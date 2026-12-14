"""Evaluate held-out Direct SFT answers on the dataset's CPU state fixtures."""

import argparse
import ast
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from scripts.build_direct_sft_dataset import attribute_path, check_reward
from validators.code_extractor import extract_code_block


ROOT = Path(__file__).resolve().parents[1]
WORKER_TIMEOUT_SECONDS = 20
MAX_ANSWER_LENGTH = 16_000
TENSOR_METHODS = frozenset(
    "abs acos asin atan2 bool clamp clamp_max clamp_min clone cos cross double exp expand_as float "
    "flatten log log1p long max mean min norm pow reshape sign sin sqrt square squeeze "
    "sum tanh to transpose unsqueeze view".split()
)
TENSOR_VALUES = frozenset({"device", "dtype", "ndim", "shape", "T"})
TORCH_CALLS = {
    "torch": frozenset(
        "abs acos arccos asin atan2 cat clamp clamp_max clamp_min cos cross exp full_like "
        "full isfinite log log1p logical_and logical_not logical_or max maximum mean min minimum "
        "nan_to_num norm ones ones_like pow relu sign sin sqrt square stack sum tanh tensor "
        "where zeros zeros_like".split()
    ),
    "torch.linalg": frozenset({"norm", "vector_norm"}),
    "torch.nn.functional": frozenset({"normalize", "relu"}),
}
TORCH_VALUES = frozenset(
    "Tensor bool float float16 float32 float64 int32 int64 long linalg nn pi".split()
)
SCALAR_CALLS = frozenset({"abs", "bool", "float", "int", "len", "max", "min", "round", "sum"})
ANNOTATION_NAMES = {"dict", "str"}
NUMERIC_NODES = (
    ast.Module, ast.Import, ast.alias, ast.FunctionDef, ast.arguments, ast.arg,
    ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return, ast.Expr, ast.If, ast.IfExp,
    ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Dict,
    ast.Attribute, ast.Subscript, ast.Slice, ast.Call, ast.keyword, ast.BinOp, ast.UnaryOp,
    ast.BoolOp, ast.Compare, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.Pow, ast.MatMult, ast.BitAnd, ast.BitOr, ast.BitXor, ast.UAdd, ast.USub,
    ast.Not, ast.Invert, ast.And, ast.Or, ast.cmpop,
)


class UnsupportedCode(ValueError):
    """The candidate needs Python outside the CPU checker's numeric subset."""


def _check_attribute(node, fields, state_names):
    base = ast.unparse(node.value)
    if base in TORCH_CALLS or base == "torch.nn":
        extra = {"torch": TORCH_VALUES, "torch.nn": {"functional"}}.get(base, ())
        if node.attr in TORCH_CALLS.get(base, ()) or node.attr in extra:
            return
        raise UnsupportedCode(f"Unsupported torch attribute: {base}.{node.attr}")

    path = attribute_path(node)
    if path:
        parent = path.rpartition(".")[0]
        if (path in fields or any(field.startswith(path + ".") for field in fields)
                or parent in fields and node.attr in TENSOR_METHODS | TENSOR_VALUES):
            return
        raise UnsupportedCode(f"Input state is not declared for this recipe: self.{path}")
    if node.attr not in TENSOR_METHODS | TENSOR_VALUES | state_names:
        raise UnsupportedCode(f"Unsupported attribute: {node.attr}")


def _inspect_candidate(code, declared_state):
    tree = ast.parse(code)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    rewards = [node for node in functions if node.name == "_get_rewards"]
    if len(rewards) != 1 or ast.unparse(rewards[0].args) != "self":
        raise ValueError("Define exactly one _get_rewards(self) function.")
    if any(not isinstance(node, (ast.FunctionDef, ast.Import)) for node in tree.body):
        raise UnsupportedCode("Use function definitions and optional import torch at module level.")

    fields = {name.removeprefix("self.") for name in declared_state}
    state_names = {part for field in fields for part in field.split(".")}
    names = {node.name for node in functions}
    protected = names | SCALAR_CALLS | {"self", "torch"}
    if len(names) != len(functions) or names & (SCALAR_CALLS | {"self", "torch"}):
        raise UnsupportedCode("Use distinct names for reward helpers.")
    nodes = list(ast.walk(tree))
    locals_ = {node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    parameters = {node.arg for node in nodes if isinstance(node, ast.arg)}
    if protected & locals_ or (protected - {"self"}) & parameters:
        raise UnsupportedCode("A local variable or argument shadows a reward function or numeric helper.")

    for node in nodes:
        if not isinstance(node, NUMERIC_NODES):
            raise UnsupportedCode(f"Unsupported Python syntax: {type(node).__name__}")
        if isinstance(node, ast.Import) and (
            node not in tree.body or [(item.name, item.asname) for item in node.names] != [("torch", None)]
        ):
            raise UnsupportedCode("Only an optional top-level import torch is supported.")
        if isinstance(node, ast.FunctionDef) and (
            node not in functions or node.decorator_list or node.args.defaults or any(node.args.kw_defaults)
        ):
            raise UnsupportedCode("Use plain reward functions and helpers without defaults or decorators.")
        if isinstance(node, ast.Name) and (
            node.id.startswith("__") or node.id not in protected | locals_ | parameters | ANNOTATION_NAMES
        ):
            raise UnsupportedCode(f"Unsupported name: {node.id}")
        if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, ast.Store):
            raise UnsupportedCode("Use read-only inputs and local variables.")
        if isinstance(node, ast.Attribute):
            _check_attribute(node, fields, state_names)
        if isinstance(node, ast.Call):
            function = node.func
            if isinstance(function, ast.Name) and function.id in names | SCALAR_CALLS:
                continue
            if isinstance(function, ast.Attribute):
                base = ast.unparse(function.value)
                if function.attr in TORCH_CALLS.get(base, ()) or (
                    base not in TORCH_CALLS and function.attr in TENSOR_METHODS
                ):
                    continue
            raise UnsupportedCode(f"Unsupported call: {ast.unparse(function)}")
    return tree


def _read_by_id(path):
    records = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            prompt_id = row["id"]
            if prompt_id in records:
                raise ValueError(f"{path}: duplicate prompt ID {prompt_id}")
            records[prompt_id] = row
    return records


def _limit_worker_memory():
    # Apply the limit after loading PyTorch, whose shared libraries map large regions.
    # The fixtures contain tiny CPU batches. Allow headroom for tensor operations only.
    status = Path("/proc/self/status")
    if not status.is_file():
        return
    import resource

    vm_size = next(line for line in status.read_text().splitlines() if line.startswith("VmSize:"))
    ceiling = int(vm_size.split()[1]) * 1024 + 256 * 1024**2
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (min(soft, ceiling) if soft >= 0 else ceiling, hard))


def _worker():
    import torch

    payload = json.load(sys.stdin)
    torch.set_num_threads(1)
    _limit_worker_memory()
    recipe = payload["recipe"]
    try:
        tree = _inspect_candidate(payload["code"], recipe["state"])
        comparisons = check_reward(recipe, tree)
        result = {"status": "accepted", "behavior_checks": comparisons}
    except Exception as error:
        result = {"status": "fixture_failed", "reason": f"{type(error).__name__}: {error}"[:1000]}
    print(json.dumps(result))


def _check_answer(code, recipe):
    try:
        _inspect_candidate(code, recipe["state"])
    except UnsupportedCode as error:
        return {"status": "unsupported_code", "reason": str(error)}
    except (SyntaxError, ValueError, RecursionError) as error:
        return {"status": "invalid_code", "reason": str(error)}

    if not recipe.get("checks"):
        return {"status": "untested", "reason": "No applicable CPU fixtures."}

    try:
        result = subprocess.run(
            [sys.executable, "-m", "scripts.benchmark_direct_sft", "--worker"],
            input=json.dumps({"code": code, "recipe": recipe}),
            text=True,
            capture_output=True,
            cwd=ROOT,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                 "PYTHONDONTWRITEBYTECODE": "1"},
            timeout=WORKER_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timed_out", "reason": f"CPU fixture check exceeded {WORKER_TIMEOUT_SECONDS} seconds."}
    if result.returncode:
        return {"status": "worker_failed", "reason": f"CPU fixture worker exited with status {result.returncode}."}
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return {"status": "worker_failed", "reason": "The CPU fixture worker did not return a result."}


def _counts(records):
    statuses = Counter(record["status"] for record in records)
    accepted = statuses["accepted"]
    return {
        "total": len(records),
        "accepted": accepted,
        "acceptance_rate": accepted / len(records) if records else 0.0,
        "status_counts": dict(sorted(statuses.items())),
    }


def evaluate_benchmark(*, dataset_dir, generations_path, report_path):
    """Match saved generations to held-out prompts and write the acceptance report."""
    dataset_dir = Path(dataset_dir)
    prompts = _read_by_id(dataset_dir / "benchmark.jsonl")
    generations = _read_by_id(Path(generations_path))
    recipes = {row["id"]: row for row in json.loads(
        (dataset_dir / "recipes.json").read_text(encoding="utf-8")
    )["recipes"]}
    if not prompts or generations.keys() - prompts.keys():
        raise ValueError("Generated prompt IDs must belong to this Direct benchmark.")
    for prompt_id, row in generations.items():
        prompt = prompts[prompt_id]
        if any(row[key] != prompt[key] for key in ("messages", "task_id", "recipe_id")):
            raise ValueError(f"{prompt_id}: generation metadata differs from the benchmark prompt.")

    results = []
    checked = {}
    for prompt_id, prompt in prompts.items():
        recipe_id = prompt["recipe_id"]
        record = {"id": prompt_id, "task_id": prompt["task_id"], "recipe_id": recipe_id}
        if "evaluation_kind" in prompt:
            record["evaluation_kind"] = prompt["evaluation_kind"]
        answer = generations.get(prompt_id, {}).get("generated_answer")
        if not isinstance(answer, str) or not answer.strip():
            record.update(status="missing_answer", reason="No generated answer was saved for this prompt.")
        elif len(answer) > MAX_ANSWER_LENGTH:
            record.update(status="unsupported_code", reason="Generated answer exceeds the code length limit.")
        elif not (code := extract_code_block(answer)):
            record.update(status="invalid_code", reason="No Python reward function was found in the answer.")
        else:
            key = recipe_id, code
            if key not in checked:
                checked[key] = _check_answer(code, recipes[recipe_id])
            record.update(checked[key], code=code)
        results.append(record)

    by_task = {
        task_id: _counts([row for row in results if row["task_id"] == task_id])
        for task_id in sorted({row["task_id"] for row in results})
    }
    report = {
        "scope": "Held-out reward code and task-specific CPU behavior fixtures",
        "totals": _counts(results),
        "by_task": by_task,
        "records": results,
    }
    categories = sorted({row["evaluation_kind"] for row in results if "evaluation_kind" in row})
    if categories:
        report["by_evaluation_kind"] = {
            name: _counts([row for row in results if row.get("evaluation_kind") == name]) for name in categories
        }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    if sys.argv[1:] == ["--worker"]:
        _worker()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data" / "direct_sft")
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_benchmark(
        dataset_dir=args.dataset_dir, generations_path=args.generations, report_path=args.report
    )
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    main()
