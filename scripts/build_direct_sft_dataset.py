"""Assemble the Direct-task SFT dataset from authored reward recipes."""

import argparse
import ast
import csv
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from validators.ast_validator import static_validate


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "direct_sft"
SPLITS = ("train", "validation", "test")
AGENT_KEYS = {
    "Isaac-Cart-Double-Pendulum-Direct-v0": ("cart", "pendulum"),
    "Isaac-Shadow-Hand-Over-Direct-v0": ("right_hand", "left_hand"),
}


def attribute_path(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name) and node.id == "self":
        return ".".join(reversed(parts))
    return None


def inspect_reward(recipe):
    code = recipe["answer"].strip()
    valid, reason = static_validate(code)
    if not valid:
        raise ValueError(f"{recipe['id']}: {reason}")
    tree = ast.parse(code)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    reward, = [node for node in functions if node.name == "_get_rewards"]
    if reward.decorator_list or ast.unparse(reward.args) != "self":
        raise ValueError(f"{recipe['id']}: expected an undecorated _get_rewards(self)")

    # Match the most specific attribute in each chain, such as self._robot.data.root_pos_w.
    parents = {node.value for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    declared = {name.removeprefix("self.") for name in recipe["state"]}
    used = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or node in parents:
            continue
        path = attribute_path(node)
        if path:
            # A final attribute such as .square is usually a tensor method.
            fields = [name for name in declared if path == name or path.startswith(name + ".")]
            used.add(max(fields, key=len, default=path))
    if used != declared:
        raise ValueError(f"{recipe['id']}: state mismatch, used {sorted(used)}, declared {sorted(declared)}")

    return tree


def fixture_tensors(value):
    if isinstance(value, dict):
        if "tensor" in value:
            yield value
        else:
            for item in value.values():
                yield from fixture_tensors(item)


def fixture_value(value, index):
    import torch

    if not isinstance(value, dict):
        return value
    if "tensor" not in value:
        return {key: fixture_value(item, index) for key, item in value.items()}
    data = value["tensor"]
    if index is not None and value.get("batched", True):
        data = data[index:index + 1]
    return torch.tensor(data)


def make_env(values, index=None):
    env = SimpleNamespace()
    for path, value in values.items():
        *parents, attr = path.split(".")
        owner = env
        for parent in parents:
            if not hasattr(owner, parent):
                setattr(owner, parent, SimpleNamespace())
            owner = getattr(owner, parent)
        setattr(owner, attr, 1 if path == "num_envs" and index is not None else fixture_value(value, index))
    return env


def reward_scores(value, agents, size, label):
    import torch

    scores = value if agents else {"environment": value}
    keys = set(agents or ("environment",))
    if not isinstance(scores, dict) or set(scores) != keys:
        raise ValueError(f"{label}: expected reward keys {sorted(keys)}")
    for score in scores.values():
        if (not isinstance(score, torch.Tensor) or score.shape != (size,)
                or not score.is_floating_point() or not torch.isfinite(score).all()):
            raise ValueError(f"{label}: expected {size} finite floating-point scores")
    return scores


def check_reward(recipe, tree):
    import torch

    namespace = {"torch": torch}
    exec(compile(tree, f"<{recipe['id']}>", "exec"), namespace)
    reward = torch.no_grad()(namespace["_get_rewards"])
    comparison_count = 0
    expected_state = {name.removeprefix("self.") for name in recipe["state"]}
    agents = AGENT_KEYS.get(recipe["task_id"])
    for check in recipe["checks"]:
        label = f"{recipe['id']} / {check['name']}"
        values = check["state"]
        if set(values) != expected_state:
            raise ValueError(f"{label}: fixture must supply exactly the declared state")
        sizes = {
            len(tensor["tensor"]) for value in values.values()
            for tensor in fixture_tensors(value) if tensor.get("batched", True)
        }
        if "num_envs" in values:
            sizes.add(values["num_envs"])
        if len(sizes) != 1 or min(sizes) < 2:
            raise ValueError(f"{label}: expected at least two environments and consistent batch sizes")
        size = sizes.pop()
        env = make_env(values)
        scores_by_agent = reward_scores(reward(env), agents, size, label)
        if recipe.get("shared_agent_reward"):
            first, *others = scores_by_agent.values()
            for other in others:
                torch.testing.assert_close(other, first, rtol=0, atol=0, msg=f"{label}: expected a shared team score")

        for i in range(size):
            # A state's score must remain the same when evaluated alone.
            alone = reward_scores(reward(make_env(values, i)), agents, 1, label)
            for agent, scores in scores_by_agent.items():
                torch.testing.assert_close(alone[agent], scores[i:i + 1], msg=f"{label}: score depends on the batch")
        for path, value in values.items():
            if any(fixture_tensors(value)):
                current = env
                for part in path.split("."):
                    current = getattr(current, part)
                torch.testing.assert_close(current, fixture_value(value, None), msg=f"{label}: changed {path}")

        for agent in check.get("agents", scores_by_agent):
            scores = scores_by_agent[agent]
            for better, worse in check.get("greater", []):
                if not scores[better] > scores[worse]:
                    raise ValueError(f"{label}: expected state {better} to score above state {worse}; {scores.tolist()}")
                comparison_count += 1
            for first, second in check.get("equal", []):
                torch.testing.assert_close(scores[first], scores[second], msg=f"{label}: expected equal scores")
                comparison_count += 1
            for index, expected in check.get("expected", []):
                torch.testing.assert_close(
                    scores[index], scores.new_tensor(expected), rtol=0, atol=0, msg=f"{label}: expected {expected}"
                )
                comparison_count += 1

    if comparison_count == 0:
        raise ValueError(f"{recipe['id']}: at least one behavioral comparison is required")
    return comparison_count


def make_prompt(recipe, objective, task, *, within_task=False):
    inputs = "\n".join(f"- `{path}` — {description}" for path, description in recipe["state"].items())
    requirements = "\n".join(f"- {text}" for text in recipe["requirements"])
    contract = "one finite floating-point score per environment"
    if task["agent_mode"] == "multi-agent":
        agent_keys = " and ".join(f"`{key}`" for key in AGENT_KEYS[task["task_id"]])
        agent_reward = "a finite floating-point tensor of shape (N,)" if within_task else contract
        contract = f"a dictionary with keys {agent_keys} and {agent_reward} for each agent"
    elif within_task:
        contract = "a finite floating-point tensor of shape (N,), one score per environment"
    helpers = " Define any helper functions at the top level, beside _get_rewards." if within_task else ""
    return (
        f"Write a reward function for {task['robot']} in the Isaac Lab Direct task `{task['task_id']}`.\n\n"
        f"{objective}\n\nRequirements\n{requirements}\n\nAvailable state\n{inputs}\n\n"
        f"Return raw Python defining _get_rewards(self), with {contract}. "
        "PyTorch is available as torch. Use the listed state as read-only input. "
        f"The environment handles resets and bookkeeping separately.{helpers}"
    )


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipes", type=Path, default=DATA_DIR / "recipes.json")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--check-fixtures", action="store_true", help="execute only the recipes that have CPU fixtures")
    args = parser.parse_args()
    package = json.loads(args.recipes.read_text(encoding="utf-8"))
    within_task = package.get("split_strategy") == "within_task"
    with (ROOT / "Direct" / "tasks.csv").open(newline="", encoding="utf-8") as file:
        tasks = {row["task_id"]: row for row in csv.DictReader(file)}
    with (ROOT / "Direct" / "reward_functions.csv").open(newline="", encoding="utf-8") as file:
        references = {row["reward_id"]: row for row in csv.DictReader(file)}

    rows_by_split = {split: [] for split in SPLITS}
    family_splits = {}
    design_splits = {}
    answer_splits = {}
    prompt_set = set()
    recipe_ids = set()
    fixture_count = 0
    fixture_recipe_count = 0
    behavior_count = 0
    benchmark_recipes = set()
    for recipe in package["recipes"]:
        recipe_id = recipe["id"]
        if recipe_id in recipe_ids:
            raise ValueError(f"Duplicate recipe {recipe_id}")
        recipe_ids.add(recipe_id)
        split = recipe["split"] if within_task else package["split_by_group"][recipe["group"]]
        task = tasks[recipe["task_id"]]
        constant = task["reward_kind"].startswith("constant")
        design_id = recipe.get("design_id", recipe_id)
        if split not in SPLITS:
            raise ValueError(f"{recipe_id}: expected a known split")
        tree = inspect_reward(recipe)
        previous_split = answer_splits.setdefault(ast.dump(tree), split)
        if previous_split != split and not (within_task and constant):
            raise ValueError(f"{recipe_id}: the same answer code crosses splits")
        checks = recipe.get("checks", [])
        if within_task:
            if not constant and design_splits.setdefault(design_id, split) != split:
                raise ValueError(f"{recipe_id}: a behavior-dependent reward design crosses splits")
            if recipe.get("benchmark"):
                if split != "test" or not checks:
                    raise ValueError(f"{recipe_id}: benchmark recipes need held-out prompts and CPU fixtures")
                benchmark_recipes.add(recipe_id)
        if checks:
            fixture_count += len(checks)
            fixture_recipe_count += 1
            if args.check_fixtures:
                behavior_count += check_reward(recipe, tree)

        targets = [task, *(tasks[task_id] for task_id in recipe.get("aliases", []))]
        same_fields = ("agent_mode", "reward_family") if within_task else ("agent_mode", "reward_family", "robot")
        for variant_index, variant in enumerate(targets):
            if variant["source_scope"] != "Isaac Lab commit" or any(
                variant[key] != task[key] for key in same_fields
            ):
                raise ValueError(f"{recipe_id}: expected a committed Direct variant of {task['task_id']}")
            if not within_task and family_splits.setdefault(variant["reward_family"], split) != split:
                raise ValueError(f"{recipe_id}: the upstream reward family crosses splits")
            reference = references[variant["reward_id"]]
            objectives = recipe["objectives"]
            if variant_index and not within_task:
                # One prompt records each equivalent variant without multiplying its paraphrases.
                start = (variant_index - 1) % len(objectives)
                objectives = objectives[start:start + 1]
            for index, objective in enumerate(objectives, start=1):
                prompt = make_prompt(recipe, objective, variant, within_task=within_task)
                if prompt in prompt_set:
                    raise ValueError(f"{recipe_id}: duplicate prompt")
                prompt_set.add(prompt)
                row_id = f"{recipe_id}_{index:02d}"
                if variant_index:
                    row_id = f"{recipe_id}_alias_{variant_index:02d}"
                    if within_task:
                        row_id += f"_{index:02d}"
                row = {
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": recipe["answer"].strip()},
                    ],
                    "id": row_id,
                    "recipe_id": recipe_id,
                    "task_id": variant["task_id"],
                    "robot": variant["robot"],
                    "reward_family": variant["reward_family"],
                    "source_commit": variant["isaaclab_commit"],
                    "reference_reward": reference["reward_source"],
                    "agent_mode": variant["agent_mode"],
                    "reward_kind": variant["reward_kind"],
                    "equivalent_task_variant": bool(variant_index),
                    "integration_note": recipe.get("integration_note", ""),
                }
                if within_task:
                    row["design_id"] = design_id
                    row["evaluation_kind"] = "constant_contract" if constant else "reward_behavior"
                rows_by_split[split].append(row)

    if not all(rows_by_split.values()):
        raise ValueError("Training, validation, and test splits must each contain examples")
    expected_tasks = {task_id for task_id, task in tasks.items() if task["source_scope"] == "Isaac Lab commit"}
    covered_tasks = {row["task_id"] for rows in rows_by_split.values() for row in rows}
    if covered_tasks != expected_tasks:
        raise ValueError(f"Missing upstream Direct tasks: {sorted(expected_tasks - covered_tasks)}")
    if within_task:
        for split, rows in rows_by_split.items():
            counts = Counter(row["task_id"] for row in rows)
            designs = {task_id: set() for task_id in counts}
            for row in rows:
                designs[row["task_id"]].add(row["design_id"])
            rows_per_task = 12 if split == "train" else 2
            designs_per_task = 6 if split == "train" else 2
            for task_id in expected_tasks:
                constant = tasks[task_id]["reward_kind"].startswith("constant")
                if counts[task_id] != (1 if constant else rows_per_task):
                    raise ValueError(f"{split}: unexpected row count for {task_id}")
                if len(designs[task_id]) != (1 if constant else designs_per_task):
                    raise ValueError(f"{split}: unexpected reward-design count for {task_id}")
        benchmark_rows = [row for row in rows_by_split["test"] if row["recipe_id"] in benchmark_recipes]
        if Counter(row["task_id"] for row in benchmark_rows) != Counter({task_id: 1 for task_id in expected_tasks}):
            raise ValueError("The benchmark must contain exactly one held-out prompt for every task")
    else:
        benchmark_rows = [
            row for row in rows_by_split["test"]
            if not row["equivalent_task_variant"] and not row["reward_kind"].startswith("constant")
        ]
    benchmarks = [{**row, "messages": row["messages"][:1]} for row in benchmark_rows]
    manifest = {
        "dataset": "direct_sft_v0",
        "examples": "Authored scoring functions informed by pinned Isaac Lab Direct task references",
        "coverage": {
            "scope": "All registered Direct tasks in the pinned Isaac Lab commit",
            "task_ids": len(covered_tasks),
            "robot_or_system_labels": len({tasks[task_id]["robot"] for task_id in covered_tasks}),
            "upstream_reward_families": len({tasks[task_id]["reward_family"] for task_id in covered_tasks}),
            "authored_recipes": len(recipe_ids),
            "equivalent_task_variant_rows": sum(
                row["equivalent_task_variant"] for rows in rows_by_split.values() for row in rows
            ),
            "constant_environment_reward_tasks": sorted(
                task_id for task_id in covered_tasks if tasks[task_id]["reward_kind"].startswith("constant")
            ),
        },
        "splits": {
            split: {
                "rows": len(rows),
                "reward_designs": len({row["recipe_id"] for row in rows}),
                "tasks": dict(sorted(Counter(row["task_id"] for row in rows).items())),
                "reward_families": sorted({row["reward_family"] for row in rows}),
            }
            for split, rows in rows_by_split.items()
        },
        "distinct_answer_syntax_trees": len(answer_splits),
        "prompt_only_benchmark_rows": len(benchmarks),
        "benchmark_scope": "Test recipes for task rewards, with one set of prompts per recipe and the answers removed",
        "validation": {
            "structure": "Syntax, declared state, upstream task coverage, and split isolation checked",
            "recipes_with_cpu_fixtures": fixture_recipe_count,
            "paired_state_fixtures_available": fixture_count,
            "paired_state_fixtures_executed": fixture_count if args.check_fixtures else 0,
            "behavior_comparisons_executed": behavior_count,
            "simulator_runs": 0,
        },
    }
    if within_task:
        manifest["split_strategy"] = "within_task"
        manifest["benchmark_scope"] = "One held-out prompt per pinned Direct task, with constant contracts reported separately"
        manifest["benchmark_categories"] = dict(Counter(row["evaluation_kind"] for row in benchmarks))
        manifest["validation"]["structure"] = (
            "Syntax, declared state, task coverage in every split, and behavior-dependent reward-design isolation checked"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in rows_by_split.items():
        write_jsonl(args.output_dir / f"{split}.jsonl", rows)
    write_jsonl(args.output_dir / "benchmark.jsonl", benchmarks)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
