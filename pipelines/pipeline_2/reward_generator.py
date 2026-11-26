"""Reward generation via vLLM + code extraction/validation for Pipeline 2.

Adapted from the vllm-reward-pipeline project: loads the base 4-bit model once,
attaches the current DPO LoRA adapter, batch-generates a reward per prompt, then
extracts and validates each reward (syntax + runtime smoke test).

The interface contract is: ``def compute_reward(self, obs: np.ndarray) -> float``.
Rewards that fail validation are saved as ``rejected_*.py`` and excluded from
simulation (their success rate is treated as 0.0).
"""

from __future__ import annotations

import ast
import contextlib
import io
import math
import os
import re
import time
from pathlib import Path

from .artifacts import write_json, write_text

REWARD_NAME_RE = re.compile(r"^reward_(\d+)(?:\.v(\d+))?$")


def extract_code(text: str) -> str | None:
    m = re.search(r"\s*```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    if "def compute_reward" in text:
        return text.strip()
    return None


FORBIDDEN_CALLS = {"exec", "eval", "open", "__import__", "compile", "input",
                   "getattr", "setattr", "delattr", "vars", "globals", "locals", "dir"}
ALLOWED_MODULES = {"numpy", "np", "math", "gym", "gymnasium"}
# Anything that can run for an unbounded time inside a single-step reward has to
# go: we score rewards by executing them over hundreds of trajectory steps, and
# a `while True` / generator / recursive helper would hang the whole pipeline
# with no way to recover. Rewards are stateless obs->float maps; loops are never
# needed, and the contract explicitly forbids helper functions.
LOOP_NODES = (ast.While, ast.For, ast.AsyncFor,
              ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
              ast.Yield, ast.YieldFrom)


def _recursive_call(tree) -> str | None:
    """Return the name of a function that calls another defined function."""
    func_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                    and node.func.id in func_names:
                return node.func.id
    return None


def validate(code: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"
    fns = [n for n in ast.walk(tree)
           if isinstance(n, ast.FunctionDef) and n.name == "compute_reward"]
    if not fns:
        return False, "missing `def compute_reward(self, obs)`"
    for fn in fns:
        a = fn.args
        scope = [n.arg for n in (a.posonlyargs + a.args)]
        if len(scope) != 2 or a.vararg is not None or a.kwarg is not None \
                or a.kwonlyargs:
            return False, f"`compute_reward` must take exactly (self, obs), got {scope}"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = (getattr(node, "module", None) or
                   (node.names[0].name if node.names else ""))
            root = mod.split(".")[0]
            if root not in ALLOWED_MODULES:
                return False, f"forbidden import: {mod}"
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                and node.value.id == "self":
            return False, "forbidden: touching `self` (reward must be stateless)"
        if isinstance(node, (ast.Name, ast.Attribute)):
            attr = getattr(node, "attr", None) or node.id
            if attr in {"os", "sys", "subprocess", "pathlib", "shutil", "__class__", "__mro__"} \
                    or (isinstance(node, ast.Attribute) and getattr(node, "attr", "").startswith("__")):
                return False, f"forbidden reference: {attr}"
    for node in ast.walk(tree):
        if isinstance(node, LOOP_NODES):
            return False, f"forbidden: {type(node).__name__} (single-step rewards must not loop)"
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else None
            if name is not None and name in FORBIDDEN_CALLS:
                return False, f"forbidden call: {name}"
            if isinstance(f, ast.Attribute) and getattr(f, "attr", "").startswith("__"):
                return False, f"forbidden dunder access: {f.attr}"
    if (rec := _recursive_call(tree)):
        return False, f"forbidden recursion: `{rec}` calls another defined function"
    return True, "ok"


def _extract_reward_fn(ns: dict):
    """Return compute_reward from module ns, unwrapping class-wrapped methods."""
    fn = ns.get("compute_reward")
    if fn is not None:
        return fn
    for v in ns.values():
        if isinstance(v, type) and hasattr(v, "compute_reward"):
            return v.compute_reward
    return None


def runtime_ok(code: str, obs_dim: int = 8) -> tuple[bool, str, dict]:
    import numpy as np

    # Silence debug prints / numpy warnings emitted by the generated code itself.
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            fake_self = type("E", (), {"obs": np.zeros(obs_dim, dtype=np.float32)})()
            ns = {"np": np, "self": fake_self}
            try:
                exec(code, ns)
                fn = _extract_reward_fn(ns)
                if fn is None:
                    return False, "no compute_reward after exec", {}
                val = fn(fake_self, np.zeros(obs_dim, dtype=np.float32))
            except Exception as e:
                return False, f"runtime error: {e}", {}
    finally:
        buf.read()
    if isinstance(val, bool):
        val = float(val)
    if isinstance(val, np.generic):
        val = val.item()
    if not isinstance(val, (int, float)):
        return False, f"returned {type(val).__name__}, expected float", {}
    val = float(val)
    if not math.isfinite(val):
        return False, f"returned non-finite reward {val}", {}
    return True, "ok", {"value": val}


def validate_reward(code: str, obs_dim: int = 8) -> tuple[bool, str, dict]:
    ok, message = validate(code)
    if not ok:
        return False, message, {}
    return runtime_ok(code, obs_dim=obs_dim)


QWEN_CHAT_TEMPLATE = (
    "{% if messages[0]['role'] == 'system' %}"
    "{{ '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}"
    "{% else %}"
    "{{ '<|im_start|>system\\nYou are Qwen, a helpful assistant.<|im_end|>\\n' }}"
    "{% endif %}"
    "{% for message in messages %}"
    "{% if message.role == 'user' %}"
    "{{ '<|im_start|>user\\n' + message.content + '<|im_end|>\\n' }}"
    "{% elif message.role == 'assistant' %}"
    "{{ '<|im_start|>assistant\\n' + message.content + '<|im_end|>\\n' }}"
    "{% endif %}"
    "{% endfor %}"
    "{{ '<|im_start|>assistant\\n' }}"
)


class VLLMClient:
    def __init__(self, base_model: str, adapter_path: str | None, cfg: dict):
        from vllm import LLM
        from vllm.transformers_utils.chat_templates.registry import (
            register_chat_template_fallback_path,
        )
        from pathlib import Path

        # Qwen2.5-Coder bnb-4bit ships without a chat template; this vllm
        # build resolves templates via its registry, so register the standard
        # Qwen template that the engine's renderer will use for model_type=qwen2.
        register_chat_template_fallback_path(
            "qwen2",
            Path(__file__).parent / "qwen_chat_template.jinja",
        )
        self.llm = LLM(
            model=base_model,
            trust_remote_code=True,
            enable_lora=bool(adapter_path),
            max_model_len=cfg["max_model_len"],
            gpu_memory_utilization=cfg["gpu_memory_utilization"],
            enforce_eager=cfg["enforce_eager"],
        )
        self._lora = None
        if adapter_path:
            from vllm.lora.request import LoRARequest
            self._lora = LoRARequest("adapter", 1, adapter_path)
        self.cfg = cfg

    def shutdown(self):
        """Free the GPU by stopping the vLLM engine. Must be called before
        DPO training, which needs the same GPU.
        vLLM 0.27's `LLM` has no shutdown(); reach into the engine core, then
        fall back to killing the engine subprocess (SIGKILL) so it cannot
        survive and block DPO training."""
        llm = getattr(self, "llm", None)
        if llm is None:
            return
        # 1) polite: call shutdown on the engine core hierarchy.
        engine = getattr(llm, "llm_engine", None)
        core = getattr(engine, "engine_core", None)
        for obj in (llm, engine, core):
            for meth in ("shutdown", "terminate"):
                fn = getattr(obj, meth, None)
                if fn is None:
                    continue
                try:
                    fn()
                    break
                except Exception:
                    continue
        # 2) hard: kill any child python process our LLM spawned that still
        #    holds a CUDA context (the EngineCore). Requiring clean API
        #    shutdown has repeatedly been unreliable on this box.
        try:
            for pid in os.listdir("/proc"):
                if not pid.isdigit():
                    continue
                try:
                    cmdline = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="ignore")
                    environ = open(f"/proc/{pid}/environ", "rb").read().decode(errors="ignore")
                except Exception:
                    continue
                if "vllm" not in cmdline and "EngineCore" not in cmdline and \
                        "MULTIPROCESS_METHOD=spawn" not in environ:
                    continue
                try:
                    ppid = int(open(f"/proc/{pid}/stat").read().split()[3])
                except Exception:
                    continue
                if ppid == os.getpid():
                    os.kill(int(pid), 9)
                    print(f"killed lingering vLLM engine pid {pid}")
        except Exception:
            pass

    def generate_batch(self, prompts: list[str]) -> list[str]:
        from vllm import SamplingParams
        sp = SamplingParams(
            max_tokens=self.cfg["max_tokens"],
            temperature=self.cfg["temperature"],
            top_p=self.cfg["top_p"],
            top_k=self.cfg["top_k"],
            repetition_penalty=1.1,
        )
        messages = [[{"role": "user", "content": p}] for p in prompts]
        outputs = self.llm.chat(messages=messages, sampling_params=sp, lora_request=self._lora)
        return [o.outputs[0].text for o in outputs]


def generate_rewards(client, prompts, out_dir: Path, logs_dir: Path,
                     reward_validator=validate_reward):
    """Generate and validate rewards for all prompts."""
    t0 = time.time()
    raw = client.generate_batch(prompts)
    print(f"batch complete: {len(raw)} in {time.time()-t0:.1f}s")

    valid: dict[int, dict] = {}
    for i, text in enumerate(raw):
        code = extract_code(text)
        if code is None:
            _save(out_dir, logs_dir, f"rejected_{i}", "# no code extracted\n", i, text)
            continue
        ok, message, metrics = reward_validator(code)
        if not ok:
            _save(out_dir, logs_dir, f"rejected_{i}", code, i, text, reason=message)
            continue
        _save(out_dir, logs_dir, f"reward_{i}", code, i, text, status="accepted", metrics=metrics)
        valid[i] = {"idx": i, "code": code, "prompt": prompts[i]}
    print(f"valid rewards: {len(valid)}/{len(raw)}")
    return valid


def _save(out_dir, logs_dir, name, code, idx, raw, reason=None, status=None, metrics=None):
    status = status or (f"rejected: {reason}" if reason else "rejected")
    meta = {
        "candidate_index": idx,
        "code": code,
        "raw_output": raw,
        "status": status,
    }
    if reason:
        meta["reason"] = reason
    if metrics:
        meta["metrics"] = metrics
    write_text(out_dir / f"{name}.py", code)
    write_json(logs_dir / f"{name}.json", meta)
