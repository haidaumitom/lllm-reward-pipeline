#!/usr/bin/env python3
"""Entry point for Pipeline 2 (Quadcopter / Isaac Lab): reward DPO loop.

Usage:
    python -m pipelines.pipeline_2.quadcopter --iterations 2
    python -m pipelines.pipeline_2.quadcopter --evaluate-only   # cheap loop test

`--evaluate-only` skips vLLM + DPO and evaluates a handful of tiny synthetic
candidates through the real Isaac batch runner, to validate the bridge
(reward-spec JSON -> Isaac -> success_rates.json) without a GPU-hungry full run.
"""
import os

# Reduce CUDA fragmentation for the bnb dequant allocations.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# MUST be imported before transformers/peft (which pipeline->dpo pulls in):
# unsloth's memory-saving fast patches only apply when it is imported first.
import unsloth  # noqa: F401,E402

from copy import deepcopy
from pathlib import Path

from ..pipeline import resolve_output_dir, run
from .prompts import TEST_PROMPTS, with_context
from .simulator import QuadcopterIsaacBackend, load_or_create_default_config

HERE = Path(__file__).resolve().parent


def _evaluate_only(cfg: dict) -> None:
    """Validate the Isaac bridge with tiny synthetic candidates (no vLLM/DPO)."""
    from ..artifacts import write_json

    good = (
        "import torch\n"
        "def _get_rewards(self) -> torch.Tensor:\n"
        "    distance_to_goal = torch.linalg.norm(\n"
        "        self._desired_pos_w - self._robot.data.root_pos_w, dim=1)\n"
        "    return 1.0 - torch.tanh(distance_to_goal / 0.8)\n"
    )
    bad = (
        "import torch\n"
        "def _get_rewards(self) -> torch.Tensor:\n"
        "    return torch.zeros(self._robot.data.root_pos_w.shape[0])\n"
    )
    valid = {0: {"idx": 0, "code": good, "prompt": "synthetic"},
             1: {"idx": 1, "code": bad, "prompt": "synthetic"}}

    backend = QuadcopterIsaacBackend(cfg)
    for idx, rec in valid.items():
        ok, msg, _metrics = backend.validate_reward(rec["code"])
        print(f"candidate {idx}: validate={ok} ({msg})")

    rates = backend.evaluate_rewards(valid, [], cfg)
    print("success rates:", rates)
    write_json(Path(cfg["scratch_dir"]) / "evaluate_only_result.json", rates)
    print("bridge OK")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Pipeline 2: Quadcopter (Isaac Lab) reward DPO loop")
    p.add_argument("--iterations", type=int, default=None,
                   help="override config iterations")
    p.add_argument("--evaluate-only", action="store_true",
                   help="run the Isaac bridge on synthetic candidates and exit")
    p.add_argument("--output-dir", help="continue an existing run directory")
    a = p.parse_args()

    cfg = load_or_create_default_config(HERE / "config.yaml")
    if a.iterations is not None:
        cfg["iterations"] = a.iterations

    if a.evaluate_only:
        cfg["scratch_dir"] = str(resolve_output_dir(cfg["scratch_dir"]))
        _evaluate_only(cfg)
        raise SystemExit(0)

    run_cfg = deepcopy(cfg)
    run(
        iterations=a.iterations,
        output_dir=a.output_dir,
        config=run_cfg,
        backend=QuadcopterIsaacBackend(run_cfg),
        base_prompts=TEST_PROMPTS[: run_cfg["prompts"]["num_prompts"]],
        context_builder=with_context,
    )
