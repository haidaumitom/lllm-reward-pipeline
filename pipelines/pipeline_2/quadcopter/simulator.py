"""Isaac Lab quadcopter backend for Pipeline 2.

Unlike the other Pipeline 2 environments (lunar_lander, bipedal_walker), this
backend does NOT run the simulator itself. The Isaac Lab repo already owns a
complete evaluate-by-PPO-training loop:

    scripts/reinforcement_learning/skrl/train_quadcopter_multi_reward.py

which takes a reward-spec JSON (one PPO agent per reward candidate, one slice
of the vectorized env each), trains briefly, and writes
``logs/skrl/quadcopter_multi_reward/<run>/success_rates.json``:

    {"rewards": [{"name": "llm_reward_719", "success_rate": 0.046,
                  "successful_episodes": 7193, "total_episodes": 154637,
                  "mean_final_distance_to_goal": 1.99}, ...]}

This backend therefore:

1. converts validated LLM reward candidates into that reward-spec JSON
   (named ``llm_reward_<idx>`` so results map deterministically back to
   candidate indices);
2. launches the existing Isaac training script once per batch of candidates
   (sequential subprocesses — the GPU is never shared between Isaac, vLLM
   and DPO training);
3. parses + merges every batch's success_rates.json into
   ``{candidate_idx: success_rate}`` — exactly the dict Pipeline 2's
   ``create_dataset`` consumes for DPO chosen/rejected pairing.

The reward contract is the Isaac-native vectorized one:

    def _get_rewards(self) -> torch.Tensor:   # (num_envs,)

NOT Pipeline 2's scalar ``compute_reward(self, obs) -> float``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from ..environment import Episode

# The Isaac-side validator rejects these names; mirroring them keeps bad
# rewards from burning a 15-minute PPO batch.
_ISAAC_RUNTIME_INPUTS = {
    "root_lin_vel_b", "root_ang_vel_b", "projected_gravity_b",
    "root_pos_w", "root_quat_w", "desired_pos_w",
    "reset_terminated", "reset_time_outs", "actions", "thrust", "moment",
    "step_dt",
}

_SUCCESS_RATE_NAME_RE = re.compile(r"^llm_reward_(\d+)$")


def candidate_name(idx: int) -> str:
    """Reward name inside the Isaac reward-spec JSON for candidate idx."""
    return f"llm_reward_{idx}"


def _name_to_idx(name: str) -> int | None:
    match = _SUCCESS_RATE_NAME_RE.match(name)
    return int(match.group(1)) if match else None


def build_reward_specs(valid_rewards: dict) -> dict:
    """Build the Isaac reward-spec JSON payload from validated candidates.

    valid_rewards: {idx: {"code", "prompt", "idx"}} — the dict produced by
    generate_rewards() where code defines ``_get_rewards(self)``.
    """
    specs = []
    for idx in sorted(valid_rewards):
        code = valid_rewards[idx]["code"]
        if "_get_rewards" not in code:
            raise ValueError(
                f"Candidate {idx} does not define `_get_rewards` — the "
                "quadcopter prompts must request the Isaac-native signature."
            )
        specs.append({
            "name": candidate_name(idx),
            "description": f"Pipeline 2 DPO candidate {idx}",
            "source_path": f"pipeline2://candidate/{idx}",
            "scale_by_dt": False,
            "function_name": "compute_rewards",
            "parameters": {},
            # The Isaac converter rewrites _get_rewards(self) into
            # compute_rewards(...); we rely on that same normalization.
            "function_source": _self_to_args(code),
        })
    return {"version": 2, "reward_specs": specs}


def _self_to_args(code: str) -> str:
    """Rewrite ``def _get_rewards(self):`` into ``def compute_rewards(...):``.

    The Isaac-side converter does richer rewriting of ``self`` attribute
    references into explicit function arguments; for self-contained rewards
    (all ``self.X`` replaced by dummy-env attributes at runtime) a faithful
    structural rewrite is enough: the body keeps its ``self.<attr>``
    references, which the Isaac trainer resolves through the same dummy-env
    convention. Only the def line and name change.
    """
    import re as _re

    rewritten = _re.sub(
        r"def\s+_get_rewards\s*\(\s*self\s*\)\s*->\s*torch\.Tensor\s*:",
        "def compute_rewards():",
        code,
    )
    rewritten = _re.sub(
        r"def\s+_get_rewards\s*\(\s*self\s*\)\s*:",
        "def compute_rewards():",
        rewritten,
    )
    return rewritten


def write_reward_spec_json(valid_rewards: dict, path: str | Path) -> Path:
    """Write the reward-spec JSON (append-only via artifacts.write_json)."""
    from ..artifacts import write_json

    return write_json(path, build_reward_specs(valid_rewards))


def parse_success_rates(path: str | Path) -> dict[int, float]:
    """Parse one success_rates.json into {candidate_idx: success_rate}."""
    data = json.loads(Path(path).read_text())
    out: dict[int, float] = {}
    for rec in data.get("rewards", []):
        idx = _name_to_idx(rec.get("name", ""))
        if idx is not None:
            out[idx] = float(rec.get("success_rate", 0.0))
    return out


def parse_success_rate_details(path: str | Path) -> dict[int, dict]:
    """Parse one success_rates.json keeping all per-candidate metrics."""
    data = json.loads(Path(path).read_text())
    out: dict[int, dict] = {}
    for rec in data.get("rewards", []):
        idx = _name_to_idx(rec.get("name", ""))
        if idx is not None:
            out[idx] = rec
    return out


def latest_run_summary(isaac_repo: str | Path) -> Path | None:
    """Newest success_rates.json under logs/skrl/quadcopter_multi_reward/."""
    root = Path(isaac_repo) / "logs" / "skrl" / "quadcopter_multi_reward"
    if not root.is_dir():
        return None
    runs = sorted((p for p in root.iterdir() if p.is_dir()),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    for run in runs:
        path = run / "success_rates.json"
        if path.exists():
            return path
    return None


class QuadcopterIsaacBackend:
    """SimulationBackend that evaluates candidates by running Isaac PPO."""

    def __init__(self, config: dict | None = None):
        self.config = config

    def _config(self, config: dict | None) -> dict:
        config = config or self.config
        if config is None:
            raise ValueError("QuadcopterIsaacBackend requires a configuration")
        return config

    # -- SimulationBackend protocol -------------------------------------

    def collect_episodes(self, config: dict | None = None) -> list[Episode]:
        # Evaluation happens through evaluate_rewards (PPO training inside
        # Isaac); no episode objects are needed.
        return []

    def validate_reward(self, code: str, config: dict | None = None):
        """Validate one candidate: extraction-independent static checks +
        CPU torch smoke test on a dummy env (mirrors the Isaac trainer's
        expectations)."""
        from validators.ast_validator import static_validate
        from validators.runtime_tester import runtime_test

        ok, message = static_validate(code)
        if not ok:
            return False, message, {}
        # The prompts produce Isaac-style `_get_rewards(self)`; the runtime
        # tester expects exactly that, so run it on the original code.
        return runtime_test(code)

    def evaluate_rewards(self, valid_rewards: dict, episodes, config: dict | None = None):
        """Run the Isaac PPO evaluation over all candidates (in batches).

        Returns {idx: success_rate} — the success rate of a PPO agent trained
        with each candidate reward, i.e. the fitness signal for DPO.
        """
        cfg = self._config(config)
        spec_path = write_reward_spec_json(valid_rewards, Path(cfg["scratch_dir"]) / "reward_specs.json")
        batch_size = int(cfg.get("batch_size", 20))
        idxs = sorted(valid_rewards)
        results: dict[int, float] = {}
        details: dict[int, dict] = {}

        for start in range(0, len(idxs), batch_size):
            batch = idxs[start:start + batch_size]
            print(f"[quadcopter] Isaac batch {start // batch_size + 1}: "
                  f"candidates {batch[0]}..{batch[-1]}")
            summary_path = self._run_isaac_batch(cfg, spec_path, start, len(batch))
            batch_details = parse_success_rate_details(summary_path)
            for idx in batch:
                rec = batch_details.get(idx)
                if rec is None:
                    # Candidate missing from the summary (e.g. env count not
                    # divisible by batch size): score 0 so it is never chosen.
                    results[idx] = 0.0
                    continue
                results[idx] = float(rec["success_rate"])
                details[idx] = rec
            # Persist per-batch details for build_reflection / debugging.
            from ..artifacts import write_json
            write_json(
                Path(cfg["scratch_dir"]) / f"success_rates_batch_{start:05d}.json",
                details,
            )
        return results

    # -- Isaac subprocess ------------------------------------------------

    def _run_isaac_batch(self, cfg: dict, spec_path: Path, start_index: int,
                         max_specs: int) -> Path:
        isaac_repo = Path(cfg["isaac_repo"])
        script = Path(cfg.get(
            "train_script",
            "scripts/reinforcement_learning/skrl/train_quadcopter_multi_reward.py",
        ))
        cmd = [
            str(isaac_repo / "isaaclab.sh"), "-p", str(script),
            "--task", cfg.get("task", "Isaac-Quadcopter-Direct-v0"),
            "--reward_config", str(spec_path),
            "--reward_start_index", str(start_index),
            "--max_reward_specs", str(max_specs),
            "--num_envs", str(cfg.get("num_envs", 4096)),
            "--headless",
        ]
        if cfg.get("max_iterations"):
            cmd += ["--max_iterations", str(int(cfg["max_iterations"]))]
        timeout_s = int(cfg.get("batch_timeout_s", 3600))

        before = latest_run_summary(isaac_repo)
        before_mtime = before.stat().st_mtime if before else -1.0

        print(f"[quadcopter] $ {' '.join(cmd)}")
        try:
            proc = subprocess.run(
                cmd, cwd=str(isaac_repo), timeout=timeout_s,
                capture_output=True, text=True,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"Isaac batch timed out after {timeout_s}s "
                f"(candidates {start_index}..{start_index + max_specs - 1})"
            )
        if proc.returncode != 0:
            tail = "\n".join(proc.stdout.splitlines()[-40:] + proc.stderr.splitlines()[-40:])
            raise RuntimeError(
                f"Isaac training failed (rc={proc.returncode}):\n{tail}"
            )

        after = latest_run_summary(isaac_repo)
        if after is None or after.stat().st_mtime <= before_mtime:
            raise RuntimeError("Isaac run did not produce a new success_rates.json")
        return after

    # -- Reflection -------------------------------------------------------

    def build_reflection(self, elite: dict, episodes, config: dict | None = None) -> str:
        """Feedback block for the next generation round.

        Uses the cached per-candidate PPO metrics (success rate + goal
        distance) instead of observation correlations: the elite's numbers
        come straight from its Isaac training run.
        """
        cfg = self._config(config)
        scratch = Path(cfg["scratch_dir"])
        lines = [
            "CONTEXT FROM PREVIOUS ROUNDS",
            "",
            f"Best reward found so far (PPO success-rate {elite['sr']:.3f}):",
            "",
            elite["code"],
            "",
            "Feedback:",
            "- success rate = fraction of episodes where a PPO agent trained "
            "with this reward survived to episode timeout (drone did not die)",
        ]
        detail_path = scratch / f"success_rates_batch_{elite['idx']:05d}.json"
        if detail_path.exists():
            rec = parse_success_rate_details(detail_path).get(elite["idx"], {})
            dist = rec.get("mean_final_distance_to_goal")
            eps = rec.get("total_episodes")
            if dist is not None:
                lines.append(f"- mean final distance to goal: {dist:.2f} m "
                             "(lower is better; near 2 m means goal tracking)")
            if eps is not None:
                lines.append(f"- evaluated over {eps} episodes")
        lines.append(
            "Improve on the best reward above: keep what survived, fix what "
            "crashed the drone, and keep the reward bounded and well-scaled."
        )
        return "\n".join(lines)


def load_or_create_default_config(path: str | Path | None = None) -> dict:
    """Helper for __main__: load the quadcopter config.yaml."""
    import yaml

    path = Path(path) if path else Path(__file__).resolve().parent / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)
