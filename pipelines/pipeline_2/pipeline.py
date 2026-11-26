"""Iterative reward-generation, simulation, and DPO orchestration.

The default backend is Lunar Lander; external simulators can provide a
``SimulationBackend`` without changing the training loop.
"""
from __future__ import annotations

import gc
import json
import os
import re
import subprocess
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import yaml

from .artifacts import (
    artifact_paths,
    complete_marker,
    latest_artifact,
    read_json,
    stage_is_complete,
    write_json,
    write_jsonl,
)
from .dpo import create_dataset, train
from .reward_generator import VLLMClient, generate_rewards

HERE = Path(__file__).resolve().parent


def _iter_int(path: Path) -> int:
    """Numeric iteration number from a `iteration_N` path (globs are lexicographic,
    so `iteration_10` would otherwise sort before `iteration_2`)."""
    return int(path.name.split("_")[1])


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _default_backend(config: dict):
    from .lunar_lander.simulator import LunarLanderBackend
    return LunarLanderBackend(config)


def flights(config: dict):
    from .lunar_lander.simulator import flights as lunar_flights
    return lunar_flights(config)


def build_reflection(best: dict, trajectories) -> str:
    from .lunar_lander.simulator import build_reflection as lunar_reflection
    return lunar_reflection(best, trajectories)


def with_context(base_prompts: list[str], context: str | None) -> list[str]:
    from .lunar_lander.prompts import with_context as lunar_with_context
    return lunar_with_context(base_prompts, context)


def compute_success_rates(valid_rewards: dict, cfg, trajs=None):
    from .lunar_lander.simulator import compute_success_rates as lunar_rates
    return lunar_rates(valid_rewards, cfg, trajs)


def reward_details(code, trajs):
    from .lunar_lander.simulator import reward_details as lunar_details
    return lunar_details(code, trajs)


def obs_success_corr(trajs):
    from .lunar_lander.simulator import obs_success_corr as lunar_corr
    return lunar_corr(trajs)


def resolve_output_dir(root: str | Path, requested: str | Path | None = None) -> Path:
    if requested is not None:
        path = Path(requested).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Output directory does not exist: {path}")
        return path

    root = Path(root).expanduser().resolve()
    while True:
        path = root / f"run_{datetime.now():%Y%m%d_%H%M%S_%f}"
        try:
            path.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return path


def _load_best(output_dir: Path) -> dict | None:
    snapshots = [(path, read_json(path)) for path in (output_dir / "best").glob("*.json")]
    if snapshots:
        return max(snapshots, key=lambda item: (float(item[1].get("sr", float("-inf"))), item[0].name))[1]
    p = output_dir / "best.json"
    if p.exists():
        return read_json(p)
    return None


def _seed_best(output_dir: Path, base_prompts: list, cfg, backend=None) -> dict | None:
    best = None
    episodes = None
    for it_dir in sorted(output_dir.glob("iteration_*/dpo_lora"), key=lambda d: _iter_int(d.parent)):
        it = it_dir.parent
        sr_p = latest_artifact(it / "success_rates.json")
        if sr_p is None:
            continue
        sr = {int(k): float(v) for k, v in read_json(sr_p).items()}
        idx = max(sr, key=sr.get)
        code_paths = artifact_paths(it / "rewards" / f"reward_{idx}.py")
        if not code_paths:
            continue
        code_path = code_paths[-1]
        elite = {"idx": idx, "sr": sr[idx], "code": code_path.read_text(),
                 "prompt": base_prompts[idx]}
        if best is None or elite["sr"] > best["sr"]:
            if backend is None:
                elite["reflection"] = build_reflection(elite, flights(cfg))
            else:
                if episodes is None:
                    episodes = backend.collect_episodes(cfg)
                elite["reflection"] = backend.build_reflection(elite, episodes, cfg)
            best = elite
    if best:
        write_json(output_dir / "best" / "seeded.json", best)
        write_json(output_dir / "best.json", best)
        print(f"seeded best from completed iterations: sr={best['sr']:.3f}")
    return best


def clear_gpu():
    """Free the GPU of stale vLLM/torch processes left over from previous runs.
    Only targets processes whose command line identifies a vLLM/EngineCore worker,
    so it never SIGKILLs unrelated CUDA jobs on a shared box. Never kills our own
    process (importing unsloth/torch creates a CUDA compute context for this very
    PID, which would otherwise be killed)."""
    def _looks_like_engine(pid: int) -> bool:
        try:
            cmdline = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="ignore")
        except OSError:
            return False
        return "vllm" in cmdline or "EngineCore" in cmdline
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            capture_output=True, text=True).stdout
        for line in out.strip().splitlines():
            if not line:
                continue
            pid, name = line.split(",", 1)
            pid = pid.strip()
            if not pid.isdigit() or int(pid) == os.getpid() or not _looks_like_engine(int(pid)):
                continue
            try:
                os.kill(int(pid), 9)
                print(f"killed stale GPU process {pid} ({name.strip()})")
            except ProcessLookupError:
                pass
    except Exception:
        pass


def free_gpu_mem():
    """Drop the DPO training model + release cached GPU blocks so the next
    iteration's vLLM engine sees the full GPU again (vLLM refuses to start
    when free VRAM is below gpu_memory_utilization)."""
    try:
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass


def _reload_valid(rewards_dir: Path, prompts: list) -> dict:
    """Rebuild the valid-reward dict from saved reward files."""
    valid = {}
    versions = {}
    for path in rewards_dir.glob("reward_*.py"):
        match = re.match(r"^reward_(\d+)(?:\.v(\d+))?$", path.stem)
        if match is None:
            continue
        idx = int(match.group(1))
        version = int(match.group(2) or 0)
        if idx not in valid or version >= versions[idx]:
            valid[idx] = {"idx": idx, "code": path.read_text(), "prompt": prompts[idx]}
            versions[idx] = version
    return valid


def _latest_adapter(output_dir: Path) -> str | None:
    iters = sorted(output_dir.glob("iteration_*/dpo_lora"), key=lambda d: _iter_int(d.parent))
    return str(iters[-1]) if iters else None


def build_accumulated_dataset(output_dir: Path, iteration: int | None = None) -> Path:
    """Build a deduplicated dataset snapshot without replacing prior snapshots."""
    seen = set()
    rows = []
    for it_dir in sorted(output_dir.glob("iteration_*"), key=_iter_int):
        dpath = latest_artifact(it_dir / "dpo_dataset.jsonl")
        if dpath is None:
            continue
        for line in dpath.read_text().splitlines(keepends=True):
            if not line.strip() or line in seen:
                continue
            seen.add(line)
            rows.append(json.loads(line))
    name = "dpo_dataset_all.jsonl" if iteration is None else f"dpo_dataset_all_after_iteration_{iteration}.jsonl"
    return write_jsonl(output_dir / name, rows)


def run(iterations: int | None = None, headless: bool | None = None,
        output_dir: str | Path | None = None, *, config: dict | None = None,
        backend=None, base_prompts: list[str] | None = None,
        context_builder=None):
    cfg = deepcopy(config) if config is not None else load_config(HERE / "lunar_lander" / "config.yaml")
    if iterations is not None:
        cfg["iterations"] = iterations
    if headless is not None:
        cfg.setdefault("simulation", {})["headless"] = headless

    if backend is None:
        backend = _default_backend(cfg)
    if base_prompts is None:
        from .lunar_lander.prompts import TEST_PROMPTS
        base_prompts = TEST_PROMPTS[: cfg["prompts"]["num_prompts"]]
    else:
        base_prompts = list(base_prompts)
    if context_builder is None:
        from .lunar_lander.prompts import with_context
        context_builder = with_context
    print(f"Loaded {len(base_prompts)} base prompts")

    output_dir = resolve_output_dir(cfg.get("output_root", "./outputs"), output_dir)
    print(f"Output directory: {output_dir}")

    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        try:
            from dotenv import load_dotenv
            load_dotenv(HERE.parent.parent / ".env")
            hf_token = os.getenv("HF_TOKEN")
        except Exception:
            pass
    # Pushing is opt-in: a token is only required when push_to_hub is enabled.
    if not hf_token and cfg.get("push_to_hub"):
        raise RuntimeError("HF_TOKEN required for DPO push (push_to_hub is enabled)")

    clear_gpu()
    vcc = cfg["vllm"]
    prev_adapter = _latest_adapter(output_dir)
    best = _load_best(output_dir) or _seed_best(output_dir, base_prompts, cfg, backend=backend)
    results = []

    for it in range(1, cfg["iterations"] + 1):
        print(f"\n===== ITERATION {it}/{cfg['iterations']} =====")
        it_dir = output_dir / f"iteration_{it}"
        rewards_dir, logs_dir = it_dir / "rewards", it_dir / "logs"
        rewards_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

        adapter_dir = it_dir / "dpo_lora"
        if stage_is_complete(it_dir) or (adapter_dir / "adapter_config.json").exists():
            print(f"iter {it}: already complete, skipping")
            continue

        prompts_path = latest_artifact(it_dir / "prompts.json")
        if prompts_path is not None:
            prompts = read_json(prompts_path)
            print(f"iter {it}: reloading {len(prompts)} prompts")
        elif any(rewards_dir.glob("reward_*.py")):
            prompts = list(base_prompts)
        else:
            prompts = context_builder(base_prompts, best.get("reflection") if best else None)
            write_json(it_dir / "prompts.json", prompts)

        if any(rewards_dir.glob("reward_*.py")):
            print(f"iter {it}: reloading generated rewards")
            valid = _reload_valid(rewards_dir, prompts)
        else:
            client = VLLMClient(cfg["base_model"], prev_adapter, vcc)
            try:
                valid = generate_rewards(
                    client, prompts, rewards_dir, logs_dir,
                    reward_validator=lambda code: backend.validate_reward(code, cfg),
                )
            finally:
                client.shutdown()

        if not valid:
            print("no valid rewards produced; skipping iteration")
            results.append({"it": it, "mean_sr": 0.0, "valid": 0, "note": "no valid rewards"})
            write_json(output_dir / "summaries" / f"after_iteration_{it}.json", results)
            continue

        episodes = None
        sr_path = latest_artifact(it_dir / "success_rates.json")
        if sr_path is not None:
            print(f"iter {it}: reloading success rates")
            sr = {int(k): float(v) for k, v in read_json(sr_path).items()}
        else:
            episodes = backend.collect_episodes(cfg)
            sr = {int(k): float(v) for k, v in backend.evaluate_rewards(valid, episodes, cfg).items()}
            write_json(it_dir / "success_rates.json", sr)

        dataset_path = latest_artifact(it_dir / "dpo_dataset.jsonl")
        stats_path = latest_artifact(it_dir / "dpo_stats.json")
        if dataset_path is None or stats_path is None:
            create_dataset(valid, sr, prompts, cfg, it_dir, elite=best)
            stats_path = latest_artifact(it_dir / "dpo_stats.json")

        elite_path = latest_artifact(it_dir / "elite.json")
        if elite_path is not None:
            elite = read_json(elite_path)
        else:
            if episodes is None:
                episodes = backend.collect_episodes(cfg)
            elite_idx = max(sr, key=lambda i: sr[i])
            elite = {"idx": elite_idx, "sr": sr[elite_idx], "code": valid[elite_idx]["code"],
                     "prompt": prompts[elite_idx]}
            elite["reflection"] = backend.build_reflection(elite, episodes, cfg)
            write_json(it_dir / "elite.json", elite)

        if best is None or elite["sr"] > best["sr"]:
            best = elite
            write_json(output_dir / "best" / f"after_iteration_{it}.json", best)
            write_json(output_dir / "best.json", best)
        print(f"iter {it}: elite sr={elite['sr']:.3f} (best so far={best['sr']:.3f})")

        accum = build_accumulated_dataset(output_dir, iteration=it)
        prev_adapter = train(accum, prev_adapter, cfg, it_dir, hf_token)
        free_gpu_mem()

        stats_path = latest_artifact(it_dir / "dpo_stats.json")
        if stats_path is None:
            raise RuntimeError(f"DPO statistics were not written for iteration {it}")
        stats = read_json(stats_path)
        results.append({"it": it, "mean_sr": stats["mean_sr"], "valid": len(valid),
                        "chosen": stats["chosen"], "rejected": stats["rejected"]})
        write_json(output_dir / "summaries" / f"after_iteration_{it}.json", results)
        complete_marker(it_dir)
        print(f"iter {it} done: mean_sr={stats['mean_sr']:.3f}")

    if results:
        write_json(output_dir / "summary_2.json", results)
    print("\n===== SUMMARY =====")
    for result in results:
        print(result)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--no-headless", action="store_true", help="show pygame window")
    a = p.parse_args()
    run(iterations=a.iterations, headless=None if a.no_headless else True)
