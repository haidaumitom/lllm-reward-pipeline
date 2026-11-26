#!/usr/bin/env python3
"""Entry point for Pipeline 2: iterative Lunar Lander reward DPO loop.

Usage:
    python -m pipelines.pipeline_2 --iterations 5
    python -m pipelines.pipeline_2 --iterations 1 --no-headless
    python -m pipelines.pipeline_2 --iterations 18 --output-dir PATH
"""
import os

# Reduce CUDA fragmentation for the bnb dequant allocations.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# MUST be imported before transformers/peft (which pipeline->dpo pulls in):
# unsloth's memory-saving fast patches only apply when it is imported first.
# This creates a ~1.5 GiB CUDA context in the main process; vLLM's
# gpu_memory_utilization in config.yaml is sized to leave room for it.
import unsloth  # noqa: F401,E402

from .pipeline import run

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Pipeline 2: Lunar Lander reward DPO loop")
    p.add_argument("--iterations", type=int, default=None, help="override config iterations")
    p.add_argument("--no-headless", action="store_true", help="show the pygame window")
    p.add_argument("--output-dir", help="continue an existing run directory")
    a = p.parse_args()
    run(iterations=a.iterations, headless=None if a.no_headless else True,
        output_dir=a.output_dir)
