# November 25, 2026 Llama SFT run

The source snapshot is based on [UPB-RAT/llm-reward-pipeline](https://github.com/UPB-RAT/llm-reward-pipeline) at commit `f08959b144f644bffdc345e257415ff02ecab82c` and includes the local notebook configuration and guide.

- Base model: `unsloth/llama-3-8b-bnb-4bit`.
- Training: 30 supervised fine-tuning steps with a LoRA adapter.
- Code acceptance: **964 accepted and 36 rejected out of 1,000 prompts (96.4%)**.
- The acceptance test used `data/test_prompts.py`, feedback disabled, and the first model reply before the `<|im_end|>` marker. The result measures code validation and execution on mock inputs.

Download model weights using Git LFS. Run `git lfs pull` from your clone if the checkpoint files are pointers.

- [Checkpoint and training state](notebooks/outputs/unsloth/llama-3-8b-bnb-4bit/run_20261125_174732/checkpoint-30/)
- [Acceptance report](notebooks/outputs/unsloth/llama-3-8b-bnb-4bit/run_20261125_174732/acceptance_20261125_191306_718725/acceptance_report.json)
- [Per-candidate logs](notebooks/outputs/unsloth/llama-3-8b-bnb-4bit/run_20261125_174732/acceptance_20261125_191306_718725/outputs/logs/)
- [Generated rewards](notebooks/outputs/unsloth/llama-3-8b-bnb-4bit/run_20261125_174732/acceptance_20261125_191306_718725/outputs/rewards/)
