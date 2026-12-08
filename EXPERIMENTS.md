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

## Pipeline 1 benchmark results through December 8, 2026

These runs use the fixed prompt list in [data/test_prompts.py](data/test_prompts.py) with repair feedback disabled. Acceptance measures code extraction, static validation, variable-name diversity, and execution on mock quadcopter data. Flight success is evaluated separately in simulation.

| Model | Setup | Accepted | Rejected | Acceptance |
| --- | --- | ---: | ---: | ---: |
| Llama 3 8B | Local SFT | 964 | 36 | 96.4% |
| Qwen3 4B Instruct 2507 | Local SFT | 949 | 51 | 94.9% |
| [Gemma 2 9B Instruct](benchmarks/gemma-2-9b-it/acceptance.json) | Local SFT | 991 | 9 | 99.1% |
| [Mistral 7B Instruct v0.3](benchmarks/mistral-7b-instruct-v0.3/acceptance.json) | Local SFT | 987 | 13 | 98.7% |
| [Olmo 3 7B Instruct](benchmarks/olmo-3-7b-instruct/acceptance.json) | Local SFT | 794 | 206 | 79.4% |
| GPT-6.2 Sol | OpenAI API | 962 | 38 | 96.2% |
| GPT-6 Astra | OpenAI API | 487 | 13 | 97.4% |

Astra used the first 500 prompts. Every other row used all 1,000. The API notebooks used low reasoning effort and a 2,048-token output cap. The local notebooks used a 512-token generation cap.

The Gemma 2 result uses the December 7 `checkpoint-30` run. The older `checkpoint-9` run scored 0/1,000. Extracting only the first function from each reply in that older run yielded 910/1,000 in an offline diagnostic.

See the [bilingual workflow guide](README_WorkFlow.md) and the notebooks for [Gemma](notebooks/reward_acceptance_rate_gemma2_sft.ipynb), [Mistral](notebooks/reward_acceptance_rate_mistral_sft.ipynb), [Olmo](notebooks/reward_acceptance_rate_sft.ipynb), [Sol](notebooks/sol_pipeline_1.ipynb), and [Astra](notebooks/astra_pipeline_1.ipynb).
