# November 25, 2026 Llama SFT run

The source snapshot is based on [UPB-RAT/llm-reward-pipeline](https://github.com/UPB-RAT/llm-reward-pipeline) at commit `f08959b144f644bffdc345e257415ff02ecab82c` and includes the local notebook configuration and guide.

- Base model: `unsloth/llama-3-8b-bnb-4bit`.
- Training: 30 supervised fine-tuning steps with a LoRA adapter.
- Code acceptance: **964 accepted and 36 rejected out of 1,000 prompts (96.4%)**.
- The acceptance test used `data/test_prompts.py`, feedback disabled, and the first model reply before the `<|im_end|>` marker. The result measures code validation and execution on mock inputs.

Download model weights using Git LFS. Run `git lfs pull` from your clone if the checkpoint files are pointers.

- [Checkpoint and training state](notebooks/outputs/02_SFT/llama-3-8b-bnb-4bit/run_20261125_174732/checkpoint-30/)
- [Acceptance report](notebooks/outputs/02_SFT/llama-3-8b-bnb-4bit/run_20261125_174732/acceptance_20261125_191306_718725/acceptance_report.json)
- [Per-candidate logs](notebooks/outputs/02_SFT/llama-3-8b-bnb-4bit/run_20261125_174732/acceptance_20261125_191306_718725/outputs/logs/)
- [Generated rewards](notebooks/outputs/02_SFT/llama-3-8b-bnb-4bit/run_20261125_174732/acceptance_20261125_191306_718725/outputs/rewards/)

## Pipeline 1 benchmark results through December 8, 2026

These runs use the fixed prompt list in [data/test_prompts.py](data/test_prompts.py) with repair feedback disabled. Acceptance measures code extraction, static validation, variable-name diversity, and execution on mock quadcopter data. Flight success is evaluated separately in simulation.

| Model | Setup | Accepted | Rejected | Acceptance |
| --- | --- | ---: | ---: | ---: |
| Llama 3 8B | Local SFT | 964 | 36 | 96.4% |
| Qwen3 4B Instruct 2507 | Local SFT | 949 | 51 | 94.9% |
| Gemma 2 9B Instruct | Local SFT | 991 | 9 | 99.1% |
| Mistral 7B Instruct v0.3 | Local SFT | 987 | 13 | 98.7% |
| Olmo 3 7B Instruct | Local SFT | 794 | 206 | 79.4% |
| [GPT-6.2 Sol](notebooks/outputs/01_API/gpt-6.2-sol/run_20261130_213138_864538/acceptance_report.json) | OpenAI API | 962 | 38 | 96.2% |
| [GPT-6 Astra](notebooks/outputs/01_API/gpt-6-astra/run_20261202_120323_485623/acceptance_report.json) | OpenAI API | 487 | 13 | 97.4% |

Astra used the first 500 prompts. Every other row used all 1,000. The API notebooks used low reasoning effort and a 2,048-token output cap. The local notebooks used a 512-token generation cap.

The Gemma 2 result uses the December 7 `checkpoint-30` run. The older `checkpoint-9` run scored 0/1,000. Extracting only the first function from each reply in that older run yielded 910/1,000 in an offline diagnostic.

The [bilingual workflow guide](README_WorkFlow.md) describes the shared SFT workflow. Select a model in the [SFT notebook](notebooks/reward_acceptance_rate_sft.ipynb) or [DPO notebook](notebooks/reward_acceptance_rate_dpo.ipynb). The API comparisons use the [Sol](notebooks/sol_pipeline_1.ipynb) and [Astra](notebooks/astra_pipeline_1.ipynb) notebooks.

## Local SFT development journal

The November 25 Llama 3 8B run established the archived 1,000-prompt benchmark used for the later SFT comparisons. After 30 optimizer steps, **964 functions passed (96.4%)**. Most rejections came from the return type. In 32 cases, the function returned a value that was incompatible with the required PyTorch tensor. On November 29, we applied the same 30-step training budget and benchmark to Qwen3 4B Instruct 2507. It passed **949 functions (94.9%)**. Return types, unavailable attributes, and tensor shapes accounted for many of its runtime failures. [Llama report](notebooks/outputs/02_SFT/llama-3-8b-bnb-4bit/run_20261125_174732/acceptance_20261125_191306_718725/acceptance_report.json) · [Qwen3 report](notebooks/outputs/02_SFT/Qwen3-4B-Instruct-2507-bnb-4bit/run_20261129_165639/acceptance_20261129_174335_833391/acceptance_report.json)

The original Gemma 2 9B run passed **0 of 1,000**. Many replies started a second reward function and ended with incomplete Python. An offline recheck of the first function in each saved reply passed **910 of 1,000**. This helped identify where to fix the output handling. On December 7, we trained a new adapter to step 30 and used Gemma’s turn tokens to stop generation in its dedicated notebook. That setup passed **991 of 1,000 (99.1%)**. The rerun changed both the checkpoint and the stopping behavior, so the benchmark measures the combined setup. [Gemma report](notebooks/outputs/02_SFT/gemma-2-9b-it-bnb-4bit/run_20261207_130915/acceptance_20261207_141018_314206/acceptance.json)

We saved Mistral 7B Instruct v0.3 in its own SFT notebook with the Mistral chat template. Its December 7 checkpoint passed **987 of 1,000 (98.7%)**. Eleven functions failed at runtime, mainly because they read unavailable attributes or used incompatible tensor dimensions. Two failed static validation. [Mistral report](notebooks/outputs/02_SFT/mistral-7b-instruct-v0.3-bnb-4bit/run_20261207_165254/acceptance_20261207_173609_754853/acceptance.json)

The Olmo 3 7B Instruct run used Unsloth’s `FastModel` loader and Olmo’s native chat template. Training finished at step 30 on December 7, and the benchmark finished after midnight on December 8. It passed **794 of 1,000 (79.4%)**. Of the 206 rejections, 150 failed at runtime, including 49 cases where the code tried to stack tensors of different shapes. Another 43 failed static validation and 13 failed the variable-name diversity check. [Olmo report](notebooks/outputs/02_SFT/Olmo-3-7B-Instruct-unsloth-bnb-4bit/run_20261207_212138/acceptance_20261208_000509_302063/acceptance.json)

## Gemma 2 DPO development journal

The December 2 Gemma 2 DPO pilot used 64 training pairs and 16 validation pairs. It started from base Gemma 2 and trained a LoRA adapter for four epochs, completing 16 optimizer steps. The adapter favored the labeled answer on all 16 validation pairs. When we tested it on the first five Pipeline 1 prompts on December 8, only one new reward function passed. Three replies returned the wrong tensor shape, and one had a Python indentation error. The pilot showed why we needed to measure preference accuracy and code acceptance separately.

We moved inference and benchmarking into the dedicated Gemma 2 DPO notebook so it could train, save, and test the adapter in one run. For the full run on December 8, we started from base Gemma 2 with a fresh LoRA adapter and used all 4,476 training pairs and 524 validation pairs. Training took four epochs and 1,120 optimizer steps. The notebook evaluated the adapter after each epoch, saved the final adapter, and generated fresh reward functions for the same 1,000 prompts used in the SFT benchmark. The run took about 3 hours 58 minutes from setup through adapter export. The benchmark took another 2 hours 39 minutes.

The full DPO adapter favored the chosen answer on all 524 validation pairs, with a final validation loss of approximately 0.000104. On fresh prompts, **459 of 1,000 functions passed Pipeline 1 (45.9%)**, compared with **991 of 1,000 (99.1%)** for Gemma 2 SFT. Of the 541 rejections, 456 failed at runtime, 73 failed static validation, and 12 failed the variable-name diversity check. The runtime logs show three recurring problems. A total of 178 functions returned the wrong shape, 103 read an unavailable attribute, and 64 put the reward function inside a class where the pipeline could not find it as a top-level function.

When we compared the preference splits, 51 validation pairs contained a rejected answer whose text also appeared in training after normalizing whitespace. That overlap matters when interpreting the perfect preference score. A benchmark of base Gemma 2 on the same 1,000 prompts would establish the starting acceptance rate for both fine-tuning methods.

The full run is saved locally under `notebooks/outputs/03_DPO/gemma-2-9b-it-bnb-4bit/run_20261208_170005_826910/`. Its final preference metrics are in `eval_results.json` and its training history is in `checkpoint-1120/trainer_state.json`. The benchmark folder `acceptance_20261208_205800_927451/` contains the summary in `acceptance.json` and all 1,000 candidate records in `outputs/logs/`.

## Local base-model development journal

On December 10, Qwen3 4B Instruct 2507 generated reward functions using its original 4-bit checkpoint without a LoRA adapter or project fine-tuning. The five-prompt pilot saved five rejections in 19.64 seconds and confirmed that the notebook could generate replies and record each verdict. On the full 1,000-prompt benchmark, **59 passed (5.9%)** and **941 were rejected**. Generation and validation took **48 minutes 49.15 seconds**. The runtime test accounted for 808 rejections, including 275 wrong output shapes, 258 non-tensor outputs, and 183 uses of unavailable attributes. On the same prompts, the Qwen3 SFT run passed 949 and the DPO run passed 303. [Baseline acceptance report](notebooks/outputs/04_BASE/Qwen3-4B-Instruct-2507-bnb-4bit/acceptance_20261210_131624_158364/acceptance.json)
