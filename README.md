# LLMAR: Auto-reward Generator for UAV Navigation with Large Language Models

[![Code](https://img.shields.io/badge/Code-GitHub-black)](https://github.com/UPB-RAT/llm-reward-pipeline)
[![UPB-RAT](https://img.shields.io/badge/Group-UPB--RAT-blue)](https://github.com/UPB-RAT/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-UPB--RAT--Lab-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/UPB-RAT-Lab)
[![Dataset](https://img.shields.io/badge/Dataset-llm--reward--gen--quad--sft--7095-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/avishkararjan/llm-reward-gen-quad-sft-7095)
[![Model](https://img.shields.io/badge/Model-qwen2.5--coder--7b--lunar--lander--dpo--v2-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/avishkararjan/qwen2.5-coder-7b-lunar-lander-dpo-v2)

This repository contains the official implementation for **LLMAR: Auto-reward Generator for UAV Navigation with Large Language Models**. LLMAR generates executable Python reward functions for robot navigation tasks using large language models, and iteratively improves them via validation, simulation feedback, and preference-based optimization.

<img src="images/dpo_loop.svg" alt="DPO preference-optimization loop: draft, validate, score, and feedback" width="100%">

## Contents
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Code Structure](#code-structure)
- [Tasks](#tasks)
- [Prompt Example & Dataset](#prompt-example--dataset)
- [Training & DPO](#training--dpo)
- [Evaluation](#evaluation)
- [Datasets and Models](#datasets-and-models)
- [Citation](#citation)
- [License](#license)

## Installation

Designed to run locally on a single GPU (validated on an RTX 4000 Ada 12GB). Two stacks share the same environment: the root generator (`reward_generator/`) and the iterative DPO loop (`pipelines/pipeline_2/`).

### Requirements
- Python 3.11 (pinned by the conda environment)
- NVIDIA GPU with a recent driver and CUDA toolkit
- PyTorch, vLLM, transformers, peft, bitsandbytes, accelerate, unsloth
- Isaac Lab (only for the quadcopter evaluation backend)

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/UPB-RAT/llm-reward-pipeline
   cd llm-reward-pipeline
   ```

2. Create and activate the environment (conda is the primary path):
   ```bash
   conda env create -f environment.yaml
   conda activate uav-reward-gen
   ```

   A pip-only fallback is also provided:
   ```bash
   pip install -r requirements.txt
   ```

3. Verify the GPU is visible:
   ```bash
   python -c "import torch; print('CUDA:', torch.cuda.is_available())"
   ```

4. (Optional) For the llama.cpp client used by the root pipeline, build `llama-cpp-python` against your CUDA toolkit:
   ```bash
   CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --no-binary llama-cpp-python
   ```

   The vLLM client used by `pipelines/pipeline_2/` needs no extra build step.

## Quick Start

### Root pipeline: generate and validate reward candidates

The root pipeline synthesizes reward functions, then filters them through static AST checks and a runtime smoke test:

```bash
python -m reward_generator.cli \
  --config configs/quadcopter.yaml \
  --model-path /path/to/model \
  --num-candidates 5 \
  --task quadcopter
```

Accepted rewards are written to `outputs/rewards/` and full generation logs to `outputs/logs/`. Use `--client-type vllm` to serve with vLLM instead of llama.cpp, and `--feedback` to feed validation failures back into the prompt. See `python -m reward_generator.cli --help` for all options.

Generate 1000 candidates with the DPO-finetuned adapter on a local GPU via vLLM:

```bash
python -m reward_generator.cli \
  --config configs/quadcopter.yaml \
  --model-path unsloth/qwen2.5-coder-7b-instruct-bnb-4bit \
  --adapter-path avishkararjan/qwen2.5-coder-7b-quad-dpo-acceptance-v1 \
  --client-type vllm \
  --num-candidates 1000 \
  --clean \
  --prompts-file data/test_prompts.py
```

### Pipeline 2: iterative DPO loop

Pipeline 2 runs the full loop (generate, validate, score in simulation, build preference pairs, DPO fine-tune) per task. LunarLander is the default backend:

```bash
# LunarLander (default)
python -m pipelines.pipeline_2 --iterations 5

# Task-specific backends
python -m pipelines.pipeline_2.quadcopter --iterations 5
python -m pipelines.pipeline_2.bipedal_walker --iterations 5
```

Each task reads its own config (`pipelines/pipeline_2/<task>/config.yaml`) and writes timestamped run directories. Resume or inspect a run with `--output-dir PATH`; pass `--no-headless` to render the simulator window.

See [configs/](configs/) for root configs and `pipelines/pipeline_2/<task>/config.yaml` for loop settings.

## Code Structure
```
llm-reward-pipeline/
├── configs/                       # YAML configs for the root pipeline
├── images/                        # Figures for the README
├── notebooks/                     # Experimental notebooks
├── pipelines/pipeline_2/          # Iterative DPO + vLLM loop (primary research loop)
│   ├── environment.py             # Backend abstraction (validate/score/reflect)
│   ├── reward_generator.py        # vLLM generation + validation
│   ├── dpo.py                     # Preference-pair construction and DPO training
│   ├── lunar_lander/              # Backend, simulator, prompts, config
│   ├── quadcopter/                # Isaac Lab backend
│   └── bipedal_walker/            # Backend and simulator
├── prompts/                       # Prompt templates and system prompts
├── reward_generator/              # Core generation/orchestration logic
├── scripts/                       # Utility scripts
├── tests/                         # Unit and integration tests
├── utils/                         # Shared utilities
└── validators/                    # Static and runtime validation checks
```

The root pipeline (`reward_generator/`) implements the baseline generation loop; `pipelines/pipeline_2/` contains the full iterative LLMAR workflow with simulation feedback and DPO. Both stacks share a single validation gauntlet (`validators/`) and utilities.

## Tasks

Supported tasks include:
- **LunarLander** (default in pipeline_2; backend/simulator/prompts preserved)
- **Quadcopter/UAV navigation** (Isaac-based evaluation and reflection)
- **BipedalWalker** (alternative control task)

## Prompt Example and Dataset

The generator is conditioned on the task description, environment context, and previously validated or failed candidates. The prompt below illustrates the structure used to elicit a reward function from the language model.

<p align="center"><img src="images/prompt.png" alt="Prompt structure used for reward generation" width="60%"></p>

The corresponding training data comprises prompt-completion pairs drawn from simulation-validated reward candidates:

- **Quadcopter SFT dataset:** [llm-reward-gen-quad-sft-7095](https://huggingface.co/datasets/avishkararjan/llm-reward-gen-quad-sft-7095)

## Training & DPO

Preference pairs are constructed from validated candidates and their simulation scores. DPO fine-tuning refines the generator iteratively, closing the loop between generation, validation, simulation, and preference learning.

<table>
<tr>
<td><img src="images/qwen_coder_loss.png" alt="Training loss during DPO fine-tuning" width="100%"></td>
<td><img src="images/level_2_dpo_finetune_sr.png" alt="Success rate over preference-optimization iterations" width="100%"></td>
</tr>
</table>

## Evaluation

Generated reward functions are validated statically and at runtime, then evaluated in simulation. Metrics include task success rate, constraint satisfaction, and reward quality. Results are tracked across iterations as shown above.

## Datasets and Models

- **UPB-RAT Lab:** [https://huggingface.co/UPB-RAT-Lab](https://huggingface.co/UPB-RAT-Lab)
- **UPB-RAT Group:** [https://github.com/UPB-RAT/](https://github.com/UPB-RAT/)
- **Quadcopter SFT dataset:** [llm-reward-gen-quad-sft-7095](https://huggingface.co/datasets/avishkararjan/llm-reward-gen-quad-sft-7095)
- **Fine-tuned model (LunarLander DPO v2):** [qwen2.5-coder-7b-lunar-lander-dpo-v2](https://huggingface.co/avishkararjan/qwen2.5-coder-7b-lunar-lander-dpo-v2)

## Citation

If you find this work useful, please cite:
```bibtex

```

## License

This project is released under the MIT License. See the repository root for license details.
