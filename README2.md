# LLMAR beginner’s guide

LLMAR uses a language model to write Python reward functions for reinforcement learning. A **reward function** gives a numerical score to what happens in the simulator. For a quadcopter, it might give a higher score for hovering near the target and subtract a penalty for spinning. A **policy** decides how to move. The language model in this repo writes the reward code, and a separate reinforcement-learning algorithm can train a policy using that code.

| Your goal | Start here |
| --- | --- |
| See what a reward function looks like | [Run a reward check on CPU](#2-run-a-reward-check-on-cpu) |
| Generate your first Python candidates | [Generate five rewards](#3-generate-five-rewards) |
| Find which model writes usable code more often | [Compare two models](#4-compare-two-models) |
| Reuse or train an adapter in Jupyter or VS Code | [Use the notebooks](#5-use-the-notebooks) |
| Decide which formulas and weights work in flight | [Evaluate rewards in simulation](#6-evaluate-rewards-in-simulation) |
| Run generation, scoring, and fine-tuning together | [Run Pipeline 2](#7-run-pipeline-2) |

## 1. Set up the environment

Run terminal commands from the repository root, the directory containing this file and `environment.yaml`. If you already have a checkout, open a terminal there. Otherwise, clone it first.

```bash
git clone https://github.com/UPB-RAT/llm-reward-pipeline.git
cd llm-reward-pipeline
```

If your machine already has a project environment such as `llm-reward-pipeline`, find it with `conda env list` and activate it with `conda activate llm-reward-pipeline`. For a fresh installation, the repo provides a Conda environment using Python 3.11. [Environment file](environment.yaml)

```bash
conda env create -f environment.yaml
conda activate uav-reward-gen
```

If you use pip without Conda, create a Python 3.11 virtual environment with `python3.11 -m venv .venv`, activate it with `source .venv/bin/activate`, then run `python -m pip install -r requirements.txt`. [Pip dependencies](requirements.txt)

Check which Python you are using and whether PyTorch sees the GPU.

```bash
python --version
python -c "import sys, torch; print(sys.executable); print('CUDA:', torch.cuda.is_available())"
python -m reward_generator.cli --help
```

If CUDA prints `False`, you can still do the CPU check below. The vLLM and training commands in this guide assume an NVIDIA GPU visible to PyTorch. For a CPU-only environment that only runs the next check and the baseline CLI help, install `torch` and `PyYAML` in a Python 3.11 environment. The public model example works without a Hugging Face token. The first load needs network access to download the model weights unless they are already cached.

## 2. Run a reward check on CPU

The generated quadcopter function is called `_get_rewards(self)`. It returns one number per simulated quadcopter as a PyTorch tensor of shape `(N,)`, where `N` is the number of environments running in parallel. This example maps distance to a score that gets larger as the quadcopter gets closer to the target.

```bash
python - <<'PY'
from validators.ast_validator import static_validate
from validators.diversity_checker import diversity_check
from validators.runtime_tester import runtime_test

code = """import torch
def _get_rewards(self) -> torch.Tensor:
    position_error = self._desired_pos_w - self._robot.data.root_pos_w
    distance = torch.linalg.norm(position_error, dim=1)
    return 1.0 - torch.tanh(distance)
"""

for check in (static_validate, diversity_check, runtime_test):
    ok, message, *_ = check(code)
    print(f"{check.__name__}: {ok} ({message})")
    if not ok:
        raise SystemExit(1)
PY
```

All three checks should report `True`. The runtime check runs the function on mock tensors and checks the output type, shape, and finite values. You can also run `python -m pytest -q` after installing `pytest` to exercise the repository’s tests. [Runtime tester](validators/runtime_tester.py) · [Tests](tests/)

## 3. Generate five rewards

The baseline CLI sends prompts to a model, extracts the Python, and applies static, diversity, and runtime checks. It runs these checks without Isaac Lab. Start with an instruction-tuned 3B code model using standard weights. This avoids relying on the BitsAndBytes support required by the older `-bnb-4bit` vLLM example in the research README. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct) · [Generation code](reward_generator/orchestrator.py)

```bash
python -m reward_generator.cli \
  --config configs/quadcopter.yaml \
  --client-type vllm \
  --model-path Qwen/Qwen2.5-Coder-3B-Instruct \
  --prompts-file data/test_prompts.py \
  --num-candidates 5

python -m scripts.analyze_eval_logs outputs/logs
```

The CLI prints how many candidates passed. Five prompts are enough to test the workflow. It is possible to get zero accepted candidates on a small run.

| Path | What to open |
| --- | --- |
| `outputs/rewards/reward_*.py` | The Python functions that passed all baseline checks |
| `outputs/rewards/rejected_*.py` | Rejected code, or a placeholder when no code was extracted |
| `outputs/logs/*.json` | The prompt, model reply, check results, and rejection reason for each attempt |

The analyzer reads every matching log in the supplied directory. If you already have logs from earlier tests, use the separate run directories in Step 4. The flag `--clean` deletes `outputs/rewards/` and `outputs/logs/` in the working directory. [CLI options](reward_generator/cli.py) · [Log analyzer](scripts/analyze_eval_logs.py)

To change the task description or generation settings, copy `configs/quadcopter.yaml` and pass the copy to `--config`. The `model.temperature` setting changes how varied the replies are, and `model.max_tokens` limits their length. You can supply your own prompts with `--prompts-file` as a JSON array of strings, a text file with one prompt per line, or a trusted Python file defining `TEST_PROMPTS`. If you omit the flag, the generator builds prompts from the config. [Baseline config](configs/quadcopter.yaml) · [Prompt loader](reward_generator/prompt_loader.py)

Use `--feedback` to include a summary of earlier validation failures in subsequent prompts. Leave it off for the fixed-prompt comparison below. [Feedback implementation](reward_generator/orchestrator.py)

For a local GGUF model, install the optional `llama-cpp-python` package, then use `--client-type local --model-path /absolute/path/to/model.gguf` in place of the vLLM options. Choose an instruction model that expects ChatML, the prompt format used by this client. For CPU inference, set `model.n_gpu_layers: 0` in your config copy. The `n_ctx` setting controls the size of the context window for this client. [llama.cpp installation](https://github.com/abetlen/llama-cpp-python#installation) · [Local client](reward_generator/llm_client.py)

## 4. Compare two models

Use the same prompts, candidate count, model sampling settings, and validators for both runs. The repo ships a fixed list of 1,000 test prompts. Start with the first 50 to compare the general Qwen model and the code-focused model at the same size. Increase both counts together when you want a more representative comparison. [Test prompts](data/test_prompts.py) · [Qwen 3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) · [Qwen Coder 3B](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct)

Paste this block from the repo root. It creates a unique working directory per run because the CLI writes to a relative `outputs/` path.

```bash
repo="$PWD"

compare() (
  label="$1"
  shift
  mkdir -p "$repo/outputs/comparisons"
  run_dir=$(mktemp -d "$repo/outputs/comparisons/$label.XXXXXX") || exit 1
  cd "$run_dir" || exit 1
  export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
  printf 'Run directory: %s\n' "$run_dir"

  python -m reward_generator.cli \
    --config "$repo/configs/quadcopter.yaml" \
    --client-type vllm \
    --prompts-file "$repo/data/test_prompts.py" \
    --num-candidates 50 "$@" &&
  python -m scripts.analyze_eval_logs outputs/logs --tag "$label" --out report.json
)

compare qwen-3b --model-path Qwen/Qwen2.5-3B-Instruct
compare qwen-coder-3b --model-path Qwen/Qwen2.5-Coder-3B-Instruct
```

Open each `report.json` and compare `accepted`, `acceptance_rate`, and the error counts. Accepted Python files live in each run directory’s `outputs/rewards/`. To compare a base model with an adapter using vLLM, make a second call with the same `--model-path` and add `--adapter-path` with the matching LoRA adapter directory or Hub ID. Use a vLLM build that supports the base checkpoint’s quantization and the adapter. For a checkpoint with a custom tokenizer or chat template, use the notebook’s inference loader to reproduce the original setup. [vLLM client](reward_generator/hf_client.py)

Acceptance measures how often you get code that passes the checks. Use Step 6 to see how the reward affects behavior.

## 5. Use the notebooks

Both notebooks use **LoRA**, an adapter that changes a small set of weights while reusing the base language model. **SFT** (supervised fine-tuning) learns to imitate example answers. **DPO** (Direct Preference Optimization) learns to favor a preferred answer over a rejected one for the same prompt.

### Find notebook outputs

Open `notebooks/outputs/` in VS Code. The folders appear in API, SFT, and DPO order. Each group contains one folder per model.

```text
notebooks/outputs/
  01_API/<model>/run_<timestamp>/
  02_SFT/<model>/run_<timestamp>/
  03_DPO/<model>/run_<timestamp>/
```

In an SFT or DPO run, look for checkpoints in `checkpoint-*/` and benchmark results in `acceptance_*/`. DPO exports the final adapter to `adapter/`. API benchmark files are saved directly in each API run folder. Within a benchmark, `outputs/logs/` holds the candidate JSONs and `outputs/rewards/` holds the generated Python.

### Select a notebook kernel

Open the repo in VS Code with the Python and Jupyter extensions. Use **Select Kernel** to pick your Python environment. The notebook path setup works from the repo root or its `notebooks/` directory.

The base setup omits some notebook dependencies. If installing them conflicts with vLLM, create a separate environment with `conda create -n llmar-notebooks python=3.11 pip` and activate it with `conda activate llmar-notebooks`. Install the CUDA-compatible Unsloth Core stack, then add the notebook dependencies in that environment. [Unsloth Core installation](https://unsloth.ai/docs/get-started/install/pip-install)

```bash
python -m pip install ipykernel datasets trl loguru matplotlib python-dotenv tensorboard psutil
python -m pip check
python -m ipykernel install --user --name llmar-notebooks --display-name "Python (LLMAR notebooks)"
```

In a notebook cell, `import sys; print(sys.executable)` shows which Python the kernel uses. Resolve any dependency conflicts reported by `pip check` before starting training. The saved SFT run in the current workspace logged Unsloth `2026.11.6` with Transformers `5.17.0`. That is one reference for the original setup. This repo does not ship a lockfile for the notebook stack.

### Try a model or reopen a saved SFT checkpoint

1. Open [`reward_acceptance_rate_sft.ipynb`](notebooks/reward_acceptance_rate_sft.ipynb) and run **Setup**, including the configuration cell. Jump to **Inference Test**.
2. Set `MODEL_NAME` in **Setup** to the base model for the saved run. Set `outputs_dir` to the run folder before running the inference loader. The loader selects the highest-numbered `checkpoint-*` with saved adapter files. The November 25 run can be opened with `outputs_dir = str(PROJECT_ROOT / "notebooks/outputs/02_SFT/llama-3-8b-bnb-4bit/run_20261125_174732")`.

3. To load a different model directly, skip the `sorted(os.listdir(outputs_dir))` cell and replace the checkpoint-selection block before `from_pretrained(...)` with `model_to_load_name = "your-model-id-or-adapter-path"`. An adapter must have its matching base available. Keep the saved tokenizer when replaying a checkpoint.
4. To run the benchmark, use the cell under **Benchmark**. To try one prompt by hand, set `RUN_MANUAL_TEST=True` in **Setup**, then edit the **second** `user_prompt` assignment and run the prompt and decode cells. Hold the prompt and generation settings fixed when comparing two models. Restart the kernel between model loads to release GPU memory.

### Train an SFT adapter with Run All

1. In the [SFT notebook](notebooks/reward_acceptance_rate_sft.ipynb), set `MODEL_NAME` in **Setup**. The notebook selects the loader, chat template, and generation stops for the model.
2. Restart the GPU kernel and press **Run All**. The notebook trains the adapter for 30 optimizer steps and benchmarks the saved checkpoint on 1,000 prompts. Find `checkpoint-30` in the printed run folder and `acceptance.json` in its benchmark folder.
3. For a short benchmark, set `NUM_CANDIDATES = 5` in **Benchmark**. To optionally publish an SFT adapter to Hugging Face, set `PUSH_TO_HUB=True` and verify that `hf_repo_id` is the intended destination under your account.

If your TRL version rejects the SFT trainer’s `tokenizer` argument, use `processing_class=tokenizer`. In that API, set `dataset_text_field="text"`, `max_length=MAX_SEQ_LENGTH`, and `packing=False` on `SFTConfig`.

### Train a DPO adapter

1. Open the [DPO notebook](notebooks/reward_acceptance_rate_dpo.ipynb) and set `MODEL_NAME` in **Setup**. The notebook trains a fresh LoRA adapter for that base model and creates a timestamped output path.
2. In the **Preference dataset** section, the resolver checks `DATA_DIR` for `train.jsonl` and `eval.jsonl`, then for `dpo_dataset.jsonl`, then downloads `HF_DATASET_REPO`. Each pair has `prompt`, `chosen`, and `rejected` columns. The provided dataset workflow builds pairs from code acceptance. To see how to build local pairs after collecting a pool of candidates, run `python -m scripts.build_dpo_dataset --help`. [Preference dataset builder](scripts/build_dpo_dataset.py)
3. Use **Run All** to train on the full preference dataset, save validation metrics and the adapter locally, and benchmark on the 1,000 Pipeline 1 prompts.
4. To benchmark a saved DPO adapter, run **Setup**, point `benchmark_adapter_dir` in **Inference Test** to the saved `adapter/` folder, and run **Inference Test** and **Benchmark**. To isolate the effect of the adapter, compare it with its original base model under the same benchmark settings.

To run DPO from a terminal with the active environment, use `MPLBACKEND=Agg python scripts/run_dpo_notebook.py --python "$(command -v python)"`. The runner executes the shared DPO notebook with its saved `MODEL_NAME`. [Terminal notebook runner](scripts/run_dpo_notebook.py)

### Base model IDs for SFT and DPO

| Model | `MODEL_NAME` |
|---|---|
| Llama 3 8B | `unsloth/llama-3-8b-bnb-4bit` |
| Qwen3 4B Instruct 2507 | `unsloth/Qwen3-4B-Instruct-2507-bnb-4bit` |
| Gemma 2 9B Instruct | `unsloth/gemma-2-9b-it-bnb-4bit` |
| Mistral 7B Instruct v0.3 | `unsloth/mistral-7b-instruct-v0.3-bnb-4bit` |
| Olmo 3 7B Instruct | `unsloth/Olmo-3-7B-Instruct-unsloth-bnb-4bit` |

The local `notebook_archive_20261209.zip` files in `02_SFT/` and `03_DPO/` preserve the earlier notebook versions and their saved cell output.

## 6. Evaluate rewards in simulation

Start with a small shortlist of accepted Python files. Read the code and check which observations it uses. A quick sanity check is to compare the scores of a near versus far state and a stable versus rapidly spinning state. The runtime log’s reward mean and standard deviation describe mock data, while notebook loss tracks the language model’s fit to training or evaluation examples. [Runtime check](validators/runtime_tester.py)

To choose **numerical weights**, keep the formula and simulator fixed. Vary one coefficient at a time, such as the angular-velocity penalty, and keep the original reward in the comparison. Give each candidate the same policy-training budget and test the resulting policies under the same conditions and seeds. Compare goal success, final distance, and stability, and repeat promising comparisons across several seeds. The simulator result is the evidence for picking a weight.

### Set up the quadcopter simulator

The quadcopter bridge needs an external Isaac Lab checkout with `isaaclab.sh` and the custom `scripts/reinforcement_learning/skrl/train_quadcopter_multi_reward.py` runner. This repo calls that runner to train a policy per reward with Proximal Policy Optimization (PPO). Set `isaac_repo` to your checkout’s absolute path, confirm `train_script` points at the custom script, and set `scratch_dir` to an absolute path. The subprocess runs from the Isaac Lab directory. [Quadcopter config](pipelines/pipeline_2/quadcopter/config.yaml) · [Isaac bridge](pipelines/pipeline_2/quadcopter/simulator.py)

```bash
python -m pipelines.pipeline_2.quadcopter --evaluate-only
```

This command checks the bridge with two built-in rewards and still imports Unsloth. For your own files, use the backend directly after setting up the same YAML. Replace the two example paths below with the reference and one accepted candidate. For a larger shortlist, choose a `num_envs` in the YAML divisible by the number of candidates in the batch.

```bash
python - path/to/reference.py path/to/reward_candidate.py <<'PY'
import sys
from pathlib import Path
from tempfile import mkdtemp

from pipelines.pipeline_2.quadcopter.simulator import (
    QuadcopterIsaacBackend,
    load_or_create_default_config,
)

paths = [Path(name) for name in sys.argv[1:]]
if not paths:
    raise SystemExit("Pass one or more reward Python files.")
cfg = load_or_create_default_config()
if cfg["num_envs"] % len(paths):
    raise SystemExit("Set num_envs to a multiple of the number of candidates.")

scratch_root = Path(cfg["scratch_dir"]).expanduser().resolve()
scratch_root.mkdir(parents=True, exist_ok=True)
cfg["scratch_dir"] = mkdtemp(prefix="shortlist-", dir=scratch_root)
cfg["batch_size"] = len(paths)
backend = QuadcopterIsaacBackend(cfg)

candidates = {}
for i, path in enumerate(paths):
    code = path.read_text(encoding="utf-8")
    ok, message, _ = backend.validate_reward(code)
    if not ok:
        raise SystemExit(f"{path}: {message}")
    candidates[i] = {"idx": i, "code": code, "prompt": "Manual shortlist"}

for i, rate in backend.evaluate_rewards(candidates, []).items():
    print(f"{paths[i]}: PPO success rate {rate:.1%}")
print(f"Per-candidate metrics: {cfg['scratch_dir']}")
PY
```

Check the per-batch JSON in the printed directory for goal distance and episode counts when the runner provides them. A missing candidate in the runner’s output is assigned a zero rate by the bridge, so check the detailed records before interpreting zero as a measured result.

## 7. Run Pipeline 2

Pipeline 2 runs generation, validation, simulator scoring, preference data creation, and DPO training in one loop. Each new iteration uses the previous adapter and can add observations from the best reward to its prompts. It requires one environment that can run both vLLM and the Unsloth training stack, plus the simulator dependencies for your task. [Pipeline orchestration](pipelines/pipeline_2/pipeline.py)

For LunarLander and BipedalWalker, install Gymnasium’s Box2D extra in that environment. You can try the BipedalWalker simulator by itself before starting the full loop. [Gymnasium Box2D setup](https://gymnasium.farama.org/environments/box2d/)

```bash
python -m pip install 'gymnasium[box2d]'
python -m pipelines.pipeline_2.bipedal_walker.simulator --episodes 2
```

Before starting the full loop, open the corresponding task YAML. The default model is a 4-bit BitsAndBytes checkpoint. If your vLLM build lacks that support, use a standard checkpoint such as `Qwen/Qwen2.5-Coder-3B-Instruct` under `base_model` and make sure it fits in your GPU. For a first LunarLander trial, reduce `prompts.num_prompts` from 1,000 to a few dozen, reduce `dpo.max_steps` from 200, and keep `dpo.eval_steps` and `dpo.save_steps` aligned. Small trials may produce too few valid rewards or too little score separation to build preference pairs. [LunarLander config](pipelines/pipeline_2/lunar_lander/config.yaml) · [BipedalWalker config](pipelines/pipeline_2/bipedal_walker/config.yaml) · [Quadcopter config](pipelines/pipeline_2/quadcopter/config.yaml)

Run these commands individually on an idle GPU. Pipeline 2’s startup cleanup can terminate other vLLM processes that your account can signal.

```bash
python -m pipelines.pipeline_2 --iterations 1

# Other tasks, after configuring their backends
python -m pipelines.pipeline_2.bipedal_walker --iterations 1
python -m pipelines.pipeline_2.quadcopter --iterations 1
```

Each run writes to a timestamped directory under the task’s `outputs/` root. Start with `best.json` for the highest-scoring candidate and `iteration_1/success_rates.json` for its comparison set. The score has a different meaning by task.

| Task | Meaning of `success_rates.json` |
| --- | --- |
| LunarLander or BipedalWalker | How well a candidate’s accumulated reward ranks successful above failed episodes from shared heuristic rollouts. A score near 0.5 means little separation. |
| Quadcopter | Success rate reported for the PPO policy trained with that reward. |

`iteration_1/dpo_dataset.jsonl` contains preference pairs. `iteration_1/dpo_lora/` holds the trained adapter, and `training_logs.json` within that iteration holds training metrics. For versioned artifacts such as `best.v001.json`, read the highest-numbered version. To continue a completed one-iteration run to two, run the same task and model with `--iterations 2 --output-dir /path/to/existing/run`. An interrupted training stage with a partial `dpo_train/` directory may require a fresh run because the trainer refuses to overwrite that directory.

## Quick troubleshooting

| Symptom | What to check |
| --- | --- |
| `CUDA: False` | Run `nvidia-smi` and check that the active Python environment has a CUDA-enabled PyTorch and access to the GPU. |
| vLLM runs out of GPU memory | Shut down notebook kernels holding the model, try a smaller checkpoint, and consider lowering `model.max_model_len` in the baseline config. |
| vLLM rejects a quantization method or chat template | Try the standard instruction-tuned checkpoint in Step 3 or load the saved adapter and its tokenizer through Unsloth in the notebook. |
| All rewards are rejected | Use the log analyzer. Check for missing Python blocks, unavailable observations, shape errors, or truncated replies. |
| A notebook reports a missing module or trainer argument | Check which kernel is selected and run `python -m pip check` in its environment. The notebooks depend on compatible Unsloth, Transformers, and TRL versions. |
| The quadcopter bridge cannot launch or find scores | Confirm both `isaaclab.sh` and the custom runner exist, and that `isaac_repo` and `scratch_dir` are absolute. |
| Pipeline 2 quadcopter logs say `no code extracted` | Check whether the reply is a bare `_get_rewards` function. This entry point’s shared extractor expects it in a fenced Python block. For a direct comparison, use the baseline CLI and the shortlist evaluator in Step 6. |

## Where to find things

| Directory | What it contains |
| --- | --- |
| [`configs/`](configs/) and [`prompts/`](prompts/) | Baseline model settings and prompt templates |
| [`reward_generator/`](reward_generator/) and [`validators/`](validators/) | Baseline CLI, model clients, and code checks |
| [`data/`](data/) | The shipped evaluation prompt set |
| [`notebooks/`](notebooks/) | SFT and DPO training and inference experiments |
| [`pipelines/pipeline_2/`](pipelines/pipeline_2/) | The iterative loop and task-specific simulator settings |
| [`scripts/`](scripts/) and [`tests/`](tests/) | Log analysis, dataset building, and repository tests |

See the [research README](README.md) for the project overview, results, and links to published datasets and models.
