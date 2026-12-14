"""Model selection and Pipeline 1 benchmarking for local notebooks."""

import json
from contextlib import chdir
from datetime import datetime
from pathlib import Path
from time import perf_counter


MODEL_CHAT_TEMPLATES = {
    "unsloth/llama-3-8b-bnb-4bit": "qwen2.5",
    "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit": "qwen3-instruct",
    "unsloth/gemma-2-9b-it-bnb-4bit": "gemma2",
    "unsloth/mistral-7b-instruct-v0.3-bnb-4bit": "mistral",
}

BENCHMARK_METHODS = {
    "base": "base_inference",
    "sft": "supervised_fine_tuning",
    "dpo": "direct_preference_optimization",
}


def prepare_notebook_tokenizer(tokenizer, model_name):
    chat_template = MODEL_CHAT_TEMPLATES.get(model_name)
    if chat_template is not None:
        from unsloth.chat_templates import get_chat_template

        tokenizer = get_chat_template(tokenizer, chat_template=chat_template, map_eos_token=False)
    return tokenizer


def load_model_class(model_name):
    from unsloth import FastLanguageModel, FastModel

    return FastModel if model_name.rsplit("/", 1)[-1].lower().startswith("olmo-3-") else FastLanguageModel


def configure_generation(model, tokenizer, chat_template):
    if chat_template == "gemma2":
        model.generation_config.eos_token_id = [
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<end_of_turn>"),
            tokenizer.convert_tokens_to_ids("<start_of_turn>"),
        ]
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    elif chat_template == "mistral":
        model.generation_config.eos_token_id = tokenizer.eos_token_id


class NotebookClient:
    def __init__(self, model, tokenizer, model_name, method):
        self.model = model
        self.tokenizer = tokenizer
        self.chat_template = MODEL_CHAT_TEMPLATES.get(model_name)
        # The archived Llama benchmark adds a BOS token and trims the decoded ChatML marker.
        self.add_special_tokens = self.chat_template == "qwen2.5"
        self.trim_chatml = self.add_special_tokens or (
            method == "sft" and self.chat_template not in {"gemma2", "mistral"}
        )

    def generate_batch(self, conversations, max_tokens, temperature, top_p):
        replies = []
        started = perf_counter()
        total = len(conversations)
        for index, messages in enumerate(conversations, start=1):
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(
                prompt, return_tensors="pt", add_special_tokens=self.add_special_tokens
            ).to(self.model.device)
            outputs = self.model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=True,
                temperature=temperature, top_p=top_p,
            )
            reply = self.tokenizer.decode(
                outputs[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            if self.trim_chatml:
                reply = reply.split("<|im_end|>", 1)[0]
            replies.append(reply.strip())
            if index == 1 or index % 25 == 0 or index == total:
                elapsed = perf_counter() - started
                eta = elapsed / index * (total - index)
                print(f"Generated {index}/{total} | elapsed {elapsed:.0f}s | ETA {eta:.0f}s", flush=True)
        return replies


def run_notebook_benchmark(repo, training_dir, model, tokenizer, model_name, method, num_candidates, seed):
    import torch

    from reward_generator.config import load_config
    from reward_generator.orchestrator import RewardGenerationOrchestrator
    from scripts.analyze_eval_logs import build_report, load_records
    from scripts.rate_calc import main as print_rates

    method_label = BENCHMARK_METHODS[method]
    is_base = method == "base"
    if is_base and getattr(model, "peft_config", None):
        raise ValueError("Load the original model without an adapter for the baseline.")

    cfg = load_config(repo / "configs/quadcopter.yaml")
    cfg.pipeline.prompts_file = str(repo / "data/test_prompts.py")
    cfg.pipeline.num_candidates = num_candidates
    cfg.pipeline.feedback = False
    cfg.model.max_tokens = 512

    client = NotebookClient(model, tokenizer, model_name, method)
    configure_generation(model, tokenizer, client.chat_template)
    training_dir = Path(training_dir).resolve()
    run_dir = training_dir / f"acceptance_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run_dir.mkdir(parents=is_base)
    if is_base:
        print(f"Evaluating {model_name} without an adapter")
    else:
        print(f"Evaluating {model_name} adapter from {training_dir}")
    torch.manual_seed(seed)
    started = perf_counter()
    with chdir(run_dir):
        RewardGenerationOrchestrator(client, cfg).run()
    elapsed = perf_counter() - started

    records = load_records(run_dir / "outputs" / "logs")
    if len(records) != num_candidates:
        raise RuntimeError(f"Expected {num_candidates} benchmark records, found {len(records)}")
    model_slug = model_name.rsplit("/", 1)[-1].lower().removesuffix("-bnb-4bit")
    report = build_report(records, f"{model_slug}-{method}")
    report.update({
        "model": model_name,
        "method": method_label,
        "training_run": None if is_base else training_dir.name,
        "benchmark_run": run_dir.name,
        "elapsed_seconds": round(elapsed, 2),
        "prompts_file": "data/test_prompts.py",
        "repair_feedback": cfg.pipeline.feedback,
        "rejected": len(records) - report["accepted"],
        "generation": {
            "seed": seed,
            "max_new_tokens": cfg.model.max_tokens,
            "temperature": cfg.model.temperature,
            "top_p": cfg.model.top_p,
            "eos_token_ids": model.generation_config.eos_token_id,
        },
        "runtime_batch_size": cfg.runtime_test.batch_size,
    })
    if is_base:
        report["model_revision"] = getattr(model.config, "_commit_hash", None)
        report["generation"].update({
            "chat_template": client.chat_template or "native",
            "add_special_tokens": client.add_special_tokens,
            "trim_chatml": client.trim_chatml,
        })
    summary_path = run_dir / "acceptance.json"
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print_rates([run_dir / "outputs"])
    print("Saved acceptance report:", summary_path)
    print("Saved results to", run_dir / "outputs")
    return run_dir
