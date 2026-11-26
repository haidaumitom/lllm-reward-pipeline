"""DPO dataset creation + continual DPO training for Pipeline 2.

create_dataset: splits rewards into chosen (top quantile) / rejected by the
                success-rate and writes {prompt, chosen, rejected} JSONL.
train:          continually refines ONE LoRA adapter on the accumulated
                preference data, pushing it to HF after each iteration.
"""

from __future__ import annotations

import json
from pathlib import Path

from transformers import ProgressCallback, TrainerCallback

from .artifacts import write_json, write_jsonl
from .reward_generator import QWEN_CHAT_TEMPLATE


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class _PrettyLogCallback(TrainerCallback):
    """Replaces the per-step dict spam with readable columns."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        if "eval_loss" in logs:
            parts = [f"  EVAL step {state.global_step:>3}"]
            if (v := _f(logs.get("eval_loss"))) is not None:
                parts.append(f"loss={v:.4f}")
            for k in ("eval_rewards/accuracies", "eval_rewards/margins",
                      "eval_rewards/chosen", "eval_rewards/rejected"):
                if (v := _f(logs.get(k))) is not None:
                    parts.append(f"{k.split('/')[-1]}={v:.4f}")
            print(" ".join(parts))
            return
        parts = [f"step {state.global_step:>3}"]
        if (v := _f(logs.get("loss"))) is not None:
            parts.append(f"loss={v:.4f}")
        if (v := _f(logs.get("learning_rate"))) is not None:
            parts.append(f"lr={v:.2e}")
        if (v := _f(logs.get("grad_norm"))) is not None:
            parts.append(f"grad={v:.2f}")
        ch, rej = _f(logs.get("rewards/chosen")), _f(logs.get("rewards/rejected"))
        if ch is not None and rej is not None:
            parts.append(f"dp_chosen={ch:+.4f} dp_rejected={rej:+.4f}")
        if (v := _f(logs.get("rewards/accuracies"))) is not None:
            parts.append(f"acc={v:.2f}")
        if (v := _f(logs.get("rewards/margins"))) is not None:
            parts.append(f"margin={v:+.4f}")
        if len(parts) > 1:
            print("  " + "  ".join(parts))


class _CleanTqdm(ProgressCallback):
    """ProgressCallback writes the raw log dict into the tqdm bar each
    logging step; show only a compact loss postfix instead."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and self.training_bar is not None:
            loss = _f(logs.get("loss")) or logs.get("eval_loss")
            self.training_bar.set_postfix(
                loss=f"{loss:.4f}" if loss is not None else "?",
                refresh=False)


def create_dataset(valid_rewards: dict, success_rates: dict, prompts: list,
                   cfg, out_dir: Path, elite: dict | None = None) -> Path:
    """Write DPO JSONL. Chosen = top `choose_quantile` fraction by sr; pairs
    only where the sr gap >= `pair_margin`. `elite` (best reward from prior
    iterations) is always included as a chosen example.

    Returns the dataset path."""
    d = cfg["dpo"]

    items = sorted(valid_rewards.items(), key=lambda kv: success_rates.get(kv[0], 0.0))
    if not items:
        raise RuntimeError("No valid rewards to build a dataset from.")
    n = len(items)
    k = max(1, int(round(n * d["choose_quantile"])))
    top = items[-k:]
    rest = items[:-k]

    def rec(i, code, sr):
        return {"idx": i, "sr": sr, "code": code, "prompt": prompts[i]}

    chosen = [rec(i, r["code"], success_rates.get(i, 0.0)) for i, r in top]
    rejected = [rec(i, r["code"], success_rates.get(i, 0.0)) for i, r in rest]

    pairs = []
    used = set()
    band = d.get("reject_band", 0.3)
    per_chosen = d["pairs_per_chosen"]
    mid_n = d.get("mid_negatives", 0)
    worst_n = d.get("worst_negatives", 0)
    for c in chosen:
        remaining = [r for r in rejected if r["idx"] not in used]
        taken = set()
        negs = []

        def _take(cands, k):
            for r in cands:
                if len(negs) >= k:
                    break
                if r["idx"] in taken:
                    continue
                negs.append(r)
                taken.add(r["idx"])

        # 1) mid-tier: just-below-chosen band (fine "better shaping" gradient).
        if mid_n:
            in_band = [r for r in remaining
                       if c["sr"] - band <= r["sr"] <= c["sr"] - d["pair_margin"]]
            in_band.sort(key=lambda r: -r["sr"])  # nearest below the margin first
            _take(in_band, mid_n)
        # 2) worst-tier: clearest negatives (loud "don't emit garbage" gradient).
        #    Tops the mid-tier up to mid_n + worst_n, but never beyond per_chosen.
        if worst_n and len(negs) < mid_n + worst_n:
            worst = sorted(remaining, key=lambda r: r["sr"])
            _take(worst, min(mid_n + worst_n, per_chosen))
        # 3) fill any remaining slots / legacy configs: unused gap >= margin.
        if len(negs) < per_chosen:
            rest = [r for r in remaining
                    if c["sr"] - r["sr"] >= d["pair_margin"] and r["idx"] not in taken]
            rest.sort(key=lambda r: -r["sr"])
            _take(rest, per_chosen)
        for r in negs:
            used.add(r["idx"])
            pairs.append({
                "prompt": c["prompt"],
                "chosen": c["code"],
                "rejected": r["code"],
                "chosen_sr": c["sr"],
                "rejected_sr": r["sr"],
            })

    # Keep re-teaching the single best reward found so far, twice: once against
    # this iteration's BEST rejected (fine shaping) and once against the WORST
    # (loud "don't emit garbage" anchor).
    if elite and rejected:
        best_rej = rejected[-1]  # pool is sorted ascending by sr
        if elite["sr"] - best_rej["sr"] >= d["pair_margin"]:
            pairs.insert(0, {
                "prompt": elite["prompt"],
                "chosen": elite["code"],
                "rejected": best_rej["code"],
                "chosen_sr": elite["sr"],
                "rejected_sr": best_rej["sr"],
            })
        worst_rej = rejected[0]
        if elite["sr"] - worst_rej["sr"] >= d["pair_margin"]:
            pairs.insert(1, {
                "prompt": elite["prompt"],
                "chosen": elite["code"],
                "rejected": worst_rej["code"],
                "chosen_sr": elite["sr"],
                "rejected_sr": worst_rej["sr"],
            })

    dataset_path = write_jsonl(
        out_dir / "dpo_dataset.jsonl",
        ({"prompt": p["prompt"], "chosen": p["chosen"], "rejected": p["rejected"]}
         for p in pairs),
    )
    stats = {"chosen": len(chosen), "rejected": len(rejected), "pairs": len(pairs),
             "mean_sr": sum(success_rates.values()) / len(success_rates) if success_rates else 0.0}
    write_json(out_dir / "dpo_stats.json", stats)
    print(f"DPO: {len(pairs)} pairs ({len(chosen)} chosen / {len(rejected)} rejected), "
          f"mean_sr={stats['mean_sr']:.3f}")
    return dataset_path


def train(dataset_path: Path, prev_adapter: str | None, cfg, out_dir: Path,
          hf_token: str) -> str:
    """Continually refine the same LoRA adapter; returns local adapter path."""
    from unsloth import FastLanguageModel, PatchDPOTrainer, is_bfloat16_supported
    from trl import DPOTrainer, DPOConfig
    from transformers import EarlyStoppingCallback, PrinterCallback
    from datasets import Dataset

    d = cfg["dpo"]
    for existing in (out_dir / "dpo_lora", out_dir / "dpo_train"):
        if existing.exists():
            raise FileExistsError(f"Refusing to overwrite existing training output: {existing}")
    PatchDPOTrainer()

    # Coerce YAML strings like "5e-6" to float.
    for k in ("learning_rate", "beta", "lora_dropout", "warmup_ratio"):
        d[k] = float(d[k])

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["base_model"],
        max_seq_length=d["max_seq_length"],
        dtype=None,
        load_in_4bit=True,
    )
    if tokenizer.chat_template is None:
        tokenizer.chat_template = QWEN_CHAT_TEMPLATE
    model = FastLanguageModel.get_peft_model(
        model,
        r=d["lora_r"],
        target_modules=d["target_modules"],
        lora_alpha=d["lora_alpha"],
        lora_dropout=d["lora_dropout"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    if prev_adapter and Path(prev_adapter).exists():
        # continue refining the SAME adapter from the previous iteration
        model.load_adapter(prev_adapter, adapter_name="resumed")
        model.set_adapter("resumed")

    rows = []
    with open(dataset_path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    raw = Dataset.from_list(rows).shuffle(seed=42)
    if len(raw) == 0:
        raise RuntimeError("Empty DPO dataset — lower success_threshold or add chosen rewards.")
    # Robust splitting: only carve out eval/test when there are enough pairs.
    if len(raw) >= 16:
        tr_te = raw.train_test_split(test_size=0.15, seed=42)
        tv = tr_te["test"].train_test_split(test_size=0.5, seed=42)
        ds = {"train": tr_te["train"], "eval": tv["train"], "test": tv["test"]}
    else:
        ds = {"train": raw, "eval": raw, "test": raw}

    def fmt(ex):
        return {
            "prompt": [{"role": "user", "content": ex["prompt"]}],
            "chosen": [{"role": "assistant", "content": ex["chosen"]}],
            "rejected": [{"role": "assistant", "content": ex["rejected"]}],
        }
    ds = {k: v.map(fmt) for k, v in ds.items()}

    args = DPOConfig(
        # batch 2 -> 1: ref+policy forward builds an fp32 logits tensor over the
        # concatenated (chosen+rejected) batch; at 2048 tokens batch 2 saturates
        # the 15.5 GiB GPU. grad accum 4 keeps effective batch at 4.
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        warmup_steps=int(d["max_steps"] * d["warmup_ratio"]),
        max_steps=d["max_steps"],
        learning_rate=d["learning_rate"],
        beta=d["beta"],
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=d["eval_steps"],
        # Unsloth's PatchDPOTrainer auto-sets this to ~cpu_count() (8 here); that
        # forks N copies of the model-fat process for preprocessing and trips the
        # kernel OOM killer when system RAM is tight. The DPO dataset is only a few
        # hundred rows, so force single-process preprocessing.
        dataset_num_proc=1,
        save_strategy="steps",
        save_steps=d["save_steps"],
        save_total_limit=None,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        output_dir=str(out_dir / "dpo_train"),
        report_to=[],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=42,
    )
    trainer = DPOTrainer(
        model=model, ref_model=None, args=args,
        train_dataset=ds["train"], eval_dataset=ds["eval"], tokenizer=tokenizer,
        max_length=d["max_seq_length"], max_prompt_length=d["max_seq_length"] // 2,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    # Replace the noisy logging: raw dict is written by ProgressCallback's
    # on_log (PrinterCallback is only added when tqdm is disabled).
    trainer.pop_callback(PrinterCallback)
    trainer.pop_callback(ProgressCallback)
    trainer.add_callback(_PrettyLogCallback())
    trainer.add_callback(_CleanTqdm())
    trainer.train()

    # Persist every logged metric (per-step loss/grad/lr/rewards + evals).
    write_json(out_dir / "training_logs.json", trainer.state.log_history)

    adapter_local = out_dir / "dpo_lora"
    model.save_pretrained(adapter_local)
    tokenizer.save_pretrained(adapter_local)
    # Pushing is opt-in and versioned: every iteration publishes its own revision
    # instead of silently replacing the published adapter.
    push = cfg.get("push_to_hub")
    if push and hf_token and hf_token != "dummy_token":
        repo = cfg["hf_repo"]
        revision = cfg.get("hf_revision") or f"iteration-{out_dir.name}"
        model.push_to_hub(repo, token=hf_token, revision=revision)
        tokenizer.push_to_hub(repo, token=hf_token, revision=revision)
        print(f"DPO adapter -> {adapter_local} and "
              f"https://huggingface.co/{repo}/tree/{revision}")
    else:
        print(f"DPO adapter -> {adapter_local} (push skipped: not enabled)")
    return str(adapter_local)
