from reward_generator.io import timestamp
from reward_generator.prompt_builder import build_messages
from reward_generator.prompt_loader import load_prompts
from validators.code_extractor import extract_code_block
from validators.ast_validator import static_validate
from validators.diversity_checker import diversity_check
from validators.runtime_tester import runtime_test
from reward_generator.reward_store import RewardStore


class RewardGenerationOrchestrator:
    def __init__(self, llm_client, config):
        self.llm = llm_client
        self.config = config
        self.store = RewardStore("outputs/rewards", "outputs/logs")
        self.prompts = None
        prompts_file = getattr(self.config.pipeline, "prompts_file", None)
        if prompts_file:
            self.prompts = load_prompts(prompts_file)
            print(f"Loaded {len(self.prompts)} prompts from {prompts_file}")

    def run(self):
        use_batch = (
            not self.config.pipeline.feedback
            and self.prompts
            and hasattr(self.llm, "generate_batch")
        )
        if use_batch:
            return self._run_batched()
        return self._run_sequential()

    def _run_batched(self):
        """Batch all prompts into a single vLLM call for maximum throughput."""
        import time

        num = self.config.pipeline.num_candidates
        temperatures = getattr(self.config.pipeline, "temperatures", None)

        # Build all message lists up front
        all_messages = []
        prompt_indices = []
        temp_used = []
        for idx in range(num):
            prompt_index = idx % len(self.prompts)
            prompt_override = self.prompts[prompt_index]
            messages = build_messages(
                config=self.config,
                prior_results=[],
                feedback=False,
                prompt_override=prompt_override,
            )
            all_messages.append(messages)
            prompt_indices.append(prompt_index)
            temp_used.append(
                temperatures[idx % len(temperatures)]
                if temperatures
                else self.config.model.temperature
            )

        print(f"🚀 Batched inference: {num} candidates in one call...")
        t0 = time.time()
        raw_outputs = self.llm.generate_batch(
            all_messages,
            max_tokens=self.config.model.max_tokens,
            temperature=temp_used[0],
            top_p=self.config.model.top_p,
        )
        elapsed = time.time() - t0
        print(f"✅ Batch complete: {num} outputs in {elapsed:.1f}s ({num/elapsed:.2f} prompts/s)")

        accepted = []
        all_results = []
        for idx, raw_output in enumerate(raw_outputs):
            record = {
                "candidate_index": idx,
                "temperature_used": temp_used[idx],
                "prompt_style": getattr(self.config.pipeline, "prompt_style", "detailed"),
                "prompt_index": prompt_indices[idx],
                "prompt": self.prompts[prompt_indices[idx]],
                "raw_output": raw_output,
                "code": None,
            }
            self._validate_candidate(idx, record, all_results, accepted)

        self._print_summary(all_results)
        return accepted

    def _run_sequential(self):
        """Original sequential generation (required when feedback is enabled)."""
        accepted = []
        all_results = []

        for idx in range(self.config.pipeline.num_candidates):
            prompt_override = None
            prompt_index = None
            if self.prompts:
                prompt_index = idx % len(self.prompts)
                prompt_override = self.prompts[prompt_index]

            messages = build_messages(
                config=self.config,
                prior_results=all_results,
                feedback=self.config.pipeline.feedback,
                prompt_override=prompt_override,
            )

            temperatures = getattr(self.config.pipeline, "temperatures", None)
            temperature = (
                temperatures[idx % len(temperatures)]
                if temperatures
                else self.config.model.temperature
            )
            raw_output = self.llm.generate(
                messages,
                max_tokens=self.config.model.max_tokens,
                temperature=temperature,
                top_p=self.config.model.top_p,
            )

            record = {
                "candidate_index": idx,
                "temperature_used": temperature,
                "prompt_style": getattr(self.config.pipeline, "prompt_style", "detailed"),
                "prompt_index": prompt_index,
                "prompt": prompt_override,
                "raw_output": raw_output,
                "code": None,
            }
            self._validate_candidate(idx, record, all_results, accepted)

        self._print_summary(all_results)
        return accepted

    def _validate_candidate(self, idx, record, all_results, accepted):
        """Run the 4-stage validation gauntlet on a single candidate."""
        raw_output = record["raw_output"]

        # ── STAGE 1: Code Extraction ──────────────────────────────────
        code = extract_code_block(raw_output)
        if code is None:
            record["status"] = "rejected"
            record["reason"] = "no_code_block"
            record["stage"] = "code_extractor"
            self.store.save_candidate(
                f"rejected_{timestamp()}_{idx}", "# no code extracted\n", record
            )
            all_results.append(record)
            return

        record["code"] = code

        # ── STAGE 2: AST Static Validation ───────────────────────────
        ok_static, msg_static = static_validate(code)
        record["static_validation"] = {"ok": ok_static, "message": msg_static}
        if not ok_static:
            record["status"] = "rejected"
            record["reason"] = "static_validation_failed"
            record["stage"] = "ast_validator"
            self.store.save_candidate(
                f"rejected_{timestamp()}_{idx}", code, record
            )
            all_results.append(record)
            return

        # ── STAGE 3: Diversity Check ──────────────────────────────────
        domain = getattr(self.config, "domain", None)
        ref_comps = set(domain.cfg_scales.keys()) if domain else None
        ok_diverse, msg_diverse = diversity_check(code, reference_components=ref_comps)
        record["diversity_check"] = {"ok": ok_diverse, "message": msg_diverse}
        if not ok_diverse:
            record["status"] = "rejected"
            record["reason"] = "too_similar_to_reference"
            record["stage"] = "diversity_checker"
            self.store.save_candidate(
                f"rejected_{timestamp()}_{idx}", code, record
            )
            all_results.append(record)
            return

        # ── STAGE 4: Runtime Smoke Test ───────────────────────────────
        ok_runtime, msg_runtime, metrics = runtime_test(
            code,
            batch_size=self.config.runtime_test.batch_size,
        )
        record["runtime_test"] = {
            "ok": ok_runtime,
            "message": msg_runtime,
            "metrics": metrics,
        }
        if not ok_runtime:
            record["status"] = "rejected"
            record["reason"] = "runtime_test_failed"
            record["stage"] = "runtime_tester"
            self.store.save_candidate(
                f"rejected_{timestamp()}_{idx}", code, record
            )
            all_results.append(record)
            return

        # ── ACCEPTED ─────────────────────────────────────────────────
        record["status"] = "accepted"
        record["reason"] = "passed_all_checks"
        record["stage"] = "done"
        name = f"reward_{timestamp()}_{idx}"
        code_path, meta_path = self.store.save_candidate(name, code, record)
        accepted.append({
            "code_path": code_path,
            "meta_path": meta_path,
            "metrics": metrics,
        })
        all_results.append(record)

    def _print_summary(self, all_results: list):
        total = len(all_results)
        accepted = sum(1 for r in all_results if r["status"] == "accepted")
        print(f"\n{'='*50}")
        print(f"  Generation Summary")
        print(f"{'='*50}")
        print(f"  Total candidates : {total}")
        print(f"  Accepted         : {accepted}")
        print(f"  Rejected         : {total - accepted}")
        print(f"{'─'*50}")
        stage_counts = {}
        for r in all_results:
            if r["status"] == "rejected":
                stage = r.get("reason", "unknown")
                stage_counts[stage] = stage_counts.get(stage, 0) + 1
        for reason, count in stage_counts.items():
            print(f"  ✗ {reason:<35} {count}")
        print(f"{'='*50}\n")
