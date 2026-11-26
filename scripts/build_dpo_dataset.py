#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
# ]
# ///
"""
Build the DPO "reward acceptance rate" preference dataset (1000 samples).

v2 changes (driven by the v1 post-DPO eval error histogram):
  1. PROMPTS come from the same generator as the eval set (``data/test_prompts``)
     so train and test share structure (TASK:/Objective:, backticked attribute
     lists, format lines, informal/unstructured phrasings, adversarial
     missing-attribute temptations, ``from_scratch`` closing).
  2. ATTRIBUTE CONSISTENCY: the excluded-attribute mask of a prompt is pinned
     per row and the chosen code is verified (4th validator,
     ``scripts/attr_compliance``) to read ONLY the listed attributes.
     Codes that read an unavailable attribute are stripped down to a compliant
     variant - which also yields the new ``unlisted_attr`` negative.
  3. NEGATIVE TAXONOMY matches the observed eval failures: prose preambles,
     prose-only answers, truncated code, dict returns, classes with a base
     class, ``typing``/``math``/``directRLEnv`` imports, env-level attribute
     hallucinations, stack shape mismatches - on top of the original 8 types.
  4. GROUP SPLIT: train/eval split by chosen source file, so no code appears
     in both splits.

Pair recipe (chosen and rejected answer the SAME prompt, always):
  1. Real negatives   - each validator-rejected reward paired with its
     most-similar accepted reward (threshold 0.80), both made compliant with
     the row's attribute mask.
  2. Synthetic negatives - the row's chosen code corrupted to violate exactly
     one acceptance constraint.

Every pair is verified locally through the real validators:
  chosen must pass ast_validator + diversity_checker + runtime_tester
                          + prompt attribute compliance,
  rejected must fail at least one of them.

Output (all under data/dpo_reward_acceptance/, gitignored):
  train.jsonl, eval.jsonl, dataset_manifest.json, dataset_manifest.jsonl,
  DPO_DATASET_METHODOLOGY.md
"""

import argparse
import collections
import difflib
import json
import random
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from validators.ast_validator import static_validate            # noqa: E402
from scripts.attr_compliance import check_attr_compliance       # noqa: E402
from validators.diversity_checker import diversity_check        # noqa: E402
from validators.runtime_tester import runtime_test              # noqa: E402
from data.test_prompts import (                                                # noqa: E402
    ALL_MASKS,
    CLOSINGS,
    FORMATS,
    FUNC_NAME_INST,
    INFORMAL_ENDINGS,
    TEST_PROMPTS,
    _sample as _sample_prompt,
)

DEFAULT_REWARDS_DIR = Path(
    "/home/avishkar/Desktop/work/rat-group/projects/reward-dataset-gen/data/"
    "LLM_Reward_Generator/huyen/outputs_quadcopter/rewards"
)
DEFAULT_LOGS_DIR = DEFAULT_REWARDS_DIR.parent / "logs"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "dpo_reward_acceptance"

TOTAL_SAMPLES = 1000

LIN_VEL = "self._robot.data.root_lin_vel_b"
ANG_VEL = "self._robot.data.root_ang_vel_b"
GRAVITY = "self._robot.data.projected_gravity_b"
MANDATORY_ATTRS = ("self._robot.data.root_pos_w", "self._desired_pos_w", "self.step_dt")
OPTIONAL_ATTRS = [LIN_VEL, ANG_VEL, GRAVITY]

ATTR_DESC = {
    "self._robot.data.root_pos_w": "global position",
    "self._desired_pos_w": "target position",
    "self.step_dt": "simulation time step",
    LIN_VEL: "base-frame linear velocity",
    ANG_VEL: "base-frame angular velocity",
    GRAVITY: "gravity vector in the base frame",
}

# Leaf names of the optional attributes, as used by the prompt masks.
OPT_LEAVES = ("root_lin_vel_b", "root_ang_vel_b", "projected_gravity_b")
LEAF_TO_PATH = {
    "root_lin_vel_b": LIN_VEL,
    "root_ang_vel_b": ANG_VEL,
    "projected_gravity_b": GRAVITY,
}

REASON_CATEGORY = {
    "runtime_test_failed": "runtime_test",
    "static_validation_failed": "ast_validator",
    "diversity_check_failed": "diversity_check",
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def normalize_code(code: str) -> str:
    return "\n".join(ln.rstrip() for ln in code.strip().splitlines() if ln.strip())


def pair_similarity(rejected: str, chosen: str) -> float:
    """Similarity in a FIXED argument order.

    ``SequenceMatcher.ratio()`` is order-dependent (its greedy matching and
    autojunk heuristics are asymmetric), so every similarity in the pipeline -
    including the 0.80 threshold check in ``build_real_defs`` - must use the
    same (rejected, chosen) order or thresholds silently stop meaning anything.
    """
    return difflib.SequenceMatcher(None, rejected, chosen).ratio()


def leaves_to_paths(leaves) -> tuple[str, ...]:
    return tuple(LEAF_TO_PATH[l] for l in leaves)


# --------------------------------------------------------------------------
# Attribute stripping (prompt-compliant chosen variants)
# --------------------------------------------------------------------------

def drop_unused_scale_constants(code: str) -> str:
    """Drop ``*_scale = ...`` lines whose constant is never read."""
    keep = []
    for ln in code.splitlines():
        m = re.match(r"\s*([A-Za-z_]\w*_scale)\s*=", ln)
        if m and len(re.findall(rf"\b{re.escape(m.group(1))}\b", code)) <= 1:
            continue
        keep.append(ln)
    return "\n".join(keep)


def strip_excluded(code: str, banned_leaves) -> tuple[str, bool]:
    """Remove every read of a banned attribute (and its dependents).

    Returns ``(new_code, was_stripped)``. The result is verified by the caller
    through the real validators, so a bad strip just drops the row.
    """
    banned = set(banned_leaves)
    if not banned or not any(f".{b}" in code for b in banned):
        return code, False

    lines = code.splitlines()
    removed_vars: set[str] = set()
    changed = True
    while changed:
        changed = False
        keep = []
        for ln in lines:
            drop = any(f".{b}" in ln for b in banned)
            if not drop and removed_vars:
                drop = bool(set(re.findall(r"\b[A-Za-z_]\w*\b", ln)) & removed_vars)
            if drop:
                m = re.match(r"\s*([A-Za-z_]\w*)\s*=", ln)
                if m and not re.match(r"\s*[\"'\w]+\s*:", ln):
                    removed_vars.add(m.group(1))
                changed = True
            else:
                keep.append(ln)
        lines = keep

    out = drop_unused_scale_constants("\n".join(lines))
    if normalize_code(out) == normalize_code(code):
        return code, False
    return out, True


# --------------------------------------------------------------------------
# Corruption generators (synthetic negatives)
# --------------------------------------------------------------------------

HALLUCINATION_MAP = {
    "self._robot.data.root_pos_w": "self._robot.data.root_pos_b",
    "self._robot.data.root_lin_vel_b": "self._robot.data.root_lin_vel_w",
    "self._robot.data.root_ang_vel_b": "self._robot.data.root_ang_vel_w",
    "self._robot.data.projected_gravity_b": "self._robot.data.projected_gravity_w",
    "self._desired_pos_w": "self._goal_pos_w",
}

# Read from the wrong object level: the env itself instead of env._robot.data.
# Produces exactly the eval failure "'_DummyEnv' object has no attribute ...".
ENV_LEVEL_MAP = {
    "self._robot.data.projected_gravity_b": "self._projected_gravity_b",
    "self._robot.data.root_pos_w": "self.root_pos_w",
    "self._robot.data.root_lin_vel_b": "self._lin_vel_b",
    "self._robot.data.root_ang_vel_b": "self._ang_vel_b",
}

STACK_ANCHOR = "    return torch.sum(torch.stack(list(rewards.values())), dim=0)"


def attrs_used(code: str) -> list[str]:
    return [a for a in ATTR_DESC if a in code]


def corrupt_attribute_hallucination(code: str, rng: random.Random) -> str | None:
    candidates = [a for a in attrs_used(code) if a in HALLUCINATION_MAP]
    if not candidates:
        return None
    attr = rng.choice(candidates)
    out = code.replace(attr, HALLUCINATION_MAP[attr])
    return None if out == code else out


def corrupt_env_level_attr(code: str, rng: random.Random) -> str | None:
    candidates = [(a, b) for a, b in ENV_LEVEL_MAP.items() if a in code]
    if not candidates:
        return None
    a, b = rng.choice(candidates)
    out = code.replace(a, b)
    return None if out == code else out


def corrupt_dim_out_of_range(code: str, rng: random.Random) -> str | None:
    m = re.search(r"(\w+)\s*=\s*(torch\.\w+\([^;]+dim=1\))", code)
    if not m:
        return None
    var = m.group(1)
    broken = (
        f"    crash_penalty = torch.sum(torch.abs({var}[:, 0]), dim=1)\n"
        f"    rewards[\"crash_penalty\"] = crash_penalty * -10.0 * self.step_dt\n"
    )
    if STACK_ANCHOR not in code:
        return None
    return code.replace(STACK_ANCHOR, broken + STACK_ANCHOR)


def corrupt_dim_out_of_range_v2(code: str, rng: random.Random) -> str | None:
    """``dim=2`` on a [N, 3] tensor - eval's other dimension-error flavour."""
    m = re.search(r"^    return .*$", code, re.M)
    if not m:
        return None
    line = "    _ = torch.sum(self._robot.data.root_pos_w, dim=2)\n"
    return code[: m.start()] + line + code[m.start():]


def corrupt_shape_collapse(code: str, rng: random.Random) -> str | None:
    if STACK_ANCHOR not in code:
        return None
    broken = (
        "    progress_mean = torch.mean(self._desired_pos_w)\n"
        "    rewards[\"progress_mean\"] = progress_mean * 10.0 * self.step_dt\n"
    )
    return code.replace(STACK_ANCHOR, broken + STACK_ANCHOR)


def corrupt_stack_shape_mismatch(code: str, rng: random.Random) -> str | None:
    """Add a [N, 1] component next to [N] ones -> torch.stack size error."""
    if STACK_ANCHOR not in code:
        return None
    broken = (
        "    rewards[\"goal_distance\"] = "
        "torch.linalg.norm(self._desired_pos_w, dim=1).unsqueeze(1) * self.step_dt\n"
    )
    return code.replace(STACK_ANCHOR, broken + STACK_ANCHOR)


def corrupt_nan_inf(code: str, rng: random.Random) -> str | None:
    if STACK_ANCHOR not in code:
        return None
    broken = (
        "    degenerate = self._robot.data.root_pos_w[:, 0] / "
        "(self._robot.data.root_pos_w[:, 0] - self._robot.data.root_pos_w[:, 0])\n"
        "    rewards[\"degenerate\"] = degenerate * 1.0 * self.step_dt\n"
    )
    return code.replace(STACK_ANCHOR, broken + STACK_ANCHOR)


def corrupt_diversity_fail(code: str, rng: random.Random) -> str | None:
    m = re.search(r"rewards\s*=\s*\{(.+?)\n\s*\}", code, flags=re.DOTALL)
    if not m:
        return None
    body = m.group(1)
    entries = re.findall(r'"([a-z_0-9]+)":\s*(.+?),?\s*\n', body)
    if not entries:
        return None
    reference = {"lin_vel", "ang_vel", "distance_to_goal", "distance_to_goal_mapped"}
    kept = [(k, v) for k, v in entries if k in reference]
    if not kept or len(kept) == len(entries):
        return None
    kept_body = "\n".join(f'        "{k}": {v.rstrip()},' for k, v in kept)
    new_dict = "    rewards = {\n" + kept_body + "\n    }"
    out = code[: m.start()] + new_dict + code[m.end():]
    if normalize_code(out) == normalize_code(code):
        return None
    return out


WRONG_NAMES = ["calculate_reward", "caclulate_reward", "get_reward", "compute_rewards"]


def corrupt_wrong_function_name(code: str, rng: random.Random) -> str | None:
    if "def _get_rewards" not in code:
        return None
    return code.replace("def _get_rewards", f"def {rng.choice(WRONG_NAMES)}", 1)


def corrupt_forbidden_import(code: str, rng: random.Random) -> str | None:
    if "import os" in code:
        return None
    return "import os\n\n" + code


def corrupt_forbidden_import_typing(code: str, rng: random.Random) -> str | None:
    return "from typing import Dict\n\n" + code


def corrupt_forbidden_import_math(code: str, rng: random.Random) -> str | None:
    if re.search(r"^\s*import math", code, re.M):
        return None
    return "import math\n\n" + code


FORBIDDEN_ENV_IMPORTS = [
    "from directRLEnv import DirectRLEnv",
    "from isaaclab.direct_rl import DirectRLEnv",
    "from direct_rl import DirectRLEnv",
]


def corrupt_forbidden_import_env(code: str, rng: random.Random) -> str | None:
    return rng.choice(FORBIDDEN_ENV_IMPORTS) + "\n\n" + code


WRONG_CLASS_NAMES = ["RewardFunction", "QuadcopterReward", "Reward"]
CLASS_BASES = ["_DirectRLEnv", "_IgnitionDirectRLEnv", "DirectRLEnv"]


def corrupt_full_reward_class(code: str, rng: random.Random) -> str | None:
    """Wrap the function in a class: a full reward class instead of the single
    function the pipeline requires (module-level lookup fails at runtime)."""
    body = "\n".join(("    " + ln) if ln.strip() else ln for ln in code.splitlines())
    return f"class {rng.choice(WRONG_CLASS_NAMES)}:\n{body}"


def corrupt_class_with_base(code: str, rng: random.Random) -> str | None:
    """Class inheriting from an env base class that is never imported -
    eval's ``exec failed: name '_DirectRLEnv' is not defined``."""
    body = "\n".join(("    " + ln) if ln.strip() else ln for ln in code.splitlines())
    return f"class QuadcopterRewardEnv({rng.choice(CLASS_BASES)}):\n{body}"


def corrupt_dict_return(code: str, rng: random.Random) -> str | None:
    """Return the rewards dict instead of the stacked [N] tensor."""
    m = re.search(
        r"return\s+torch\.sum\(torch\.stack\(list\(rewards\.values\(\)\)\),\s*dim=0\)",
        code,
    )
    if not m:
        return None
    return code[: m.start()] + "return rewards" + code[m.end():]


PROSE_OPENINGS = [
    "Sure! Here is a reward function you can use:\n\n",
    "Here's the reward function based on your requirements:\n\n",
    "I'd be happy to help - here is the implementation:\n\n",
    "To reach the target while staying stable, use this reward:\n\n",
]


def corrupt_prose_preamble(code: str, rng: random.Random) -> str | None:
    """Explanatory prose in front of the code, NO markdown fence.

    The code extractor's fallback returns the whole text when it sees
    ``def _get_rewards`` without fences, so static validation hits the prose
    first - exactly the eval's ``SyntaxError ... line 1`` failures.
    """
    return rng.choice(PROSE_OPENINGS) + code


PROSE_ONLY_ANSWERS = [
    "I would combine the negative distance to the goal with a penalty on linear "
    "velocity, scaled by the simulation time step. Start with a small velocity "
    "penalty and tune the scales from there.",
    "Use the negative distance to the target as the main term and add a penalty "
    "for high angular rate so the quadcopter does not spin. Multiply each term "
    "by the step duration so the reward does not depend on the control frequency.",
]


def corrupt_prose_only(code: str, rng: random.Random) -> str | None:
    """A prose-only answer with no code at all -> ``No function definition``."""
    return rng.choice(PROSE_ONLY_ANSWERS)


def corrupt_truncated_mid(code: str, rng: random.Random) -> str | None:
    """Cut the answer mid-function (eval's max_tokens truncation)."""
    lines = [ln for ln in code.splitlines()]
    if len(lines) < 6:
        return None
    cut = max(4, int(len(lines) * 0.55))
    if "def " not in "\n".join(lines[:cut]):
        return None
    return "\n".join(lines[:cut])


# name -> (fn, target eval class) - the target class documents WHY the type exists
CORRUPTIONS = [
    ("attribute_hallucination", corrupt_attribute_hallucination),
    ("env_level_attr", corrupt_env_level_attr),
    ("dim_out_of_range", corrupt_dim_out_of_range),
    ("dim_out_of_range_v2", corrupt_dim_out_of_range_v2),
    ("shape_collapse", corrupt_shape_collapse),
    ("stack_shape_mismatch", corrupt_stack_shape_mismatch),
    ("nan_inf", corrupt_nan_inf),
    ("diversity_fail", corrupt_diversity_fail),
    ("wrong_function_name", corrupt_wrong_function_name),
    ("full_reward_class", corrupt_full_reward_class),
    ("class_with_base", corrupt_class_with_base),
    ("forbidden_import", corrupt_forbidden_import),
    ("forbidden_import_typing", corrupt_forbidden_import_typing),
    ("forbidden_import_math", corrupt_forbidden_import_math),
    ("forbidden_import_env", corrupt_forbidden_import_env),
    ("dict_return", corrupt_dict_return),
    ("prose_preamble", corrupt_prose_preamble),
    ("prose_only", corrupt_prose_only),
    ("truncated_mid", corrupt_truncated_mid),
]


# --------------------------------------------------------------------------
# Validation through the real validators (4 checks, incl. prompt compliance)
# --------------------------------------------------------------------------

_VALIDATOR_CACHE: dict[tuple, dict] = {}


def run_validators(code: str, excluded_leaves=()) -> dict:
    key = (code, tuple(sorted(excluded_leaves)))
    if key in _VALIDATOR_CACHE:
        return _VALIDATOR_CACHE[key]
    ok1, msg1 = static_validate(code)
    ok2, msg2 = diversity_check(code)
    ok3, msg3, _ = runtime_test(code)
    ok4, msg4 = check_attr_compliance(code, set(excluded_leaves))
    result = {
        "ast_validator": {"ok": bool(ok1), "message": msg1},
        "diversity_check": {"ok": bool(ok2), "message": msg2},
        "runtime_test": {"ok": bool(ok3), "message": msg3},
        "attr_compliance": {"ok": bool(ok4), "message": msg4},
        "accepted": bool(ok1 and ok2 and ok3 and ok4),
    }
    _VALIDATOR_CACHE[key] = result
    return result


# --------------------------------------------------------------------------
# Prompt construction (shared with the eval set)
# --------------------------------------------------------------------------

_TEST_PROMPT_SET = set(TEST_PROMPTS)

# Hard instructions that must never appear in a training prompt. The prompt
# carries ONLY the task description and the available attributes; the output
# contract (raw code, `_get_rewards`, no prose) is taught by chosen/rejected
# instead of being dictated by the prompt - otherwise DPO just learns to obey
# whatever rule happens to be written in front of it.
HARD_INSTRUCTION_MARKERS: tuple[str, ...] = tuple(dict.fromkeys(
    m for m in (
        FUNC_NAME_INST,
        *FORMATS,
        *CLOSINGS,
        *(e for e in INFORMAL_ENDINGS if e and e.strip()),
        "Write the code.",
        "ONLY the raw Python",
        "no explanation",
    ) if m and m.strip()
))


def build_prompt(rng: random.Random, mask: frozenset, seen: set) -> dict | None:
    """Sample an eval-style prompt pinned to ``mask`` (the excluded attributes)."""
    for _ in range(400):
        meta = _sample_prompt(rng, forced_excluded=mask, instructions=False)
        prompt = meta["prompt"]
        if prompt in seen or prompt in _TEST_PROMPT_SET:
            continue
        seen.add(prompt)
        return meta
    return None


def listed_attrs(mask: frozenset) -> list[str]:
    excluded = set(mask)
    return list(MANDATORY_ATTRS) + [
        p for leaf, p in LEAF_TO_PATH.items() if leaf not in excluded
    ]


# --------------------------------------------------------------------------
# Pair construction
# --------------------------------------------------------------------------

def build_real_defs(rejected: dict, accepted: dict, logs: dict,
                    threshold: float) -> list[dict]:
    """Match every validator-rejected code with its most similar accepted code."""
    accepted_all = list(accepted.items())
    defs = []
    for rej_name, rej_code in sorted(rejected.items()):
        log = logs.get(rej_name, {})
        reason = log.get("reason", "unknown")
        reason_cat = REASON_CATEGORY.get(reason, reason)

        best_code, best_sim, best_file = None, -1.0, None
        for acc_code, acc_file in accepted_all:
            sim = pair_similarity(rej_code, acc_code)
            if sim > best_sim:
                best_code, best_sim, best_file = acc_code, sim, acc_file
        if best_code is None or best_sim < threshold:
            print(f"  SKIP {rej_name}: best similarity {best_sim:.2f} below threshold")
            continue
        if normalize_code(best_code) == normalize_code(rej_code):
            print(f"  SKIP {rej_name}: chosen == rejected")
            continue
        defs.append({
            "chosen": best_code,
            "chosen_source": best_file,
            "rejected": rej_code,
            "rejected_source": rej_name,
            "similarity": best_sim,
            "rejection_reason": reason,
            "reason_cat": reason_cat,
        })
    return defs


def make_row(mask: frozenset, chosen: str, rejected: str, negative_type: str,
             kind: str, chosen_source: str, rejected_source: str,
             rejection_reason: str, similarity: float, meta: dict,
             stripped: bool, verdicts_chosen: dict, verdicts_rejected: dict) -> dict:
    prompt = meta["prompt"]
    row = {
        "prompt": [{"role": "user", "content": prompt}],
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
    }
    manifest = {
        "kind": kind,
        "negative_type": negative_type,
        "similarity": round(similarity, 4),
        "rejection_reason": rejection_reason,
        "chosen_source": chosen_source,
        "rejected_source": rejected_source,
        "structure": meta["structure"],
        "detail_level": meta["detail"],
        "attr_style": meta["attr_style"],
        "excluded_attrs": sorted(mask),
        "listed_attrs": listed_attrs(mask),
        "num_listed_attrs": len(listed_attrs(mask)),
        "adversarial": meta["adversarial"],
        "format_line": meta["format_line"],
        "closing": meta["closing"],
        "env_mentioned": meta["env"],
        "chosen_stripped": stripped,
        "validator_verdicts": {"chosen": verdicts_chosen, "rejected": verdicts_rejected},
    }
    return {"row": row, "manifest": manifest}


def make_real_row(defn: dict, mask: frozenset, rng: random.Random,
                  seen: set) -> dict | None:
    banned = set(mask)
    chosen, stripped = strip_excluded(defn["chosen"], banned)
    verdicts_chosen = run_validators(chosen, banned)
    if not verdicts_chosen["accepted"]:
        return None

    # The rejected side may also read excluded attributes; offering both the
    # original and the stripped variant keeps the pair close to the real
    # near-miss while still failing at least one validator.
    original = defn["rejected"]
    stripped_rej, _ = strip_excluded(original, banned)
    variants = {}
    for cand in (original, stripped_rej):
        if normalize_code(cand) == normalize_code(chosen):
            continue
        if run_validators(cand, banned)["accepted"]:
            continue
        variants[normalize_code(cand)] = cand
    if not variants:
        return None
    rejected = max(variants.values(),
                   key=lambda c: pair_similarity(c, chosen))
    sim = pair_similarity(rejected, chosen)
    if sim < 0.80:
        return None
    verdicts_rejected = run_validators(rejected, banned)
    meta = build_prompt(rng, mask, seen)
    if meta is None:
        return None
    reason = defn["rejection_reason"]
    if rejected is not original:
        reason += ";chosen_and_rejected_stripped"
    return make_row(
        mask=mask, chosen=chosen, rejected=rejected,
        negative_type=f"real:{defn['reason_cat']}", kind="real",
        chosen_source=defn["chosen_source"], rejected_source=defn["rejected_source"],
        rejection_reason=reason, similarity=sim, meta=meta,
        stripped=stripped, verdicts_chosen=verdicts_chosen,
        verdicts_rejected=verdicts_rejected,
    )


def make_synthetic_row(mask: frozenset, next_accepted, rng: random.Random,
                       seen: set, cycle_ptr: list[int], max_attempts: int = 40
                       ) -> dict | None:
    banned = set(mask)
    n_types = len(CORRUPTIONS) + 1  # +1 for the unlisted_attr negative
    for _ in range(max_attempts):
        base = next_accepted()
        base_src = verdicts_source(base)
        chosen, stripped = strip_excluded(base, banned)
        verdicts_chosen = run_validators(chosen, banned)
        if not verdicts_chosen["accepted"]:
            continue
        for k in range(n_types):
            idx = (cycle_ptr[0] + k) % n_types
            if idx < len(CORRUPTIONS):
                ctype, cfn = CORRUPTIONS[idx]
                neg = cfn(chosen, rng)
                if neg is None:
                    continue
                neg_source = f"synthetic:{ctype} on {base_src}"
                rejection_reason = f"intended:{ctype}"
            else:
                if not stripped:
                    continue
                ctype = "unlisted_attr"
                neg = base
                neg_source = f"unlisted_attr:{base_src}"
                rejection_reason = "intended:unlisted_attr"
            if normalize_code(neg) == normalize_code(chosen):
                continue
            verdicts_rejected = run_validators(neg, banned)
            if verdicts_rejected["accepted"]:
                continue
            cycle_ptr[0] = (idx + 1) % n_types
            failed = [k2 for k2 in ("ast_validator", "diversity_check",
                                    "runtime_test", "attr_compliance")
                      if not verdicts_rejected[k2]["ok"]]
            rejection_reason += "; validators_failed=" + ",".join(failed)
            meta = build_prompt(rng, mask, seen)
            if meta is None:
                return None
            sim = pair_similarity(neg, chosen)
            return make_row(
                mask=mask, chosen=chosen, rejected=neg,
                negative_type=f"synthetic:{ctype}", kind="synthetic",
                chosen_source=base_src,
                rejected_source=neg_source,
                rejection_reason=rejection_reason, similarity=sim, meta=meta,
                stripped=stripped, verdicts_chosen=verdicts_chosen,
                verdicts_rejected=verdicts_rejected,
            )
    return None


_SOURCE_BY_CODE: dict[str, str] = {}


def verdicts_source(code: str) -> str:
    return _SOURCE_BY_CODE.get(code, "unknown")


# --------------------------------------------------------------------------
# Split + output
# --------------------------------------------------------------------------

def group_split(rows: list, manifest: list, eval_fraction: float,
                rng: random.Random) -> tuple[list[int], list[int]]:
    """Split train/eval so no code leaks across splits.

    Rows are unioned when they share a chosen source file OR identical chosen
    content (stripping near-duplicate sources can collapse them to the same
    text), and whole components go to one split.
    """
    n = len(manifest)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_source: dict[str, int] = {}
    by_content: dict[str, int] = {}
    for i, (r, m) in enumerate(zip(rows, manifest)):
        src = m["chosen_source"]
        if src in by_source:
            union(i, by_source[src])
        else:
            by_source[src] = i
        content = r["chosen"][0]["content"]
        if content in by_content:
            union(i, by_content[content])
        else:
            by_content[content] = i

    components: dict[int, list[int]] = collections.defaultdict(list)
    for i in range(n):
        components[find(i)].append(i)

    keys = list(components)
    rng.shuffle(keys)
    n_eval_target = round(n * eval_fraction)
    eval_idx: list[int] = []
    for key in keys:
        if len(eval_idx) >= n_eval_target:
            break
        eval_idx.extend(components[key])
    eval_set = set(eval_idx)
    train_idx = [i for i in range(n) if i not in eval_set]
    return train_idx, eval_idx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rewards-dir", type=Path, default=DEFAULT_REWARDS_DIR)
    ap.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--samples", type=int, default=TOTAL_SAMPLES)
    ap.add_argument("--similarity-threshold", type=float, default=0.80)
    ap.add_argument("--eval-fraction", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    prompt_rng = random.Random(args.seed * 7 + 3)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Load reward files -------------------------------------------------
    accepted, rejected = {}, {}
    for p in sorted(args.rewards_dir.glob("*.py")):
        code = normalize_code(p.read_text())
        if p.name.startswith("reward_"):
            accepted.setdefault(code, p.name)
        elif p.name.startswith("rejected_"):
            rejected[p.name] = code
    _SOURCE_BY_CODE.update(accepted)  # accepted is already {code: filename}
    print(f"Loaded {len(accepted)} unique accepted codes, {len(rejected)} rejected codes")

    # ---- 2. Load logs (rejection reasons) ------------------------------------
    logs = {}
    for p in sorted(args.logs_dir.glob("*.json")):
        try:
            logs[p.name.replace(".json", ".py")] = json.loads(p.read_text())
        except json.JSONDecodeError:
            pass

    # ---- 3. Real negative pairs ----------------------------------------------
    real_defs = build_real_defs(rejected, accepted, logs, args.similarity_threshold)
    print(f"Real base pairs: {len(real_defs)}")

    # ---- 4. Slots: one excluded-attribute mask each, balanced like the eval set
    per_mask = args.samples // len(ALL_MASKS)
    remainder = args.samples % len(ALL_MASKS)
    masks_sorted = sorted(ALL_MASKS, key=lambda m: sorted(m))
    mask_quota: collections.Counter = collections.Counter()
    for i, mask in enumerate(masks_sorted):
        mask_quota[mask] = per_mask + (1 if i < remainder else 0)

    rows, manifest = [], []
    seen_prompts: set[str] = set()
    cycle_ptr = [0]

    # ---- 5. Place the real pairs first ---------------------------------------
    # Each real pair prefers a mask under which its chosen needs no stripping,
    # which keeps the near-miss similarity above the threshold; the mask quota
    # is still respected.
    def _complies(defn: dict, mask: frozenset) -> bool:
        return not any(f".{leaf}" in defn["chosen"] for leaf in mask)

    n_real_used = 0
    n_real_unplaced = 0
    for defn in real_defs:
        candidates = [m for m in masks_sorted if mask_quota[m] > 0]
        candidates.sort(key=lambda m: (not _complies(defn, m), rng.random()))
        placed = None
        for mask in candidates:
            placed = make_real_row(defn, mask, prompt_rng, seen_prompts)
            if placed is not None:
                mask_quota[mask] -= 1
                break
        if placed is None:
            n_real_unplaced += 1
            continue
        placed["manifest"]["pair_id"] = f"rea{n_real_used:04d}"
        n_real_used += 1
        rows.append(placed["row"])
        manifest.append(placed["manifest"])
    print(f"Placed {n_real_used}/{len(real_defs)} real pairs "
          f"({n_real_unplaced} unplaceable under the 0.80 similarity floor)")

    # ---- 6. Fill the remaining slots with synthetic pairs ---------------------
    accepted_codes = sorted(accepted)
    rng.shuffle(accepted_codes)
    ptr = {"i": 0}

    def next_accepted() -> str:
        code = accepted_codes[ptr["i"] % len(accepted_codes)]
        ptr["i"] += 1
        return code

    remaining_slots: list[frozenset] = []
    for mask in masks_sorted:
        remaining_slots.extend([mask] * mask_quota[mask])
    rng.shuffle(remaining_slots)

    n_syn = 0
    n_retried = 0
    for mask in remaining_slots:
        row = make_synthetic_row(mask, next_accepted, rng, seen_prompts, cycle_ptr)
        if row is None:
            n_retried += 1
            row = make_synthetic_row(mask, next_accepted, rng, seen_prompts, cycle_ptr)
        if row is None:
            raise SystemExit(f"Could not fill a synthetic slot (mask={sorted(mask)})")
        row["manifest"]["pair_id"] = f"syn{n_syn:04d}"
        n_syn += 1
        rows.append(row["row"])
        manifest.append(row["manifest"])

    n_stripped = sum(int(m["chosen_stripped"]) for m in manifest)
    print(f"Filled {len(rows)} slots: {n_real_used} real, {n_syn} synthetic, "
          f"{n_stripped} stripped chosen, {n_retried} retried")

    # ---- 6. Sanity checks -----------------------------------------------------
    _verify(rows, manifest, args.samples)

    # ---- 7. Split + save ------------------------------------------------------
    train_idx, eval_idx = group_split(rows, manifest, args.eval_fraction,
                                       random.Random(args.seed + 1))
    train_chosen = {rows[i]["chosen"][0]["content"] for i in train_idx}
    eval_chosen = {rows[i]["chosen"][0]["content"] for i in eval_idx}
    leaked = train_chosen & eval_chosen
    if leaked:
        raise SystemExit(f"{len(leaked)} chosen codes appear in both splits")
    train_rows = [rows[i] for i in train_idx]
    eval_rows = [rows[i] for i in eval_idx]
    train_man = [manifest[i] for i in train_idx]
    eval_man = [manifest[i] for i in eval_idx]

    (out_dir / "train.jsonl").write_text("\n".join(json.dumps(r) for r in train_rows) + "\n")
    (out_dir / "eval.jsonl").write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n")

    summary = {
        "source_rewards_dir": str(args.rewards_dir),
        "seed": args.seed,
        "prompt_generator": "data.test_prompts (shared with the eval set, seed offset)",
        "unique_accepted_codes": len(accepted),
        "rejected_codes": len(rejected),
        "real_base_pairs": len(real_defs),
        "real_pairs_used": n_real_used,
        "real_pairs_unplaced": n_real_unplaced,
        "synthetic_pairs": len(rows) - n_real_used,
        "total_pairs": len(rows),
        "train_pairs": len(train_rows),
        "eval_pairs": len(eval_rows),
        "split": "union-find over chosen_source + chosen content (no code across splits)",
        "unique_chosen_codes": len({r["chosen"][0]["content"] for r in rows}),
        "unique_prompts": len({r["prompt"][0]["content"] for r in rows}),
        "test_prompt_overlap": len({r["prompt"][0]["content"] for r in rows} & _TEST_PROMPT_SET),
        "instruction_free_prompts": True,
        "chosen_stripped_rows": n_stripped,
        "attr_consistency_violations": 0,
        "excluded_mask_counts": dict(collections.Counter(
            "+".join(sorted(m["excluded_attrs"])) or "none" for m in manifest)),
        "excluded_size_counts": dict(collections.Counter(
            len(m["excluded_attrs"]) for m in manifest)),
        "structure_counts": dict(collections.Counter(m["structure"] for m in manifest)),
        "detail_level_counts": dict(collections.Counter(m["detail_level"] for m in manifest)),
        "attr_style_counts": dict(collections.Counter(m["attr_style"] for m in manifest)),
        "adversarial_rows": sum(m["adversarial"] for m in manifest),
        "format_line_rows": sum(m["format_line"] for m in manifest),
        "num_listed_attrs_counts": dict(collections.Counter(
            m["num_listed_attrs"] for m in manifest)),
        "kind_counts": dict(collections.Counter(m["kind"] for m in manifest)),
        "negative_type_counts": dict(collections.Counter(
            m["negative_type"] for m in manifest)),
        "similarity": {
            "order": "SequenceMatcher(None, rejected, chosen)",
            "min": round(min(m["similarity"] for m in manifest), 4),
            "median": round(sorted(m["similarity"] for m in manifest)[len(manifest) // 2], 4),
            "max": round(max(m["similarity"] for m in manifest), 4),
        },
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    with open(out_dir / "dataset_manifest.jsonl", "w") as f:
        for split, mans in (("train", train_man), ("eval", eval_man)):
            for m in mans:
                f.write(json.dumps({"split": split, **m}) + "\n")

    print(json.dumps(summary, indent=2))
    print("\n--- example prompts ---")
    for r in (train_rows[0], train_rows[len(train_rows) // 2], eval_rows[0]):
        print(r["prompt"][0]["content"])
        print("~~~")


def _verify(rows: list, manifest: list, samples: int) -> None:
    """Fail loudly if any dataset invariant is violated."""
    if len(rows) != samples:
        raise SystemExit(f"Expected {samples} rows, built {len(rows)}")

    prompts = [r["prompt"][0]["content"] for r in rows]
    if len(set(prompts)) != len(prompts):
        raise SystemExit("Duplicate prompts in the dataset")
    overlap = set(prompts) & _TEST_PROMPT_SET
    if overlap:
        raise SystemExit(f"{len(overlap)} training prompts leak into the eval test set")
    for i, prompt in enumerate(prompts):
        for marker in HARD_INSTRUCTION_MARKERS:
            if marker in prompt:
                raise SystemExit(
                    f"row {i}: hard instruction in prompt -> {marker[:70]!r}")

    prose_heads = ("def ", "import ", "class ", "#", "@")
    for i, (r, m) in enumerate(zip(rows, manifest)):
        chosen = r["chosen"][0]["content"]
        rejected = r["rejected"][0]["content"]
        if not chosen.lstrip().startswith(prose_heads):
            raise SystemExit(f"row {i}: chosen does not start with code:\n{chosen[:120]}")
        if "```" in chosen:
            raise SystemExit(f"row {i}: chosen contains a markdown fence")
        banned = {l for l in OPT_LEAVES if l in m["excluded_attrs"]}
        if banned and any(f".{b}" in chosen for b in banned):
            raise SystemExit(f"row {i}: chosen reads an excluded attribute {banned}")
        # re-run the four checks (cache hit - already executed during build)
        if not run_validators(chosen, banned)["accepted"]:
            raise SystemExit(f"row {i}: chosen does not pass all validators")
        if run_validators(rejected, banned)["accepted"]:
            raise SystemExit(f"row {i}: rejected passes all validators")


if __name__ == "__main__":
    main()
