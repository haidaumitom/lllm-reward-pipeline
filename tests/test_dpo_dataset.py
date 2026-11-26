import hashlib
import random

import pytest

from data import test_prompts as tp
from scripts import build_dpo_dataset as bld
from scripts.attr_compliance import check_attr_compliance
from validators.ast_validator import static_validate
from validators.diversity_checker import diversity_check
from validators.runtime_tester import runtime_test

# Frozen fingerprint of the eval prompt set - the DPO builder must never
# change it (test_prompts._sample gained a forced-mask argument for the builder).
TEST_PROMPTS_SHA = "9924a9c1ca71d190e33d73c383589015d430649aaa1fafdff904424e3dfd9bd5"

SAMPLE_CODE = """def _get_rewards(self) -> torch.Tensor:
    lin_vel_reward_scale = -0.05
    ang_vel_reward_scale = -0.01
    distance_to_goal_reward_scale = 15.0
    orientation_reward_scale = -0.02

    lin_vel = torch.sum(torch.square(self._robot.data.root_lin_vel_b), dim=1)
    ang_vel = torch.sum(torch.square(self._robot.data.root_ang_vel_b), dim=1)
    distance_to_goal = torch.linalg.norm(
        self._desired_pos_w - self._robot.data.root_pos_w, dim=1
    )
    orientation = torch.sum(torch.abs(self._robot.data.projected_gravity_b), dim=1)

    rewards = {
        "lin_vel": lin_vel * lin_vel_reward_scale * self.step_dt,
        "ang_vel": ang_vel * ang_vel_reward_scale * self.step_dt,
        "distance_to_goal": (1 - torch.tanh(distance_to_goal / 0.8))
        * distance_to_goal_reward_scale
        * self.step_dt,
        "orientation": orientation * orientation_reward_scale * self.step_dt,
    }
    return torch.sum(torch.stack(list(rewards.values())), dim=0)
"""


# --------------------------------------------------------------------------
# prompt generation (shared with the eval set)
# --------------------------------------------------------------------------

def test_eval_prompt_set_unchanged():
    digest = hashlib.sha256("\n".join(tp.TEST_PROMPTS).encode()).hexdigest()
    assert digest == TEST_PROMPTS_SHA


def test_forced_excluded_mask():
    rng = random.Random(0)
    for mask in tp.ALL_MASKS:
        meta = tp._sample(rng, forced_excluded=mask)
        assert meta["excluded"] == set(mask)
        prompt = meta["prompt"]
        for leaf, path in bld.LEAF_TO_PATH.items():
            mentioned = f"`{path}`" in prompt
            if leaf in mask:
                assert not mentioned, f"{path} listed although excluded"
            else:
                assert mentioned, f"{path} missing although available"


def test_prompts_never_overlap_test_set():
    rng = random.Random(1234)
    seen = set()
    for mask in tp.ALL_MASKS:
        meta = tp._sample(rng, forced_excluded=mask)
        assert meta["prompt"] not in seen
        seen.add(meta["prompt"])


# --------------------------------------------------------------------------
# instruction-free training prompts (task description + attributes only)
# --------------------------------------------------------------------------

def test_training_prompts_carry_no_hard_instructions():
    rng = random.Random(99)
    assert bld.HARD_INSTRUCTION_MARKERS, "marker set must not be empty"
    checked = 0
    for mask in tp.ALL_MASKS:
        for _ in range(12):
            meta = tp._sample(rng, forced_excluded=mask, instructions=False)
            prompt = meta["prompt"]
            for marker in bld.HARD_INSTRUCTION_MARKERS:
                assert marker not in prompt, f"prompt contains {marker!r}:\n{prompt}"
            # the two allowed components must still be there
            assert "reward" in prompt.lower()
            assert "self." in prompt
            checked += 1
            assert not meta["format_line"] and not meta["closing"] and not meta["informal_ending"]
    assert checked == 96


def test_default_prompts_still_carry_instructions():
    # the eval benchmark is unchanged: its prompts still contain the directives
    rng = random.Random(5)
    hits = 0
    for _ in range(20):
        prompt = tp._sample(rng)["prompt"]
        hits += int(any(m in prompt for m in bld.HARD_INSTRUCTION_MARKERS))
    assert hits > 0


def test_instruction_free_prompt_example_shape():
    rng = random.Random(11)
    meta = tp._sample(rng, forced_excluded=frozenset({"root_lin_vel_b"}),
                      instructions=False)
    prompt = meta["prompt"]
    # attribute list present, excluded attribute absent
    assert "`self._robot.data.root_lin_vel_b`" not in prompt
    assert "`self._robot.data.root_pos_w`" in prompt
    # nothing but task/attribute text - ends on the attribute list or the task line
    last = [ln for ln in prompt.splitlines() if ln.strip()][-1]
    assert "self." in last or last == "Write a reward function.", f"prompt ends on {last!r}"


# --------------------------------------------------------------------------
# attr compliance
# --------------------------------------------------------------------------

def test_attr_compliance_passes_when_all_listed():
    ok, msg = check_attr_compliance(SAMPLE_CODE, set())
    assert ok, msg


def test_attr_compliance_flags_excluded_attribute():
    ok, msg = check_attr_compliance(SAMPLE_CODE, {"root_ang_vel_b"})
    assert not ok
    assert "root_ang_vel_b" in msg


def test_attr_compliance_skips_syntax_errors():
    ok, _ = check_attr_compliance("Sure! here's code\n def _get_rewards(:",
                                  {"root_ang_vel_b"})
    assert ok


# --------------------------------------------------------------------------
# attribute stripping
# --------------------------------------------------------------------------

def test_strip_removes_banned_reads_and_passes_validators():
    banned = {"root_lin_vel_b", "root_ang_vel_b"}
    stripped, was_stripped = bld.strip_excluded(SAMPLE_CODE, banned)
    assert was_stripped
    assert not any(f".{b}" in stripped for b in banned)
    assert bld.run_validators(stripped, banned)["accepted"]
    # the compliant original needs no strip
    same, was = bld.strip_excluded(stripped, banned)
    assert not was


def test_strip_keeps_unrelated_attributes():
    stripped, _ = bld.strip_excluded(SAMPLE_CODE, {"projected_gravity_b"})
    assert "root_lin_vel_b" in stripped
    assert "projected_gravity_b" not in stripped
    assert bld.run_validators(stripped, {"projected_gravity_b"})["accepted"]


# --------------------------------------------------------------------------
# corruptions - every type must produce a rejected that fails a validator
# --------------------------------------------------------------------------

@pytest.mark.parametrize("ctype,cfn", bld.CORRUPTIONS)
def test_corruption_produces_failing_rejected(ctype, cfn):
    rng = random.Random(7)
    neg = cfn(SAMPLE_CODE, rng)
    if neg is None:
        pytest.skip(f"{ctype} not applicable to the sample code")
    verdict = bld.run_validators(neg, set())
    assert not verdict["accepted"], f"{ctype} produced code that passes all validators"
    failed = [k for k in ("ast_validator", "diversity_check", "runtime_test",
                          "attr_compliance") if not verdict[k]["ok"]]
    assert failed, f"{ctype} has no failing check"


def test_prose_preamble_fails_static_validation():
    neg = bld.corrupt_prose_preamble(SAMPLE_CODE, random.Random(1))
    ok, msg = static_validate(neg)
    assert not ok
    assert "SyntaxError" in msg


def test_prose_only_has_no_function():
    neg = bld.corrupt_prose_only(SAMPLE_CODE, random.Random(1))
    ok, msg = static_validate(neg)
    assert not ok
    assert "No function definition" in msg


def test_dict_return_fails_runtime():
    neg = bld.corrupt_dict_return(SAMPLE_CODE, random.Random(1))
    ok, msg, _ = runtime_test(neg)
    assert not ok
    assert "not a torch.Tensor" in msg


def test_class_with_base_fails_exec():
    neg = bld.corrupt_class_with_base(SAMPLE_CODE, random.Random(1))
    ok, msg, _ = runtime_test(neg)
    assert not ok
    assert "exec failed" in msg and "not defined" in msg


def test_typing_import_is_forbidden():
    neg = bld.corrupt_forbidden_import_typing(SAMPLE_CODE, random.Random(1))
    ok, msg = static_validate(neg)
    assert not ok
    assert "Forbidden ImportFrom: typing" == msg


def test_unlisted_attr_is_caught_by_compliance_only():
    # the un-corrupted code is fine for validators but not for the prompt mask
    banned = {"projected_gravity_b"}
    verdict = bld.run_validators(SAMPLE_CODE, banned)
    assert not verdict["accepted"]
    assert not verdict["attr_compliance"]["ok"]
    assert verdict["ast_validator"]["ok"]
    assert verdict["runtime_test"]["ok"]


def test_sample_code_passes_all_validators():
    assert bld.run_validators(SAMPLE_CODE, set())["accepted"]


def test_diversity_and_runtime_still_pass_on_sample():
    assert diversity_check(SAMPLE_CODE)[0]
    assert runtime_test(SAMPLE_CODE)[0]


# --------------------------------------------------------------------------
# group split
# --------------------------------------------------------------------------

def test_group_split_keeps_sources_disjoint():
    n = 50
    manifest = [{"chosen_source": f"a_{i % 3}.py"} for i in range(30)] + \
               [{"chosen_source": f"b_{i % 2}.py"} for i in range(20)]
    rows = [{"chosen": [{"content": f"code_{i}"}]} for i in range(n)]
    train_idx, eval_idx = bld.group_split(rows, manifest, 0.2, random.Random(0))
    train_src = {manifest[i]["chosen_source"] for i in train_idx}
    eval_src = {manifest[i]["chosen_source"] for i in eval_idx}
    assert not train_src & eval_src
    assert len(train_idx) + len(eval_idx) == n
    assert len(eval_idx) >= round(n * 0.2)


def test_group_split_unions_identical_content_across_sources():
    # two different sources that strip down to the same code must stay together
    manifest = [
        {"chosen_source": "x.py"}, {"chosen_source": "y.py"},
        {"chosen_source": "z.py"},
    ]
    rows = [
        {"chosen": [{"content": "same"}]},
        {"chosen": [{"content": "same"}]},
        {"chosen": [{"content": "other"}]},
    ]
    train_idx, eval_idx = bld.group_split(rows, manifest, 0.5, random.Random(0))
    assert (0 in eval_idx) == (1 in eval_idx)


def test_pair_similarity_uses_canonical_order():
    import difflib
    rejected, chosen = "def _get_rewards(self):\n    return x\n" * 20, \
                       "def _get_rewards(self):\n    return y\n" * 20
    expected = difflib.SequenceMatcher(None, rejected, chosen).ratio()
    assert bld.pair_similarity(rejected, chosen) == expected
    assert 0.0 <= expected <= 1.0
