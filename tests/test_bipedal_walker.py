"""Tests for the BipedalWalker test environment (no gymnasium import needed).

Gym/Box2D rollouts are exercised separately via
`python -m pipelines.pipeline_2.bipedal_walker.simulator`.
"""
import numpy as np
import pytest

from pipelines.pipeline_2.environment import Episode
from pipelines.pipeline_2.reward_generator import runtime_ok, validate_reward
from pipelines.pipeline_2.bipedal_walker.prompts import (
    OBS,
    TEST_PROMPTS,
    generate_prompts,
    with_context,
)
from pipelines.pipeline_2.bipedal_walker.simulator import (
    BipedalWalkerBackend,
    _GaitController,
    _gait_params,
    _is_success,
    build_reflection,
    compute_success_rates,
    obs_success_corr,
    reward_details,
)


def _trajs(n=6, steps=12, seed=0, thresholds=(260.0, 90.0)):
    """Synthetic 24-dim trajectories where even-indexed episodes are strong
    walkers: every obs dim has episode-means of +1 (success) vs -1 (failure),
    so a reward on any well-scaled dim separates the two groups perfectly."""
    rng = np.random.RandomState(seed)
    trajs = []
    for i in range(n):
        level = 1.0 if i % 2 == 0 else -1.0
        obs = rng.randn(steps, 24).astype(np.float32) * 0.1 + level
        trajs.append((obs, thresholds[i % len(thresholds)], True))
    return trajs


class TestGaitController:
    def test_params_deterministic_per_seed(self):
        assert _gait_params(42) == _gait_params(42)
        assert _gait_params(42) != _gait_params(7)

    def test_actions_finite_and_bounded(self):
        params = _gait_params(42)
        rng = np.random.RandomState(0)
        obs = rng.randn(24).astype(np.float32)
        controller = _GaitController(params)
        for _ in range(20):
            a = controller.action(obs)
            assert a.shape == (4,)
            assert np.all(np.isfinite(a))
            assert np.all(np.abs(a) <= 1.0)


class TestRewardValidation:
    GOOD = ("import numpy as np\n"
            "def compute_reward(self, obs):\n"
            "    return -abs(obs[2])\n")

    def test_24_dim_probe_passes(self):
        ok, msg, meta = runtime_ok(self.GOOD, obs_dim=24)
        assert ok, msg
        assert meta["value"] == 0.0

    def test_default_is_still_8_dim(self):
        # backward compat: lunar lander path unchanged
        ok, _msg, _meta = validate_reward(self.GOOD)
        assert ok
        # a reward indexing obs[10] works with 24 dims but is still valid code
        code = "import numpy as np\ndef compute_reward(self, obs):\n    return obs[10]\n"
        ok24, msg24, _ = runtime_ok(code, obs_dim=24)
        assert ok24, msg24

    def test_non_finite_rejected_with_24_dim(self):
        code = "import numpy as np\ndef compute_reward(self, obs):\n    return np.nan\n"
        ok, msg, _meta = runtime_ok(code, obs_dim=24)
        assert not ok
        assert "finite" in msg


GOOD_WALKER_REWARD = ("import numpy as np\n"
                      "def compute_reward(self, obs):\n"
                      "    return obs[2]\n")  # forward velocity -> ranks walkers first


class TestScoring:
    def test_success_threshold_split(self):
        assert _is_success(200.0, 200.0)
        assert _is_success(250.0, 200.0)
        assert not _is_success(90.0, 200.0)

    def test_compute_success_rates_ranks_forward_velocity_first(self):
        # reward = forward velocity should perfectly separate 260-return
        # episodes from 90-return episodes -> AUC 1.0
        valid = {0: {"idx": 0, "code": GOOD_WALKER_REWARD, "prompt": "p"}}
        cfg = {"simulation": {"workers": 1, "success_threshold": 200.0}}
        rates = compute_success_rates(valid, cfg, _trajs())
        assert rates[0] == pytest.approx(1.0)

    def test_constant_reward_is_0_5(self):
        code = "import numpy as np\ndef compute_reward(self, obs):\n    return 1.0\n"
        valid = {0: {"idx": 0, "code": code, "prompt": "p"}}
        cfg = {"simulation": {"workers": 1, "success_threshold": 200.0}}
        rates = compute_success_rates(valid, cfg, _trajs())
        assert rates[0] == pytest.approx(0.5)

    def test_reward_details_no_crash_on_bad_reward(self):
        code = ("import numpy as np\n"
                "def compute_reward(self, obs):\n"
                "    assert obs[2] > -100, 'too fast'\n"
                "    return obs[2]\n")
        d = reward_details(code, _trajs(), 200.0)
        assert d is not None
        auc, _ms, _mf, mstep, sstep = d
        assert 0.0 <= auc <= 1.0
        assert np.isfinite(mstep) and np.isfinite(sstep)

    def test_obs_corr_shape_and_range(self):
        corr = obs_success_corr(_trajs(), 200.0)
        assert corr.shape == (24,)
        assert np.all(corr >= -1.0) and np.all(corr <= 1.0)

    def test_build_reflection_uses_walker_labels(self):
        best = {"idx": 0, "sr": 0.9, "prompt": "p", "code": GOOD_WALKER_REWARD}
        txt = build_reflection(best, _trajs(), 200.0)
        assert "success-rate 0.900" in txt
        assert GOOD_WALKER_REWARD in txt
        assert "episode outcomes:" in txt
        assert "observation dimensions that best separate successful from failed episodes:" in txt
        # top-3 dims are labeled with obs descriptions and correlations (which
        # specific dims win depends on random tie-breaking)
        import re
        labels = re.findall(r"- `obs\[(\d+)\]` \((.+)\): r=[+-]", txt)
        assert len(labels) == 3
        assert all(OBS[f"obs[{i}]"] == desc for i, desc in labels)


class TestBackend:
    def test_delegates_and_round_trips_episodes(self):
        episode = Episode(observations=[[0.0] * 24], native_return=210.0,
                          terminated=True, success=True)
        valid = {0: {"code": "x"}}
        backend = BipedalWalkerBackend({"simulation": {"workers": 1,
                                                       "success_threshold": 200.0}})

        got = backend.evaluate_rewards(valid, [episode], backend.config)
        # "x" has no compute_reward -> scored as 0.0
        assert got == {0: 0.0}

        refl = backend.build_reflection(
            {"idx": 0, "sr": 0.9, "code": GOOD_WALKER_REWARD, "prompt": "p"},
            [episode], backend.config)
        assert "success-rate 0.900" in refl

    def test_requires_config(self):
        with pytest.raises(ValueError, match="requires a configuration"):
            BipedalWalkerBackend().collect_episodes()


class TestPrompts:
    def test_distinct_and_walker_focused(self):
        assert len(TEST_PROMPTS) == 1000
        assert len(set(TEST_PROMPTS)) == 1000
        assert "length 24" in TEST_PROMPTS[0]
        # walker context appears across the prompt set (task names / env names)
        assert any("walker" in p.lower() for p in TEST_PROMPTS[:50])

    def test_all_labels_described(self):
        assert len(OBS) == 24
        assert "obs[2]" in OBS and "lidar" in OBS["obs[23]"]

    def test_generate_prompts_seeded(self):
        a = generate_prompts(20, seed=7)
        b = generate_prompts(20, seed=7)
        assert a == b

    def test_with_context_prepends(self):
        out = with_context(["base"], "CONTEXT")
        assert out[0] == "CONTEXT\n\nbase"
        assert with_context(["a"], None) == ["a"]
