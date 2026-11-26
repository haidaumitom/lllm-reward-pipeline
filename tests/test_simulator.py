import numpy as np
import pytest

from pipelines.pipeline_2.lunar_lander.simulator import _SpeedyAUC, _run_reward, reward_details, compute_success_rates, flights, obs_success_corr


def _brute_auc(succ, fail):
    # P(X > Y) + 0.5*P(X == Y) over all pairs; deterministic reference.
    n = 0
    gt = 0
    eq = 0
    for x in succ:
        for y in fail:
            n += 1
            if x > y:
                gt += 1
            elif x == y:
                eq += 1
    if n == 0:
        raise ValueError("gotcha")
    return (gt + 0.5 * eq) / n


class TestSpeedyAUC:
    def test_matches_brute_force(self):
        rng = np.random.RandomState(0)
        succ = rng.randn(30) + 1.0
        fail = rng.randn(40)
        auc = _SpeedyAUC()
        for v in succ:
            auc.add(np.array([v]), True)
        for v in fail:
            auc.add(np.array([v]), False)
        assert auc.auc() == pytest.approx(_brute_auc(succ, fail), abs=1e-9)

    def test_constant_reward_is_0_5(self):
        auc = _SpeedyAUC()
        for v in [1.0] * 20:
            auc.add(np.array([v]), True)
        for v in [1.0] * 20:
            auc.add(np.array([v]), False)
        assert auc.auc() == pytest.approx(0.5, abs=1e-6)

    def test_perfect_separation(self):
        auc = _SpeedyAUC()
        for v in range(10):
            auc.add(np.array([100.0 + v]), True)
        for v in range(10):
            auc.add(np.array([v]), False)
        assert auc.auc() == 1.0

    def test_empty_returns_none(self):
        auc = _SpeedyAUC()
        auc.add(np.array([1.0]), True)
        assert auc.auc() is None


def _synthetic_trajs(n=3, steps=10, seed=0):
    rng = np.random.RandomState(seed)
    trajs = []
    for i in range(n):
        obs = rng.randn(steps, 8).astype(np.float32)
        native = 250.0 if i == 0 else 100.0
        trajs.append((obs, native, True))
    return trajs


class TestRunReward:
    GOOD = "import numpy as np\ndef compute_reward(self, obs):\n    return -abs(obs[3])\n"
    CRASHY = "import numpy as np\ndef compute_reward(self, obs):\n    assert obs[3] > -1.0, 'too fast'\n    return -obs[3]\n"
    NODEF = "import numpy as np\nx = 1\n"

    def test_good_reward_sums_per_episode(self):
        out = _run_reward(self.GOOD, _synthetic_trajs())
        assert len(out) == 3
        cums = [c for c, _ in out]
        assert all(np.isfinite(c) for c in cums)

    def test_no_reward_fn_returns_none(self):
        assert _run_reward(self.NODEF, _synthetic_trajs()) is None

    def test_crashing_reward_does_not_raise(self):
        # _run_reward must guard the same input reward_details must not crash on
        out = _run_reward(self.CRASHY, _synthetic_trajs(seed=0))
        assert out is not None
        assert len(out) == 3

    def test_crash_flight_scored_as_failure(self):
        for obs, native, term in _synthetic_trajs():
            obs[:] = 0.0
            obs[0, 3] = -2.5  # triggers the assert
        trajs = [(np.array([[0.0, 0, 0, -2.5, 0, 0, 1, 1]], np.float32), 250.0, True)]
        out = _run_reward(self.CRASHY, trajs)
        assert out[0][0] == -1e9  # crashed episode ranks as failure


class TestRewardDetails:
    def test_does_not_raise_on_crashing_reward(self):
        # regression: this used to blow up the whole pipeline via build_reflection
        code = ("import numpy as np\n"
                "def compute_reward(self, obs):\n"
                "    assert obs[3] > -1.0, 'too fast'\n"
                "    return -obs[3]\n")
        d = reward_details(code, _synthetic_trajs(seed=0))
        assert d is not None
        auc, mean_succ, mean_fail, mstep, sstep = d
        assert 0.0 <= auc <= 1.0

    def test_none_for_no_fn(self):
        assert reward_details("import numpy as np\nx=1\n", _synthetic_trajs()) is None

    def test_step_stats_bounded(self):
        code = "import numpy as np\ndef compute_reward(self, obs):\n    return np.tanh(obs[3])\n"
        d = reward_details(code, _synthetic_trajs())
        assert d is not None
        _, _, _, mstep, sstep = d
        assert np.isfinite(mstep) and np.isfinite(sstep)


class TestComputeSuccessRates:
    GOOD = "import numpy as np\ndef compute_reward(self, obs):\n    return -abs(obs[3])\n"
    CONST = "import numpy as np\ndef compute_reward(self, obs):\n    return 1.0\n"

    def test_matrix_of_rewards(self, tmp_path):
        trajs = _synthetic_trajs(n=6, steps=15, seed=0)
        valid = {0: {"idx": 0, "code": self.GOOD, "prompt": "p"},
                 1: {"idx": 1, "code": self.CONST, "prompt": "p"}}
        rates = compute_success_rates(valid, {"simulation": {"workers": 2}}, trajs)
        assert set(rates.keys()) == {0, 1}
        assert 0.0 <= rates[0] <= 1.0
        assert 0.0 <= rates[1] <= 1.0


class TestFlights:
    def test_pools_seeds_in_order(self, monkeypatch):
        seen = {}

        def fake_trajs(n_eps, headless, seed):
            seen[seed] = (n_eps, headless)
            return [(np.zeros((1, 8), np.float32), 200.0, True)] * n_eps

        monkeypatch.setattr("pipelines.pipeline_2.lunar_lander.simulator._heuristic_trajs", fake_trajs)
        cfg = {"simulation": {"heuristic_episodes": 2, "headless": True, "seeds": [7, 2024, 42]}}
        out = flights(cfg)
        assert len(out) == 6
        assert list(seen) == [7, 2024, 42]
        assert all(h for _, h in seen.values())

    def test_legacy_single_seed(self, monkeypatch):
        seen = []

        def fake_trajs(n_eps, headless, seed):
            seen.append(seed)
            return [(np.zeros((1, 8), np.float32), 200.0, True)] * n_eps

        monkeypatch.setattr("pipelines.pipeline_2.lunar_lander.simulator._heuristic_trajs", fake_trajs)
        cfg = {"simulation": {"heuristic_episodes": 1, "headless": True, "seed": 7}}
        out = flights(cfg)
        assert seen == [7]
        assert len(out) == 1


class TestObsSuccessCorr:
    def test_values_in_range(self):
        rng = np.random.RandomState(3)
        trajs = [(rng.randn(8, 8).astype(np.float32), 250.0 if i % 2 else 100.0, True) for i in range(10)]
        corr = obs_success_corr(trajs)
        assert corr.shape == (8,)
        assert np.all(corr >= -1.0) and np.all(corr <= 1.0)