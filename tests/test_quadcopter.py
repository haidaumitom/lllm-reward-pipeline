"""Tests for the quadcopter (Isaac Lab) backend.

These tests never launch Isaac Sim — the subprocess call in
QuadcopterIsaacBackend._run_isaac_batch is monkeypatched with a fake that
writes success_rates.json files matching the real format (verified against
the actual output of train_quadcopter_multi_reward.py).
"""
import json
from pathlib import Path

import pytest

from pipelines.pipeline_2.quadcopter.simulator import (
    QuadcopterIsaacBackend,
    build_reward_specs,
    candidate_name,
    latest_run_summary,
    parse_success_rate_details,
    parse_success_rates,
    _name_to_idx,
)


GOOD_QUAD_REWARD = (
    "import torch\n"
    "def _get_rewards(self) -> torch.Tensor:\n"
    "    distance_to_goal = torch.linalg.norm(\n"
    "        self._desired_pos_w - self._robot.data.root_pos_w, dim=1)\n"
    "    return 1.0 - torch.tanh(distance_to_goal / 0.8)\n"
)
CONST_QUAD_REWARD = (
    "import torch\n"
    "def _get_rewards(self) -> torch.Tensor:\n"
    "    return torch.zeros(self._robot.data.root_pos_w.shape[0])\n"
)


def _valid(n=3):
    return {i: {"idx": i, "code": GOOD_QUAD_REWARD, "prompt": "p"} for i in range(n)}


# Real format written by train_quadcopter_multi_reward.py::write_success_rate_summary
REAL_SUMMARY = {
    "metric": "success_rate",
    "definition": "successful_episodes / total_episodes, where success means timeout without early termination",
    "reward_config": "/workspace/isaaclab/scripts/reinforcement_learning/skrl/quadcopter_multi_reward_specs.json",
    "reward_start_index": 580,
    "max_reward_specs": 20,
    "num_envs": 32768,
    "total_timesteps": 4800,
    "training_time_s": 879.61,
    "training_completed": True,
    "rewards": [
        {"name": "llm_reward_719", "success_rate": 0.0465,
         "successful_episodes": 7193, "total_episodes": 154637,
         "mean_final_distance_to_goal": 1.998},
        {"name": "llm_reward_720", "success_rate": 0.0256,
         "successful_episodes": 1613, "total_episodes": 62893,
         "mean_final_distance_to_goal": 13.912},
        {"name": "llm_reward_721", "success_rate": 0.1191,
         "successful_episodes": 6033, "total_episodes": 50618,
         "mean_final_distance_to_goal": 16.958},
    ],
}


class TestNames:
    def test_candidate_name_roundtrip(self):
        assert candidate_name(719) == "llm_reward_719"
        assert _name_to_idx("llm_reward_719") == 719
        assert _name_to_idx("weighted_dense") is None

    def test_build_reward_specs_maps_names_and_code(self):
        specs = build_reward_specs(_valid(2))
        assert specs["version"] == 2
        rs = specs["reward_specs"]
        assert [r["name"] for r in rs] == ["llm_reward_0", "llm_reward_1"]
        assert rs[0]["function_name"] == "compute_rewards"
        assert "compute_rewards()" in rs[0]["function_source"]
        assert "_get_rewards" not in rs[0]["function_source"]
        assert "torch.linalg.norm" in rs[0]["function_source"]

    def test_build_reward_specs_rejects_scalar_style(self):
        bad = {0: {"idx": 0, "code": "def compute_reward(self, obs):\n    return 0.0\n", "prompt": "p"}}
        with pytest.raises(ValueError, match="_get_rewards"):
            build_reward_specs(bad)


class TestParse:
    def test_parse_real_format(self, tmp_path):
        p = tmp_path / "success_rates.json"
        p.write_text(json.dumps(REAL_SUMMARY))
        rates = parse_success_rates(p)
        assert rates == {719: 0.0465, 720: 0.0256, 721: 0.1191}
        details = parse_success_rate_details(p)
        assert details[720]["mean_final_distance_to_goal"] == 13.912

    def test_ignores_foreign_names(self, tmp_path):
        data = {"rewards": [
            {"name": "llm_reward_5", "success_rate": 0.5},
            {"name": "sparse_upright", "success_rate": 0.9},
        ]}
        p = tmp_path / "s.json"
        p.write_text(json.dumps(data))
        assert parse_success_rates(p) == {5: 0.5}


class TestLatestRun:
    def test_newest_run_with_file_wins(self, tmp_path):
        import os
        root = tmp_path / "logs" / "skrl" / "quadcopter_multi_reward"
        old, new = root / "2026_run_old", root / "2026_run_new"
        (old / "x").mkdir(parents=True)
        (new / "x").mkdir(parents=True)
        (old / "success_rates.json").write_text("{}")
        (new / "success_rates.json").write_text("{}")
        os.utime(old / "success_rates.json", (1, 1))
        os.utime(new / "success_rates.json", (2, 2))
        assert latest_run_summary(tmp_path) == new / "success_rates.json"

    def test_none_when_missing(self, tmp_path):
        assert latest_run_summary(tmp_path) is None


class TestEvaluateRewards:
    def _cfg(self, tmp_path, batch_size):
        return {
            "isaac_repo": str(tmp_path / "isaac"),
            "scratch_dir": str(tmp_path / "scratch"),
            "batch_size": batch_size,
            "num_envs": 64,
            "max_iterations": 1,
        }

    def _fake_isaac(self, monkeypatch, tmp_path):
        """Replace the Isaac subprocess with one that writes a summary whose
        success rates correlate with the candidate's spec order."""
        calls = []

        def fake_run(self, cfg, spec_path, start_index, max_specs):
            calls.append((start_index, max_specs))
            summary = {"rewards": []}
            for i in range(start_index, start_index + max_specs):
                summary["rewards"].append({
                    "name": candidate_name(i),
                    "success_rate": 0.1 * (i + 1),
                    "successful_episodes": i,
                    "total_episodes": 100,
                    "mean_final_distance_to_goal": 2.0,
                })
            out = tmp_path / "isaac" / "logs" / "skrl" / "quadcopter_multi_reward" / f"run{start_index}"
            out.mkdir(parents=True, exist_ok=True)
            (out / "success_rates.json").write_text(json.dumps(summary))
            return out / "success_rates.json"

        monkeypatch.setattr(QuadcopterIsaacBackend, "_run_isaac_batch", fake_run)
        return calls

    def test_batches_and_merges(self, monkeypatch, tmp_path):
        calls = self._fake_isaac(monkeypatch, tmp_path)
        backend = QuadcopterIsaacBackend(self._cfg(tmp_path, batch_size=2))
        valid = _valid(3)
        rates = backend.evaluate_rewards(valid, [], backend.config)

        assert calls == [(0, 2), (2, 1)]  # 3 candidates, batch size 2
        assert rates == pytest.approx({0: 0.1, 1: 0.2, 2: 0.3})
        # per-batch detail snapshots persisted for reflection
        assert (tmp_path / "scratch" / "success_rates_batch_00000.json").exists()
        assert (tmp_path / "scratch" / "success_rates_batch_00002.json").exists()

    def test_missing_candidate_scores_zero(self, monkeypatch, tmp_path):
        def fake_run(self, cfg, spec_path, start_index, max_specs):
            # only reports candidate 0, "loses" candidate 1
            summary = {"rewards": [{"name": candidate_name(start_index),
                                    "success_rate": 0.42}]}
            out = tmp_path / "isaac" / "logs" / "skrl" / "quadcopter_multi_reward" / f"run{start_index}"
            out.mkdir(parents=True, exist_ok=True)
            (out / "success_rates.json").write_text(json.dumps(summary))
            return out / "success_rates.json"

        monkeypatch.setattr(QuadcopterIsaacBackend, "_run_isaac_batch", fake_run)
        backend = QuadcopterIsaacBackend(self._cfg(tmp_path, batch_size=2))
        rates = backend.evaluate_rewards(_valid(2), [], backend.config)
        assert rates == {0: 0.42, 1: 0.0}

    def test_spec_json_written_to_scratch(self, monkeypatch, tmp_path):
        self._fake_isaac(monkeypatch, tmp_path)
        backend = QuadcopterIsaacBackend(self._cfg(tmp_path, batch_size=10))
        backend.evaluate_rewards(_valid(2), [], backend.config)
        spec = json.loads((tmp_path / "scratch" / "reward_specs.json").read_text())
        assert [r["name"] for r in spec["reward_specs"]] == ["llm_reward_0", "llm_reward_1"]


class TestReflection:
    def _cfg(self, tmp_path):
        return {
            "isaac_repo": str(tmp_path / "isaac"),
            "scratch_dir": str(tmp_path / "scratch"),
            "batch_size": 10,
        }

    def test_uses_cached_ppo_metrics(self, tmp_path):
        cfg = self._cfg(tmp_path)
        scratch = Path(cfg["scratch_dir"])
        scratch.mkdir(parents=True)
        detail = {"rewards": [{"name": "llm_reward_3", "success_rate": 0.28,
                               "total_episodes": 47313,
                               "mean_final_distance_to_goal": 1.318}]}
        (scratch / "success_rates_batch_00003.json").write_text(json.dumps(detail))

        backend = QuadcopterIsaacBackend(cfg)
        elite = {"idx": 3, "sr": 0.28, "code": GOOD_QUAD_REWARD, "prompt": "p"}
        txt = backend.build_reflection(elite, [], cfg)

        assert "PPO success-rate 0.280" in txt
        assert GOOD_QUAD_REWARD in txt
        assert "mean final distance to goal: 1.32 m" in txt
        assert "47313 episodes" in txt

    def test_works_without_cached_details(self, tmp_path):
        cfg = self._cfg(tmp_path)
        Path(cfg["scratch_dir"]).mkdir(parents=True)
        backend = QuadcopterIsaacBackend(cfg)
        elite = {"idx": 9, "sr": 0.1, "code": GOOD_QUAD_REWARD, "prompt": "p"}
        txt = backend.build_reflection(elite, [], cfg)
        assert "PPO success-rate 0.100" in txt
        assert "distance" not in txt.lower().split("feedback:")[1][:80]
