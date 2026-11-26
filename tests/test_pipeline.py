import json
from datetime import datetime

import numpy as np
import pytest

from pipelines.pipeline_2 import pipeline
from pipelines.pipeline_2.artifacts import latest_artifact, write_text
from pipelines.pipeline_2.environment import Episode, ExternalSimulationBackend


def _trajs(n=6, steps=12, seed=0):
    rng = np.random.RandomState(seed)
    return [(rng.randn(steps, 8).astype(np.float32), 260.0 if i % 2 == 0 else 90.0, True)
            for i in range(n)]


class TestOutputDir:
    def test_new_run_gets_timestamped_directory(self, tmp_path):
        root = tmp_path / "outputs"
        got = pipeline.resolve_output_dir(root)
        assert got.parent == root.resolve()
        assert got.is_dir()
        datetime.strptime(got.name.removeprefix("run_"), "%Y%m%d_%H%M%S_%f")

    def test_existing_run_directory_is_reused(self, tmp_path):
        existing = tmp_path / "previous"
        existing.mkdir()
        got = pipeline.resolve_output_dir(tmp_path / "unused", existing)
        assert got == existing.resolve()
        assert not (tmp_path / "unused").exists()

    def test_missing_run_directory_is_rejected(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="does not exist"):
            pipeline.resolve_output_dir(tmp_path / "outputs", tmp_path / "missing")


class TestBuildReflection:
    def test_happy_path(self):
        best = {"idx": 0, "sr": 0.9, "prompt": "p",
                "code": "import numpy as np\ndef compute_reward(self, obs):\n    return obs[3]"}
        txt = pipeline.build_reflection(best, _trajs())
        assert "success-rate 0.900" in txt
        assert best["code"] in txt
        assert "observation dimensions that best separate successful from failed flights:" in txt
        assert "Improve on the best reward above" in txt

    def test_elite_that_crashes_on_real_obs_does_not_crash(self):
        # regression: reward_details used to raise out of build_reflection on a
        # reward that passed the zero-obs smoke test but crashed on real obs
        best = {"idx": 0, "sr": 0.9, "prompt": "p",
                "code": ("import numpy as np\n"
                         "def compute_reward(self, obs):\n"
                         "    assert obs[3] > -1.0, 'too fast'\n"
                         "    return -obs[3]\n")}
        txt = pipeline.build_reflection(best, _trajs())
        assert "success-rate 0.900" in txt
        assert "observation dimensions that best separate successful from failed flights:" in txt


class TestLatestAdapter:
    def test_lexicographic_order_bug(self, tmp_path):
        # iteration_10 must beat iteration_2, not sort before it
        for name in ("iteration_2", "iteration_10", "iteration_9"):
            (tmp_path / name / "dpo_lora").mkdir(parents=True)
        got = pipeline._latest_adapter(tmp_path)
        assert got == str(tmp_path / "iteration_10" / "dpo_lora")

    def test_none_when_no_adapters(self, tmp_path):
        assert pipeline._latest_adapter(tmp_path) is None


class TestSeedBest:
    def test_seeds_from_completed_iterations(self, tmp_path, monkeypatch):
        it = tmp_path / "iteration_1" / "dpo_lora"
        it.mkdir(parents=True)
        rw = it.parent / "rewards"
        rw.mkdir()
        (rw / "reward_3.py").write_text("import numpy as np\ndef compute_reward(self, obs):\n    return 1.0")
        (it.parent / "success_rates.json").write_text(json.dumps({"1": 0.4, "3": 0.95}))
        base = ["p0", "p1", "p2", "p3"]
        monkeypatch.setattr(pipeline, "flights", lambda cfg: _trajs())
        best = pipeline._seed_best(tmp_path, base, {})
        assert best["idx"] == 3
        assert best["sr"] == 0.95
        assert best["prompt"] == "p3"
        saved = json.loads((tmp_path / "best.json").read_text())
        assert saved["sr"] == 0.95


class TestWithContext:
    def test_context_prepended(self):
        p = pipeline.with_context(["base prompt"], "CONTEXT BLOCK")
        assert p[0] == "CONTEXT BLOCK\n\nbase prompt"

    def test_no_context_passthrough(self):
        assert pipeline.with_context(["a"], None) == ["a"]


class TestAccumulate:
    def test_dedupes_across_iterations(self, tmp_path):
        rows = [
            {"prompt": "p", "chosen": "c", "rejected": "r"},
            {"prompt": "p", "chosen": "c2", "rejected": "r2"},
        ]
        for name in ("iteration_1", "iteration_2"):
            d = tmp_path / name
            d.mkdir()
            with open(d / "dpo_dataset.jsonl", "w") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
        out = pipeline.build_accumulated_dataset(tmp_path)
        lines = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
        assert len(lines) == len(rows)  # duplicates dropped
        assert lines[0] == rows[0]
        assert lines[1] == rows[1]


def test_external_backend_delegates_callbacks():
    episode = Episode(observations=[[0.0]], native_return=1.0, success=True)
    valid = {0: {"code": "x"}}

    backend = ExternalSimulationBackend(
        collect_episodes=lambda config: [episode],
        validate_reward=lambda code, config: (True, "ok", {"value": 1.0}),
        evaluate_rewards=lambda rewards, episodes, config: {0: 0.75},
        build_reflection=lambda elite, episodes, config: "reflection",
    )

    assert backend.collect_episodes({}) == [episode]
    assert backend.validate_reward("x", {}) == (True, "ok", {"value": 1.0})
    assert backend.evaluate_rewards(valid, [episode], {}) == {0: 0.75}
    assert backend.build_reflection({}, [episode], {}) == "reflection"


def test_artifact_writes_are_versioned_instead_of_overwritten(tmp_path):
    path = tmp_path / "result.txt"
    first = write_text(path, "first")
    second = write_text(path, "second")

    assert first.read_text() == "first"
    assert second.read_text() == "second"
    assert latest_artifact(path) == second
    assert write_text(path, "second") == second
