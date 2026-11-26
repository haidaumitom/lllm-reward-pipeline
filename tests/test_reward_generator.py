import pytest

from pipelines.pipeline_2.reward_generator import (
    extract_code,
    validate,
    runtime_ok,
    _save,
)


class TestExtractCode:
    def test_fenced_python(self):
        code = "```python\nimport numpy as np\ndef compute_reward(self, obs):\n    return 1.0\n```"
        assert extract_code(code) == "import numpy as np\ndef compute_reward(self, obs):\n    return 1.0"

    def test_fenced_plain(self):
        code = "```\ndef compute_reward(self, obs):\n    return 1.0\n```"
        out = extract_code(code)
        assert out and out.startswith("def compute_reward")

    def test_indented_fence_is_stripped(self):
        # fence with leading whitespace must still be extracted, not returned raw
        code = "    ```python\n    def compute_reward(self, obs):\n        return 1.0\n    ```"
        out = extract_code(code)
        assert out is not None
        assert "```" not in out

    def test_no_fence_falls_back_to_decl(self):
        text = "explanation\ndef compute_reward(self, obs):\n    return -obs[3]\n"
        assert extract_code(text) == text.strip()

    def test_first_fence_wins(self):
        text = "```python\ndef compute_reward(self, obs):\n    return 1.0\n```\n\ntrailing text"
        assert extract_code(text).startswith("def compute_reward")

    def test_no_code(self):
        assert extract_code("just prose, no function") is None


class TestValidate:
    def test_good_reward(self):
        code = "import numpy as np\ndef compute_reward(self, obs):\n    return -abs(obs[3])\n"
        ok, _ = validate(code)
        assert ok

    def test_missing_def(self):
        ok, msg = validate("import numpy as np\nx = 1")
        assert not ok and "compute_reward" in msg

    def test_syntax_error(self):
        ok, _ = validate("def compute_reward(self, obs):\n    return (1\n")
        assert not ok

    def test_forbidden_import(self):
        ok, _ = validate("import os\ndef compute_reward(self, obs):\n    return 0.0")
        assert not ok

    def test_forbidden_call(self):
        ok, _ = validate("def compute_reward(self, obs):\n    return eval('1')")
        assert not ok

    def test_forbidden_module_reference(self):
        ok, _ = validate("def compute_reward(self, obs):\n    return os.getpid()")
        assert not ok

    @pytest.mark.parametrize("loop", [
        "while True:\n        pass",
        "for i in range(10):\n        pass",
        "x = [i for i in range(3)]",
    ])
    def test_loops_rejected(self, loop):
        code = f"import numpy as np\ndef compute_reward(self, obs):\n    {loop}\n    return 0.0\n"
        ok, msg = validate(code)
        assert not ok, f"loop should be rejected: {loop}"
        assert "loop" in msg

    def test_recursion_rejected(self):
        code = ("import numpy as np\n"
                "def compute_reward(self, obs):\n"
                "    return _helper(obs)\n"
                "def _helper(obs):\n"
                "    return _helper(obs)\n")
        ok, msg = validate(code)
        assert not ok and "recursion" in msg

    def test_toplevel_loops_rejected(self):
        code = ("import numpy as np\n"
                "while True:\n    pass\n"
                "def compute_reward(self, obs):\n    return 0.0\n")
        ok, _ = validate(code)
        assert not ok

    @pytest.mark.parametrize("bad_attr", ["getattr", "setattr", "delattr"])
    def test_attr_introspection_rejected(self, bad_attr):
        code = f"def compute_reward(self, obs):\n    return {bad_attr}(1, 'x')\n"
        ok, _ = validate(code)
        assert not ok

    def test_class_mro_bypass_rejected(self):
        code = "def compute_reward(self, obs):\n    return ().__class__.__mro__\n"
        ok, _ = validate(code)
        assert not ok


class TestRuntimeOk:
    def test_stateless_reward(self):
        code = "import numpy as np\ndef compute_reward(self, obs):\n    return -abs(obs[3])\n"
        ok, msg, meta = runtime_ok(code)
        assert ok, msg
        assert meta["value"] == 0.0

    def test_finite_only(self):
        code = "import numpy as np\ndef compute_reward(self, obs):\n    return np.nan\n"
        ok, msg, _meta = runtime_ok(code)
        assert not ok, "non-finite rewards must be rejected"
        assert "finite" in msg

    def test_stateless_reward_ignores_self(self):
        code = "import numpy as np\ndef compute_reward(self, obs):\n    return -abs(obs[3])\n"
        ok, msg, _meta = runtime_ok(code)
        assert ok, msg

    def test_self_attribute_rejected_by_validate(self):
        # statelessness is enforced statically in validate(); runtime_ok just
        # smoke-tests the zeros input
        code = "import numpy as np\ndef compute_reward(self, obs):\n    return float(self.obs[3])\n"
        ok, msg = validate(code)
        assert not ok
        assert "self" in msg

    def test_self_store_rejected_by_validate(self):
        code = "import numpy as np\ndef compute_reward(self, obs):\n    self.total = 1.0\n    return 0.0\n"
        ok, msg = validate(code)
        assert not ok
        assert "self" in msg

    def test_class_wrapped_stateless_reward_passes(self):
        code = ("import numpy as np\n"
                "class Reward:\n"
                "    def compute_reward(self, obs):\n"
                "        return -abs(obs[3])\n")
        ok, msg = validate(code)
        assert ok, msg

    def test_non_float_return(self):
        code = "import numpy as np\ndef compute_reward(self, obs):\n    return [1, 2]\n"
        ok, msg, _meta = runtime_ok(code)
        assert not ok
        assert "float" in msg


class TestSaveMeta:
    def test_accepted_meta(self, tmp_path):
        _save(tmp_path, tmp_path, "reward_3", "code", 3, "raw", status="accepted")
        meta = (tmp_path / "reward_3.json").read_text()
        assert '"accepted"' in meta
        assert (tmp_path / "reward_3.py").read_text() == "code"

    def test_rejected_meta(self, tmp_path):
        _save(tmp_path, tmp_path, "rejected_1", "code", 1, "raw", reason="syntax error")
        meta = (tmp_path / "rejected_1.json").read_text()
        assert "rejected: syntax error" in meta