import json

from scripts.analyze_eval_logs import build_report, classify


def _rec(**kw):
    base = {"status": "rejected", "reason": "unknown"}
    base.update(kw)
    return base


def test_classify_accepted():
    verdict, cls, _ = classify({"status": "accepted", "reason": "passed_all_checks"})
    assert (verdict, cls) == ("accepted", "accepted")


def test_classify_static_classes():
    cases = [
        ("SyntaxError: invalid syntax (<unknown>, line 1)", "prose_or_unparseable"),
        ("SyntaxError: unterminated string literal (detected at line 1)", "prose_or_unparseable"),
        ("No function definition found — code may be truncated", "truncated_or_no_function"),
        ("Forbidden ImportFrom: typing", "forbidden_import"),
        ("Forbidden import: math", "forbidden_import"),
        ("Neither '_get_rewards' nor 'compute_reward' function found. LLM used a different function name.",
         "wrong_function_name"),
    ]
    for msg, expected in cases:
        verdict, cls, got = classify(_rec(
            reason="static_validation_failed", static_validation={"ok": False, "message": msg}))
        assert (verdict, cls) == ("rejected", expected), msg
        assert got == msg


def test_classify_runtime_classes():
    cases = [
        ("'_DummyEnv' object has no attribute '_projected_gravity_b'", "missing_attribute"),
        ("Runtime call failed: Dimension out of range (expected to be in range of [-2, 1], but got 2)",
         "dim_out_of_range"),
        ("Runtime call failed: stack expects each tensor to be equal size, but got [16]",
         "stack_shape_mismatch"),
        ("Output is not a torch.Tensor (got <class 'dict'>)", "wrong_output_type"),
        ("Neither '_get_rewards' nor 'compute_reward' found after exec", "entry_point_missing"),
        ("exec failed: name '_DirectRLEnv' is not defined", "exec_name_error"),
        ("exec failed: name 'torch' is not defined", "exec_name_error"),
        ("NaN in reward output", "nan_inf"),
        ("Wrong output shape: (16, 1), expected (16,)", "wrong_output_shape"),
        ("Shape mismatch in reward components — expected (16,)", "shape_mismatch"),
    ]
    for msg, expected in cases:
        verdict, cls, _ = classify(_rec(
            reason="runtime_test_failed", runtime_test={"ok": False, "message": msg}))
        assert (verdict, cls) == ("rejected", expected), msg


def test_classify_reason_overrides():
    assert classify(_rec(reason="no_code_block"))[1] == "no_code_block"
    assert classify(_rec(reason="too_similar_to_reference"))[1] == "too_similar"


def test_build_report_end_to_end(tmp_path):
    recs = [
        {"status": "accepted", "reason": "passed_all_checks"},
        _rec(reason="static_validation_failed",
             static_validation={"ok": False, "message": "Forbidden ImportFrom: typing"}),
        _rec(reason="runtime_test_failed",
             runtime_test={"ok": False, "message": "Output is not a torch.Tensor (got <class 'dict'>)"}),
    ]
    report = build_report(recs, tag="fixture")
    assert report["records"] == 3
    assert report["accepted"] == 1
    assert report["acceptance_rate"] == 0.3333
    assert report["classes"]["forbidden_import"] == 1
    assert report["classes"]["wrong_output_type"] == 1
    assert report["prompt_join"]["joined"] == 0
    assert "forbidden_import" in report["top_messages"]


def test_build_report_joins_test_prompts(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from data.test_prompts import TEST_PROMPTS

    recs = [
        {"status": "accepted", "reason": "passed_all_checks", "prompt": TEST_PROMPTS[0]},
        {"status": "rejected", "reason": "runtime_test_failed", "prompt": TEST_PROMPTS[1],
         "runtime_test": {"ok": False, "message": "NaN in reward output"}},
    ]
    report = build_report(recs, tag="joined")
    assert report["prompt_join"]["joined"] == 2
    assert sum(v["total"] for v in report["prompt_join"]["by_structure"].values()) == 2
    # report must be JSON-serialisable after transient rows are popped
    report.pop("_rows", None)
    json.dumps(report)
