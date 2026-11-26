#!/usr/bin/env python3
"""Analyse reward-generation eval logs: acceptance rate + error-class histogram.

Reads the per-candidate JSON records written by ``reward_generator`` (or the
pipeline_2 harness), groups rejection messages into canonical error classes and
(optionally) cross-tabs them against the test-prompt structure from
``data/test_prompts.py``.

Usage:
    python scripts/analyze_eval_logs.py outputs/logs_v1_dpo
    python scripts/analyze_eval_logs.py outputs/logs_v1_dpo --tag dpo-v1 \
        --out outputs/analysis/dpo_v1.json

The report is printed as tables and written (with ``--out``) as JSON so that
two checkpoints can be diffed:
    python scripts/analyze_eval_logs.py <logs_dir> --tag v2 --out ... && \\
    python scripts/analyze_eval_logs.py <other_logs_dir> --tag base --out ...
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


# --------------------------------------------------------------------------
# Error classification
# --------------------------------------------------------------------------

# Order matters: first matching rule wins.
_STATIC_RULES = [
    ("prose_or_unparseable", ("SyntaxError", "IndentationError", "invalid syntax",
                              "unterminated string", "invalid decimal literal")),
    ("truncated_or_no_function", ("No function definition",)),
    ("forbidden_import", ("Forbidden import", "Forbidden ImportFrom")),
    ("forbidden_api", ("Forbidden call", "Forbidden module reference")),
    ("wrong_function_name", ("Neither '_get_rewards'",)),
]

_RUNTIME_RULES = [
    ("missing_attribute", ("has no attribute",)),
    ("dim_out_of_range", ("dimension out of range",)),
    ("stack_shape_mismatch", ("stack expects each tensor",)),
    ("shape_mismatch", ("shape mismatch", "bad components")),
    ("wrong_output_type", ("not a torch.Tensor",)),
    ("wrong_output_shape", ("wrong output shape",)),
    ("nan_inf", ("nan in reward", "inf in reward")),
    ("entry_point_missing", ("neither '_get_rewards' nor 'compute_reward' found after exec",)),
    ("exec_name_error", ("exec failed: name",)),
    ("exec_syntax", ("exec failed: syntaxerror", "exec failed: indentationerror")),
]

_REASON_OVERRIDES = {
    "no_code_block": "no_code_block",
    "too_similar_to_reference": "too_similar",
}


def _match(message: str, rules) -> str | None:
    low = message.lower()
    for cls, needles in rules:
        if any(n.lower() in low for n in needles):
            return cls
    return None


def classify(rec: dict) -> tuple[str, str, str]:
    """Return (verdict, error_class, message) for one log record."""
    if rec.get("status") == "accepted" or rec.get("reason") == "passed_all_checks":
        return "accepted", "accepted", ""

    reason = rec.get("reason", "unknown")
    if reason in _REASON_OVERRIDES:
        return "rejected", _REASON_OVERRIDES[reason], ""

    if reason == "static_validation_failed":
        msg = (rec.get("static_validation") or {}).get("message", "")
        return "rejected", _match(msg, _STATIC_RULES) or "other_static", msg

    if reason == "runtime_test_failed":
        msg = (rec.get("runtime_test") or {}).get("message", "")
        return "rejected", _match(msg, _RUNTIME_RULES) or "other_runtime", msg

    return "rejected", reason, ""


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_records(logs_dir: Path, pattern: str = "*.json") -> list[dict]:
    files = sorted(logs_dir.glob(pattern)) or sorted(logs_dir.rglob(pattern))
    recs = []
    for p in files:
        try:
            recs.append(json.loads(p.read_text()))
        except (json.JSONDecodeError, OSError) as e:
            print(f"  ! skip {p.name}: {e}", file=sys.stderr)
    return recs


def _prompt_meta_index() -> dict[str, dict]:
    try:
        from data.test_prompts import TEST_PROMPTS_META
    except Exception as e:  # pragma: no cover - eval metadata is optional
        print(f"  ! test_prompts unavailable ({e}); prompt cross-tabs skipped", file=sys.stderr)
        return {}
    return {m["prompt"]: m for m in TEST_PROMPTS_META}


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def _table(title: str, rows: list[tuple[str, int, int]], width: int = 34) -> str:
    out = [title, f"  {'class':<{width}} {'count':>6} {'share':>8}"]
    out.append("  " + "-" * (width + 15))
    total = sum(c for _, c, _ in rows) or 1
    for name, count, _ in rows:
        out.append(f"  {name:<{width}} {count:>6} {count / total:>7.1%}")
    return "\n".join(out)


def build_report(records: list[dict], tag: str) -> dict:
    meta_idx = _prompt_meta_index()

    n = len(records)
    classes: collections.Counter = collections.Counter()
    messages: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    reasons: collections.Counter = collections.Counter()
    accepted = 0

    by_structure: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    by_flag: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    by_mask: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    joined = 0

    for rec in records:
        verdict, cls, msg = classify(rec)
        classes[cls] += 1
        reasons[str(rec.get("reason", "unknown"))] += 1
        if msg:
            messages[cls][msg.strip().splitlines()[0][:110]] += 1
        if verdict == "accepted":
            accepted += 1

        prompt = rec.get("prompt")
        meta = meta_idx.get(prompt) if isinstance(prompt, str) else None
        if meta is None:
            continue
        joined += 1
        bucket = by_structure[meta["structure"]]
        bucket["total"] += 1
        if verdict == "accepted":
            bucket["accepted"] += 1
        for flag, on in (("adversarial", meta["adversarial"]),
                         ("format_line", meta["format_line"]),
                         ("closing", meta["closing"])):
            b = by_flag[f"{flag}={'yes' if on else 'no'}"]
            b["total"] += 1
            b["accepted"] += int(verdict == "accepted")
        bm = by_mask[f"excluded={len(meta['excluded'])}"]
        bm["total"] += 1
        bm["accepted"] += int(verdict == "accepted")

    acc_rate = accepted / n if n else 0.0

    report = {
        "tag": tag,
        "records": n,
        "accepted": accepted,
        "acceptance_rate": round(acc_rate, 4),
        "classes": dict(classes.most_common()),
        "reasons": dict(reasons.most_common()),
        "top_messages": {c: dict(m.most_common(3)) for c, m in messages.items()},
        "prompt_join": {
            "joined": joined,
            "by_structure": {
                k: {"total": v["total"], "accepted": v["accepted"],
                    "rate": round(v["accepted"] / v["total"], 4) if v["total"] else None}
                for k, v in sorted(by_structure.items())
            },
            "by_flag": {
                k: {"total": v["total"], "accepted": v["accepted"],
                    "rate": round(v["accepted"] / v["total"], 4) if v["total"] else None}
                for k, v in sorted(by_flag.items())
            },
            "by_excluded_count": {
                k: {"total": v["total"], "accepted": v["accepted"],
                    "rate": round(v["accepted"] / v["total"], 4) if v["total"] else None}
                for k, v in sorted(by_mask.items())
            },
        },
    }
    return report


def print_report(report: dict) -> None:
    tag = report["tag"]
    print(f"\n{'=' * 70}\n[{tag}] records={report['records']}  "
          f"accepted={report['accepted']}  acceptance_rate={report['acceptance_rate']:.1%}\n"
          f"{'=' * 70}")

    print("\nREJECTION REASONS (raw)")
    for r, c in report["reasons"].items():
        if r != "passed_all_checks":
            print(f"  {c:>5}  {r}")

    print("\nERROR CLASSES")
    rows = [(c, cnt, 0) for c, cnt in report["classes"].items() if c != "accepted"]
    print(_table("", rows))

    print("\nTOP MESSAGES PER CLASS")
    for cls, tops in report["top_messages"].items():
        for msg, c in tops.items():
            print(f"  {c:>4}  [{cls}] {msg}")

    pj = report["prompt_join"]
    if pj["joined"]:
        print(f"\nPROMPT CROSS-TABS ({pj['joined']} records joined to data/test_prompts.py)")
        print(f"  {'structure':<16} {'n':>5} {'acc':>5} {'rate':>7}")
        for k, v in pj["by_structure"].items():
            print(f"  {k:<16} {v['total']:>5} {v['accepted']:>5} {v['rate']:>6.1%}")
        print(f"  {'flag':<22} {'n':>5} {'acc':>5} {'rate':>7}")
        for k, v in pj["by_flag"].items():
            print(f"  {k:<22} {v['total']:>5} {v['accepted']:>5} {v['rate']:>6.1%}")
        print(f"  {'excluded attrs':<22} {'n':>5} {'acc':>5} {'rate':>7}")
        for k, v in pj["by_excluded_count"].items():
            print(f"  {k:<22} {v['total']:>5} {v['accepted']:>5} {v['rate']:>6.1%}")
    else:
        print("\nPROMPT CROSS-TABS skipped (no 'prompt' field matched "
              "data/test_prompts.py TEST_PROMPTS_META)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs_dir", type=Path, help="directory containing *.json log records")
    ap.add_argument("--pattern", default="*.json", help="glob for records (default: *.json)")
    ap.add_argument("--tag", default=None, help="label for this run (default: dir name)")
    ap.add_argument("--out", type=Path, default=None, help="write the JSON report here")
    ap.add_argument("--quiet", action="store_true", help="only write JSON, no tables")
    args = ap.parse_args()

    records = load_records(args.logs_dir, args.pattern)
    if not records:
        raise SystemExit(f"No records found under {args.logs_dir} (pattern {args.pattern})")

    report = build_report(records, tag=args.tag or args.logs_dir.name)
    if not args.quiet:
        print_report(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nJSON report: {args.out}")


if __name__ == "__main__":
    main()
