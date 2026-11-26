from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable


_VERSION_RE = re.compile(r"\.v(\d+)$")


def _version(path: Path) -> int:
    match = _VERSION_RE.search(path.stem)
    return int(match.group(1)) if match else 0


def artifact_paths(path: str | Path) -> list[Path]:
    path = Path(path)
    paths = [path] if path.exists() else []
    paths.extend(sorted(path.parent.glob(f"{path.stem}.v*{path.suffix}"), key=_version))
    return paths


def latest_artifact(path: str | Path) -> Path | None:
    paths = artifact_paths(path)
    return paths[-1] if paths else None


def _next_path(path: Path) -> Path:
    version = 1
    while True:
        candidate = path.with_name(f"{path.stem}.v{version:03d}{path.suffix}")
        if not candidate.exists():
            return candidate
        version += 1


def write_text(path: str | Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for existing in artifact_paths(path):
        if existing.read_text() == text:
            return existing
    candidate = path
    while True:
        if candidate.exists():
            candidate = _next_path(path)
            continue
        try:
            with candidate.open("x") as f:
                f.write(text)
            return candidate
        except FileExistsError:
            continue


def write_json(path: str | Path, value: Any) -> Path:
    return write_text(path, json.dumps(value, indent=2, default=str) + "\n")


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    text = "".join(json.dumps(row) + "\n" for row in rows)
    return write_text(path, text)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def complete_marker(stage_dir: str | Path) -> Path:
    return write_json(Path(stage_dir) / "COMPLETE.json", {"status": "complete"})


def stage_is_complete(stage_dir: str | Path) -> bool:
    return latest_artifact(Path(stage_dir) / "COMPLETE.json") is not None
