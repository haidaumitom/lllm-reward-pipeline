#!/usr/bin/env python
"""Execute notebooks/reward_acceptance_rate_dpo.ipynb outside VS Code / Jupyter.

Why this exists
---------------
DPO training keeps a 7B 4-bit model, optimizer state and dataloaders in the same
process that is serving the notebook UI. On a box that is already short on RAM the
Linux OOM killer then takes out VS Code and the Jupyter kernel *together*, which is
what "the notebook crashed" looks like from the editor.

This script lifts the notebook's code cells into a plain .py file and runs it in its
own process (in the notebook's own kernelspec interpreter), so the editor only has to
render a log tail instead of hosting a multi-GB training run.

Usage
-----
    python scripts/run_dpo_notebook.py               # run, tee output to a log file
    python scripts/run_dpo_notebook.py --dry-run      # only emit the .py + command
    tmux new -s dpo                                   # then run it there, so a dropped
                                                      # SSH session cannot kill the run

Notes
-----
* The extracted script runs from the repo root, which is what the notebook's path
  resolution expects.
* Only Python cells are extracted. IPython magics written as ``%magic`` / ``!cmd``
  would break, so any found abort the run (the notebook currently has none outside
  the ``IN_COLAB`` branches, which are reached via ``get_ipython()``).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOTEBOOK = ROOT / "notebooks" / "reward_acceptance_rate_dpo.ipynb"
DEFAULT_KERNEL = "llm-reward-pipeline"
LOG_DIR = ROOT / "outputs" / "logs"
BUILD_DIR = ROOT / "outputs" / "notebook_runs"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK, help="notebook to execute")
    p.add_argument("--kernel", default=DEFAULT_KERNEL, help="kernelspec name to run in")
    p.add_argument("--dry-run", action="store_true", help="emit the .py and print the command, do not run")
    p.add_argument("--python", default=None, help="interpreter to use (default: the kernel's)")
    return p.parse_args()


def kernel_python(kernel: str) -> Path | None:
    """Resolve argv[0] from a Jupyter kernelspec, so we run in the notebook's own env."""
    candidates = [
        Path.home() / ".local" / "share" / "jupyter" / "kernels" / kernel / "kernel.json",
        Path("/usr/local/share/jupyter/kernels") / kernel / "kernel.json",
        Path("/usr/share/jupyter/kernels") / kernel / "kernel.json",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        argv = json.loads(path.read_text()).get("argv") or []
        if argv and Path(argv[0]).exists():
            return Path(argv[0])
    return None


def extract_cells(notebook: Path) -> list[tuple[str, str]]:
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    cells: list[tuple[str, str]] = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        text = "".join(cell.get("source", []))
        if text.strip():
            cells.append((str(cell.get("id", "cell")), text))
    return cells


def find_magics(cells: list[tuple[str, str]]) -> list[str]:
    """IPython magics that would fail under a plain script."""
    hits = []
    for cid, text in cells:
        for line in text.splitlines():
            stripped = line.lstrip()
            if stripped.startswith(("%", "!")):
                hits.append(f"{cid}: {stripped}")
    return hits


def write_script(cells: list[tuple[str, str]], dest: Path) -> None:
    parts = [
        '"""Auto-generated from the DPO notebook - do not edit, edit the notebook."""\n',
        "import os\nimport sys\nfrom pathlib import Path\n\n",
    ]
    for cid, text in cells:
        parts.append(f"\n# %% [cell {cid}]\n")
        parts.append(text if text.endswith("\n") else text + "\n")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("".join(parts), encoding="utf-8")


def run_with_tee(cmd: list[str], cwd: Path, log_file: Path) -> int:
    """Run cmd, mirroring stdout+stderr to the console and to log_file."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
    )
    with log_file.open("w", encoding="utf-8") as log:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
    return proc.wait()


def main() -> int:
    args = parse_args()

    notebook = args.notebook.resolve()
    if not notebook.is_file():
        print(f"notebook not found: {notebook}", file=sys.stderr)
        return 2

    cells = extract_cells(notebook)
    if not cells:
        print(f"no code cells in {notebook}", file=sys.stderr)
        return 2

    magics = find_magics(cells)
    if magics:
        print("Notebook contains IPython magics that this runner cannot execute:", file=sys.stderr)
        for m in magics:
            print(f"  {m}", file=sys.stderr)
        print("Run those cells interactively, or strip them from the notebook.", file=sys.stderr)
        return 2

    stamp = time.strftime("%Y%m%d_%H%M%S")
    script = BUILD_DIR / f"dpo_run_{stamp}.py"
    log_file = LOG_DIR / f"dpo_run_{stamp}.log"
    write_script(cells, script)

    python = Path(args.python) if args.python else (kernel_python(args.kernel) or Path(sys.executable))
    ipython = python.with_name("ipython")
    cmd = [str(ipython if ipython.exists() else python), str(script)]

    print(f"Notebook : {notebook.relative_to(ROOT)}  ({len(cells)} code cells)")
    print(f"Script   : {script.relative_to(ROOT)}")
    print(f"Log      : {log_file.relative_to(ROOT)}")
    print(f"Command  : {' '.join(cmd)}")
    print(f"cwd      : {ROOT}")

    if args.dry_run:
        print("\n--dry-run: not executing.")
        return 0

    if shutil.which("tmux") and not sys.stdin.isatty():
        print("\nTip: run this under tmux/screen so a dropped session does not kill the run.")

    started = time.time()
    code = run_with_tee(cmd, cwd=ROOT, log_file=log_file)
    print(f"\nFinished with exit code {code} in {time.time() - started:.0f}s -> {log_file.relative_to(ROOT)}")
    return code


if __name__ == "__main__":
    sys.exit(main())
