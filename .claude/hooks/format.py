"""PostToolUse hook: ruff on a Python file Claude has just edited or written (step 0.8).

``ruff check --fix``, then ``ruff format``, then a last ``ruff check``. Errors that ruff
cannot fix are reported to Claude (exit code 2: stderr is shown to Claude, the edit
itself has already happened).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from hooklib import PROJECT, read_input, relative_path, setup_io


def ruff(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "ruff", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def format_file(path: Path, cwd: Path = PROJECT) -> str | None:
    """Fix and format ``path``; return the errors ruff could not fix, or None."""
    ruff("check", "--fix", "--quiet", str(path), cwd=cwd)
    ruff("format", "--quiet", str(path), cwd=cwd)
    result = ruff("check", "--quiet", "--output-format=concise", str(path), cwd=cwd)
    if result.returncode == 0:
        return None
    return (result.stdout + result.stderr).strip() or f"ruff exited with {result.returncode}"


def main() -> int:
    setup_io()
    data = read_input()
    rel = relative_path((data.get("tool_input") or {}).get("file_path"))
    if rel is None or not rel.endswith(".py") or rel.startswith(".venv/"):
        return 0
    path = PROJECT / rel
    if not path.is_file():
        return 0
    errors = format_file(path)
    if errors:
        print(f"ruff signale des erreurs qu'il ne sait pas corriger dans {rel} :", file=sys.stderr)
        print(errors, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # never block Claude because of a bug in this hook
        print(f"numbench format hook failed: {exc!r}", file=sys.stderr)
        sys.exit(1)
