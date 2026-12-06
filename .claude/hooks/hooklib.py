"""Shared helpers of the Claude Code hooks of numbench (step 0.8 of PLAN.md).

The hooks are launched by ``.claude/settings.json`` through ``run.sh``, which picks
the project's Python (``.venv``). They read one JSON object on stdin and answer on
stdout (JSON) or stderr, following the Claude Code hooks protocol.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
MY_FILES = PROJECT / ".claude" / "mes-fichiers.txt"


def setup_io() -> None:
    """UTF-8 on stdout/stderr (the Windows default code page cannot encode the messages)."""
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")


def read_input() -> dict:
    """The hook input: one JSON object on stdin, decoded as UTF-8."""
    raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
    return json.loads(raw) if raw.strip() else {}


def emit(output: dict) -> None:
    """Print the hook output as a single JSON object (ASCII-escaped, so encoding-proof)."""
    print(json.dumps(output))


def relative_path(file_path: str | None, project: Path = PROJECT) -> str | None:
    """Project-relative POSIX path of ``file_path``, or None if it lies outside the project.

    Windows paths arrive with backslashes; they are normalized first.
    """
    if not file_path:
        return None
    path = Path(str(file_path).replace("\\", "/"))
    if not path.is_absolute():
        path = project / path
    try:
        return path.resolve().relative_to(project.resolve()).as_posix()
    except ValueError:
        return None


def git(*args: str, project: Path = PROJECT) -> list[str]:
    """Run ``git -z``-style commands and split their NUL-separated output."""
    result = subprocess.run(["git", *args], cwd=project, capture_output=True, check=True)
    return [item for item in result.stdout.decode("utf-8", errors="replace").split("\0") if item]


def tracked(pathspec: str, project: Path = PROJECT) -> set[str]:
    """Files committed (tracked by git) under ``pathspec``."""
    return set(git("ls-files", "-z", "--", pathspec, project=project))


def changed_paths(project: Path = PROJECT) -> list[str]:
    """Paths with uncommitted changes: modified, added, deleted, renamed or untracked."""
    fields = git("status", "--porcelain", "-z", "--untracked-files=all", project=project)
    paths, i = [], 0
    while i < len(fields):
        status, path = fields[i][:2], fields[i][3:]
        paths.append(path)
        if "R" in status or "C" in status:  # the original path follows as its own field
            i += 1
            if i < len(fields):
                paths.append(fields[i])
        i += 1
    return paths


def my_files(path: Path = MY_FILES) -> set[str]:
    """The ✍️ files listed in .claude/mes-fichiers.txt (one path per line, # comments)."""
    if not path.exists():
        return set()
    files = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = line.split("#", 1)[0].strip().replace("\\", "/")
        if entry.startswith("./"):
            entry = entry[2:]
        if entry:
            files.add(entry)
    return files
