"""Stop hook: Claude may not end its turn while frozen tests are red (step 0.8).

If the working tree has uncommitted changes to ``.py`` files, ``pyproject.toml`` or
``tests/reference/``, run ``pytest -m "not slow"`` on the test files already committed
(the frozen tests). If they fail, answer ``{"decision": "block", "reason": ...}``:
Claude Code then makes Claude continue, with the end of the pytest output as reason.

* New test files are not run: during a ✍️ step they are red on purpose until the
  user's code exists (they are checked by the definition of done and the git hook).
* If a ✍️ file of ``.claude/mes-fichiers.txt`` has uncommitted changes, the user is
  coding it: only warn, since Claude must not touch that code.
* Anti-loop guard: after ``MAX_BLOCKS`` consecutive blocks in a session, let Claude
  stop and warn the user (the count resets when the tests are green again).
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

from hooklib import PROJECT, changed_paths, emit, my_files, read_input, setup_io, tracked

MAX_BLOCKS = 3
TAIL_LINES = 40
TIMEOUT_S = 540  # below the 600 s timeout of the hook itself

RunTests = Callable[[list[str]], tuple[bool, str]]


def relevant(changes: list[str]) -> list[str]:
    """Changes that can break a test."""
    return [
        p
        for p in changes
        if p.endswith(".py") or p == "pyproject.toml" or p.startswith("tests/reference/")
    ]


def committed_tests(project: Path = PROJECT) -> list[str]:
    """Test files committed under tests/ that still exist in the working tree."""
    names = tracked("tests/test_*.py", project=project)
    return sorted(name for name in names if (project / name).is_file())


def run_frozen_tests(test_files: list[str], project: Path = PROJECT) -> tuple[bool, str]:
    """Run the fast tests of ``test_files``; return (all green, output)."""
    command = [sys.executable, "-m", "pytest", "-m", "not slow", "-q", "--no-header"]
    command += ["--tb=line", "-p", "no:cacheprovider", *test_files]  # one line per failure
    result = subprocess.run(
        command,
        cwd=project,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=TIMEOUT_S,
    )
    return result.returncode == 0, result.stdout + result.stderr


def decide(
    changes: list[str],
    mine: set[str],
    test_files: list[str],
    run_tests: RunTests,
    blocks: int,
) -> tuple[dict | None, int]:
    """Return (hook output or None, new number of consecutive blocks)."""
    if not relevant(changes) or not test_files:
        return None, 0
    try:
        green, output = run_tests(test_files)
    except subprocess.TimeoutExpired:
        message = f"numbench : les tests figés dépassent {TIMEOUT_S} s, non vérifiés."
        return {"systemMessage": message}, blocks
    if green:
        return None, 0
    tail = "\n".join(output.strip().splitlines()[-TAIL_LINES:])
    in_progress = sorted(set(changes) & mine)
    if in_progress:
        message = (
            "numbench : des tests figés sont rouges, mais un fichier ✍️ est en cours "
            f"d'écriture ({', '.join(in_progress)}) : Claude ne le corrige pas. "
            'Vérifie avec : .venv\\Scripts\\python -m pytest -m "not slow"'
        )
        return {"systemMessage": message}, 0
    if blocks >= MAX_BLOCKS:
        message = (
            f"numbench : les tests figés sont encore rouges après {MAX_BLOCKS} tentatives de "
            'Claude. Regarde avec : .venv\\Scripts\\python -m pytest -m "not slow"'
        )
        return {"systemMessage": message}, blocks
    reason = (
        "Des tests déjà commités (figés) sont rouges : corrige le code avant de terminer ton "
        "tour (jamais les tests figés, ils ne se modifient qu'avec l'accord de "
        "l'utilisateur). Si l'échec ne vient pas de tes modifications, explique-le à "
        f"l'utilisateur. Tentative {blocks + 1}/{MAX_BLOCKS}. Fin de la sortie de pytest :\n" + tail
    )
    return {"decision": "block", "reason": reason}, blocks + 1


def state_file(session_id: str) -> Path:
    """Where the number of consecutive blocks of a session is kept."""
    safe = "".join(c for c in session_id if c.isalnum() or c in "-_") or "unknown"
    return Path(tempfile.gettempdir()) / "numbench-claude-hooks" / f"stop-{safe}.txt"


def read_blocks(path: Path) -> int:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0


def write_blocks(path: Path, blocks: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(blocks), encoding="utf-8")


def main() -> int:
    setup_io()
    data = read_input()
    state = state_file(str(data.get("session_id") or "unknown"))
    output, blocks = decide(
        changed_paths(), my_files(), committed_tests(), run_frozen_tests, read_blocks(state)
    )
    write_blocks(state, blocks)
    if output is not None:
        emit(output)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # a bug here must not trap Claude: report it and let it stop
        print(f"numbench stop hook failed: {exc!r}", file=sys.stderr)
        sys.exit(1)
