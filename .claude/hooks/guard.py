"""PreToolUse hook: ask the user before Claude modifies a protected file (step 0.8).

Protected files:

* the ✍️ files listed in ``.claude/mes-fichiers.txt``: the user writes them, Claude
  never does;
* the files already committed under ``tests/``: frozen tests, conftest, references
  (a *new* test file is free);
* every file of ``tests/reference/``.

For Edit, Write, MultiEdit and NotebookEdit the target path is checked. For shell
commands (Bash, PowerShell) the check is best effort: any ``--update-reference``, and
write operations (``sed -i``, redirection, ``rm``, ``mv``, ``cp``, ``git restore``,
``write_text``, ``Set-Content``...) on a protected path. The answer is
``permissionDecision: "ask"``: Claude Code then asks the user to confirm.
"""

from __future__ import annotations

import re
import sys

from hooklib import PROJECT, emit, my_files, read_input, relative_path, setup_io, tracked

FILE_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
SHELL_TOOLS = {"Bash", "PowerShell"}
REFERENCE_DIR = "tests/reference"

WRITE_OPERATION = re.compile(
    r"sed\s+(-\w*\s+)*-i|\btee\b|\brm\b|\bmv\b|\bcp\b|\bgit\s+(checkout|restore|rm|mv)\b"
    r"|write_text|write_bytes|open\([^)]*['\"][wax]"
    r"|Set-Content|Add-Content|Clear-Content|Out-File|Remove-Item|Move-Item|Copy-Item|New-Item",
    re.IGNORECASE,
)
DESTRUCTIVE_ON_TESTS = re.compile(
    r"\b(rm|mv|Remove-Item|Move-Item|git\s+(checkout|restore|rm|mv))\b[^|;&\n]*\btests\b",
    re.IGNORECASE,
)

UPDATE_REFERENCE = (
    "cette commande lance pytest --update-reference : elle réécrit les références figées "
    "de tests/reference/. Accepte seulement pour un changement de résultat voulu, puis "
    "relis git diff tests/reference."
)


def protection(rel: str, mine: set[str], frozen: set[str]) -> str | None:
    """Why the project file ``rel`` is protected (message for the user), or None."""
    if rel in mine:
        return (
            f"{rel} est un fichier ✍️ (listé dans .claude/mes-fichiers.txt) : c'est toi qui "
            "l'écris, Claude ne doit pas le modifier. Accepte seulement si tu l'as demandé "
            "explicitement."
        )
    if rel == REFERENCE_DIR or rel.startswith(REFERENCE_DIR + "/"):
        return f"{rel} est une référence figée : la modifier exige ton accord explicite."
    if rel in frozen:
        return (
            f"{rel} est un test déjà commité (figé) : on corrige le code, pas le test. "
            "Accepte seulement si tu as validé ce changement de test."
        )
    return None


def check_file(tool_input: dict, mine: set[str], frozen: set[str], project=PROJECT) -> str | None:
    """Reason to ask before an Edit/Write/MultiEdit/NotebookEdit, or None."""
    path = tool_input.get("file_path") or tool_input.get("notebook_path")
    rel = relative_path(path, project)
    return protection(rel, mine, frozen) if rel else None


def check_command(command: str, mine: set[str], frozen: set[str]) -> str | None:
    """Reason to ask before a shell command, or None (best effort)."""
    cmd = command.replace("\\", "/")
    if "--update-reference" in cmd:
        return UPDATE_REFERENCE
    writes = bool(WRITE_OPERATION.search(cmd))
    for rel in [*sorted(mine | frozen), REFERENCE_DIR]:
        if rel not in cmd:
            continue
        redirected = re.search(r">\s*['\"]?[^\s'\"|;&]*" + re.escape(rel), cmd)
        if writes or redirected:
            return "la commande semble modifier un fichier protégé. " + protection(
                rel, mine, frozen
            )
    if DESTRUCTIVE_ON_TESTS.search(cmd):
        return (
            "la commande semble supprimer, déplacer ou restaurer des fichiers de tests/ "
            "(tests figés et références) : accepte seulement si tu l'as demandé."
        )
    return None


def decide(data: dict, mine: set[str], frozen: set[str], project=PROJECT) -> dict | None:
    """The hook output for the PreToolUse input ``data``, or None to let the call proceed."""
    tool = data.get("tool_name", "")
    tool_input = data.get("tool_input") or {}
    if tool in FILE_TOOLS:
        reason = check_file(tool_input, mine, frozen, project)
    elif tool in SHELL_TOOLS:
        reason = check_command(str(tool_input.get("command", "")), mine, frozen)
    else:
        return None
    if reason is None:
        return None
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "ask",
            "permissionDecisionReason": "numbench : " + reason,
        }
    }


def main() -> int:
    setup_io()
    data = read_input()
    if data.get("tool_name") not in FILE_TOOLS | SHELL_TOOLS:
        return 0
    output = decide(data, my_files(), tracked("tests"))
    if output is not None:
        emit(output)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # a bug in the guard must not block Claude: report it
        print(f"numbench guard hook failed: {exc!r}", file=sys.stderr)
        sys.exit(1)
