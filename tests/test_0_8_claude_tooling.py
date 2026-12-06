"""Step 0.8: Claude Code tooling (skills and hooks of .claude/).

Acceptance criteria: /etape exists as a skill; an attempt to edit a ✍️ file makes
Claude Code ask the user for confirmation (PreToolUse hook); a red frozen test keeps
Claude from ending its turn (Stop hook). The hooks are tested here as programs: their
JSON answers are those of the Claude Code hooks protocol. The Stop hook is tested
with a fake pytest runner (running the real suite from the suite would recurse).
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLAUDE = ROOT / ".claude"
HOOKS = CLAUDE / "hooks"
sys.path.insert(0, str(HOOKS))  # the hook scripts import their shared hooklib


def load(name):
    spec = importlib.util.spec_from_file_location(f"claude_hook_{name}", HOOKS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hooklib = load("hooklib")
guard = load("guard")
format_hook = load("format")
stop_tests = load("stop_tests")


def run_hook(script, data):
    """Run a hook script as Claude Code does: JSON on stdin, answer on stdout."""
    return subprocess.run(
        [sys.executable, str(HOOKS / script)],
        input=json.dumps(data).encode("utf-8"),
        capture_output=True,
        cwd=ROOT,
        check=False,
    )


# --- PreToolUse guard (acceptance criterion: confirmation before editing a ✍️ file) ---

MINE = {"numbench/fd/poisson1d.py"}
FROZEN = {"tests/conftest.py", "tests/reference/0.7.json", "tests/test_0_2_interface.py"}


def write(path):
    return {"tool_name": "Write", "tool_input": {"file_path": str(path), "content": "x = 1\n"}}


def edit(path):
    return {
        "tool_name": "Edit",
        "tool_input": {"file_path": str(path), "old_string": "a", "new_string": "b"},
    }


def shell(command, tool="Bash"):
    return {"tool_name": tool, "tool_input": {"command": command}}


def reason(data):
    output = guard.decide(data, MINE, FROZEN, ROOT)
    if output is None:
        return None
    specific = output["hookSpecificOutput"]
    assert specific["hookEventName"] == "PreToolUse"
    assert specific["permissionDecision"] == "ask"
    return specific["permissionDecisionReason"]


WINDOWS_STYLE = str(ROOT).replace("/", "\\") + "\\numbench\\fd\\poisson1d.py"


@pytest.mark.parametrize(
    "data, expected",
    [
        (write(ROOT / "numbench" / "fd" / "poisson1d.py"), "fichier ✍️"),
        (write("numbench/fd/poisson1d.py"), "fichier ✍️"),
        (write(WINDOWS_STYLE), "fichier ✍️"),
        (
            {"tool_name": "NotebookEdit", "tool_input": {"notebook_path": WINDOWS_STYLE}},
            "fichier ✍️",
        ),
        (edit(ROOT / "tests" / "test_0_2_interface.py"), "test déjà commité"),
        (edit("tests/conftest.py"), "test déjà commité"),
        (write("tests/reference/1.1.json"), "référence figée"),
        (
            shell(".venv/Scripts/python -m pytest tests/test_1_1_x.py --update-reference"),
            "--update",
        ),
        (shell("sed -i 's/a/b/' tests/test_0_2_interface.py"), "test déjà commité"),
        (shell("echo {} > tests/reference/0.7.json"), "référence figée"),
        (shell("git restore tests/test_0_2_interface.py"), "test déjà commité"),
        (shell("python - <<'EOF'\nPath('numbench/fd/poisson1d.py').write_text('')\nEOF"), "✍️"),
        (shell("rm -rf tests"), "tests/"),
        (shell("Set-Content tests\\reference\\0.7.json '{}'", tool="PowerShell"), "référence"),
    ],
)
def test_guard_asks_before_touching_a_protected_file(data, expected):
    message = reason(data)
    assert message is not None, "the guard should ask for confirmation"
    assert message.startswith("numbench : ") and expected in message


@pytest.mark.parametrize(
    "data",
    [
        write("README.md"),
        edit(ROOT / "numbench" / "core" / "mms.py"),
        write("tests/test_1_1_poisson.py"),  # a new test file is free
        write(Path(tempfile.gettempdir()) / "elsewhere.py"),  # outside the project
        shell(".venv/Scripts/python -m pytest tests/test_0_2_interface.py -q 2>&1 | tail -5"),
        shell("git add tests/test_0_2_interface.py tests/reference/0.7.json"),
        shell("cat tests/reference/0.7.json"),
        shell("sed -n '1,5p' tests/test_0_2_interface.py"),
        {"tool_name": "Read", "tool_input": {"file_path": "tests/test_0_2_interface.py"}},
    ],
)
def test_guard_lets_ordinary_actions_through(data):
    assert reason(data) is None


def test_guard_end_to_end_on_the_repository():
    # ✍️ file listed in .claude/mes-fichiers.txt, and a test committed in the repository
    for data in (write("numbench/fd/poisson1d.py"), edit("tests/test_0_2_interface.py")):
        result = run_hook("guard.py", data)
        assert result.returncode == 0, result.stderr.decode()
        answer = json.loads(result.stdout)
        assert answer["hookSpecificOutput"]["permissionDecision"] == "ask"
    for data in (write("README.md"), {}):  # nothing to say: no output at all
        result = run_hook("guard.py", data)
        assert result.returncode == 0 and result.stdout.strip() == b""


# --- PostToolUse: ruff after an edit ---------------------------------------------------


def test_format_hook_fixes_and_formats(tmp_path):
    path = tmp_path / "messy.py"
    path.write_text("import os,sys\nx=1+2\nprint(sys.argv,x)\n", encoding="utf-8")
    assert format_hook.format_file(path, cwd=tmp_path) is None
    text = path.read_text(encoding="utf-8")
    assert "import os" not in text  # unused import removed (ruff check --fix)
    assert "x = 1 + 2" in text and "print(sys.argv, x)" in text  # ruff format


def test_format_hook_reports_what_ruff_cannot_fix(tmp_path):
    path = tmp_path / "bad.py"
    path.write_text("print(undefined_name)\n", encoding="utf-8")
    errors = format_hook.format_file(path, cwd=tmp_path)
    assert errors is not None and "F821" in errors


@pytest.mark.parametrize(
    "data",
    [write("README.md"), write(Path(tempfile.gettempdir()) / "elsewhere.py"), {}],
)
def test_format_hook_ignores_other_files(data):
    result = run_hook("format.py", data)
    assert result.returncode == 0 and result.stdout.strip() == b""


# --- Stop hook (acceptance criterion: red frozen tests keep Claude from stopping) ------

TESTS = ["tests/test_0_2_interface.py", "tests/test_0_7_reference.py"]


def runner(green, output="..F\nFAILED tests/test_0_7_reference.py::test_x - AssertionError"):
    calls = []

    def run(files):
        calls.append(list(files))
        return green, output

    run.calls = calls
    return run


def test_stop_without_code_change_does_not_run_the_tests():
    run = runner(False)
    output, blocks = stop_tests.decide(["README.md", "notes/0.8.md"], set(), TESTS, run, 0)
    assert output is None and blocks == 0 and run.calls == []


@pytest.mark.parametrize(
    "change", ["numbench/core/dummy.py", "tests/reference/0.7.json", "pyproject.toml"]
)
def test_stop_runs_the_committed_tests_after_a_relevant_change(change):
    run = runner(True)
    output, blocks = stop_tests.decide([change], set(), TESTS, run, 2)
    assert output is None and blocks == 0  # green: Claude may stop, the count resets
    assert run.calls == [TESTS]  # only the committed (frozen) test files


def test_stop_blocks_while_frozen_tests_are_red():
    output, blocks = stop_tests.decide(["numbench/core/dummy.py"], set(), TESTS, runner(False), 0)
    assert output["decision"] == "block" and blocks == 1
    assert "FAILED tests/test_0_7_reference.py::test_x" in output["reason"]
    assert "Tentative 1/3" in output["reason"]


def test_stop_anti_loop_guard():
    blocks = 0
    for attempt in range(1, stop_tests.MAX_BLOCKS + 1):
        output, blocks = stop_tests.decide(["a.py"], set(), TESTS, runner(False), blocks)
        assert output["decision"] == "block" and blocks == attempt
    output, blocks = stop_tests.decide(["a.py"], set(), TESTS, runner(False), blocks)
    assert "decision" not in output and "3 tentatives" in output["systemMessage"]
    output, blocks = stop_tests.decide(["a.py"], set(), TESTS, runner(True), blocks)
    assert output is None and blocks == 0


def test_stop_only_warns_while_a_my_file_is_being_written():
    mine = {"numbench/fd/poisson1d.py"}
    output, blocks = stop_tests.decide(["numbench/fd/poisson1d.py"], mine, TESTS, runner(False), 0)
    assert "decision" not in output and blocks == 0
    assert "fichier ✍️" in output["systemMessage"]


def test_stop_warns_on_timeout():
    def too_slow(files):
        raise subprocess.TimeoutExpired("pytest", stop_tests.TIMEOUT_S)

    output, blocks = stop_tests.decide(["a.py"], set(), TESTS, too_slow, 1)
    assert "decision" not in output and "non vérifiés" in output["systemMessage"]
    assert blocks == 1


def test_stop_counts_blocks_per_session(tmp_path, monkeypatch):
    monkeypatch.setattr(stop_tests.tempfile, "gettempdir", lambda: str(tmp_path))
    path = stop_tests.state_file("abc-123/../x")
    assert path.parent == tmp_path / "numbench-claude-hooks" and "/" not in path.name
    assert stop_tests.read_blocks(path) == 0
    stop_tests.write_blocks(path, 2)
    assert stop_tests.read_blocks(path) == 2


def test_committed_tests_are_the_tracked_test_files():
    files = stop_tests.committed_tests()
    assert "tests/test_0_2_interface.py" in files
    assert all(f.startswith("tests/test_") and f.endswith(".py") for f in files)


# --- shared helpers --------------------------------------------------------------------


def test_relative_path():
    assert hooklib.relative_path(WINDOWS_STYLE, ROOT) == "numbench/fd/poisson1d.py"
    assert hooklib.relative_path("tests/x.py", ROOT) == "tests/x.py"
    assert hooklib.relative_path(str(Path(tempfile.gettempdir()) / "x.py"), ROOT) is None
    assert hooklib.relative_path(None, ROOT) is None


def test_changed_paths_parses_git_status(monkeypatch):
    fields = ["R  new.py", "old.py", " M numbench/a.py", "?? tests/test_9_9_x.py"]
    monkeypatch.setattr(hooklib, "git", lambda *args, **kwargs: fields)
    assert hooklib.changed_paths() == ["new.py", "old.py", "numbench/a.py", "tests/test_9_9_x.py"]


def test_my_files_parsing(tmp_path):
    path = tmp_path / "mes-fichiers.txt"
    path.write_text("# comment\n\n./numbench/a.py  # 1.1\nnumbench\\b.py\n", encoding="utf-8")
    assert hooklib.my_files(path) == {"numbench/a.py", "numbench/b.py"}
    assert hooklib.my_files(tmp_path / "missing.txt") == set()


def test_my_files_list_of_the_project():
    files = hooklib.my_files()
    assert "numbench/fd/poisson1d.py" in files
    assert all(f.startswith("numbench/") and f.endswith(".py") for f in files)


# --- configuration: settings.json and skills (acceptance criterion: /etape exists) -----


def test_settings_wire_the_three_hooks():
    hooks = json.loads((CLAUDE / "settings.json").read_text(encoding="utf-8"))["hooks"]
    expected = {
        "PreToolUse": ("guard.py", {"Edit", "Write", "NotebookEdit", "Bash", "PowerShell"}),
        "PostToolUse": ("format.py", {"Edit", "Write"}),
        "Stop": ("stop_tests.py", set()),
    }
    assert set(hooks) == set(expected)
    for event, (script, tools) in expected.items():
        (group,) = hooks[event]
        assert tools <= set(group.get("matcher", "").split("|"))
        (handler,) = group["hooks"]
        assert handler["type"] == "command"
        assert handler["command"].endswith(f".claude/hooks/run.sh {script}")
        assert (HOOKS / script).is_file()


def frontmatter(name):
    text = (CLAUDE / "skills" / name / "SKILL.md").read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{name}: SKILL.md must start with its YAML header"
    header, body = text.split("---\n", 2)[1:]
    meta = {}
    for line in header.splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip('"')
    return meta, body


@pytest.mark.parametrize("name", ["etape", "relecture", "publication"])
def test_skills_are_user_commands(name):
    meta, body = frontmatter(name)
    assert meta["name"] == name and meta["description"]
    assert meta["disable-model-invocation"] == "true"  # only the user runs them, with /name
    assert body.strip()


def test_etape_skill_follows_the_protocol():
    meta, body = frontmatter("etape")
    assert meta["argument-hint"] == "[X.Y]" and "$ARGUMENTS" in body
    for point in (
        "Garde-fou",
        "ordre d'exécution",
        "mes-fichiers.txt",
        "Ne JAMAIS écrire l'implémentation",
        "explication pour un étudiant",
        "check_reference",
        "Essaie toi-même",
        "Pause",
    ):
        assert point in body, point


def test_relecture_skill_cannot_write():
    meta, body = frontmatter("relecture")
    removed = {tool.strip() for tool in meta["disallowed-tools"].split(",")}
    assert {"Edit", "Write"} <= removed
    assert "indice" in body and "$ARGUMENTS" in body


def test_shell_scripts_keep_lf_endings():
    assert b"\r" not in (HOOKS / "run.sh").read_bytes()
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "*.sh text eol=lf" in attributes
