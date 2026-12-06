#!/bin/sh
# Launch a Claude Code hook script of .claude/hooks/ with the project's Python (.venv).
# Used by .claude/settings.json, e.g.:  sh .claude/hooks/run.sh guard.py
# stdin (the hook input) and the exit code pass through unchanged.

# Windows paths may arrive with backslashes (octal 134): turn them into slashes.
script=$(printf '%s\n' "$0" | tr '\134' '/')
here=$(cd "$(dirname "$script")" && pwd)
root=$(cd "$here/../.." && pwd)

if [ -x "$root/.venv/Scripts/python.exe" ]; then
    py="$root/.venv/Scripts/python.exe"
elif [ -x "$root/.venv/bin/python" ]; then
    py="$root/.venv/bin/python"
else
    py=python3
fi

exec "$py" "$here/$1"
