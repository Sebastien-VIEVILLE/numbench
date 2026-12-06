# numbench

[![CI](https://github.com/Sebastien-VIEVILLE/numbench/actions/workflows/ci.yml/badge.svg)](https://github.com/Sebastien-VIEVILLE/numbench/actions/workflows/ci.yml)

A test bench for numerical methods for PDEs. Finite differences, finite volumes,
finite elements, spectral methods and scientific machine learning (PINN, neural
operators) are implemented from scratch and compared on the same family of
advection-diffusion problems: accuracy, order of convergence, cost, conservation,
monotonicity and geometric flexibility.

> Work in progress. See [PLAN.md](PLAN.md) for the roadmap (in French).

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"            # core + pytest + ruff
pip install -e ".[dev,sciml]"      # + PyTorch for the SciML part
```

## Test

```bash
pytest                  # full suite (convergence studies and SciML included)
pytest -m "not slow"    # fast tests only (< 1 min)
ruff check . && ruff format --check .
```

## Development

- **Pre-commit hook.** Enable it once per clone: `git config core.hooksPath .githooks`.
  Before every commit, [.githooks/pre-commit](.githooks/pre-commit) runs ruff and the fast
  tests with the project's `.venv`.
- **Reference results.** Each validated step freezes its numbers in
  `tests/reference/X.Y.json`; tests compare to them with the `check_reference` fixture
  (tolerances in [numbench/testing.py](numbench/testing.py)), so a silent change of result
  fails the suite. `pytest --update-reference` rewrites the differing references: use it
  only for an intended change, then review `git diff tests/reference`.
- **Claude Code tooling.** [.claude/](.claude/) holds the skills `/etape`, `/relecture`,
  `/verifie` (completion of a hand-written step, 90 % threshold), `/indice` (graded hints,
  never the answer) and `/publication`, and hooks that ask for confirmation before Claude edits a file the
  author writes by hand ([.claude/mes-fichiers.txt](.claude/mes-fichiers.txt)), a committed
  test or a reference, run ruff after each edit, and keep Claude working until the frozen
  tests are green.
- **Test files** are named `tests/test_X_Y_<name>.py`, after the step X.Y of
  [PLAN.md](PLAN.md); long tests are marked `@pytest.mark.slow`.

## License

[MIT](LICENSE)
