# Changelog

## [Unreleased]

### Added
- Repository skeleton: package layout, `pyproject.toml` (extras `[dev]`, `[sciml]`), pytest and ruff configuration, GitHub Actions CI.
- Common interface in `numbench.core`: `Problem` (advection-diffusion data, boundary conditions per labelled boundary part), `Box` domain, `Dirichlet` / `Neumann` / `Periodic`, `ConstantField`, abstract `Solver` / `Solution` (timed solve, `evaluate`, `error` in L1, L2, Linf, H1 seminorm), and a `DummySolver` returning the exact solution.
