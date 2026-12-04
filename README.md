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
pytest            # full suite
ruff check . && ruff format --check .
```

## License

[MIT](LICENSE)
