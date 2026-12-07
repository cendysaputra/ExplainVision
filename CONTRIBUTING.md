# Contributing

ExplainVision is a learning and portfolio project. Issues and pull requests are
welcome.

## Set up

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[app,dev]"
```

On Linux without a GPU, install the CPU build of PyTorch first, so pip does not
pull the CUDA wheels:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Before you open a pull request

```bash
make check      # ruff, mypy and the unit tests
```

To run ruff on every commit, `pip install pre-commit && pre-commit install`;
the hooks in `.pre-commit-config.yaml` call the ruff already in your
environment.

The unit tests build tiny random networks and never download weights. Tests
that need torchvision's pretrained weights carry the `pretrained` marker and
run with `pytest -m pretrained`.

## Rules the code keeps

- The score an explainer differentiates is the class **logit**, never the
  softmax probability.
- Preprocessing has one function per model. The app and the evaluation
  scripts call the same one.
- A number reaches the README only when a script in `eval/` wrote it into a
  run directory. See the evidence rule in [PLAN.md](PLAN.md#evidence-rule).
