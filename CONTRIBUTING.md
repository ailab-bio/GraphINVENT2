# Contributing to GraphINVENT2

Contributions are welcome as issues or pull requests. Bug reports are most useful when they
include the failing job's `results/config.resolved.yaml`, which records the full merged
configuration the run actually used, and its `results/metrics.json`, whose `run` block records
the job type, dataset, seed, device and timestamp. For a `preprocess` failure, send the
dataset's `preprocessing.yaml` instead: its `run_info` block carries the library versions,
device and git commit.

## Code style

No formatter and no linter is enforced: match the style of the file you are editing, at a
line length of about 88. mypy is configured but not enforced, since tensor-heavy code
produces more noise than signal under strict settings.

All importable code lives under `src/`; `submit.py`, `visualize.py`, and `cleanup.py` are at
the repository root and are not part of any package.

```bash
python -m mypy src/graphinvent --ignore-missing-imports
```

### Pre-commit hooks

```bash
pip install pre-commit
pre-commit install
```

The standard whitespace, YAML, JSON, and debug-statement hooks then run on every commit. To
run them across the whole tree:

```bash
pre-commit run --all-files
```

### If you change a dependency

`pyproject.toml` and `uv.lock` move together: run `uv lock` after any edit to the first, or
`uv sync --frozen` installs a set the second no longer describes and nothing warns you.
Then **rebuild the Apptainer image** on every cluster you use, since it carries its own copy of
`pyproject.toml`, `uv.lock` and `tools/install.sh`. A stale image is a silently old environment.

## Type hints

New public functions should carry PEP 484 annotations. For tensor-heavy code, annotate at
least the non-tensor arguments and use `torch.Tensor` for the rest; a more precise shape
annotation is not currently expressible and pretending otherwise makes the signature harder to
read rather than easier.

```python
def write_likelihoods(likelihood_filename: str, likelihoods: torch.Tensor) -> None:
    ...
```

## Docstrings

NumPy style for public classes and functions:

```python
def foo(x: int, y: float) -> str:
    """
    One-line summary.

    Parameters
    ----------
    x : int
        Description of x.
    y : float
        Description of y.

    Returns
    -------
    str
        Description of the return value.
    """
```

Comments should explain why the code is the way it is. A comment restating what the next line
does is worse than no comment, because it has to be maintained and it will drift.

## Tests

Tests live in `tests/` and use pytest without `unittest.TestCase` subclasses. They fall into two
groups. `test_model.py`, `test_metrics.py`, `test_metrics_module.py`, `test_scoring.py`,
`test_oracles.py`, `test_uncertainty.py`, `test_graph_roundtrip.py`, and
`test_conditioning.py` are self-contained and run anywhere.
`test_preprocessing.py` verifies a *completed preprocessing job*, so it needs
`tests/config.py` to point at a dataset directory that already holds the `.smi` and `.h5`
files; it defaults to `data/datasets/dev_zinc`.

```bash
pytest tests/ -v
pytest tests/test_preprocessing.py::TestSMILESReconstruction -v
```

No test needs network access. The oracle tests build their models in-process or inject a
stub docking backend through `VinaOracle(dock_fn=...)`, so a contributor can run the whole
suite without a docking installation or any downloaded model.

## Development install

Install PyTorch first, from pytorch.org for your platform and CUDA version, then:

```bash
pip install -e ".[dev]"     # mypy, pytest, pre-commit
pre-commit install
```

Do not rely on the editable install putting `src/` on the import path. On a cluster the job
runs inside the Apptainer image, which is built with `--no-install-project` because the
repository is bind-mounted, so there is no `.pth` there at all; and the modules under
`src/graphinvent/` import each other by bare name, which no install of the `graphinvent`
package supplies. The symptoms when a path is missing are `ModuleNotFoundError: No module
named 'metrics'` or `... named 'parameters'`, and a `graphinvent-submit` console script that
fails on import. Run scripts from the repository root, prepend both `src` and `src/graphinvent`
where you need them, as the existing entry points do, and invoke jobs as `python submit.py`
rather than through the console script.

A repository path containing spaces, such as an iCloud Drive directory, breaks the editable
install on top of this, because setuptools writes a `.pth` that is then not honored. Clone
somewhere without spaces.
