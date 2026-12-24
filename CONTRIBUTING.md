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

### If you change a dependency

`pyproject.toml` and `uv.lock` move together: run `uv lock` after any edit to the first, or
`uv sync --frozen` installs a set the second no longer describes and nothing warns you.
Then **rebuild the Apptainer images** on every cluster you use — both of them on Arrhenius, one per
partition architecture — since each carries its own copy of `pyproject.toml`, `uv.lock` and
`tools/install.sh`. A stale image is a silently old environment.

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

Tests live in `tests/` and use pytest. **There are seven files and the list is deliberately
short** — `AGENTS.md` § Tests is the authority on which are allowed and why, and a new file needs a
one-line justification of the specific failure it catches, recorded at the top of the file.

| file | what it catches |
|---|---|
| `test_preprocessing_roundtrip.py` | silent corruption in the graph representation: SMILES → HDF5 → graph → SMILES must return the same canonical SMILES, and the whole split must match the decoding routes recomputed from the corpus |
| `test_split_disjointness.py` | the leakage described under Data splits — no molecule in two splits, and no subgraph deriving from a molecule in another |
| `test_conditioning.py` | a condition signal that is silently ignored, which looks exactly like a model that failed to learn |
| `test_smoke.py` | interface breakage: a few steps of every job type on a tiny dataset |
| `test_metric_sanity.py` | the four above exercise `src/graphinvent/` and none imports `src/metrics/`, which is where every reported number comes from |
| `test_guards_fire.py` | a behavior-selecting guard that is correct code and never runs; every case inherits the bad value from the experiment layer, which is the path that was dead |
| `test_surrogate_cv.py` | the cross-validation and grouping logic the oracles' reported performance rests on |

Every test runs anywhere, needs no network and needs no GPU, and the suite passes on a laptop with
no accelerator. Any test that guards a fix is mutation-tested: break the thing deliberately, confirm
the test fails, revert. A test that passes against the broken code is worse than no test.

```bash
pytest tests/ -v
pytest tests/test_preprocessing_roundtrip.py -v
```

This section named nine files until 2026-12-15 — `test_model.py`, `test_metrics.py`,
`test_metrics_module.py`, `test_scoring.py`, `test_oracles.py`, `test_uncertainty.py`,
`test_graph_roundtrip.py`, `test_preprocessing.py` — and a `tests/config.py` pointing at a
preprocessed dataset. **None of them exists**, and the suite has needed no such configuration for a
long time: the tests that want a preprocessed dataset build one into a temporary directory. It also
described oracle tests injecting a stub docking backend; there are none.

`pytest-timeout` is in the dev extra with a default timeout, because a metric that stops terminating
hangs the suite at 100% CPU with no error rather than failing.

## Development install

Install PyTorch first, from pytorch.org for your platform and CUDA version, then:

```bash
pip install -e ".[dev]"     # mypy, pytest, pytest-timeout
```

Nothing runs on `git commit`: there are no pre-commit hooks, no formatter and no linter.
Run `pytest` and the checks under *Check what you changed* in `README.md` yourself.

**This repository is public, so check that no allocation identifier has crept in** — a SLURM
account, a project directory name or an absolute home path. Every per-person value belongs in
`~/.bashrc` and reaches the code as `${VAR}`:

```bash
grep -rnEi 'naiss[0-9]{4}-[0-9]+-[0-9]+|berzelius-20[0-9]{2}-[0-9]+|/Users/|/home/[a-z]' \
    --include='*.py' --include='*.md' --include='*.yaml' --include='*.sh' --include='*.sbatch' \
    --include='*.def' --include='*.json' --include='*.toml' --exclude-dir=.venv .
```

It runs in well under a second. Five hits are expected and none is a value: three from this
paragraph and the command above it, the `/proj/<dir>/users/$USER` *pattern* in `RUN.md`'s Berzelius
table, and `RUN.md`'s own instruction that no rendered `run.sbatch` should contain `/Users/`.
Anything else is a real identifier to remove. An ignore rule does not settle it either way: the
question is what a reader of the published repository can see.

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
