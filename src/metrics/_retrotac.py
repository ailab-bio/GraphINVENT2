"""
RetroTAC: route-derived synthesizability for whole PROTACs.

Whole-molecule SA score reads a PROTAC's size as difficulty. Measured on 500
real TPD-DB degraders, median SA is 4.71 and 58.6% fail the `sa_score < 4.5`
quality gate, against 2.87 and 6.2% for drug-like ZINC molecules of median 23
heavy atoms. Those degraders were made and tested, so on bifunctional molecules
that gate rejects the majority of chemistry that demonstrably exists, and
`sa_score_mean` measures size more than synthesizability.

RetroTAC predicts a route-derived score from the SMILES directly, without
calling a retrosynthesis planner at inference, which is what makes it usable
inside an evaluation loop. It replaces SA score at the whole-PROTAC level
only; SA score remains the right measure for the decomposed warheads, where
the molecules are drug-sized and it behaves, and for every non-bifunctional
dataset.

Runs in its own interpreter. RetroTAC pins `python ==3.12.*` and
`xgboost>=2.0,<3.0`; this project is 3.13 with `xgboost>=3.2` for aarch64 GPU
support. The two cannot share an environment, so this module shells out, the
same arrangement `_components.py` uses for PROTAC-Splitter.

Two things about the score, both from the authors' own notes:

- It is not clipped to [0, 1]. A value outside that range is a signal that
  the molecule is far from the training distribution, not a bug, so nothing
  here clamps it.
- The 0.7 threshold is a reporting convention, not a calibrated decision
  boundary. The continuous score and its ranking are the primary output. Any
  hard gate built on a threshold inherits that caveat; see
  `QUALITY_RETROTAC_MIN` in `_budget.py`.

The synthesizability model this work uses is the published RetroTAC
ensemble, `ailab-bio/RetroTAC` on the Hugging Face Hub: a Caruana-weighted
ensemble of 27 per-fold members (GNN 13, MLP 7, XGB 7) selected by greedy
forward selection over 5x5-CV fold models, reported RMSE **0.1320**. That is
the model, not a stand-in for one: every `retrotac_*` number and the
bifunctional form of `quality_filtered_top10_mean` come from it.

Changed from the single GNN refit on 2026-11-14, on the instruction to
score against the lab's published models. The previous model was the local
checkpoint `gnn_20260828_182305_final`, held-out R² 0.615 and RMSE 0.140, and
is one of the 13 GNN members the ensemble now weights. Two consequences, both
of which have to be settled before a number from this module is reported:

- `QUALITY_RETROTAC_MIN` is no longer calibrated. Its value of 0.30 was
  chosen in `_budget.py` because `retrotac >= 0.30` passed 94.0% of the 500
  real TPD-DB degraders under the single GNN, matching the permissiveness of
  `SA < 4.5` on drug-like ZINC. The ensemble is a different predictor with a
  different spread, so that 94.0% is a measurement of a model this module no
  longer runs. Re-measure on
  `manuscript/evidence/splitter_sample_500.smi` -- which is NOT in the
  repository, because `manuscript/` is gitignored in full. Ask the maintainer
  for it, or redraw a 500-molecule seeded sample from the committed
  `data/datasets/tpddb_protac/tpddb_protac.smi` and record which you used: a
  redraw is not the sample the figures above were measured on, and the corpus
  has grown since. Either way, confirm 0.30 or move it, recording which.
- Every cached and committed `retrotac_*` number predates the change and
  is not comparable with one computed after it.
"""

from __future__ import annotations

import json
import os
import subprocess

import numpy as np

from ._core import TOOLS, MissingInput

RETROTAC_ROOT = TOOLS / "RetroTAC"
RETROTAC_PYTHON = RETROTAC_ROOT / ".venv" / "bin" / "python"

# The published ensemble on the Hub, not a local checkpoint. `from_pretrained`
# resolves and validates `ensemble.json` and `config.json` and downloads the 27
# member files into RETROTAC_HF_HOME on first use, so there is nothing to unpack
# from tools/RetroTAC/release/ any more.
RETROTAC_HF_REPO = "ailab-bio/RetroTAC"
# Pinned by revision, like every other downloaded model in tools/README.md.
# `from_pretrained` resolves `main` when this is None, so an upstream re-push
# would silently change every `retrotac_*` number in this repository with
# nothing in a config or a log to show it had moved. This is the repo state of
# 2026-09-02, read from the Hub API on 2026-11-15.
RETROTAC_HF_REVISION = "d4bed92aa9a73ee41af49da9f9bce4d1e026a079"

# ---------------------------------------------------------------------------
# PENDING: THIS MODEL IS BEING REPLACED. Flagged 2026-12-18 on the maintainer's
# notice. A newer in-house retrained ensemble exists and is expected to land
# here, so treat the repo and revision above as the CURRENT pin rather than the
# intended one, and update both together when it arrives.
#
# What has to move with it, because none of it follows automatically:
#   * this repo id and revision, and tools/README.md's RetroTAC entry, which
#     records the pin for the inventory.
#   * `QUALITY_RETROTAC_MIN` in src/metrics/_budget.py. It is ALREADY
#     uncalibrated against the ensemble pinned above -- the 0.30 floor was
#     matched to 94.0% of real degraders under the superseded single GNN refit
#     `gnn_20260828_182305_final` -- so a second model change makes it two
#     models stale, not one. Re-measure on a degrader sample and record the
#     number.
#   * every committed `retrotac_*` figure, which is a measurement of whichever
#     model produced it. A `.log` or PERFORMANCE.md carrying one is a record of
#     the old model, not a claim about the new one.
# A different predictor has a different spread, so nothing above transfers by
# assumption. AGENTS.md § "Goal-directed only" carries the calibration rule.
# ---------------------------------------------------------------------------

# Any model weight this tool downloads lands under tools/, never in a library's
# default cache: a cluster home directory has a small quota.
RETROTAC_HF_HOME = TOOLS / "hf-cache"

# Everything goes over in one subprocess call. Loading the checkpoint costs
# about 6 s against 0.05 s to score a molecule, so chunking here would pay that
# load per chunk: at 10,000 molecules in chunks of 256 it would be forty model
# loads, four minutes of pure startup. Chemprop batches internally (64 at a
# time), so a single call is already memory-bounded.
#
# Chemprop prints "Dropping last batch of size 1 to avoid issues with batch
# normalization" when a trailing batch holds one molecule. That is a training
# dataloader message: verified at n = 1, 65, 129 and 300 that `predict` still
# returns one row per input. The length check below would catch it regardless.


_SCORE_SCRIPT = """
import json, sys, os
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")
from retrotac.models.ensemble import RetroTAC

payload = json.load(sys.stdin)
model = RetroTAC.from_pretrained(
    payload["repo_id"], revision=payload["revision"], device="cpu"
)
# `return_details=False` returns a 1-D array of the Caruana-weighted mean,
# one entry per input, per RetroTAC.predict's documented contract. The old
# single-GNN path indexed [:, 0] because CheMeleonRegressor returns one
# column per target; the ensemble reduces over members and does not.
preds = model.predict(payload["smiles"])
# Not clipped, deliberately: see this module's docstring.
out = [None if v != v else float(v) for v in preds]
print(json.dumps(out))
"""


def _run_retrotac(smiles: list) -> list:
    """Score `smiles` in RetroTAC's own interpreter, preserving order."""
    if not RETROTAC_PYTHON.exists():
        raise MissingInput(
            f"RetroTAC is not installed: no interpreter at {RETROTAC_PYTHON}. "
            "Run `bash tools/install.sh`."
        )
    # No local checkpoint to check for: the members come from the Hub and
    # `from_pretrained` raises if they cannot be resolved. A first call on a
    # cold cache downloads about 1.5 GB into RETROTAC_HF_HOME, which on a
    # compute node with no outbound network is the failure to expect here --
    # warm the cache on the login node, then set HF_HUB_OFFLINE=1.

    # Extend the environment rather than replace it. Replacing it drops
    # LD_LIBRARY_PATH, which on Linux is how Lmod- and conda-provided shared
    # objects are found, and HOME, which breaks `~` resolution inside RDKit and
    # HuggingFace. Only HF_HOME is overridden, to pin any download under tools/.
    env = dict(os.environ)
    env["HF_HOME"] = str(RETROTAC_HF_HOME)

    result = subprocess.run(
        [str(RETROTAC_PYTHON), "-c", _SCORE_SCRIPT],
        input=json.dumps(
            {
                "repo_id": RETROTAC_HF_REPO,
                "revision": RETROTAC_HF_REVISION,
                "smiles": smiles,
            }
        ),
        capture_output=True,
        text=True,
        # cwd matters: RetroTAC resolves its own relative paths from here.
        cwd=str(RETROTAC_ROOT),
        env=env,
    )
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-8:])
        raise MissingInput(
            f"RetroTAC failed to score {len(smiles)} molecules "
            f"(exit {result.returncode}):\n{tail}"
        )
    try:
        scores = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as error:
        raise MissingInput(
            f"RetroTAC produced output this module could not read: {error}"
        ) from None

    if len(scores) != len(smiles):
        raise MissingInput(
            f"RetroTAC returned {len(scores)} scores for {len(smiles)} molecules; "
            "the two must line up by position."
        )
    return scores


def retrotac_scores(smiles: list) -> list:
    """
    RetroTAC score for each input SMILES, in order, None where it has none.

    Raises `MissingInput` when the tool or its checkpoint is absent, so the
    caller records a reason rather than a bare null.
    """
    wanted = [(i, s) for i, s in enumerate(smiles) if s]
    out: list = [None] * len(smiles)
    if not wanted:
        return out
    for (i, _), value in zip(wanted, _run_retrotac([s for _, s in wanted])):
        out[i] = value
    return out


def compute_retrotac_metrics(unique_valid_smiles: list) -> tuple:
    """
    (`retrotac_mean`/`retrotac_median`, score per molecule).

    The aggregate uses the same denominator as `sa_score_mean`, so the two read
    side by side: this reports whole-molecule synthesizability for bifunctional
    molecules, SA score reports it for everything else, and both are kept
    rather than one overwriting the other.

    The per-molecule dict is returned as well so the goal-directed quality gate
    can reuse these scores instead of paying for a second pass.
    """
    per_molecule = {
        smi: value
        for smi, value in zip(unique_valid_smiles, retrotac_scores(unique_valid_smiles))
        if value is not None
    }
    if not per_molecule:
        return {"retrotac_mean": None, "retrotac_median": None}, {}
    values = list(per_molecule.values())
    return (
        {
            "retrotac_mean": float(np.mean(values)),
            "retrotac_median": float(np.median(values)),
        },
        per_molecule,
    )
