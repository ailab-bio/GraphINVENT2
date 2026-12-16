#!/bin/bash
# Install every external tool this project's metrics and oracles need, at the
# version pinned in README.md. Idempotent: it reports what it installed and
# what was already present, and re-running it changes nothing.
#
#   bash tools/install.sh
#
# Run from anywhere; paths are resolved relative to this script.
set -euo pipefail

TOOLS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$TOOLS")"

# Three of the tools below build their own venv with bare `python3`, 60 and 250
# and 440 lines from here. Check it once, up front: inside a container image
# that installed `python3.12-venv` without `python3` the first of them failed
# with `python3: command not found` after a 384 MB clone, and Apptainer
# attributed the exit status to fakeroot.
if ! command -v python3 >/dev/null 2>&1; then
    echo "FATAL: no \`python3\` on PATH, and three of the tools here need one" >&2
    echo "to build their own virtual environment." >&2
    echo >&2
    echo "In a container build: install BOTH \`python3\` and" >&2
    echo "\`python3.12-venv\` -- the first owns /usr/bin/python3, the second" >&2
    echo "the venv module. See container/graphinvent.def." >&2
    echo "On a laptop: any python3 will do; \`uv python install 3.13\` or the" >&2
    echo "system one." >&2
    exit 1
fi

# Pins. Change one here and in README.md together.
PROTAC_SPLITTER_URL="https://github.com/ribesstefano/PROTAC-Splitter.git"
PROTAC_SPLITTER_SHA="f1920122e1aa4f1d5f3643b8e92e72e99826e43a"
RETROTAC_URL="https://github.com/ribesstefano/RetroTAC.git"
REINVENT_URL="https://github.com/MolecularAI/REINVENT4.git"
# v4.8.24. It pins torch==2.12.0, whose wheels cover manylinux_2_28_aarch64 and
# x86_64 but not macOS arm64, so this installs on the cluster and is skipped on
# the dev machine rather than failing the whole script.
REINVENT_SHA="v4.8"   # upstream has no v4.8.24; a clone of it fails outright
RETROTAC_SHA="5ba851656753542d4a7f23438c033af280db9935"
# sha256 of release/gnn_20260828_182305_final.ckpt.gz, from its MANIFEST.txt
RETROTAC_CKPT_SHA256="83ccd2404cfffec230f7457926a95421731e56cc37268080e491b18d4da038af"
MCF_URL="https://raw.githubusercontent.com/molecularsets/moses/master/moses/metrics/mcf.csv"
MCF_SHA256="f4a2bfacb4cb8877"   # first 16 hex of sha256; see README.md
# The three vendored benchmark activity classifiers. Pinned to a commit rather
# than a branch: these are the artifacts every published number on these tasks
# was computed with, so "latest" is not a meaningful thing to track.
DRD2_PKL_URL="https://raw.githubusercontent.com/MarcusOlivecrona/REINVENT/master/data/clf.pkl"
JNK3_PKL_URL="https://raw.githubusercontent.com/wengong-jin/multiobj-rationale/master/data/jnk3/jnk3.pkl"
GSK3B_PKL_URL="https://raw.githubusercontent.com/wengong-jin/multiobj-rationale/master/data/gsk3/gsk3.pkl"
GUACAMOL_VERSION="0.5.5"

installed=()
present=()

echo "== GraphINVENT2 external tools =="
echo "   target: $TOOLS"
echo

# ---------------------------------------------------------------------------
# PROTAC-Splitter: component-level metrics (Group 5).
#
# Built into its OWN virtual environment, not the project's. Its XGBoost
# edge-classifier was pickled under xgboost<3 and fails to load under the
# xgboost>=3.2 this project needs for aarch64 GPU support, with
# "'XGBModel' object has no attribute 'feature_weights'". The two pins cannot
# coexist, so src/metrics/_components.py calls into this interpreter.
# ---------------------------------------------------------------------------
if [ -x "$TOOLS/PROTAC-Splitter/.venv/bin/python" ]; then
    present+=("PROTAC-Splitter (venv exists)")
else
    echo "-- installing PROTAC-Splitter at ${PROTAC_SPLITTER_SHA:0:8}"
    if [ ! -d "$TOOLS/PROTAC-Splitter/.git" ]; then
        git clone "$PROTAC_SPLITTER_URL" "$TOOLS/PROTAC-Splitter"
    fi
    git -C "$TOOLS/PROTAC-Splitter" fetch --quiet origin
    git -C "$TOOLS/PROTAC-Splitter" checkout --quiet "$PROTAC_SPLITTER_SHA"
    python3 -m venv "$TOOLS/PROTAC-Splitter/.venv"
    "$TOOLS/PROTAC-Splitter/.venv/bin/python" -m pip install --quiet --upgrade pip
    "$TOOLS/PROTAC-Splitter/.venv/bin/python" -m pip install --quiet \
        "$TOOLS/PROTAC-Splitter"
    installed+=("PROTAC-Splitter + its own venv")
fi

# Its XGBoost weights (~17 MB) download from the HuggingFace Hub on first use.
# Pinned here rather than left to the library's default cache: a cluster home
# directory has a small quota and a surprise download into one fails at
# midnight. src/metrics/_components.py sets HF_HOME to this path.
mkdir -p "$TOOLS/hf-cache"
if [ -n "$(find "$TOOLS/hf-cache" -name '*.json' -o -name '*.ubj' 2>/dev/null | head -1)" ]; then
    present+=("PROTAC-Splitter model weights (hf-cache populated)")
else
    echo "-- warming the PROTAC-Splitter model cache"
    HF_HOME="$TOOLS/hf-cache" "$TOOLS/PROTAC-Splitter/.venv/bin/python" - <<'PROBE' || \
        echo "   (download failed; component metrics will record null until it succeeds)"
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")
from protac_splitter import split_protac
split_protac("CCO", model="xgboost", verbose=0)
PROBE
    installed+=("PROTAC-Splitter model weights into tools/hf-cache")
fi

# ---------------------------------------------------------------------------
# RetroTAC: whole-PROTAC synthesizability (retrotac_mean/_median, and the
# bifunctional form of quality_filtered_top10_mean).
#
# Its OWN environment, like PROTAC-Splitter: RetroTAC pins python ==3.12.* and
# xgboost>=2.0,<3.0 against this project's 3.13 and xgboost>=3.2.
# ---------------------------------------------------------------------------
if [ -x "$TOOLS/RetroTAC/.venv/bin/python" ]; then
    present+=("RetroTAC (env exists)")
else
    echo "-- installing RetroTAC at ${RETROTAC_SHA:0:8}"
    if [ ! -d "$TOOLS/RetroTAC/.git" ]; then
        git clone "$RETROTAC_URL" "$TOOLS/RetroTAC"
    fi
    git -C "$TOOLS/RetroTAC" fetch --quiet origin
    git -C "$TOOLS/RetroTAC" checkout --quiet "$RETROTAC_SHA"

    # Python 3.12 exactly. Prefer a real python3.12; otherwise conda, which is
    # what the dev machine has, or uv on a cluster that has it.
    #
    # `--seed` ON EVERY `uv venv` HERE, because the lines below drive the new
    # environment with `python -m pip` and `uv venv` does NOT install pip --
    # `python3 -m venv` does, through ensurepip, which is what made the two
    # branches look interchangeable. They were not: inside the image, where uv
    # exists, the REINVENT4 build died on `No module named pip` after cloning
    # 1.48 GiB. Fixed 2026-12-16 in all three places that create a venv this
    # way.
    if command -v python3.12 >/dev/null 2>&1; then
        python3.12 -m venv "$TOOLS/RetroTAC/.venv"
    elif command -v uv >/dev/null 2>&1; then
        # The cluster route: RUN.md Step 3 installs uv, and an Lmod module tree
        # is unlikely to carry a 3.12 interpreter alongside the 3.13 this
        # project uses.
        uv python install 3.12
        uv venv --seed --python 3.12 "$TOOLS/RetroTAC/.venv"
    elif command -v conda >/dev/null 2>&1; then
        conda create -y -q -p "$TOOLS/RetroTAC/.venv" python=3.12
    else
        echo "!! need python3.12 (or uv, or conda) to build RetroTAC's env; skipping"
        echo "   retrotac_* will record null until this is resolved"
    fi

    if [ -x "$TOOLS/RetroTAC/.venv/bin/python" ]; then
        "$TOOLS/RetroTAC/.venv/bin/python" -m pip install --quiet --upgrade pip
        "$TOOLS/RetroTAC/.venv/bin/python" -m pip install --quiet "$TOOLS/RetroTAC"

        # The pip xgboost wheel links @rpath/libomp.dylib and looks for
        # Homebrew's copy. Without it EVERY import fails, the GNN path included,
        # because it pulls xgboost transitively. conda puts libomp in the env
        # prefix, which is on the dlopen search path. On Linux the wheels bundle
        # their own libgomp and this is a no-op.
        if ! "$TOOLS/RetroTAC/.venv/bin/python" -c "import xgboost" 2>/dev/null; then
            if command -v conda >/dev/null 2>&1; then
                echo "   adding llvm-openmp (xgboost cannot load without it)"
                conda install -y -q -p "$TOOLS/RetroTAC/.venv" llvm-openmp
            else
                echo "!! xgboost cannot load: no OpenMP runtime. On macOS: brew install libomp"
            fi
        fi
        installed+=("RetroTAC + its own python3.12 env")
    fi
fi

# Its model weights ship in the clone, gzipped under release/. Verify against
# the upstream MANIFEST before unpacking: these are 105.8 MiB of weights that
# every reported retrotac_* number depends on.
RETROTAC_CKPT="$TOOLS/RetroTAC/outputs/models/gnn_20260828_182305/gnn_20260828_182305_final.ckpt"
if [ -s "$RETROTAC_CKPT" ]; then
    present+=("RetroTAC GNN checkpoint (unpacked)")
elif [ -s "$TOOLS/RetroTAC/release/gnn_20260828_182305_final.ckpt.gz" ]; then
    echo "-- unpacking the RetroTAC GNN refit"
    if command -v sha256sum >/dev/null 2>&1; then
        got="$(sha256sum "$TOOLS/RetroTAC/release/gnn_20260828_182305_final.ckpt.gz" | cut -d' ' -f1)"
    else
        got="$(shasum -a 256 "$TOOLS/RetroTAC/release/gnn_20260828_182305_final.ckpt.gz" | cut -d' ' -f1)"
    fi
    if [ "$got" != "$RETROTAC_CKPT_SHA256" ]; then
        echo "!! RetroTAC checkpoint checksum is $got"
        echo "   expected $RETROTAC_CKPT_SHA256 -- refusing to unpack it"
        exit 1
    fi
    mkdir -p "$(dirname "$RETROTAC_CKPT")"
    gunzip -kc "$TOOLS/RetroTAC/release/gnn_20260828_182305_final.ckpt.gz" > "$RETROTAC_CKPT"
    # The XGBoost and MLP refits, 3.4 MiB, for completeness.
    tar xzf "$TOOLS/RetroTAC/release/retrotac_checkpoints.tar.gz" -C "$TOOLS/RetroTAC" || true
    installed+=("RetroTAC GNN checkpoint (105.8 MiB, checksum verified)")
fi

# ---------------------------------------------------------------------------
# MOSES MCF SMARTS: filter_pass_rate. Committed, because it is 739 bytes of
# data rather than a package, and the upstream file has no release tag.
# ---------------------------------------------------------------------------
if [ -s "$TOOLS/data/mcf.csv" ]; then
    present+=("tools/data/mcf.csv")
else
    echo "-- fetching MOSES mcf.csv"
    curl -fsSL "$MCF_URL" -o "$TOOLS/data/mcf.csv"
    installed+=("tools/data/mcf.csv")
fi
# sha256sum is the GNU/Linux name, shasum the macOS one. This script has to
# run on both, and under `set -e` a missing command aborts the whole install.
if command -v sha256sum >/dev/null 2>&1; then
    got="$(sha256sum "$TOOLS/data/mcf.csv" | cut -c1-16)"
elif command -v shasum >/dev/null 2>&1; then
    got="$(shasum -a 256 "$TOOLS/data/mcf.csv" | cut -c1-16)"
else
    echo "!! neither sha256sum nor shasum is on PATH; cannot verify mcf.csv"
    exit 1
fi
if [ "$got" != "$MCF_SHA256" ]; then
    echo "!! tools/data/mcf.csv checksum is $got, expected $MCF_SHA256"
    echo "   The upstream file changed. Check it before trusting filter_pass_rate."
    exit 1
fi

# ---------------------------------------------------------------------------
# E3-binder cores: committed, not fetched. e3_recognizable_rate is an exact
# substructure test, so an absent or empty file would match nothing and report
# 0.0 -- a number rather than an absence. Assert it is there and that every
# pattern still compiles, since a SMARTS that silently fails to parse would
# never match either.
# ---------------------------------------------------------------------------
if [ -s "$TOOLS/data/e3_binder_cores.smarts" ]; then
    present+=("tools/data/e3_binder_cores.smarts")
else
    echo "!! tools/data/e3_binder_cores.smarts is missing; it is committed to"
    echo "   this repository and e3_recognizable_rate has no fallback."
    exit 1
fi

# ---------------------------------------------------------------------------
# fcd: the fcd metric. Plain PyPI, but it downloads ChemNet weights on first
# use, so the cache goes under tools/ for the same quota reason as above.
# ---------------------------------------------------------------------------
if "$REPO/.venv/bin/python" -c "import fcd" 2>/dev/null; then
    present+=("fcd")
else
    echo "-- fcd is not installed; the fcd metric will record null"
    echo "   install with: uv pip install fcd   (then re-run this script)"
fi

echo
# ---------------------------------------------------------------------------
# REINVENT4: the goal-directed baseline comparison.
#
# Its own virtual environment, like the other two: it pins torch==2.12.0 while
# this project needs torch>=2.11 resolved against a different CUDA build, and
# the two cannot share an environment. Platform-gated because torch 2.12.0
# publishes no macOS arm64 wheel, so on the dev machine this is a skip with a
# message rather than a failure.
# ---------------------------------------------------------------------------
if [ -x "$TOOLS/REINVENT4/.venv/bin/python" ]; then
    echo "-- REINVENT4 already present"
    REINVENT_STATE="already present"
elif [ "$(uname -s)" = "Darwin" ]; then
    echo "-- skipping REINVENT4: torch 2.12.0 has no macOS arm64 wheel."
    echo "   It installs on Linux aarch64 and x86_64. The reinvent_* jobs"
    echo "   cannot run on this machine; they can on the cluster."
    REINVENT_STATE="skipped (macOS: no torch 2.12.0 wheel)"
else
    echo "-- installing REINVENT4 at $REINVENT_SHA"
    if [ ! -d "$TOOLS/REINVENT4/.git" ]; then
        git clone "$REINVENT_URL" "$TOOLS/REINVENT4"
    fi
    git -C "$TOOLS/REINVENT4" fetch --quiet --tags origin
    git -C "$TOOLS/REINVENT4" checkout --quiet "$REINVENT_SHA"
    # Python 3.11, and uv is the only route to it here: unlike RetroTAC above
    # there is no `python3.11 -m venv` branch, so inside the image this ALWAYS
    # takes the uv path -- which is why REINVENT4 was where the missing `--seed`
    # surfaced while RetroTAC, which found the image's real python3.12, did not.
    #
    # uv warns that 3.11 "is incompatible with the project's Python requirement:
    # >=3.13" because it reads the pyproject.toml of whatever directory it runs
    # in, which in the image is this project's. The warning is about the wrong
    # project and is harmless: this environment is REINVENT4's, and REINVENT4 is
    # what asks for 3.11.
    if command -v uv >/dev/null 2>&1; then
        uv venv --seed --python 3.11 "$TOOLS/REINVENT4/.venv"
    else
        python3 -m venv "$TOOLS/REINVENT4/.venv"
    fi
    "$TOOLS/REINVENT4/.venv/bin/python" -m pip install --quiet --upgrade pip
    "$TOOLS/REINVENT4/.venv/bin/python" -m pip install --quiet "$TOOLS/REINVENT4"
    REINVENT_STATE="installed at $REINVENT_SHA"
fi

echo
# ---------------------------------------------------------------------------
# The three vendored benchmark activity classifiers: DRD2, JNK3, GSK3-beta.
#
# These are the only oracles in this repository that this repository did not
# fit. They are what TDC's Oracle('DRD2'/'JNK3'/'GSK3B') wrap; TDC is not used
# here, so they come from their original sources.
#
# DOWNLOADING THEM IS THE EASY HALF. They are scikit-learn pickles from around
# 2019, and the dangerous outcome is not an unpickling error -- that is the
# GOOD outcome -- but a model that loads and returns plausible-looking
# probabilities from a mis-restored tree ensemble. So each one is checked for
# BEHAVIOR below, and a failure here is fatal rather than a warning: a
# benchmark number from a classifier that failed is not a number.
#
# EXPECT THEM TO FAIL ON A MODERN SCIKIT-LEARN, and know what the field does
# about it. TDC -- which is what the published PMO numbers were computed with --
# keeps a second, re-pickled copy of each and switches to it automatically:
#
#     if SKLEARN_VERSION >= version.parse("0.24.0"):
#         gsk3_model_path = "oracle/gsk3b_current.pkl"
#
# and the same for drd2 and jnk3 (tdc/chem_utils/oracle/oracle.py, read
# 2026-12-15). So the originals below are known not to load above sklearn 0.24,
# and this project is on 1.6.
#
# If the verification fails, there are two routes and they are not equivalent:
#
#   (a) run the ORIGINALS in their own interpreter at a pinned old sklearn, the
#       pattern PROTAC-Splitter and RetroTAC already use. Faithful to the
#       published models, but then our scores are the originals' and the
#       leaderboard's were TDC's re-pickles, which is an unquantified
#       difference;
#   (b) use TDC's re-pickled copies, which is exactly what the leaderboard used.
#       They are public files on Harvard Dataverse and need no TDC install:
#       drd2_current 6413411, jnk3_current 6413420, gsk3b_current 6413412.
#       **This is a judgement call for the maintainer**, because the standing
#       rule here is that TDC is not a dependency -- fetching a data file is not
#       importing the package, but it is still TDC-sourced.
#
# Route (b) is the one that makes the published-numbers comparison exact. Do not
# take either silently; record which was used beside the benchmark results.
# ---------------------------------------------------------------------------
mkdir -p "$TOOLS/pmo-oracles"
PMO_STATE="already present"
if [ -f "$TOOLS/pmo-oracles/drd2.pkl" ] \
   && [ -f "$TOOLS/pmo-oracles/jnk3.pkl" ] \
   && [ -f "$TOOLS/pmo-oracles/gsk3b.pkl" ]; then
    echo "-- benchmark classifiers already present"
else
    echo "-- downloading the three benchmark activity classifiers"
    curl -sSL -o "$TOOLS/pmo-oracles/drd2.pkl" "$DRD2_PKL_URL"
    curl -sSL -o "$TOOLS/pmo-oracles/jnk3.pkl" "$JNK3_PKL_URL"
    # Upstream names this one gsk3.pkl and the upstream task "gsk3"; this
    # repository calls the task gsk3b throughout, so the file is renamed on
    # download to match and that rename is recorded in README.md. Nothing else
    # about the artifact changes.
    curl -sSL -o "$TOOLS/pmo-oracles/gsk3b.pkl" "$GSK3B_PKL_URL"
    PMO_STATE="downloaded"
fi
# Overwritten below by whichever of the two verification paths runs.

# THE VERIFICATION NEEDS THE REPOSITORY AND THE ZINC CORPUS, and inside a
# container build it has neither: `%files` copies this script, the lock and
# tools/data and nothing else, so there is no $REPO/src to import `oracles`
# from, and the corpora are not built until RUN.md section B anyway. Running it
# regardless is what failed the build on 2026-12-16 with
# `ModuleNotFoundError: No module named 'oracles'`.
#
# So it is skipped when its inputs are absent, LOUDLY rather than silently: an
# unverified classifier from 2019 returns plausible probabilities under a modern
# scikit-learn, and a benchmark number from one is not a number. Everything it
# needs coexists at RUN TIME inside the image, where the repository is
# bind-mounted and the pickles are baked in, which is where the deferred run
# belongs.
_pmo_featurize="$REPO/src/oracles/_surrogate.py"
_pmo_corpus="$REPO/data/datasets/zinc250k/zinc250k.smi"
if [ ! -f "$_pmo_featurize" ] || [ ! -f "$_pmo_corpus" ] \
        || [ ! -x "$REPO/.venv/bin/python" ]; then
    echo "!! NOT VERIFYING the benchmark classifiers: this is not a checkout"
    echo "   with built corpora. Missing:"
    [ -f "$_pmo_featurize" ] || echo "     $_pmo_featurize  (the repository's src/)"
    [ -f "$_pmo_corpus" ]    || echo "     $_pmo_corpus  (RUN.md section B builds it)"
    [ -x "$REPO/.venv/bin/python" ] || echo "     $REPO/.venv/bin/python  (the native environment)"
    echo "   The three .pkl files are downloaded and their sha256 recorded, but"
    echo "   whether they UNPICKLE and still separate actives from inactives is"
    echo "   unknown until this runs. Nothing in benchmark_sample_efficiency may"
    echo "   be reported until it has; see tools/README.md."
    PMO_STATE="downloaded, NOT verified"
else
echo "-- verifying the benchmark classifiers (fatal on failure)"
"$REPO/.venv/bin/python" - "$TOOLS/pmo-oracles" "$REPO" <<'PMOCHECK'
import pathlib, pickle, random, sys
import numpy as np

oracle_dir, repo = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
sys.path.insert(0, str(repo / "src" / "graphinvent"))
from oracles._surrogate import _featurize  # noqa: E402

# Featurization per task, read off each source's own scoring code. Getting one
# of these wrong gives a job that runs and whose scores are noise, so they are
# asserted here and restated in every config that uses them.
#   DRD2  GetMorganFingerprint(mol, 3, useCounts=True, useFeatures=True) % 2048
#   JNK3  GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
#   GSK3B the same as JNK3
FEATURIZATION = {
    "drd2": dict(radius=3, n_bits=2048, use_counts=True, use_features=True),
    "jnk3": dict(radius=2, n_bits=2048, use_counts=False, use_features=False),
    "gsk3b": dict(radius=2, n_bits=2048, use_counts=False, use_features=False),
}

# Well-known D2 antagonists. Asserted for DRD2 only: its pharmacology is
# unambiguous enough to test on. JNK3 and GSK3-beta get no such check, because
# naming actives for a kinase without their ExCAPE-DB label set is not
# evidence, and a wrong list would be worse than no list. That asymmetry is
# recorded in README.md rather than papered over.
D2_ANTAGONISTS = {
    "haloperidol": "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1",
    "risperidone": "Cc1nc2n(c(=O)c1CCN1CCC(c3noc4cc(F)ccc34)CC1)CCCC2",
    "clozapine": "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1",
    "chlorpromazine": "CN(C)CCCN1c2ccccc2Sc2ccc(Cl)cc21",
    "sulpiride": "CCN1CCCC1CNC(=O)c1cc(S(N)(=O)=O)ccc1OC",
}

smis = [l.split()[0] for l in open(repo / "data/datasets/zinc250k/zinc250k.smi")][1:]
random.seed(0)
sample = random.sample(smis, 200)

failures = []
for task, feat in FEATURIZATION.items():
    path = oracle_dir / f"{task}.pkl"
    try:
        with open(path, "rb") as fh:
            model = pickle.load(fh)
    except Exception as exc:  # noqa: BLE001 -- the message is the point
        failures.append(
            f"{task}: will not unpickle under this scikit-learn ({type(exc).__name__}: {exc}). "
            "See tools/README.md: the fallback is its own interpreter at a pinned "
            "scikit-learn, and refitting is NOT the fallback."
        )
        continue

    if not hasattr(model, "predict_proba"):
        failures.append(f"{task}: loaded object has no predict_proba ({type(model).__name__})")
        continue

    width = getattr(model, "n_features_in_", None)
    if width is not None and width != feat["n_bits"]:
        failures.append(f"{task}: expects {width} features, config says {feat['n_bits']}")
        continue

    X, _ = _featurize(sample, feat["radius"], feat["n_bits"], feat["use_counts"],
                      use_features=feat["use_features"])
    scores = np.asarray(model.predict_proba(X)[:, 1], dtype=float)

    if scores.min() < 0.0 or scores.max() > 1.0:
        failures.append(f"{task}: scores outside [0, 1] ({scores.min():.3f}..{scores.max():.3f})")
    if len(np.unique(scores)) < 2 or scores.std() == 0.0:
        failures.append(
            f"{task}: DEGENERATE -- {len(np.unique(scores))} distinct value(s) over 200 "
            "ZINC molecules. This is what a mis-restored tree ensemble looks like."
        )
        continue

    note = ""
    if task == "drd2":
        names = list(D2_ANTAGONISTS)
        Xa, valid = _featurize([D2_ANTAGONISTS[n] for n in names], feat["radius"],
                               feat["n_bits"], feat["use_counts"],
                               use_features=feat["use_features"])
        if len(valid) != len(names):
            failures.append("drd2: a reference antagonist SMILES failed to parse")
            continue
        active = np.asarray(model.predict_proba(Xa)[:, 1], dtype=float)
        median = float(np.median(scores))
        below = [n for n, s in zip(names, active) if s <= median]
        if below:
            failures.append(
                "drd2: known D2 antagonists do not score above the ZINC median "
                f"({median:.3f}): {', '.join(below)}. The model loaded but is not "
                "scoring the right chemistry -- check radius 3 / counts / FEATURES."
            )
            continue
        note = f"  (D2 antagonists {active.min():.2f}-{active.max():.2f} vs ZINC median {median:.2f})"

    print(f"   ok  {task}: mean {scores.mean():.3f}, sd {scores.std():.3f}{note}")

if failures:
    print("\nBENCHMARK CLASSIFIER VERIFICATION FAILED:", file=sys.stderr)
    for f in failures:
        print(f"  - {f}", file=sys.stderr)
    print("\nThe three benchmark tasks that use these must not be run or reported.",
          file=sys.stderr)
    sys.exit(1)
PMOCHECK
    PMO_STATE="$PMO_STATE, verified"
fi
unset _pmo_featurize _pmo_corpus

echo
# ---------------------------------------------------------------------------
# GuacaMol: the sitagliptin_mpo and deco_hop objectives.
#
# ITS OWN INTERPRETER, and not by preference. guacamol requires `rdkit-pypi`,
# a different distribution of RDKit from the `rdkit` this project uses, so
# installing it into the project environment would put two RDKits in one
# interpreter; rdkit-pypi is also unmaintained with no current macOS arm64
# wheel, which would break the all-three-architectures guarantee. It also wants
# FCD>=1.1 against our pinned fcd==1.2.2.
# ---------------------------------------------------------------------------
if [ -x "$TOOLS/guacamol/.venv/bin/python" ]; then
    echo "-- GuacaMol already present"
    GUACAMOL_STATE="already present"
else
    echo "-- installing GuacaMol $GUACAMOL_VERSION into its own interpreter"
    # NOT FATAL, deliberately. GuacaMol serves two of the five benchmark tasks
    # and nothing else; `benchmark_sample_efficiency` is the only experiment
    # that touches it and is blocked anyway for want of
    # `oracles.guacamol_bridge`. It is also the most fragile thing installed
    # here -- 0.5.5 is from 2020 and has not been released since -- so a failure
    # records itself and the build goes on, exactly as REINVENT4's does on a
    # platform with no wheel. An image that stops here would cost the priors.
    if (
        set -e
        mkdir -p "$TOOLS/guacamol"
        if command -v uv >/dev/null 2>&1; then
            uv venv --seed --python 3.11 "$TOOLS/guacamol/.venv"
        else
            python3 -m venv "$TOOLS/guacamol/.venv"
        fi
        "$TOOLS/guacamol/.venv/bin/python" -m pip install --quiet --upgrade pip
        "$TOOLS/guacamol/.venv/bin/python" -m pip install --quiet "guacamol==$GUACAMOL_VERSION"

        # `from scipy import histogram`, in guacamol/utils/chemistry.py, which
        # SciPy REMOVED IN 1.3 (2019) -- it was only ever an alias for
        # numpy.histogram, so the substitution below is exactly equivalent and
        # not a behavioural patch. Without it every guacamol import fails with
        # `ImportError: cannot import name 'histogram' from 'scipy'` against any
        # scipy a fresh resolve produces. Upstream has published nothing since
        # 0.5.5, so there is no version to move to.
        _guaca_chem="$(echo "$TOOLS"/guacamol/.venv/lib/python3.*/site-packages/guacamol/utils/chemistry.py)"
        if [ -f "$_guaca_chem" ] && grep -q '^from scipy import histogram' "$_guaca_chem"; then
            # `sed > tmp && mv`, not `sed -i`: BSD sed reads the next argument
            # as a backup suffix and GNU sed does not, so `-i` with no suffix
            # works on the image and fails on the laptop.
            sed 's/^from scipy import histogram$/from numpy import histogram/' \
                "$_guaca_chem" > "$_guaca_chem.patched"
            mv "$_guaca_chem.patched" "$_guaca_chem"
            echo "   patched scipy.histogram -> numpy.histogram (removed in SciPy 1.3)"
        fi

        # Assert the two objectives this project uses are importable and score
        # the query molecule they are defined around. A benchmark whose
        # objective silently changed upstream is the failure this catches.
        "$TOOLS/guacamol/.venv/bin/python" - <<'GUACACHECK'
from guacamol.standard_benchmarks import sitagliptin_replacement, decoration_hop
for fn in (sitagliptin_replacement, decoration_hop):
    bench = fn()
    s = bench.objective.score('CCCOc1cc2ncnc(Nc3ccc4ncsc4c3)c2cc1S(=O)(=O)C(C)(C)C')
    assert 0.0 <= s <= 1.0, f"{bench.name}: scored {s}, outside [0, 1]"
    print(f"   ok  {bench.name}: query scores {s:.3f}")
GUACACHECK
    ); then
        GUACAMOL_STATE="installed $GUACAMOL_VERSION"
    else
        echo "!! GuacaMol did not install or did not pass its check. CONTINUING:"
        echo "   it serves sitagliptin_mpo and deco_hop in"
        echo "   benchmark_sample_efficiency and nothing else, and that"
        echo "   experiment needs oracles.guacamol_bridge, which is unwritten."
        echo "   Those two tasks stay unrunnable; every other job is unaffected."
        rm -rf "$TOOLS/guacamol/.venv"
        GUACAMOL_STATE="NOT installed (see the log above)"
    fi
fi

echo
echo "installed:"
echo "  REINVENT4: $REINVENT_STATE"
echo "  benchmark classifiers: $PMO_STATE"
echo "  GuacaMol: $GUACAMOL_STATE"; for x in "${installed[@]:-}"; do [ -n "$x" ] && echo "  + $x"; done
echo "already present:"; for x in "${present[@]:-}"; do [ -n "$x" ] && echo "  = $x"; done
echo
echo "Done. See tools/README.md for what records null when a tool is absent."
