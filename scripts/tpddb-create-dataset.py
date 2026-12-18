"""
Builds a GraphINVENT dataset of targeted protein degraders from TPDdb.

TPDdb (https://tpddb.idrblab.net) catalogues targeted protein degradation
agents: PROTACs, molecular glues, and lysosome-directed modalities.  It serves
its release as static tab-separated files, so a download is reproducible
without a browser, a login, or an API key.  See Qin et al., Nucleic Acids
Research 54(D1):D1683-D1691 (2026), doi:10.1093/nar/gkaf996.

Reproducibility is the reason this exists as a script rather than a one-off
download.  Each run records the source URL, the retrieval timestamp, and a
SHA-256 of every raw file in a ``PROVENANCE.json`` beside the dataset, so a
later run can be checked against an earlier one rather than assumed equal to
it.  Molecule selection is deterministic: candidates are sorted by heavy-atom
count and then by canonical SMILES, so ties break the same way on every run and
the same N molecules come out.

Selecting the *smallest* degraders is deliberate.  A PROTAC is a bivalent
molecule -- a target ligand and an E3-ligase ligand joined by a linker -- and
routinely has 60 to 120 heavy atoms, whereas the molecular glues in the same
database are conventional small molecules.  Since GraphINVENT allocates its
action-probability tensor as
``max_n_nodes x |atom types| x |charges| x |implicit H| x |bond types|``, and
the readout MLPs are sized from that, cost grows steeply with the largest
molecule in the set.  A small subset keeps preprocessing and training tractable
while still exercising real degrader chemistry.

Molecules are filtered to what the graph representation can encode: RDKit must
sanitize them, and they must be single-fragment, because the BFS/DFS traversal
that builds the decoding route cannot order a disconnected graph and will
reject salts and mixtures.

Usage:
    python scripts/tpddb-create-dataset.py \
        --modality both --n-molecules 10 --output data/datasets/tpddb_small/
"""

import argparse
import csv
import datetime
import hashlib
import importlib.util
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors

# The curated raw-string -> canonical-symbol resolver, loaded from the sibling
# script that owns it. Conditional classes and surrogate labels have to name the
# same molecules -- `CLAUDE.md` asserts that a target's "conditional class and
# its label set now mean the same thing" -- and they only do if both resolve
# through this one map. Matching the raw `Target Symbol` string instead dropped
# every alias spelling: measured on the committed PROTAC main table for the
# AR,BTK,EGFR panel, 298 rows that the map resolves to one of those three were
# discarded, 282 of them `AR-V7`, which is 6.2% of the AR class and a
# recognizable chemotype rather than a random slice of it.
# Loaded by path because the filename is not an identifier; the same pattern is
# in `scripts/render-sbatch.py`.
_LABELS_PATH = Path(__file__).resolve().parent / "tpddb-activity-labels.py"
_labels_spec = importlib.util.spec_from_file_location("_tpddb_labels", _LABELS_PATH)
_labels = importlib.util.module_from_spec(_labels_spec)
_labels_spec.loader.exec_module(_labels)

BASE_URL = "https://tpddb.idrblab.net/sites/files/tpd_download"

# TPDdb has no degrader-type column; the modality is implied by which file a
# record came from, so it is attached here at ingest.
SOURCE_FILES = {
    "protac": "PROTAC_main_table.txt",
    "glue": "MG_main_table.txt",
}

CITATION = (
    "Qin X, Zhang Y, Wang Y, et al. TPDdb: the comprehensive database of "
    "targeted protein degrader. Nucleic Acids Research 54(D1):D1683-D1691 "
    "(2026). doi:10.1093/nar/gkaf996"
)

# AutoTPD+, the second bioactivity source, merged with TPDdb rather than used
# instead of it. The two are largely DISJOINT: measured 2026-12-15, only 89 of
# AutoTPD+'s 400 curated glues were already in the TPDdb glue corpus, so the
# merge adds 313 molecules rather than deduplicating a near-copy.
#
# One row per ASSAY RECORD, so the same compound appears once per measurement;
# `curate` collapses them on canonical SMILES, which is also what removes the
# overlap with TPDdb. Downloaded by `scripts/download_data.py --source autotpd`.
AUTOTPD_FILES = {
    "protac": "AutoTPDplus-PROTAC.csv",
    "glue": "AutoTPDplus-MG.csv",
}

AUTOTPD_CITATION = (
    "Rao Y, Jalalypour F, Krishnan NMA, Mercado R. Agentic Literature "
    "Extraction Augments Targeted Protein Degradation Databases. "
    "arXiv:2605.11221. Data CC BY 4.0."
)


def parse_autotpd(path: Path, modality: str) -> Tuple[List[Dict[str, str]], int]:
    """
    Reads one AutoTPD+ CSV into the same record shape as `parse_table`.

    Returns the records and the number of rows carrying NO structure, which is
    large and has to be reported rather than silently dropped: measured
    2026-12-15, 196 of 869 glue rows (22.6%) and 2,370 of 6,929 PROTAC rows
    (34.2%) have an empty SMILES field. Those are assay measurements whose
    compound the extraction could not resolve to a structure. They are useful
    as labels keyed by name and useless for a generative corpus, so they are
    counted here and dropped.

    `Degradation_Target_Gene` is a gene symbol rather than TPDdb's free text,
    which is why it still has to go through `target_symbol_map.tsv`: the two
    sources spell the same protein differently and a conditional class has to
    mean one set of molecules.
    """
    if not path.exists():
        raise SystemExit(
            f"{path} does not exist.\n"
            "AutoTPD+ is fetched by `python scripts/download_data.py "
            "--source autotpd`. It is a LIVING monthly database, so re-pull it "
            "before building a corpus you intend to train on rather than "
            "reusing a cached copy."
        )
    records, no_structure = [], 0
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            smiles = (row.get("SMILES") or "").strip()
            if not smiles:
                no_structure += 1
                continue
            records.append(
                {
                    "smiles": smiles,
                    "tpd_id": (row.get("AutoTPD_ID") or "").strip(),
                    "modality": modality,
                    "target": (row.get("Degradation_Target_Gene") or "").strip(),
                }
            )
    return records, no_structure


def download(url: str, dest: Path) -> Tuple[bytes, str]:
    """
    Fetches *url* into *dest*, returning its bytes and their SHA-256.

    An existing file is reused rather than re-fetched, which keeps repeated runs
    cheap and offline-capable; delete the cache directory to force a refresh.
    """
    if dest.exists():
        raw = dest.read_bytes()
        print(f"  cached: {dest} ({len(raw)} bytes)", flush=True)
    else:
        print(f"  fetching {url}", flush=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            if response.status != 200:
                raise RuntimeError(f"{url} returned HTTP {response.status}")
            raw = response.read()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        print(f"  saved {len(raw)} bytes to {dest}", flush=True)
    return raw, hashlib.sha256(raw).hexdigest()


def parse_table(raw: bytes, modality: str) -> List[Dict[str, str]]:
    """
    Parses a TPDdb main table into records with SMILES, identifier, and modality.

    Column 4 is ``SMILES`` in every main table.  Molecular glues additionally
    carry a ``Subtype`` column separating degraders from stabilizers; only
    degraders are kept, since a stabilizer does not induce degradation.  A
    handful of rows have UniProt accessions leaked into that column, so the
    filter tests for the expected value rather than excluding the other one.
    """
    text = raw.decode("utf-8", errors="replace")
    lines = [ln for ln in text.split("\n") if ln.strip()]
    header = lines[0].split("\t")

    try:
        smiles_col = header.index("SMILES")
    except ValueError as exc:
        raise RuntimeError(
            f"No 'SMILES' column in TPDdb table; header was {header}"
        ) from exc
    id_col = header.index("TPD ID") if "TPD ID" in header else 0
    subtype_col = header.index("Subtype") if "Subtype" in header else None
    target_col = header.index("Target Symbol") if "Target Symbol" in header else None

    records = []
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) <= smiles_col:
            continue
        smiles = parts[smiles_col].strip()
        if not smiles:
            continue
        if subtype_col is not None and len(parts) > subtype_col:
            if parts[subtype_col].strip() != "Degrader":
                continue
        records.append(
            {
                "smiles": smiles,
                "tpd_id": parts[id_col].strip() if len(parts) > id_col else "",
                "modality": modality,
                "target": (
                    parts[target_col].strip()
                    if target_col is not None and len(parts) > target_col
                    else ""
                ),
            }
        )
    return records


def parse_enumerated(path: Path) -> Tuple[List[Dict[str, str]], int]:
    """
    Reads the PROTAC-Splitter enumerated recombinant library out of its Zenodo
    archive, without extracting the archive to disk.

    This is the ~1.3M-molecule synthetic library built by recombining the
    warheads, linkers and E3 binders of 492 decomposed TPDdb degraders. Until
    2026-12-15 it was a corpus of its own and the PROTAC prior trained on it;
    it is now merged into the single PROTAC task corpus, which the one transfer
    stage trains on. `curate`'s canonical-SMILES deduplication is what resolves
    the overlap with the real degraders -- the generator already drops any
    recombination identical to a real one, so the overlap is expected to be
    nil, and the dedup is what makes that a measurement rather than a promise.

    The archive is a zip of CSVs; the column is `PROTAC SMILES`. Rows are
    streamed rather than loaded, because the extracted table is several hundred
    megabytes and nothing here needs more than one column of it.
    """
    if not path.exists():
        raise SystemExit(
            f"{path} does not exist.\n"
            "The enumerated library is fetched by `python scripts/download_data.py "
            "--source protac_splitter`, a 223.6 MB Zenodo archive. Build the "
            "PROTAC corpus without --enumerated-zip to get the real degraders "
            "alone, which is a valid corpus and 23,276 molecules rather than "
            "1.3M."
        )

    records: List[Dict[str, str]] = []
    no_structure = 0
    with zipfile.ZipFile(path) as archive:
        # `dataset-synthetic-*` ONLY, and the narrowness is the point. The
        # archive also carries `smiles/dataset-curated-held-out.csv`, which is
        # REAL degraders deliberately held out by PROTAC-Splitter's authors, and
        # `graphs/dataset-graph-based-*.csv`, which are 3 GB of graph
        # descriptors with no SMILES column at all. Matching on "has a PROTAC
        # SMILES column" would pull the held-out curated set into the training
        # corpus, which is a leak rather than a bigger corpus.
        members = sorted(
            n
            for n in archive.namelist()
            if n.lower().endswith(".csv") and "dataset-synthetic-" in n
        )
        if not members:
            raise SystemExit(
                f"{path} contains no dataset-synthetic-*.csv member.\n"
                f"Members: {', '.join(archive.namelist()[:20])}"
            )
        for member in members:
            with archive.open(member) as handle:
                reader = csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8"))
                if "PROTAC SMILES" not in (reader.fieldnames or []):
                    continue
                for row in reader:
                    smiles = (row.get("PROTAC SMILES") or "").strip()
                    if not smiles:
                        no_structure += 1
                        continue
                    records.append(
                        {
                            "smiles": smiles,
                            "tpd_id": "",
                            "modality": "protac",
                            # The library carries no target annotation at all,
                            # which is why the active holdout never had to touch
                            # it. Merging it into the task corpus does NOT change
                            # that for these rows: they stay unannotated, and the
                            # holdout still bites only the real degraders.
                            "target": "",
                        }
                    )
    if not records:
        raise SystemExit(
            f"{path} has no member carrying a 'PROTAC SMILES' column.\n"
            "The archive layout changed; inspect it before trusting this build."
        )
    return records, no_structure


# The elements degrader and glue chemistry actually contains. An allowlist
# rather than a denylist, because a new curation artifact in a later TPDdb
# snapshot would pass a denylist in silence.
#
# Measured on the 2026-10-17 snapshot, 21,429 PROTAC records carried sixteen
# distinct atom symbols, and five of them were artifacts of mangled SMILES
# rather than chemistry: moscovium (`Mc`, 1 molecule, a synthetic element whose
# half-life is milliseconds), chromium (1, in `[c]([Cr])`), nickel (3, in
# `[Ni]2[CH2]CC`), arsenic (4), and bare `[H]` as a heavy atom (12). Three of
# those also carried radical electrons. Twenty-one molecules, 0.1% of the
# corpus.
#
# They are excluded for two reasons beyond being wrong. The action tensor is
# linear in the atom-type count, so at max_nodes 108 sixteen atom types give an
# 83,377-wide action_probs against 57,457 for eleven, a 31% narrower output
# layer on a corpus whose HDF5 runs to tens of gigabytes. And `preprocess_tpddb`
# shares one feature vocabulary with the 1.3M-molecule synthetic library through
# `extra_dataset`, so an artifact in either corpus widens the tensor for both.
#
# This is dataset curation and belongs in the manuscript's methods: the rule,
# the counts and the reason are recorded here and echoed into PROVENANCE.json by
# main(), so the numbers can be quoted without re-deriving them.
ALLOWED_ELEMENTS = frozenset(("B", "Br", "C", "Cl", "F", "I", "N", "O", "P", "S", "Se"))

# Filled by curate() and written into PROVENANCE.json, so every molecule the
# builder discarded is accounted for by reason rather than only by the surviving
# count. The manuscript's methods section quotes these.
CURATION_COUNTS: dict = {}


def curate(
    records: List[Dict[str, str]], max_heavy_atoms: Optional[int]
) -> List[Dict[str, object]]:
    """
    Keeps records the graph representation can encode, annotating each with
    heavy-atom count, molecular weight, and Crippen logP.

    Rejects anything RDKit cannot sanitize and anything with more than one
    fragment: the decoding route is produced by a graph traversal that cannot
    order disconnected components, so salts and mixtures are unusable rather
    than merely awkward.  Also rejects molecules outside ALLOWED_ELEMENTS and
    molecules carrying radical electrons; an open shell is not a molecule, and
    the generated-molecule writer refuses to emit one, so training on them asks
    the model to learn a distribution it is then forbidden to sample from.
    Duplicates are collapsed on canonical SMILES.
    """
    kept: Dict[str, Dict[str, object]] = {}
    n_unparseable = 0
    n_multifragment = 0
    n_too_large = 0
    n_bad_element = 0
    n_radical = 0
    n_duplicate = 0
    rejected_elements: Dict[str, int] = {}

    for record in records:
        mol = Chem.MolFromSmiles(record["smiles"])
        if mol is None:
            n_unparseable += 1
            continue
        if len(Chem.GetMolFrags(mol)) > 1:
            n_multifragment += 1
            continue
        foreign = {a.GetSymbol() for a in mol.GetAtoms()} - ALLOWED_ELEMENTS
        if foreign:
            n_bad_element += 1
            for symbol in foreign:
                rejected_elements[symbol] = rejected_elements.get(symbol, 0) + 1
            continue
        if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
            n_radical += 1
            continue
        n_heavy = mol.GetNumHeavyAtoms()
        if max_heavy_atoms is not None and n_heavy > max_heavy_atoms:
            n_too_large += 1
            continue

        canonical = Chem.MolToSmiles(mol)
        if canonical in kept:
        # COUNTED, NOT JUST COLLAPSED. Deduplication is the single largest
        # curation action this builder takes and it was invisible until
        # 2026-12-18: the printed line named five rejection reasons and omitted
        # this one, so "no duplicates" and "duplicates silently removed" looked
        # identical. On the 2026-12-17 Arrhenius build that hid 19,684 of them --
        # 1,346,203 records in, 1,326,499 out, 20 drops accounted for. That
        # number is also the measurement of how much the real and synthetic
        # halves of the combined corpus overlap, which is a result rather than
        # bookkeeping.
            n_duplicate += 1
            continue
        kept[canonical] = {
            "smiles": canonical,
            "tpd_id": record["tpd_id"],
            "modality": record["modality"],
            "target": record.get("target", ""),
            "n_heavy_atoms": n_heavy,
            "mol_weight": round(Descriptors.MolWt(mol), 2),
            "logp": round(Crippen.MolLogP(mol), 3),
        }

    print(
        f"  {len(kept)} usable, {n_unparseable} unparseable, "
        f"{n_multifragment} multi-fragment, {n_too_large} over the size cap, "
        f"{n_bad_element} outside the element vocabulary, {n_radical} radical, "
        f"{n_duplicate} duplicate",
        flush=True,
    )
    if rejected_elements:
        breakdown = ", ".join(
            f"{sym} {n}" for sym, n in sorted(rejected_elements.items())
        )
        print(f"  elements rejected: {breakdown}", flush=True)
    CURATION_COUNTS.update(
        {
            "unparseable": n_unparseable,
            "multi_fragment": n_multifragment,
            "over_size_cap": n_too_large,
            "outside_element_vocabulary": n_bad_element,
            "radical_bearing": n_radical,
            "rejected_element_counts": dict(sorted(rejected_elements.items())),
        }
    )
    return list(kept.values())


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--modality",
        choices=["protac", "glue", "both"],
        default="both",
        help="Which TPDdb tables to draw from.",
    )
    parser.add_argument(
        "--n-molecules",
        type=int,
        default=None,
        help=(
            "Keep only this many molecules, the smallest by heavy-atom count. "
            "The default keeps ALL of them. This used to default to 10, which "
            "meant the documented build command for a 21,429-molecule corpus "
            "wrote ten molecules and said so only in a line above the success "
            "message. The subset is also the least representative one "
            "available, since it takes the smallest, so it is for building a "
            "deliberate toy and nothing else."
        ),
    )
    parser.add_argument(
        "--max-heavy-atoms",
        type=int,
        default=None,
        help=(
            "Discard molecules above this heavy-atom count before selecting. "
            "Pass the program's max_n_nodes, so the corpus and the model's cap "
            "agree and the exclusion is recorded in PROVENANCE.json rather "
            "than happening silently inside a preprocess run: 150 for PROTAC, "
            "75 for glues."
        ),
    )
    parser.add_argument(
        "--enumerated-zip",
        type=Path,
        default=None,
        help=(
            "The PROTAC-Splitter enumerated recombinant library, as the Zenodo "
            "Datasets.zip that `download_data.py --source protac_splitter` "
            "fetches. Given, its ~1.3M synthetic recombinations are merged with "
            "the real degraders into ONE corpus and deduplicated on canonical "
            "SMILES; this is what protac_transfer trains on, and omitting it "
            "builds the real degraders alone."
        ),
    )
    parser.add_argument(
        "--conditioning-classes",
        default=None,
        help=(
            "comma-separated target symbols, e.g. AR,BTK,EGFR. Writes the .smi "
            "as a tab-separated file whose first column is SMILES and whose "
            "remaining columns are one-hot indicators named is_<class>, in the "
            "order given, and keeps only molecules annotated against exactly "
            "one of them. Without this flag the .smi is a plain SMILES list. "
            "The column names and their ORDER have to match "
            "conditioning.properties in the experiment config, because the "
            "condition vector is built positionally from these columns."
        ),
    )
    parser.add_argument(
        "--target-map",
        type=Path,
        default=_labels.DEFAULT_TARGET_MAP,
        help=(
            "The curated raw-string -> canonical-symbol map that "
            "--conditioning-classes is resolved through, so a conditional class "
            "holds the same molecules as the surrogate label set for that "
            "target. Read only when --conditioning-classes is given."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/datasets/tpddb_small/"),
        help="Directory to write the dataset into.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/raw/tpddb/"),
        help="Where the raw TPDdb tables are cached.",
    )
    parser.add_argument(
        "--autotpd-dir",
        type=Path,
        default=Path("data/raw/autotpd/"),
        help=(
            "Where the AutoTPD+ CSVs live, from `download_data.py --source "
            "autotpd`. AutoTPD+ is merged with TPDdb rather than replacing it, "
            "and the two are deduplicated on canonical SMILES. It is a LIVING "
            "monthly database, so re-pull before a corpus you will train on."
        ),
    )
    args = parser.parse_args()

    RDLogger.DisableLog("rdApp.*")

    modalities = ["protac", "glue"] if args.modality == "both" else [args.modality]

    print(f"* Downloading TPDdb tables for: {', '.join(modalities)}", flush=True)
    all_records: List[Dict[str, str]] = []
    sources = []
    for modality in modalities:
        filename = SOURCE_FILES[modality]
        url = f"{BASE_URL}/{filename}"
        raw, digest = download(url, args.cache_dir / filename)
        records = parse_table(raw, modality)
        print(f"  {filename}: {len(records)} records with SMILES", flush=True)
        sources.append(
            {
                "modality": modality,
                "url": url,
                "filename": filename,
                "bytes": len(raw),
                "sha256": digest,
                "records_with_smiles": len(records),
            }
        )
        all_records.extend(records)

    # AutoTPD+, merged in before curation so `curate`'s canonical-SMILES
    # deduplication is what resolves the overlap between the two databases.
    print(f"* Reading AutoTPD+ for: {', '.join(modalities)}", flush=True)
    n_tpddb = len(all_records)
    for modality in modalities:
        filename = AUTOTPD_FILES[modality]
        path = args.autotpd_dir / filename
        records, no_structure = parse_autotpd(path, modality)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(
            f"  {filename}: {len(records)} records with SMILES, "
            f"{no_structure} without (dropped)",
            flush=True,
        )
        sources.append(
            {
                "modality": modality,
                "database": "AutoTPD+",
                "filename": filename,
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": digest,
                "records_with_smiles": len(records),
                "records_without_structure": no_structure,
            }
        )
        all_records.extend(records)
    print(
        f"  {n_tpddb} TPDdb + {len(all_records) - n_tpddb} AutoTPD+ "
        f"= {len(all_records)} records before curation",
        flush=True,
    )

    # The enumerated recombinant library, merged in last and only when asked
    # for. With it this builder writes the COMBINED PROTAC corpus that the one
    # transfer stage trains on; without it, the real degraders alone.
    if args.enumerated_zip is not None:
        if "protac" not in modalities:
            raise SystemExit(
                "--enumerated-zip is a PROTAC library and --modality is "
                f"{args.modality}. Use --modality protac."
            )
        print("* Reading the enumerated recombinant library", flush=True)
        n_before = len(all_records)
        records, no_structure = parse_enumerated(args.enumerated_zip)
        digest = hashlib.sha256(args.enumerated_zip.read_bytes()).hexdigest()
        print(
            f"  {args.enumerated_zip.name}: {len(records)} records with SMILES, "
            f"{no_structure} without (dropped)",
            flush=True,
        )
        sources.append(
            {
                "modality": "protac",
                "database": "PROTAC-Splitter enumerated library",
                "filename": args.enumerated_zip.name,
                "path": str(args.enumerated_zip),
                "bytes": args.enumerated_zip.stat().st_size,
                "sha256": digest,
                "records_with_smiles": len(records),
                "records_without_structure": no_structure,
            }
        )
        all_records.extend(records)
        print(
            f"  {n_before} real + {len(records)} synthetic "
            f"= {len(all_records)} records before curation",
            flush=True,
        )

    print("* Curating molecules", flush=True)
    curated = curate(all_records, args.max_heavy_atoms)
    if not curated:
        print("No usable molecules found.", file=sys.stderr)
        return 1

    # Sorting by canonical SMILES after heavy-atom count makes ties break
    # identically on every run, so the selection is reproducible.
    # "IKZF=IKZF1|IKZF3" merges two target symbols into one class, which the
    # glue panel needs: IKZF1 and IKZF3 are reached by overlapping glutarimide
    # chemistry and are one class for conditioning purposes.
    classes, aliases = [], {}
    for spec in (args.conditioning_classes or "").split(","):
        spec = spec.strip()
        if not spec:
            continue
        if "=" in spec:
            label, members = spec.split("=", 1)
            label = label.strip()
            aliases[label.lower()] = {m.strip().lower() for m in members.split("|")}
        else:
            label = spec
            aliases[label.lower()] = {label.lower()}
        classes.append(label)
    if classes:
        # One class per molecule: a multi-label molecule has no single label to
        # condition on, and quietly picking its first annotation would make the
        # condition vector a record of table order.
        kept = []
        n_multi = 0
        target_map = _labels.load_target_map(args.target_map)
        # Every requested class has to be a canonical symbol the map produces.
        # Without this check a class name the map never emits -- a typo, or a
        # raw spelling like `BCL-xL` where the canonical symbol is `BCL2L1` --
        # selects nothing and reports an empty class rather than an error.
        canonical = {
            s.lower() for symbols, _kind in target_map.values() for s in symbols
        }
        missing_classes = [c for c in classes if c.lower() not in canonical]
        if missing_classes:
            print(
                f"These conditioning classes are not canonical symbols in "
                f"{args.target_map}: {missing_classes}.\n"
                "The map resolves raw target strings onto canonical symbols, so "
                "a class has to be named as one of those. Check the map's "
                "second column for the spelling it emits.",
                file=sys.stderr,
            )
            return 1
        unmapped: Dict[str, int] = {}
        for record in curated:
            raw = (record.get("target") or "").strip()
            symbols: set = set()
            if raw in target_map:
                # An exact row wins, so the curated `/` composites
                # (`AR/AR-V7`, `KRAS/CRAF`) resolve as written.
                symbols = {s.lower() for s in target_map[raw][0]}
            elif raw:
                # Only a string with no row is decomposed on `;`, which is the
                # map's own rule 3. A component with no row is counted and
                # reported below rather than raising: the PROTAC main table
                # annotates 348 distinct targets the map does not cover, none of
                # which can be a panel class, so raising would make every
                # conditional dataset unbuildable over targets nobody requested.
                # Counting them keeps the exclusion auditable instead of silent.
                for part in (p.strip() for p in raw.split(";")):
                    if not part:
                        continue
                    if part not in target_map:
                        unmapped[part] = unmapped.get(part, 0) + 1
                        continue
                    part_symbols, part_kind = target_map[part]
                    if part_kind == "poi" and part_symbols:
                        symbols |= {s.lower() for s in part_symbols}
            labels = {c.lower() for c in classes if symbols & aliases[c.lower()]}
            if len(labels) == 1:
                record["label"] = labels.pop()
                kept.append(record)
            elif len(labels) > 1:
                n_multi += 1
        print(
            f"  {len(kept)} molecules in exactly one of {classes}; "
            f"{n_multi} dropped for carrying more than one.",
            flush=True,
        )
        if unmapped:
            total = sum(unmapped.values())
            top = sorted(unmapped.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
            print(
                f"  {len(unmapped)} target strings in {total} records are not in "
                f"{args.target_map} and contributed no class: "
                + ", ".join(f"{name} ({count})" for name, count in top)
                + (", ..." if len(unmapped) > 10 else ""),
                flush=True,
            )
        if not kept:
            print(
                f"No molecules annotated against any of {classes}.",
                file=sys.stderr,
            )
            return 1
        curated = kept

    curated.sort(key=lambda r: (r["n_heavy_atoms"], r["smiles"]))
    if args.n_molecules is None:
        selected = curated
    else:
        selected = curated[: args.n_molecules]
        print(
            f"  NOTE: --n-molecules {args.n_molecules} keeps the "
            f"{args.n_molecules} SMALLEST of {len(curated)} curated molecules. "
            "This is a toy subset, not a sample.",
            flush=True,
        )

    if classes:
        from collections import Counter

        counts = Counter(r["label"] for r in selected)
        print(f"  class sizes in the selection: {dict(counts)}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    name = args.output.name or "tpddb"
    smi_path = args.output / f"{name}.smi"
    with open(smi_path, "w") as f:
        if classes:
            columns = [f"is_{c.lower()}" for c in classes]
            f.write("SMILES\t" + "\t".join(columns) + "\n")
            for record in selected:
                onehot = [
                    "1.0" if record["label"] == c.lower() else "0.0" for c in classes
                ]
                f.write(record["smiles"] + "\t" + "\t".join(onehot) + "\n")
        else:
            for record in selected:
                f.write(f"{record['smiles']}\n")

    # A parallel TSV carries the identifiers and properties; the .smi stays
    # plain because that is what the preprocessing job reads.
    tsv_path = args.output / f"{name}_metadata.tsv"
    with open(tsv_path, "w") as f:
        f.write("SMILES\tTPD_ID\tmodality\tn_heavy_atoms\tmol_weight\tlogp\n")
        for r in selected:
            f.write(
                f"{r['smiles']}\t{r['tpd_id']}\t{r['modality']}\t"
                f"{r['n_heavy_atoms']}\t{r['mol_weight']}\t{r['logp']}\n"
            )

    sizes = [r["n_heavy_atoms"] for r in selected]
    logps = [r["logp"] for r in selected]
    provenance = {
        "database": "TPDdb + AutoTPD+ (merged, deduplicated on canonical SMILES)",
        "homepage": "https://tpddb.idrblab.net",
        "citation": CITATION,
        "autotpd_homepage": "https://yaochenr.github.io/AutoTPDplus/",
        "autotpd_citation": AUTOTPD_CITATION,
        # AutoTPD+ is a LIVING monthly database and its files carry no version
        # string, so the sha256 under `sources` IS the version. Two pulls hours
        # apart on 2026-12-15 differed. A corpus whose recorded digest is not
        # the current one was built from a superseded release.
        "autotpd_is_living": (
            "re-pull with `download_data.py --source autotpd` and rebuild "
            "before training; the sha256 in `sources` identifies the release"
        ),
        "retrieved_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "sources": sources,
        "rdkit_version": rdkit.__version__,
        "selection": {
            "rule": "sorted by (heavy atom count, canonical SMILES); first N kept",
            "n_molecules": len(selected),
            "modality": args.modality,
            "max_heavy_atoms": args.max_heavy_atoms,
            "n_candidates_after_curation": len(curated),
        },
        # Why molecules were discarded, not only how many survived. The element
        # vocabulary is an allowlist; see ALLOWED_ELEMENTS for the rule and the
        # measured artifact counts it exists to remove.
        "curation": {
            "allowed_elements": sorted(ALLOWED_ELEMENTS),
            "radicals_rejected": True,
            "counts": CURATION_COUNTS,
        },
        "summary": {
            "heavy_atoms_min": min(sizes),
            "heavy_atoms_max": max(sizes),
            "logp_min": min(logps),
            "logp_max": max(logps),
            "modalities": sorted({r["modality"] for r in selected}),
        },
        # --conditioning-classes has to appear here when it was given. It used
        # to be omitted, so the recorded command for a conditional dataset
        # rebuilt it as a plain SMILES list: the one-hot columns the whole
        # experiment conditions on would have vanished, and nothing would have
        # failed until a training job reported condition_dim against zero
        # property columns.
        "regenerate_with": (
            "python scripts/tpddb-create-dataset.py "
            f"--modality {args.modality} --n-molecules {args.n_molecules} "
            + (
                f"--conditioning-classes {args.conditioning_classes} "
                if args.conditioning_classes
                else ""
            )
            + f"--output {args.output}/"
        ),
    }
    with open(args.output / "PROVENANCE.json", "w") as f:
        json.dump(provenance, f, indent=2)
        # json.dump writes no trailing newline; add one so the file ends the
        # way every other text file in the repository does.
        f.write("\n")

    print(f"* Wrote {len(selected)} molecules to {smi_path}", flush=True)
    print(
        f"  heavy atoms {min(sizes)}-{max(sizes)}, logP {min(logps)}-{max(logps)}",
        flush=True,
    )
    print(f"  provenance: {args.output / 'PROVENANCE.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
