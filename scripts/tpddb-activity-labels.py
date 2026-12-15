#!/usr/bin/env python3
"""
Build pDC50 labels for one target from the TPD-DB activity table.

    python scripts/tpddb-activity-labels.py --target SMARCA2 \
        --output data/surrogates/smarca2_pdc50.tsv

This is the single source of pDC50 for this project. The raw `Activity` column
is not a number: of 7,726 PROTAC DC50 rows, 3,923 are letter grades, 2,560 are
a number with a unit, and the rest are censored values, ranges, symbols or a
number with no unit at all. Within one target the units are mixed, so a
pipeline that calls `float()` on the column is wrong by three orders of
magnitude on most of it.

What this does, in order, reporting n at every step:

  - keeps DC50 and its replicate or assay suffixes, dropping Dmax, DIC50,
    rest, because pooling degradation potency with antiproliferative potency
    gives a label that is not one endpoint
  - requires a unit token, converts to molar, and takes pDC50 = -log10(M)
  - drops censored rows (a `>` is the inactives, so dropping them truncates the
    label distribution and that is recorded rather than hidden) and ranges
  - normalizes cell-line strings case-insensitively, since LNCaP and Lncap are
    the same line and would otherwise become two features
  - aggregates replicate (compound, cell line) rows by the geometric mean of
    DC50, so one compound with eight measurements contributes one row
  - carries the cell line and the E3 ligase as columns, for the surrogate to
    one-hot rather than pool away
  - resolves the free-text target to a canonical symbol set through
    `data/surrogates/target_symbol_map.tsv` and writes it as `poi`, with the
    raw string beside it as `poi_raw`. `--target all` drops the single-target
    filter and writes the pooled multi-target table, which is what
    POI-grouped cross-validation holds out folds from and what the pooled
    ensemble oracle is fitted on. An unmapped target string raises.

The letter grades are written to a second file as ordered intervals. No row in
the table carries both a grade and a number, and no (compound, cell line) pair
appears once as a grade and once as a number, so the bin edges cannot be
derived empirically from this release. They are therefore left as an ordering
and the intended consumer is an interval-censored fit (`survival:aft`), which
needs the order and not the edges.

`--endpoint selectivity` builds a different kind of label from a different
table, and the two must not be confused. pDC50 and Dmax are MEASUREMENTS read
off the activity table. Selectivity is an ANNOTATION read off the main table's
`Target Symbol` column: the label is 1 when the only protein a molecule is
annotated against is the requested one, and 0 when it is annotated against
some other neo-substrate. Nobody measured that. It is what the database says
was looked at, which is why the output carries `source` and why the fit that
consumes it has to be grouped by publication before its number means anything.
See `experiments/surrogate_mg_optimization/PERFORMANCE.md`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

UNITS = {"pm": 1e-12, "nm": 1e-9, "um": 1e-6, "µm": 1e-6, "μm": 1e-6, "mm": 1e-3}
NUMERIC = re.compile(r"^\s*(\d+\.?\d*)\s*([pnuµμm]M)\s*\*?\s*$", re.I)
CENSORED = re.compile(r"[<>≤≥]")
GRADE = re.compile(r"^\s*([A-D])\s*$")
# A < B < C < D, most potent first. The direction is a property of the source
# release and is recorded here so a reader can check it rather than infer it.
GRADE_ORDER = ["A", "B", "C", "D"]
# DC50 and its replicate or assay suffixes, but not DIC50 and not Dmax.
DC50_TYPE = re.compile(r"^DC50(?:$|[_(\s])", re.I)

# Dmax and its replicate suffixes. A glue row can carry the assay concentration
# in the type, as `Dmax(10nM)`, and those are not pooled with a plain `Dmax`:
# maximum degradation at 10 nM and at 20 µM are different measurements of
# different things, and averaging them produces a label that is neither.
DMAX_TYPE = re.compile(r"^Dmax(?:$|[_\s])", re.I)

# Dmax is a percentage of the protein degraded, so it carries no unit token and
# a plain number is complete. Values above 100 are percent-of-control artifacts
# rather than measurements and are dropped rather than clipped, because
# clipping invents a 100% that nobody observed.
PERCENT = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*%?\s*$")
DMAX_CEILING = 100.0

DEFAULT_TARGET_MAP = Path("data/surrogates/target_symbol_map.tsv")


def load_target_map(path: Path) -> dict[str, tuple[frozenset[str], str]]:
    """
    Read the curated raw-string -> canonical symbol set map.

    `Target Symbols` is free text: the same protein arrives as `AR`,
    `Androgen receptor`, `AR L702H` and `AR-V7`, and `KRAS/CRAF` names two
    proteins at once. POI-grouped cross-validation estimates the error on an
    unseen target, and that estimate is only honest if no molecule measured
    against a protein sits in the training folds under another spelling. The
    map is data rather than code because it is a chemistry judgment a reader
    has to be able to audit; its header records the rules it was built under.
    """
    if not path.exists():
        raise SystemExit(
            f"The target-symbol map {path} does not exist.\n"
            "It carries the raw-string -> canonical-symbol mapping that makes "
            "the `poi` column meaningful. Pass --target-map to point at it, or "
            "restore it; it is committed."
        )
    table: dict[str, tuple[frozenset[str], str]] = {}
    for number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip() or line.startswith("#") or line.startswith("raw\t"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            raise SystemExit(
                f"{path}:{number} has {len(parts)} fields, expected at least 3 "
                f"(raw, symbols, kind): {line!r}"
            )
        raw, symbols, kind = parts[0], parts[1], parts[2]
        if kind not in ("poi", "non_human", "ambiguous", "unspecified"):
            raise SystemExit(
                f"{path}:{number} has kind {kind!r}; implemented kinds are "
                "poi, non_human, ambiguous, unspecified."
            )
        resolved = frozenset(s for s in symbols.split(";") if s and s != "-")
        if raw in table and table[raw] != (resolved, kind):
            # This file is the leakage guard. Two rows for one string with
            # different symbol sets would silently change fold membership
            # depending on which came last, so the collision is fatal rather
            # than last-one-wins.
            previous, previous_kind = table[raw]
            raise SystemExit(
                f"{path}:{number} maps {raw!r} to "
                f"{sorted(resolved)} ({kind}), but an earlier row maps it to "
                f"{sorted(previous)} ({previous_kind}). One string cannot have "
                "two canonical symbol sets; delete the wrong row."
            )
        table[raw] = (resolved, kind)

    # Every canonical POI symbol resolves to itself, added here rather than as
    # 69 hand-written rows.
    #
    # The map was curated against TPDdb, whose `Target Symbols` column is free
    # text and never writes a bare gene symbol: CK1-alpha arrives as `CK1α`,
    # so `CSNK1A1 -> CSNK1A1` was never needed. AutoTPD+ emits
    # `Degradation_Target_Gene`, which IS the gene symbol, so merging it made
    # 69 of the 191 canonical symbols unresolvable -- including CSNK1A1, a
    # conditional panel class, where 128 glue records would have been counted
    # as unmapped and silently contributed no class.
    #
    # This is not a chemistry judgment and so does not belong in the file: it
    # says only that a string already in canonical form maps to itself, which
    # is mechanically true and stays true as the map grows. A curated row still
    # wins, because it is inserted first and this never overwrites.
    for symbols, kind in list(table.values()):
        if kind != "poi":
            continue
        for symbol in symbols:
            table.setdefault(symbol, (frozenset({symbol}), "poi"))
    return table


def resolve_target(raw: str, table) -> tuple[frozenset[str], str, list[str]]:
    """
    One raw target string to (canonical symbols, kind, components dropped).

    An exact row wins, always and first, so every string the activity tables
    carry resolves exactly as it did before this function existed and no
    committed table moves.

    Only when there is no exact row is the string DECOMPOSED on `;` and each
    component resolved on its own, which is the map's rule 3 applied by the
    code instead of by hand. The main table's `Target Symbol` column holds 144
    composite strings that appear in no activity table -- `IKZF1;IKZF3;GSPT1`,
    `CK1a;WEE1;IKZF1;IKZF2;IKZF3;GSPT1` -- and curating each whole string would
    mean writing the same component judgment over and over, with the chance of
    writing it differently in two places. An unmapped COMPONENT still raises.

    Components that are not resolved human proteins contribute no symbols and
    are returned so the caller can count them. A string resolves to kind `poi`
    when at least one component did; `excluded` when none did, which is the
    case the caller drops.
    """
    if raw in table:
        symbols, kind = table[raw]
        return symbols, kind, []
    symbols: set[str] = set()
    dropped: list[str] = []
    for part in (p.strip() for p in raw.split(";")):
        if not part:
            continue
        if part not in table:
            raise SystemExit(
                f"The target component {part!r}, from the composite string "
                f"{raw!r}, is not in the target map.\n"
                "An unmapped component means the map is out of date, and "
                "grouping on the raw string would leak the target across "
                "folds. Add a row for it: raw <TAB> semicolon-separated "
                "canonical symbols <TAB> kind <TAB> note. The file's header "
                "states the curation rules."
            )
        part_symbols, part_kind = table[part]
        if part_kind == "poi" and part_symbols:
            symbols |= part_symbols
        else:
            dropped.append(f"{part_kind}: {part}")
    return frozenset(symbols), ("poi" if symbols else "excluded"), dropped


def write_selectivity_table(args, target_map, main_rows) -> int:
    """
    The one-versus-rest chemotype label for `--endpoint selectivity`.

    This is an annotation and not a measurement. The positive class
    is "every protein this molecule is annotated against is the requested
    one"; the negative class is "annotated against at least one other
    neo-substrate". A molecule annotated against the requested target and
    something else is a negative, because the objective is degrading this
    target rather than another, and a promiscuous degrader does not do that.

    The honest caveat, which belongs next to the label rather than in a
    report nobody opens: a sole annotation records what was tested, not what
    is selective. A molecule screened against one protein and never
    counter-screened is indistinguishable here from one screened against
    twenty and active on one. So the label is a chemotype label -- does this
    molecule look like the molecules the literature reports as degraders of
    this target -- and the fit is reported against both a
    publication-grouped split and a descriptors-only ablation, because those
    are the two ways it can be right for the wrong reason.
    """
    from rdkit import Chem

    counts = defaultdict(int)
    excluded_kinds = defaultdict(int)
    symbols_of: dict[str, set[str]] = defaultdict(set)
    sources_of: dict[str, set[str]] = defaultdict(set)
    annotations_of: dict[str, int] = defaultdict(int)

    for record in main_rows:
        smiles = (record.get("SMILES") or "").strip()
        raw = (record.get("Target Symbol") or "").strip()
        if not smiles:
            counts["dropped: no SMILES"] += 1
            continue
        if not raw or raw == ".":
            counts["dropped: no recorded target"] += 1
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            counts["dropped: unparseable SMILES"] += 1
            continue
        symbols, kind, dropped = resolve_target(raw, target_map)
        for label in dropped:
            excluded_kinds[label] += 1
        if kind != "poi":
            excluded_kinds[f"{kind}: {raw}"] += 1
            counts["dropped: no resolved human protein"] += 1
            continue
        # Annotations are unioned per CANONICAL molecule. The same compound
        # appears in the main table once per publication that reported it, and
        # a compound reported against GSPT1 in one paper and against IKZF1 in
        # another is a promiscuous degrader -- a negative -- however the rows
        # are spread. Labeling per row would put it in both classes at once.
        canonical = Chem.MolToSmiles(mol)
        symbols_of[canonical] |= set(symbols)
        annotations_of[canonical] += 1
        source = (record.get("Source") or "").strip()
        if source:
            sources_of[canonical].add(source)

    known = {
        s for symbols, kind in target_map.values() if kind == "poi" for s in symbols
    }
    wanted = next((s for s in known if s.lower() == args.target.lower()), None)
    if wanted is None:
        raise SystemExit(
            f"{args.target!r} is not a canonical symbol in {args.target_map}. "
            "Selection resolves through the map, so the target must be a "
            "canonical gene symbol rather than a raw TPDdb string. The "
            f"symbols that exist are: {', '.join(sorted(known))}."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        handle.write("smiles\tselective\tpoi\tn_annotations\tsource\n")
        for canonical in sorted(symbols_of):
            symbols = symbols_of[canonical]
            selective = 1 if symbols == {wanted} else 0
            counts["positives" if selective else "negatives"] += 1
            if wanted in symbols and len(symbols) > 1:
                counts[f"  negatives that DO degrade {wanted}, non-selectively"] += 1
            # One source per molecule, so a publication-grouped fold is well
            # defined. A compound reported in several places takes the first
            # alphabetically; the choice is arbitrary and recorded, and it
            # only affects which of its own publications it is held out with.
            source = (
                sorted(sources_of[canonical])[0] if sources_of[canonical] else "unknown"
            )
            handle.write(
                f"{canonical}\t{selective}\t{';'.join(sorted(symbols))}\t"
                f"{annotations_of[canonical]}\t{source}\n"
            )
    counts["rows written"] = len(symbols_of)
    counts["distinct sources"] = len({s for ss in sources_of.values() for s in ss})

    print(
        f"* {wanted} one-versus-rest chemotype label, from `Target Symbol`", flush=True
    )
    for key in (
        "dropped: no SMILES",
        "dropped: no recorded target",
        "dropped: unparseable SMILES",
        "dropped: no resolved human protein",
        "rows written",
        "positives",
        "negatives",
        f"  negatives that DO degrade {wanted}, non-selectively",
        "distinct sources",
    ):
        if counts[key]:
            print(f"    {key:48} {counts[key]}", flush=True)
    print(f"  labels -> {args.output}", flush=True)

    provenance = args.output.with_name(args.output.stem + "_PROVENANCE.json")
    provenance.write_text(
        json.dumps(
            {
                "target": wanted,
                "endpoint": "selectivity",
                "source_table": f"{args.modality} main table, `Target Symbol` column",
                "label": (
                    "1 when the union of a molecule's canonical target symbols "
                    f"is exactly {{{wanted}}}; 0 when it names any other "
                    "protein. A molecule annotated against "
                    f"{wanted} AND another protein is 0, because the objective "
                    "is degrading this target RATHER THAN another."
                ),
                "what_this_is_not": (
                    "a measurement. A sole annotation records what was tested, "
                    "not what was shown to be selective: a molecule never "
                    "counter-screened is indistinguishable here from one "
                    "counter-screened and found clean. Read the fit's "
                    "publication-grouped number and its descriptors-only "
                    "ablation, not its scaffold-grouped number."
                ),
                "aggregation": "annotations unioned per canonical SMILES across all rows",
                "target_map": str(args.target_map),
                "target_map_sha256": hashlib.sha256(
                    args.target_map.read_bytes()
                ).hexdigest(),
                "counts": dict(counts),
                "targets_excluded": dict(excluded_kinds),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"  provenance -> {provenance}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--raw", type=Path, default=Path("data/raw/tpddb"))
    ap.add_argument(
        "--target",
        required=True,
        help="exact Target Symbols value, e.g. SMARCA2, or `all` for the "
        "pooled multi-target table. The pooled table is what POI-grouped "
        "cross-validation needs: with one target per file there is no unseen "
        "target to hold out, and it is also the table the pooled-ensemble "
        "oracle design in CLAUDE.md is fitted on.",
    )
    ap.add_argument(
        "--target-map",
        type=Path,
        default=DEFAULT_TARGET_MAP,
        help="the curated raw-string -> canonical-symbol map that fills the "
        "`poi` column",
    )
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--endpoint",
        choices=("pdc50", "dmax", "selectivity"),
        default="pdc50",
        help=(
            "pdc50 is -log10(DC50 in molar), the potency. dmax is the maximum "
            "fraction of the protein degraded, in [0, 1]. They are different "
            "questions: a degrader can be potent and only ever remove half the "
            "protein, and an optimization that reads one as the other will "
            "chase the wrong molecule. selectivity is neither: it is a binary "
            "ANNOTATION label read off the main table rather than a "
            "measurement read off the activity table, 1 when the only protein "
            "a molecule is annotated against is --target. See the module "
            "docstring for why that is a weaker thing than it sounds."
        ),
    )
    ap.add_argument(
        "--modality",
        choices=("protac", "glue"),
        default="protac",
        help=(
            "which pair of TPD-DB tables to read. The two are never pooled: a "
            "PROTAC presents a defined E3 ligand and a glue has none, the size "
            "regimes differ by more than a factor of two, and a pooled model "
            "would be dominated by molecular size rather than by chemistry."
        ),
    )
    args = ap.parse_args()

    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")

    prefix = "PROTAC" if args.modality == "protac" else "MG"
    main_rows = list(
        csv.DictReader((args.raw / f"{prefix}_main_table.txt").open(), delimiter="\t")
    )
    act_rows = list(
        csv.DictReader((args.raw / f"{prefix}_activity.txt").open(), delimiter="\t")
    )
    by_id = {(r.get("TPD ID") or "").strip(): r for r in main_rows}

    target_map = load_target_map(args.target_map)

    if args.endpoint == "selectivity":
        # A different table, a different column and a label nobody measured,
        # so it does not share the unit parsing, the censoring rules or the
        # replicate aggregation below -- none of which has a meaning for an
        # annotation. It shares the target map, which is the part that has to
        # agree between the two.
        if args.target.lower() == "all":
            raise SystemExit(
                "--endpoint selectivity needs one --target to be selective "
                "FOR; `all` names no positive class."
            )
        return write_selectivity_table(args, target_map, main_rows)

    pooled = args.target.lower() == "all"

    counts = defaultdict(int)
    rows = list(act_rows)

    # Resolve every row's target to a canonical symbol set before selecting a
    # target, so selection and grouping agree about what a target is. Filtering
    # on the raw string first and canonicalizing afterward meant `--target AR`
    # kept the rows spelled exactly `AR` and dropped `AR L702H`, `AR T878A` and
    # `AR-V7`, which this map resolves to AR -- so the per-target tables and the
    # pooled table disagreed, and CLAUDE.md's "AR merges its aliases and
    # mutants" was false of the code that built AR's labels. An out-of-date map
    # fails here rather than producing a `poi` column that silently splits one
    # protein across two groups.
    excluded_kinds = defaultdict(int)
    kept_rows = []
    for r in rows:
        raw_target = (r.get("Target Symbols") or "").strip()
        if raw_target not in target_map and ";" not in raw_target:
            raise SystemExit(
                f"The target string {raw_target!r} is not in {args.target_map}.\n"
                "An unmapped string means the map is out of date, and grouping "
                "on the raw string would leak the target across folds. Add a "
                "row for it: raw <TAB> semicolon-separated canonical symbols "
                "<TAB> kind <TAB> note. The file's header states the curation "
                "rules."
            )
        symbols, kind, dropped_components = resolve_target(raw_target, target_map)
        for label in dropped_components:
            excluded_kinds[label] += 1
        if kind != "poi" or not symbols:
            # `ambiguous` could not be resolved to a protein, `non_human`
            # shares no chemistry axis with the human panel, `unspecified` is
            # TPDdb's placeholder. Excluded, counted and reported -- never
            # given a group of their own, which would be a fold that holds out
            # nothing identifiable.
            excluded_kinds[f"{kind}: {raw_target}"] += 1
            continue
        # The canonical symbol set, joined, travels on the row itself: a
        # semicolon-separated sorted set, so `KRAS/CRAF` and `CRAF/KRAS` give
        # one string and the trainer's union-find sees one edge.
        r["__poi__"] = ";".join(sorted(symbols))
        r["__poi_raw__"] = raw_target
        r["__symbols__"] = symbols
        kept_rows.append(r)
    if excluded_kinds:
        counts["dropped: target not a resolved human protein"] = sum(
            excluded_kinds.values()
        )
    rows = kept_rows

    if not pooled:
        # Selection is membership in the row's canonical symbol set, so a
        # composite like `SMARCA2;SMARCA4` is a SMARCA2 measurement and lands
        # in SMARCA2's table. The composites are counted separately below
        # because a per-target label built partly from dual-degrader rows is
        # worth seeing rather than inferring.
        known = {
            s for symbols, kind in target_map.values() if kind == "poi" for s in symbols
        }
        wanted_symbol = next(
            (s for s in known if s.lower() == args.target.lower()), None
        )
        if wanted_symbol is None:
            raise SystemExit(
                f"{args.target!r} is not a canonical symbol in "
                f"{args.target_map}. Selection resolves through the map, so "
                "the target must be a canonical gene symbol rather than a raw "
                "TPDdb string. The symbols that exist are: "
                f"{', '.join(sorted(known))}."
            )
        selected_rows = [r for r in rows if wanted_symbol in r["__symbols__"]]
        counts[f"rows resolving to {wanted_symbol}"] = len(selected_rows)
        composites = sum(1 for r in selected_rows if len(r["__symbols__"]) > 1)
        if composites:
            counts[f"  of which multi-target rows naming {wanted_symbol}"] = composites
        spellings = sorted({r["__poi_raw__"] for r in selected_rows})
        print(
            f"* {wanted_symbol}: {len(selected_rows)} rows from "
            f"{len(spellings)} raw spelling(s): {', '.join(spellings)}",
            flush=True,
        )
        rows = selected_rows
    # DC50, DC50_1, DC50_2 and DC50(SMARCA2) are all DC50 measurements,
    # suffixed by replicate or assay. DIC50 is a different endpoint and Dmax
    # a different quantity, so neither is pooled in.
    is_dmax = args.endpoint == "dmax"
    matcher = DMAX_TYPE if is_dmax else DC50_TYPE
    selected = [
        r for r in rows if matcher.match((r.get("Activity Type") or "").strip())
    ]
    counts[f"{args.endpoint} rows"] = len(selected)

    numeric, grades = [], []
    for r in selected:
        raw = (r.get("Activity") or "").strip()
        if CENSORED.search(raw):
            counts["dropped: censored"] += 1
            continue
        if GRADE.match(raw):
            grades.append((r, GRADE.match(raw).group(1).upper()))
            continue
        if is_dmax:
            m = PERCENT.match(raw)
            if not m:
                counts["dropped: unparseable"] += 1
                continue
            percent = float(m.group(1))
            if percent > DMAX_CEILING:
                counts["dropped: above 100 percent"] += 1
                continue
            if percent < 0:
                counts["dropped: negative"] += 1
                continue
            numeric.append((r, percent / 100.0))
            continue
        m = NUMERIC.match(raw)
        if not m:
            counts["dropped: unparseable or no unit"] += 1
            continue
        molar = float(m.group(1)) * UNITS[m.group(2).lower().replace("u", "µ")]
        if molar <= 0:
            counts["dropped: non-positive"] += 1
            continue
        numeric.append((r, molar))
    counts["numeric kept"] = len(numeric)
    counts["letter grades"] = len(grades)

    def context(record):
        tpd = (record.get("TPD ID") or "").strip()
        parent = by_id.get(tpd, {})
        smiles = (parent.get("SMILES") or "").strip()
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        return (
            tpd,
            Chem.MolToSmiles(mol) if mol is not None else None,
            (record.get("Cell Line") or "").strip().lower() or "unspecified",
            (parent.get("Ligase") or "").strip().lower() or "unspecified",
            record["__poi__"],
            record["__poi_raw__"],
        )

    # Replicates of one (compound, cell line) collapse to the geometric mean of
    # DC50, which is the mean of pDC50.
    # The POI is part of the key. One compound can carry endpoints against two
    # proteins, and a key of (compound, cell line, ligase) alone would average
    # a SMARCA2 measurement with a SMARCA4 one into a label that is neither.
    # In single-target mode the column is constant, which keeps the two modes'
    # tables the same shape.
    grouped = defaultdict(list)
    for record, value in numeric:
        tpd, smiles, cell, ligase, poi, poi_raw = context(record)
        if not smiles:
            counts["dropped: no parseable parent SMILES"] += 1
            continue
        grouped[(smiles, cell, ligase, poi, poi_raw)].append(value)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        handle.write(
            f"smiles\t{args.endpoint}\tcell_line\tligase\tpoi\tpoi_raw\tn_replicates\n"
        )
        for (smiles, cell, ligase, poi, poi_raw), values in sorted(grouped.items()):
            if is_dmax:
                # Dmax is a bounded fraction, so replicates average
                # arithmetically. pDC50 is a log, so its replicates average as
                # the geometric mean of DC50, which is the mean of pDC50.
                label = sum(values) / len(values)
            else:
                geo = math.exp(sum(math.log(v) for v in values) / len(values))
                label = -math.log10(geo)
            handle.write(
                f"{smiles}\t{label:.4f}\t{cell}\t{ligase}\t{poi}\t{poi_raw}\t"
                f"{len(values)}\n"
            )
    counts["rows written"] = len(grouped)
    counts["distinct compounds"] = len({k[0] for k in grouped})
    counts["distinct cell lines"] = len({k[1] for k in grouped})
    counts["distinct canonical POIs"] = len({k[3] for k in grouped})
    counts["distinct raw target strings"] = len({k[4] for k in grouped})

    # The grades, as ordered intervals for an interval-censored fit.
    graded = defaultdict(set)
    for record, grade in grades:
        _, smiles, cell, ligase, poi, poi_raw = context(record)
        if smiles:
            graded[(smiles, cell, ligase, poi, poi_raw)].add(grade)
    grade_path = args.output.with_name(args.output.stem + "_grades.tsv")
    with grade_path.open("w") as handle:
        handle.write("smiles\tgrade\tgrade_rank\tcell_line\tligase\tpoi\tpoi_raw\n")
        for (smiles, cell, ligase, poi, poi_raw), gs in sorted(graded.items()):
            if len(gs) != 1:
                counts["dropped: conflicting grades"] += 1
                continue
            grade = gs.pop()
            handle.write(
                f"{smiles}\t{grade}\t{GRADE_ORDER.index(grade)}\t{cell}\t{ligase}\t"
                f"{poi}\t{poi_raw}\n"
            )
    counts["graded rows written"] = sum(1 for v in graded.values() if len(v) == 1)

    print(f"* {'all targets (pooled)' if pooled else args.target}", flush=True)
    for key in (
        *(
            ()
            if pooled
            else (
                f"rows resolving to {wanted_symbol}",
                f"  of which multi-target rows naming {wanted_symbol}",
            )
        ),
        f"{args.endpoint} rows",
        # This used to print "exact DC50 rows" and "numeric with a unit",
        # neither of which any code path sets, so the count that survives
        # parsing was omitted from the table it belongs in.
        "numeric kept",
        "letter grades",
        "dropped: censored",
        "dropped: target not a resolved human protein",
        # The three dmax-only counters. Without them a `--endpoint dmax` run
        # with out-of-range percentages shows `dmax rows` and `numeric kept`
        # differing with nothing accounting for the gap.
        "dropped: unparseable",
        "dropped: above 100 percent",
        "dropped: negative",
        "dropped: unparseable or no unit",
        "dropped: non-positive",
        "dropped: no parseable parent SMILES",
        "dropped: conflicting grades",
        "rows written",
        "distinct compounds",
        "distinct cell lines",
        "distinct canonical POIs",
        "distinct raw target strings",
        "graded rows written",
    ):
        if counts[key]:
            print(f"    {key:38} {counts[key]}", flush=True)
    if excluded_kinds:
        print(
            "  targets excluded as not a resolved human protein "
            "(counted, never given a fold group):",
            flush=True,
        )
        for label, n in sorted(excluded_kinds.items(), key=lambda kv: -kv[1]):
            print(f"    {n:6d}  {label}", flush=True)
    print(f"  numeric labels -> {args.output}", flush=True)
    print(f"  ordered grades -> {grade_path}", flush=True)

    provenance = args.output.with_name(args.output.stem + "_PROVENANCE.json")
    provenance.write_text(
        json.dumps(
            {
                "target": "all (pooled)" if pooled else args.target,
                "endpoint": "pDC50 = -log10(DC50 in molar)",
                "activity_type_kept": "DC50 (exact match only)",
                "replicate_aggregation": "geometric mean of DC50 per (compound, cell line)",
                "censored_rows": "dropped, which truncates the label distribution at the "
                "inactive end; the retained range is the model's "
                "applicability window",
                "grade_edges": "not derivable from this release: no row carries both a "
                "grade and a number, and no (compound, cell line) pair "
                "appears as both. Grades are an ordering only, for an "
                "interval-censored fit.",
                "grade_order_most_to_least_potent": GRADE_ORDER,
                "target_map": str(args.target_map),
                "target_map_sha256": hashlib.sha256(
                    args.target_map.read_bytes()
                ).hexdigest(),
                "poi_column": "canonical HGNC symbols, semicolon-separated and "
                "sorted, from the target map. A composite such as KRAS/CRAF "
                "carries both symbols so that POI-grouped folds put it with "
                "each member rather than in a group of its own.",
                "poi_composites": {
                    raw: ";".join(sorted(symbols))
                    for raw, (symbols, kind) in sorted(target_map.items())
                    if kind == "poi" and len(symbols) > 1
                },
                "targets_excluded": dict(excluded_kinds),
                "rows_per_canonical_poi": {
                    poi: n
                    for poi, n in sorted(
                        Counter(k[3] for k in grouped).items(),
                        key=lambda kv: (-kv[1], kv[0]),
                    )
                },
                "counts": dict(counts),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(f"  provenance     -> {provenance}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
