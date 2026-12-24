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

# ---------------------------------------------------------------------------
# REPLICATE RECONCILIATION
# ---------------------------------------------------------------------------
#
# Replicates of one (compound, cell line, ligase, POI) are averaged, and a set
# that disagrees sharply is refused rather than averaged. Averaging a 10-fold
# discrepancy produces a number no experiment reported and no replicate
# supports, sitting between two readings that cannot both be right.
#
# THE THRESHOLDS ARE ON THE LABEL SCALE, which is why the values are converted
# to pDC50 or to a Dmax fraction BEFORE grouping rather than after. A log-unit
# tolerance means nothing applied to molar DC50.
#
#   pDC50: 1.0 log unit of SPREAD (max - min), i.e. a 10-fold discrepancy in
#   DC50. Set against this project's own measurement rather than a convention:
#   the within-(compound, target) replicate SD is 0.405 for SMARCA2 pDC50
#   against a total label SD of 0.851, so 1.0 is about 2.5 replicate SDs and
#   sits well outside ordinary assay noise while staying inside the range the
#   label actually spans. It also agrees with the public curation literature on
#   aggregated potency data, where ~0.5 log units is the measured reproducibility
#   of ChEMBL IC50/Ki and 1 log unit is the usual discard threshold.
#
#   Dmax: 0.30 of SPREAD, on a fraction in [0, 1]. The within-group replicate SD
#   is 0.095 for SMARCA2 Dmax, so 0.30 is about three replicate SDs. It is also
#   the point past which the readings disagree about the biology rather than
#   about the number: 50% and 80% degradation are different outcomes.
#
# These are constants and not flags on purpose. They are curation decisions that
# every reported number depends on, so they belong where they can be read beside
# their derivation, and a sensitivity analysis that moves them is a one-line
# edit recorded in the provenance of the run it produced.
MAX_REPLICATE_SPREAD = {"pdc50": 1.0, "dmax": 0.30}


def reconcile_replicates(values: list[float], max_spread: float):
    """
    Which replicates to average, which to discard, and why.

    Returns `(kept, dropped, status)` as INDICES into `values`. `status` is one
    of `single`, `agree`,
    `outlier_dropped` or `no_consensus`, and is reported per row so a reader can
    tell an averaged measurement from a reconciled one.

    THE RULE: keep the largest subset of replicates that agrees internally,
    provided that subset is a STRICT MAJORITY and is the only subset of its
    size. Everything else is discarded as having no consensus. Agreement means a
    spread at or under `max_spread`, so on sorted values an agreeing subset is a
    contiguous window and the largest one is found by sliding.

    That rule is the maintainer's two stated cases generalized rather than two
    special cases:

      * TWO replicates that disagree -> the largest agreeing subset is a single
        value, which is not a strict majority of two, so BOTH go. Correct:
        nothing distinguishes the good reading from the bad one.
      * THREE where one is off -> the other two agree, 2 of 3 is a majority and
        no other pair agrees, so the outlier alone goes.
      * THREE evenly spread, say 5.0 / 6.0 / 7.0 at a spread of 1.0 -> the low
        pair and the high pair each agree, so there are two subsets of size two
        and no way to choose. The group goes. This is the case a "drop the
        worst" rule would get wrong: an evenly spread triplet has no outlier, it
        has no consensus.
      * FOUR splitting two and two -> the largest agreeing subset is two, which
        is not a strict majority of four. The group goes.
    """
    n = len(values)
    if n == 1:
        return [0], [], "single"
    # Indices into the ORIGINAL list, ordered by value. Indices rather than
    # values because each replicate carries a censoring operator the caller has
    # to keep aligned with it, and two replicates may share a value.
    order = sorted(range(n), key=lambda k: values[k])
    if values[order[-1]] - values[order[0]] <= max_spread:
        return list(range(n)), [], "agree"

    best = 0
    windows = []
    for i in range(n):
        for j in range(i + 1, n + 1):
            if values[order[j - 1]] - values[order[i]] > max_spread:
                break
            if j - i > best:
                best, windows = j - i, [(i, j)]
            elif j - i == best:
                windows.append((i, j))

    # A strict majority, so two replicates never carry a one-value "consensus"
    # and a four-way two-two split is refused rather than resolved by order.
    if best * 2 <= n or len(windows) != 1:
        return [], list(range(n)), "no_consensus"

    i, j = windows[0]
    return sorted(order[i:j]), sorted(order[:i] + order[j:]), "outlier_dropped"



AUTOTPD_FILE = {"protac": "AutoTPDplus-PROTAC.csv", "glue": "AutoTPDplus-MG.csv"}

# An HGNC human gene symbol: upper-case letters and digits, with a hyphen
# allowed. `Degradation_Target_Gene` is already curated, so this is not a
# normalizer -- it is the line between "canonical and simply absent from our
# TPDdb-derived map", which 285 of AutoTPD+'s 368 PROTAC genes are, and
# something that is not a human symbol at all. `Cd274` is the case that
# matters: mouse capitalization for the ortholog of human CD274, which
# upper-casing would silently merge into the human target.
HGNC_LIKE = re.compile(r"^[A-Z0-9]+(?:-[A-Z0-9]+)*$")


def load_autotpd(path: Path, modality: str, target_map, counts) -> list[dict]:
    """
    AutoTPD+ rows reshaped as TPDdb activity rows, so ONE merged set is curated.

    THE MERGE HAPPENS HERE, BEFORE ANYTHING ELSE, which is the maintainer's rule
    of 2026-12-18: merge the two databases into one PROTAC set and one MG set,
    then standardize, deduplicate and reconcile over the union. Doing it the
    other way -- curating each and combining after -- would let the same compound
    survive twice under two spellings and would reconcile replicates only within
    a database, never across them, which is exactly where a disagreement is most
    likely.

    Until 2026-12-18 this script read TPDdb alone while the CORPUS builders
    merged both, so the surrogates were fitted on roughly half the available
    labels: AutoTPD+ carries 4,093 numeric DC50 and 2,390 numeric Dmax rows with
    SMILES, and PARP1's Dmax exists only there.

    AutoTPD+ is the better-structured source and the mapping is mostly direct:
    `Degradation_Target_Gene` is already a canonical symbol, `Cell_Line_STD` a
    standardized cell line and `Recruiter_Gene` the E3 ligase, where TPDdb gives
    free text for all three. The reshaping only has to put them under the names
    the rest of this script reads.

    Each row carries its OWN SMILES and ligase rather than a `TPD ID` into the
    main table, so `context` prefers `__smiles__` and `__ligase__` when they are
    set. `DC50` is in nM throughout the release (verified over all 4,093 rows),
    and `Dmax` is a percentage, which is what `PERCENT` already expects. The
    operator is written back onto the value so the censoring rule -- keep the
    bound, flag the row -- applies to these rows exactly as to TPDdb's.
    """
    source = path / AUTOTPD_FILE[modality]
    if not source.exists():
        raise SystemExit(
            f"\n{source} is missing.\n"
            "The surrogate labels are built from TPDdb AND AutoTPD+ merged, so "
            "this is not optional. Fetch it with\n"
            "    python scripts/download_data.py --source autotpd\n"
            "AutoTPD+ is a living monthly database: re-pull it rather than "
            "reusing a cached copy."
        )

    out: list[dict] = []
    with source.open(encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            smiles = (row.get("SMILES") or "").strip()
            gene = (row.get("Degradation_Target_Gene") or "").strip()
            if not smiles or smiles == "." or not gene or gene == ".":
                counts["autotpd dropped: no SMILES or no target gene"] += 1
                continue
            # THE TARGET FIELD IS `Degradation_Target_Gene`, per the maintainer's
            # decision of 2026-12-18, and it is already a canonical symbol -- so
            # it does not go through `resolve_target`, which exists to normalize
            # TPDdb's free text. A curated map row still wins where one exists,
            # so an alias family or a non-human tag is applied exactly as it is
            # to a TPDdb row and the two databases group together; otherwise the
            # symbol stands for itself when it looks like an HGNC one.
            if gene in target_map:
                symbols, kind, _ = resolve_target(gene, target_map)
                if kind != "poi" or not symbols:
                    counts[f"autotpd dropped: {kind} target {gene}"] += 1
                    continue
                poi = ";".join(sorted(symbols))
            elif HGNC_LIKE.match(gene):
                poi = gene
            else:
                counts["autotpd dropped: target not an HGNC-style human symbol"] += 1
                continue
            cell = (row.get("Cell_Line_STD") or row.get("Cell_Line") or "").strip()
            ligase = (row.get("Recruiter_Gene") or row.get("Recruiter") or "").strip()
            for column, activity_type, unit in (
                ("DC50", "DC50", " nM"),
                ("Dmax", "Dmax", ""),
            ):
                raw = (row.get(column) or "").strip()
                if not raw or raw in (".", "nan"):
                    continue
                try:
                    float(raw)
                except ValueError:
                    counts[f"autotpd dropped: unparseable {column}"] += 1
                    continue
                operator = (row.get(f"{column}_operator") or "").strip()
                # `~` means approximate rather than censored, so it is dropped
                # from the string: CENSORED matches only < > <= >=, and an
                # approximate reading is an exact one with wider error.
                prefix = operator if operator in ("<", ">", "<=", ">=") else ""
                out.append(
                    {
                        "TPD ID": "",
                        "Target Symbols": gene,
                        "__poi__": poi,
                        "__poi_raw__": gene,
                        "__symbols__": frozenset(poi.split(";")),
                        "Activity Type": activity_type,
                        "Activity": f"{prefix}{raw}{unit}",
                        "Cell Line": cell,
                        "__smiles__": smiles,
                        "__ligase__": ligase,
                        "__source__": "autotpd",
                    }
                )
    counts["autotpd rows contributed"] = len(out)
    return out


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


def write_activity_table(args, rows, by_id, pooled, counts, excluded_kinds) -> int:
    """
    Build binary degradation activity labels (`1` = active, `0` = inactive)
    from merged TPDdb + AutoTPD+ DC50 and Dmax records, including censored
    bounds and letter grades.

    Thresholds:
      * DC50 <= 1 uM (pDC50 >= 6.0) -> active (exact, `<`, `<=`);
        DC50 > 1 uM (pDC50 < 6.0, or `>`/`>=` at >= 1 uM) -> inactive;
        letter grades A/B -> active, D -> inactive (C skipped as borderline).
      * Dmax >= 50% (0.50) -> active (exact, `>`, `>=`);
        Dmax < 50% (or `<`/`<=` at <= 50%) -> inactive.
    Ambiguous censored readings (e.g., `DC50 > 10 nM`, `Dmax < 80%`) are
    skipped rather than guessed. When both DC50 and Dmax votes exist for one
    (smiles, cell_line, ligase, poi) group, both must pass for active (`1`);
    any strict-majority inactive endpoint classifies the group as inactive.
    """
    from rdkit import Chem

    def _classify_dc50(raw_str: str, op: str):
        if GRADE.match(raw_str):
            g = GRADE.match(raw_str).group(1).upper()
            if g in ("A", "B"):
                return 1
            if g == "D":
                return 0
            counts["dropped: borderline grade C"] += 1
            return None
        m = NUMERIC.match(raw_str)
        if not m:
            counts["dropped: unparseable DC50"] += 1
            return None
        molar = float(m.group(1)) * UNITS[m.group(2).lower().replace("u", "µ")]
        if molar <= 0:
            return None
        pdc50 = -math.log10(molar)
        if op in ("", "<", "<="):
            if pdc50 >= 6.0:
                return 1
            if op == "":
                return 0
            counts["dropped: ambiguous censored DC50"] += 1
            return None
        # op in (">", ">=", "≥")
        if pdc50 <= 6.0:
            return 0
        counts["dropped: ambiguous censored DC50"] += 1
        return None

    def _classify_dmax(raw_str: str, op: str):
        m = PERCENT.match(raw_str)
        if not m:
            counts["dropped: unparseable Dmax"] += 1
            return None
        pct = float(m.group(1))
        if pct < 0 or pct > DMAX_CEILING:
            counts["dropped: out-of-range Dmax"] += 1
            return None
        frac = pct / 100.0
        if op in ("", ">", ">=", "≥"):
            if frac >= 0.50:
                return 1
            if op == "":
                return 0
            counts["dropped: ambiguous censored Dmax"] += 1
            return None
        # op in ("<", "<=", "≤")
        if frac <= 0.50:
            return 0
        counts["dropped: ambiguous censored Dmax"] += 1
        return None

    dc50_votes = defaultdict(list)
    dmax_votes = defaultdict(list)
    all_keys = set()

    for r in rows:
        atype = (r.get("Activity Type") or "").strip()
        is_dc50 = bool(DC50_TYPE.match(atype))
        is_dmax = bool(DMAX_TYPE.match(atype))
        if not (is_dc50 or is_dmax):
            continue
        raw = (r.get("Activity") or "").strip()
        op = ""
        hit = CENSORED.search(raw)
        if hit:
            op = hit.group(0)
            raw = CENSORED.sub("", raw).strip()
        vote = _classify_dc50(raw, op) if is_dc50 else _classify_dmax(raw, op)
        if vote is None:
            continue

        tpd = (r.get("TPD ID") or "").strip()
        parent = by_id.get(tpd, {})
        smiles_raw = (r.get("__smiles__") or parent.get("SMILES") or "").strip()
        mol = Chem.MolFromSmiles(smiles_raw) if smiles_raw else None
        if mol is None:
            counts["dropped: no parseable parent SMILES"] += 1
            continue
        key = (
            Chem.MolToSmiles(mol),
            (r.get("Cell Line") or "").strip().lower() or "unspecified",
            (r.get("__ligase__") or parent.get("Ligase") or "").strip().lower()
            or "unspecified",
            r["__poi__"],
            r["__poi_raw__"],
        )
        all_keys.add(key)
        if is_dc50:
            dc50_votes[key].append(vote)
        else:
            dmax_votes[key].append(vote)

    def _majority(votes: list[int]):
        if not votes:
            return None
        ones = sum(votes)
        zeros = len(votes) - ones
        if ones > zeros:
            return 1
        if zeros > ones:
            return 0
        return None

    written = 0
    positives = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        handle.write(
            "smiles\tactivity\tcell_line\tligase\tpoi\tpoi_raw\tn_votes\tsource_endpoints\n"
        )
        for key in sorted(all_keys):
            v_dc = _majority(dc50_votes.get(key, []))
            v_dm = _majority(dmax_votes.get(key, []))
            if dc50_votes.get(key) and v_dc is None:
                counts["dropped: tied DC50 votes"] += 1
                continue
            if dmax_votes.get(key) and v_dm is None:
                counts["dropped: tied Dmax votes"] += 1
                continue
            if v_dc is not None and v_dm is not None:
                label = 1 if (v_dc == 1 and v_dm == 1) else 0
                src_ep = "dc50+dmax"
            elif v_dc is not None:
                label = v_dc
                src_ep = "dc50"
            elif v_dm is not None:
                label = v_dm
                src_ep = "dmax"
            else:
                continue
            smiles, cell, ligase, poi, poi_raw = key
            n_votes = len(dc50_votes.get(key, [])) + len(dmax_votes.get(key, []))
            handle.write(
                f"{smiles}\t{label}\t{cell}\t{ligase}\t{poi}\t{poi_raw}\t"
                f"{n_votes}\t{src_ep}\n"
            )
            written += 1
            positives += label

    counts["rows written"] = written
    counts["active (1)"] = positives
    counts["inactive (0)"] = written - positives
    print(f"* {'all targets (pooled)' if pooled else args.target} [activity]", flush=True)
    print(f"    rows written                           {written}", flush=True)
    print(f"    active (1)                             {positives}", flush=True)
    print(f"    inactive (0)                           {written - positives}", flush=True)
    print(f"  activity labels -> {args.output}", flush=True)
    if written == 0:
        print("FATAL: no usable activity records found.", file=sys.stderr)
        return 1

    provenance = args.output.with_name(args.output.stem + "_PROVENANCE.json")
    provenance.write_text(
        json.dumps(
            {
                "target": "all (pooled)" if pooled else args.target,
                "modality": args.modality,
                "endpoint": "binary degradation activity (1=active, 0=inactive)",
                "rule": "DC50 <= 1 uM (pDC50 >= 6.0) or grade A/B, and Dmax >= 50%; "
                "when both endpoints exist for one (compound, cell_line, ligase, poi) "
                "group, both must pass for 1.",
                "counts": dict(counts),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--raw", type=Path, default=Path("data/raw/tpddb"))
    # The same default and the same name as tpddb-create-dataset.py's, so the
    # corpus and the labels are built from one pair of directories.
    ap.add_argument(
        "--autotpd-dir",
        type=Path,
        default=Path("data/raw/autotpd/"),
        help="AutoTPD+ directory, merged with TPDdb before curation.",
    )
    ap.add_argument(
        "--target",
        required=True,
        help="exact Target Symbols value, e.g. SMARCA2, or `all` for the "
        "pooled multi-target table. The pooled table is what POI-grouped "
        "cross-validation needs: with one target per file there is no unseen "
        "target to hold out, and it is also the table the pooled-ensemble "
        "oracle design in AGENTS.md is fitted on.",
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
        choices=("pdc50", "dmax", "activity", "selectivity"),
        default="pdc50",
        help=(
            "pdc50 is -log10(DC50 in molar), the potency. dmax is the maximum "
            "fraction of the protein degraded, in [0, 1]. activity is a binary "
            "degradation classification label (1 = active degrader: DC50 <= 1 uM "
            "and/or Dmax >= 50%%, including censored and graded records; 0 = "
            "inactive), used as a continuous-probability activity gate in RL. "
            "selectivity is a binary ANNOTATION label read off the main table "
            "rather than a measurement read off the activity table, 1 when the "
            "only protein a molecule is annotated against is --target."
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

    # ONE MERGED SET, BEFORE CURATION. See load_autotpd for why the order
    # matters: merge the two databases first, then standardize, deduplicate and
    # reconcile over the union, so the same compound cannot survive twice under
    # two spellings and a replicate disagreement ACROSS the two databases is
    # reconciled rather than invisible. The selectivity endpoint returned above
    # and reads the main table alone -- its label is an annotation about what
    # TPDdb reports rather than a measurement, and AutoTPD+ carries no such
    # annotation.
    counts["tpddb activity rows"] = len(act_rows)
    act_rows = act_rows + load_autotpd(args.autotpd_dir, args.modality, target_map, counts)
    counts["merged activity rows"] = len(act_rows)

    rows = list(act_rows)

    # Resolve every row's target to a canonical symbol set before selecting a
    # target, so selection and grouping agree about what a target is. Filtering
    # on the raw string first and canonicalizing afterward meant `--target AR`
    # kept the rows spelled exactly `AR` and dropped `AR L702H`, `AR T878A` and
    # `AR-V7`, which this map resolves to AR -- so the per-target tables and the
    # pooled table disagreed, and AGENTS.md's "AR merges its aliases and
    # mutants" was false of the code that built AR's labels. An out-of-date map
    # fails here rather than producing a `poi` column that silently splits one
    # protein across two groups.
    excluded_kinds = defaultdict(int)
    kept_rows = []
    for r in rows:
        # An AutoTPD+ row arrives already resolved -- its target column is a
        # curated gene symbol, not free text -- so it skips the normalizer and
        # the raise below. See load_autotpd. Everything after this point treats
        # the two databases identically, which is what merging before curation
        # is for.
        if r.get("__poi__"):
            kept_rows.append(r)
            continue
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

    if args.endpoint == "activity":
        return write_activity_table(args, rows, by_id, pooled, counts, excluded_kinds)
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
    censored_ops: Counter = Counter()
    for r in selected:
        raw = (r.get("Activity") or "").strip()
        # CENSORED VALUES ARE KEPT AT THE BOUND. Decided by the maintainer on
        # 2026-12-18; until then every one was dropped, which removed 685 of
        # 4,093 AutoTPD+ DC50 rows and cut in two directions at once -- the
        # `>` rows are the measured INACTIVES, which a reward fitted only on
        # compounds that worked has never seen, and the `<` rows are the MOST
        # POTENT compounds in the set, whose removal truncates the very tail
        # the optimization is shaped to reach.
        #
        # THE COST, STATED PLAINLY BECAUSE IT IS REAL AND WAS ACCEPTED: for `>`
        # this is not what the experiment measured. `DC50 > 10000 nM` means the
        # assay reached 10 uM without 50% degradation, so the true value is
        # above 10 uM and may not exist at all; recording pDC50 5.00 asserts a
        # potency for a compound shown to be inactive and pulls it into the
        # middle of the label range rather than past its weak end. `<` and `<=`
        # are the benign direction -- the true value is beyond the bound in the
        # potent direction, so the label understates a real compound. Every such
        # row is flagged in the `censored` column and counted per operator here,
        # so a later fit can exclude or down-weight them without re-deriving
        # which they were.
        operator = ""
        hit = CENSORED.search(raw)
        if hit:
            operator = hit.group(0)
            raw = CENSORED.sub("", raw).strip()
        r["__censored__"] = operator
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
    # Counted over the rows that were KEPT, not the ones that carried an
    # operator. Stripping `>` does not make the rest of the field parseable --
    # a censored row with no unit still falls to `dropped: unparseable or no
    # unit` -- so counting at detection reported 168 censored against 154 rows
    # kept for KRAS pDC50, a figure that cannot be true of the table it
    # describes.

    def context(record):
        tpd = (record.get("TPD ID") or "").strip()
        parent = by_id.get(tpd, {})
        # An AutoTPD+ row carries its own structure and ligase and has no TPD ID
        # to look up; a TPDdb row carries neither and resolves through the main
        # table. One expression rather than two code paths, so the merged set is
        # curated, grouped and reconciled identically whichever database a row
        # came from -- which is the whole point of merging first.
        smiles = (record.get("__smiles__") or parent.get("SMILES") or "").strip()
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        return (
            tpd,
            Chem.MolToSmiles(mol) if mol is not None else None,
            (record.get("Cell Line") or "").strip().lower() or "unspecified",
            (record.get("__ligase__") or parent.get("Ligase") or "")
            .strip()
            .lower()
            or "unspecified",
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
    # GROUPED ON THE LABEL SCALE, not the measured one. pDC50 is stored here as
    # -log10(molar) and Dmax as a fraction, so the arithmetic mean below is the
    # mean of the label and the replicate-spread threshold is in label units. It
    # used to store molar DC50 and take the geometric mean, which is the same
    # number -- the geometric mean of DC50 is the arithmetic mean of pDC50 -- but
    # a spread tolerance in log units cannot be applied to a molar value, so the
    # conversion has to come first.
    grouped = defaultdict(list)
    for record, value in numeric:
        tpd, smiles, cell, ligase, poi, poi_raw = context(record)
        if not smiles:
            counts["dropped: no parseable parent SMILES"] += 1
            continue
        label_value = value if is_dmax else -math.log10(value)
        grouped[(smiles, cell, ligase, poi, poi_raw)].append(
            (label_value, record.get("__censored__") or "")
        )

    max_spread = MAX_REPLICATE_SPREAD[args.endpoint]
    written = 0
    no_consensus = []
    refused_keys = set()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        handle.write(
            f"smiles\t{args.endpoint}\tcell_line\tligase\tpoi\tpoi_raw"
            "\tn_replicates\tcensored"
            "\treplicate_spread\treplicates_dropped\treplicate_status\n"
        )
        for (smiles, cell, ligase, poi, poi_raw), pairs in sorted(grouped.items()):
            values = [v for v, _ in pairs]
            spread = max(values) - min(values)
            kept_idx, dropped_idx, status = reconcile_replicates(values, max_spread)
            counts[f"replicate groups: {status}"] += 1
            if not kept_idx:
                # NO LABEL IS WRITTEN FOR A GROUP WITH NO CONSENSUS. Averaging it
                # would put a number between two readings that cannot both be
                # right, and nothing downstream could tell it from a measurement.
                # Every one is listed in the provenance, so the decision is
                # auditable without re-deriving which groups they were.
                refused_keys.add((smiles, cell, ligase, poi, poi_raw))
                no_consensus.append(
                    {
                        "smiles": smiles,
                        "cell_line": cell,
                        "poi": poi,
                        "values": [round(v, 4) for v in values],
                        "spread": round(spread, 4),
                    }
                )
                continue
            kept = [values[i] for i in kept_idx]
            # Arithmetic mean of the LABEL, for both endpoints, as the maintainer
            # settled on 2026-12-18. For Dmax that is the mean of a bounded
            # fraction; for pDC50 it is the mean of a log, which is the geometric
            # mean of DC50 and the only mean of a potency that is not dominated
            # by the weakest replicate.
            label = sum(kept) / len(kept)
            # `censored` carries the operators of the KEPT replicates only --
            # `.` when every one was exact. A dropped outlier's operator is not
            # reported here, because it did not reach the label.
            operators = sorted({pairs[i][1] for i in kept_idx if pairs[i][1]})
            for i in kept_idx:
                if pairs[i][1]:
                    censored_ops[pairs[i][1]] += 1
            handle.write(
                f"{smiles}\t{label:.4f}\t{cell}\t{ligase}\t{poi}\t{poi_raw}\t"
                f"{len(kept)}\t{';'.join(operators) or '.'}\t"
                f"{spread:.4f}\t{len(dropped_idx)}\t{status}\n"
            )
            written += 1
    counts["rows written"] = written
    counts["censored kept at the bound"] = sum(censored_ops.values())
    # Over the rows WRITTEN, not the groups formed: a group refused for having no
    # consensus contributes no compound, no cell line and no POI to the table,
    # and counting it here would describe a file that was not produced.
    kept_keys = [k for k in grouped if k not in refused_keys]
    counts["distinct compounds"] = len({k[0] for k in kept_keys})
    counts["distinct cell lines"] = len({k[1] for k in kept_keys})
    counts["distinct canonical POIs"] = len({k[3] for k in kept_keys})
    counts["distinct raw target strings"] = len({k[4] for k in kept_keys})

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
        "tpddb activity rows",
        "autotpd rows contributed",
        "merged activity rows",
        f"{args.endpoint} rows",
        # This used to print "exact DC50 rows" and "numeric with a unit",
        # neither of which any code path sets, so the count that survives
        # parsing was omitted from the table it belongs in.
        "numeric kept",
        "letter grades",
        "censored kept at the bound",
        "replicate groups: single",
        "replicate groups: agree",
        "replicate groups: outlier_dropped",
        "replicate groups: no_consensus",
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

    # AN EMPTY LABEL TABLE IS A DATA FACT, AND IT HAS TO BE SAID HERE. Until
    # 2026-12-18 this wrote a header-only TSV, exited 0, and left the next step
    # to discover it: `train-surrogate.py` then raised "No parseable molecules in
    # the input", which reads as a SMILES problem and is not one. PARP1 is the
    # live case -- 12 measurements, every one of them pDC50 and none Dmax -- so
    # `--target PARP1 --endpoint dmax` asks for a combination TPDdb does not
    # contain. BTK is the same shape in reverse and EGFR has two Dmax compounds.
    # A ragged target-by-endpoint grid is the shape of this data, so the caller
    # has to be able to tell "nothing measured" from "something broke", which a
    # zero and a non-zero exit do and an empty file does not.
    if not grouped:
        resolved = next(
            (v for k, v in counts.items() if k.startswith("rows resolving to ")), 0
        )
        print(
            f"\nFATAL: no {args.endpoint} measurements for "
            f"{'all targets (pooled)' if pooled else args.target}.\n"
            f"  {resolved} row(s) resolved to it and none carried a usable "
            f"{args.endpoint} value.\n"
            "This target-endpoint pair is absent from TPDdb rather than "
            "broken: the grid is ragged, and PARP1 carries pDC50 and no Dmax.\n"
            "A caller fitting both endpoints should skip this one and say so, "
            "not treat the empty table as a fit.",
            file=sys.stderr,
        )
        return 1

    provenance = args.output.with_name(args.output.stem + "_PROVENANCE.json")
    provenance.write_text(
        json.dumps(
            {
                "target": "all (pooled)" if pooled else args.target,
                "endpoint": "pDC50 = -log10(DC50 in molar)",
                "activity_type_kept": "DC50 (exact match only)",
                "replicate_aggregation": "geometric mean of DC50 per (compound, cell line)",
                "censored_rows": "KEPT AT THE BOUND, with the operator recorded in the "
                "`censored` column of each row. Decided 2026-12-18; "
                "they were dropped before that, which truncated the "
                "label distribution at BOTH ends -- `>` rows are the "
                "measured inactives and `<` rows the most potent "
                "compounds. The known cost is that a `>` bound is not "
                "what the assay measured: `DC50 > 10000 nM` means 50% "
                "degradation was never reached, so the true value is "
                "above the bound and may not exist, and recording it "
                "as the bound asserts a potency for a compound shown "
                "to be inactive. `<` and `<=` err the benign way, "
                "understating a real compound. Filter on `censored` "
                "to exclude or down-weight them.",
                "censored_operators_kept": dict(censored_ops),
                "replicate_aggregation_rule": (
                    "Arithmetic mean of the LABEL for both endpoints (pDC50 and "
                    "Dmax), over the replicates that agree. Settled 2026-12-18. "
                    f"Replicates of one (compound, cell line, ligase, POI) "
                    f"spreading more than {max_spread} label unit(s) are "
                    "reconciled rather than averaged: the largest internally "
                    "agreeing subset is kept when it is a strict majority and is "
                    "the only subset of its size, and the rest are discarded. Two "
                    "disagreeing replicates therefore both go, a lone outlier "
                    "among three goes alone, and an evenly spread triplet or a "
                    "two-two split is refused entirely -- those have no outlier, "
                    "they have no consensus. Per-row: `replicate_spread` is the "
                    "full spread before reconciliation, `replicates_dropped` the "
                    "number discarded, `replicate_status` which case applied."
                ),
                "max_replicate_spread": max_spread,
                "replicate_groups_refused": len(no_consensus),
                "replicate_groups_refused_detail": no_consensus,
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
