#!/usr/bin/env python
"""
Download candidate cage structures from the Crystallography Open Database.

    # metal-organic candidates, for the task corpus
    python scripts/cod-fetch-cages.py --metal --output data/raw/cod_moc

    # metal-free candidates, for the prior corpus
    python scripts/cod-fetch-cages.py --organic --output data/raw/cod_organic

    # see what a query would return without downloading anything
    python scripts/cod-fetch-cages.py --metal --count-only

Then convert:

    python scripts/cage-create-dataset.py --source moc \
        --input-dir data/raw/cod_moc --output data/datasets/cage_moc/cage_moc.sdf

WHY COD. It is public domain: "all data on this site have been placed in the
public domain by the contributors." **Do not add MCD or CSD-derived structures:
we have no licence for them.** Acknowledge the original depositors regardless;
public domain is not anonymity.

**THIS SCRIPT FETCHES CANDIDATES, NOT CAGES.** COD has no "is a cage" field, so
the queries below select on elements and cell volume, which also catches MOFs,
coordination polymers and large organometallics -- in the metal case, the great
majority of hits. The actual cage test is `cage-create-dataset.py`: a single
connected component, at least two metal vertices, each at a coordination number
its element supports. Expect to discard most of what this downloads. That is the
intended division of labor and not a defect in either half.
"""
from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

COD_RESULT = "https://www.crystallography.net/cod/result.php"
COD_CIF = "https://www.crystallography.net/cod/{number}.cif"

# Cage-forming metals, kept in step with `CAGE_METALS` in
# scripts/cage-create-dataset.py and src/metrics/_filters.py. COD's API takes at
# most eight element constraints and treats repeated `elN` as a conjunction, so
# the metals are queried one at a time and the results unioned.
CAGE_METALS = ("Fe", "Co", "Ni", "Zn", "Cu", "Mn", "Ru", "Pd", "Pt", "Ga")

# A discrete M4L6 cage sits in a large cell. 8,000 A^3 is a floor chosen to keep
# the smaller M2L4 assemblies in range rather than to isolate cages, which this
# query cannot do; see the module docstring. Applied client-side -- COD ignores
# a volume bound in the query string; see `query`.
DEFAULT_VOLMIN = 8000

# COD rate-limits and refused two of the first seven probes made against it on
# 2026-12-14. One request per this many seconds, and a bounded retry, because a
# polite client is the condition of keeping this route open.
#
# BE AWARE OF THE PAYLOAD. With no usable server-side volume filter, each metal
# query returns the whole element match: a single Fe/N/C response measured 39 MB
# of JSON, so a full ten-metal sweep moves a few hundred megabytes. It is a
# one-time cost and it is COD's bandwidth, so run the sweep once, keep the
# output, and use --count-only while you are still deciding.
REQUEST_INTERVAL_S = 1.5
MAX_RETRIES = 3


def _get(url: str, *, binary: bool = False):
    """One rate-limited GET with bounded retries."""
    last: Exception = RuntimeError("no request was made")
    for attempt in range(MAX_RETRIES):
        time.sleep(REQUEST_INTERVAL_S)
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "cage-dataset-builder/1.0"}
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = response.read()
            return payload if binary else payload.decode("utf-8", "replace")
        except (urllib.error.URLError, TimeoutError, OSError,
                http.client.HTTPException) as error:
            # http.client.IncompleteRead belongs here and is not an OSError.
            # The element queries return tens of megabytes each -- a single
            # Fe/N/C response was 39 MB on 2026-12-14 -- and a connection that
            # drops part-way through raises IncompleteRead, which went uncaught
            # and killed the run after the download had already been paid for.
            last = error
            time.sleep(REQUEST_INTERVAL_S * (2**attempt))
    raise RuntimeError(f"{url} failed after {MAX_RETRIES} attempts: {last}")


def query(params: dict, volmin: int) -> list:
    """
    COD entries matching `params` and at least `volmin` cubic angstroms.

    THE VOLUME FILTER IS APPLIED HERE, NOT BY THE API, and that is deliberate.
    Passing `volmin` to COD is silently ignored: measured 2026-12-14, the query
    `el1=Fe&el2=N&el3=C&volmin=8000` returned 19,212 rows whose cell volumes ran
    from 24 to 459,764 cubic angstroms, so the bound did nothing and the row
    count was the unfiltered element match. A server-side filter that is quietly
    dropped is worse than none: it would have had this script download the whole
    element match -- about 126,000 CIFs -- while reporting a volume-selected set.
    Every row carries `vol`, so the filter is applied to what comes back.
    """
    url = f"{COD_RESULT}?{urllib.parse.urlencode({'format': 'json', **params})}"
    text = _get(url)
    if not text.strip().startswith("["):
        raise RuntimeError(
            f"COD returned something that is not a JSON array for {url}:\n"
            f"{text[:300]}\n"
            "The API shape may have changed, or this is a rate-limit page."
        )
    rows = json.loads(text)
    kept = []
    for row in rows:
        try:
            if float(row.get("vol") or 0) >= volmin:
                kept.append(row)
        except (TypeError, ValueError):
            continue
    return kept


def metal_candidates(volmin: int) -> dict:
    """
    Candidate metal-organic entries, keyed by COD number.

    One query per metal, unioned. Each asks for that metal together with carbon
    and nitrogen, which is what a subcomponent self-assembled cage is made of --
    an imine or pyridyl donor set around a metal vertex.
    """
    found: dict = {}
    for metal in CAGE_METALS:
        rows = query({"el1": metal, "el2": "N", "el3": "C"}, volmin)
        new = 0
        for row in rows:
            number = row.get("file")
            if number and number not in found:
                found[number] = row
                new += 1
        print(f"    {metal:3} {len(rows):6d} hits, {new:6d} new", flush=True)
    return found


def organic_candidates(volmin: int) -> dict:
    """
    Candidate metal-free entries, by name rather than by element.

    There is no element signature for "organic cage" -- C, N and O describe most
    of the database -- so this searches the chemical-name text instead, which is
    precise where it hits and silent where a depositor named the compound
    systematically. It will miss far more than it finds, and the alternative,
    pulling every large C/N/O cell, is most of COD.
    """
    found: dict = {}
    for term in ("cage", "capsule", "cryptand", "cryptophane", "cucurbit",
                 "calixarene", "macrocycle", "tetrahedron"):
        try:
            rows = query({"text": term}, volmin)
        except RuntimeError as error:
            print(f"    {term:12} FAILED: {error}", flush=True)
            continue
        new = 0
        for row in rows:
            number = row.get("file")
            if number and number not in found:
                found[number] = row
                new += 1
        print(f"    {term:12} {len(rows):6d} hits, {new:6d} new", flush=True)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--metal", action="store_true",
                      help="metal-organic candidates, for the task corpus")
    mode.add_argument("--organic", action="store_true",
                      help="metal-free candidates, for the prior corpus")
    parser.add_argument("--output", type=Path,
                        help="directory to write CIFs into")
    parser.add_argument("--volmin", type=int, default=DEFAULT_VOLMIN,
                        help="minimum unit-cell volume in cubic angstroms")
    parser.add_argument(
        "--metals", nargs="+", metavar="EL", default=None,
        help="restrict the sweep to these metals instead of all of "
             f"{', '.join(CAGE_METALS)}. Each metal costs one query returning "
             "the whole element match -- tens of megabytes -- so a pilot should "
             "name one. Fe is the obvious choice: Fe4L6 subcomponent "
             "self-assembly is the canonical cage architecture.",
    )
    parser.add_argument("--count-only", action="store_true",
                        help="report what the query matches and download nothing")
    parser.add_argument("--limit", type=int, default=None,
                        help="stop after this many downloads, for a trial run")
    args = parser.parse_args()

    if not args.count_only and args.output is None:
        parser.error("--output is required unless --count-only is given")

    if args.metals:
        unknown = [m for m in args.metals if m not in CAGE_METALS]
        if unknown:
            parser.error(
                f"{unknown} are not cage metals. Choose from {list(CAGE_METALS)}; "
                "the set is kept in step with CAGE_METALS in "
                "scripts/cage-create-dataset.py and src/metrics/_filters.py."
            )
        globals()["CAGE_METALS"] = tuple(args.metals)

    print(f"* Querying COD (volmin {args.volmin} A^3). "
          f"One request per {REQUEST_INTERVAL_S} s; this is not fast.", flush=True)
    found = (metal_candidates if args.metal else organic_candidates)(args.volmin)

    print(f"\n* {len(found)} distinct candidate entries.", flush=True)
    print("  These are CANDIDATES. The cage test is cage-create-dataset.py, "
          "which will reject most of them.", flush=True)
    if args.count_only:
        return 0

    args.output.mkdir(parents=True, exist_ok=True)
    numbers = sorted(found, key=int)
    if args.limit:
        numbers = numbers[: args.limit]
    print(f"\n* Downloading {len(numbers)} CIFs into {args.output}.", flush=True)

    written = skipped = failed = 0
    for i, number in enumerate(numbers, 1):
        path = args.output / f"cod_{number}.cif"
        if path.exists():
            skipped += 1
            continue
        try:
            path.write_bytes(_get(COD_CIF.format(number=number), binary=True))
            written += 1
        except RuntimeError as error:
            print(f"    {number}: {error}", flush=True)
            failed += 1
        if i % 50 == 0:
            print(f"    {i}/{len(numbers)}", flush=True)

    # Provenance beside the structures, as every other corpus here carries.
    (args.output / "PROVENANCE.json").write_text(json.dumps({
        "source": "Crystallography Open Database",
        "source_url": COD_RESULT,
        "license": "public domain; acknowledge the original depositors",
        "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "query": {"mode": "metal" if args.metal else "organic",
                  "volmin": args.volmin,
                  "metals": list(CAGE_METALS) if args.metal else None},
        "n_candidates": len(found),
        "n_written": written,
        "n_skipped_existing": skipped,
        "n_failed": failed,
        "note": "Candidates only. The cage test is scripts/cage-create-dataset.py.",
    }, indent=2, sort_keys=True))

    print(f"\n* Wrote {written}, skipped {skipped} already present, "
          f"{failed} failed.", flush=True)
    print(f"  Next:  python scripts/cage-create-dataset.py --source "
          f"{'moc' if args.metal else 'organic'} --input-dir {args.output} "
          f"--output <...>.sdf", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
