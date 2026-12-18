#!/usr/bin/env python3
"""Generate simulated powder XRD patterns and causal knowledge graphs for one spec.

Examples:
    python run.py specs/ceo2_A.yaml --mode representative --out out/
    python run.py specs/ceo2_A.yaml --mode lhs --start 0 --count 10000 --out out/
    python run.py specs/ceo2_A.yaml --mode interventions --out out/
    python run.py specs/mp/mp-149_B.yaml --mode canonical --out out/

Modes:
  representative  A small slice of the Latin-hypercube design plus one
                  intervention family, with the GSAS-II identifiability pass
                  enabled on every pattern (useful for sanity checks).
  lhs             Rows [start, start + count) of the space-filling design.
                  Because the full design is deterministic given (spec, seed,
                  n_total), large runs can be sharded across --start/--count.
  interventions   The spec's do-intervention families (anchors x nodes x levels).
  canonical       Single pattern for a fully fixed spec (e.g. specs/mp/*.yaml):
                  design size 1, no identifiability pass.

Set GSASII_PATH to the directory containing the GSASII package.
The design is a pure function of (spec, seed, n_total), so any pattern can be
regenerated from its ID alone.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xrdkg import spec as SP                        # noqa: E402
from xrdkg.pipeline import Pipeline, _json_default, config_seed  # noqa: E402
from xrdkg.prior import latin_hypercube             # noqa: E402
from xrdkg.tables import kg_tables, write_tables    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--mode", default="representative", choices=["representative", "lhs", "interventions", "canonical"])
    ap.add_argument("--out", default="out")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-total", type=int, default=10000, help="size of the space-filling design")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--identifiability", action="store_true", help="GSAS-II refine-at-truth on every pattern")
    ap.add_argument("--no-signature-gate", action="store_true",
                    help="skip the type-signature gate (only to bootstrap ontology/type_signatures.json after an "
                         "ontology change: generate, run check_properties.py --write-signatures, regenerate)")
    a = ap.parse_args()

    # Canonical specs have all causes fixed, so only a single design row is needed.
    if a.mode == "canonical":
        a.n_total, a.start, a.count = 1, 0, 1
    spec = SP.load(a.spec)
    out = os.path.join(a.out, spec.name)
    os.makedirs(out, exist_ok=True)
    pl = Pipeline(spec, os.path.join(out, "_gsas"), check_signatures=not a.no_signature_gate)

    # Generate the full Latin-hypercube matrix deterministically from (seed, spec.name)
    # so different --start/--count shards slice into the exact same design.
    U = latin_hypercube(a.n_total, pl.prior.n_dims, config_seed(a.seed, spec.name))
    ident = a.identifiability or a.mode == "representative"

    jobs = []   # (pid, u, row, do, intervention)
    if a.mode in ("representative", "lhs", "canonical"):
        rows = range(a.start, a.start + a.count)
        jobs += [(f"{spec.name}_L{r:06d}", U[r], r, None, None) for r in rows]
    if a.mode in ("representative", "interventions"):
        iv = spec.raw.get("interventions", {})
        n_anchor = 1 if a.mode == "representative" else int(iv.get("anchors", 100))
        anchors = np.linspace(0, a.n_total - 1, n_anchor).astype(int)
        for ar in anchors:
            for node in iv.get("nodes", []):
                for li, lev in enumerate(pl.prior.intervention_levels(node, int(iv.get("levels", 5)))):
                    pid = f"{spec.name}_I{ar:06d}_{node}_{li}"
                    jobs.append((pid, U[ar], int(ar), {node: lev},
                                 {"anchor": f"{spec.name}_L{ar:06d}", "node": node, "value": lev}))
            # Ensure the unperturbed baseline pattern for each anchor is also generated.
            if f"{spec.name}_L{ar:06d}" not in [j[0] for j in jobs]:
                jobs.append((f"{spec.name}_L{ar:06d}", U[ar], int(ar), None, None))

    report, tables = [], []
    t0 = time.time()
    for k, (pid, u, row, do, inter) in enumerate(jobs):
        res = pl.run_one(pid, u, a.seed, row, do=do, intervention=inter, identifiability=ident, outdir=out)
        rep = dict(res["report"], pid=pid, n_confounded=len(res["kg"]["xrdsim:hasConfoundingRelation"]))
        report.append(rep)
        tables.append(kg_tables(res["kg"]))
        if rep["fails"]:
            print(f"FAIL {pid}: {rep['fails']}")
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{len(jobs)}  {(time.time() - t0) / (k + 1):.2f} s/pattern")

    # Write combined node/edge tables and the run summary report for this slice.
    write_tables(tables, os.path.join(out, f"tables_{a.mode}_{a.start}"))
    summ = {"configuration": spec.name, "mode": a.mode, "n": len(jobs), "seed": a.seed, "n_total": a.n_total,
            "spec_digest": spec.digest(), "seconds_per_pattern": (time.time() - t0) / max(len(jobs), 1),
            "n_fail": sum(bool(r["fails"]) for r in report),
            "worst": {k: max(r[k] for r in report) for k in report[0] if isinstance(report[0][k], float)},
            "patterns": report}
    with open(os.path.join(out, f"report_{a.mode}_{a.start}.json"), "w") as f:
        json.dump(summ, f, indent=1, default=_json_default)
    print(f"{spec.name}: {len(jobs)} patterns, {summ['n_fail']} failing closure, "
          f"{summ['seconds_per_pattern']:.2f} s/pattern -> {out}")


if __name__ == "__main__":
    main()
