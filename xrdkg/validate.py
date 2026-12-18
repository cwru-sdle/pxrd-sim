"""CLI for SHACL validation of xrdsim KGs against ``shapes/xrdsim_shapes.ttl``.

Uses ``shaclfast.Validator`` with RDFS inference over ``ontology/xrdsim.ttl``:

    python -m xrdkg.validate kg.jsonld [more.jsonld ...]

Prints PASS/FAIL and up to 20 violation summaries per KG; exits with code 1 if
any KG fails to conform (or parses to 0 triples).
"""
import glob
import os
import sys
import time

from .kgio import load_graph
from .shaclfast import Validator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHAPES = os.path.join(ROOT, "shapes", "xrdsim_shapes.ttl")
ONT = [os.path.join(ROOT, "ontology", "xrdsim.ttl")]


def main(argv=None):
    files = sorted(f for p in (argv or sys.argv[1:]) for f in glob.glob(p))
    if not files:
        print("usage: python -m xrdkg.validate kg.jsonld [...]")
        return 2
    v = Validator(SHAPES, ONT)
    bad, n_tr, t0 = 0, 0, time.time()
    for f in files:
        g = load_graph(f)                                # Unpack named-graph JSON-LD into one Graph
        if len(g) == 0:
            bad += 1
            print(f"FAIL     0 triples parsed  {f}")
            continue
        n_tr += len(g)
        ok, res = v.validate(g)
        print(f"{'PASS' if ok else 'FAIL'}  {len(res):4d} violations  {f}")
        if not ok:
            bad += 1
            for r in sorted(res)[:20]:
                print("      ", r[3][:100], "|", r[0].split("/")[-1], "|", r[1].split("#")[-1])
    print(f"{len(files) - bad}/{len(files)} conform ({n_tr} triples, {time.time() - t0:.1f} s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
