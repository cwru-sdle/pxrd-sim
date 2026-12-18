#!/usr/bin/env python3
"""E2: execute all 14 SPARQL competency questions and cross-check against the JSON oracle.

    python evaluation/e2_cq/run_cq.py --release /path/to/release --sample 1000 --workers 32
    python evaluation/e2_cq/run_cq.py --kgs samples/kgs

For each KG, loads the RDF triples into an in-memory pyoxigraph store, runs every
SPARQL query in competency_questions.CQS, expands compact IRIs in the independent
JSON-tree oracle output using the KG's @context, and compares both result multisets
after float normalization alongside physical closure checks.

Writes evaluation/results/e2/:
  cq_summary.json      per-CQ agreement counts, row totals, median/max query ms, check failures
  cq_per_kg.parquet    per-KG result table
  queries/CQn.rq       standalone SPARQL query files
  examples/CQn_<id>.tsv sample outputs from the first KG
"""
import argparse
import collections
import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from common import graph_of_text, ids_of, kg_path, out_dir, pattern_node, pmap, read_kg_text, write_json  # noqa: E402
import competency_questions as Q  # noqa: E402


def expand(v, ctx):
    """Expand a compact CURIE string from the JSON oracle (e.g. 'xrdsim:Foo') to a full IRI."""
    if isinstance(v, str) and ":" in v and " " not in v and not v.startswith("http"):
        p, rest = v.split(":", 1)
        if isinstance(ctx.get(p), str):
            return ctx[p] + rest
    return v


def ox_value(t):
    """Convert a pyoxigraph term (Literal, NamedNode, BlankNode, or None) to a Python value."""
    import pyoxigraph as ox
    if t is None:
        return None
    if isinstance(t, ox.Literal):
        dt = t.datatype.value
        if dt.endswith("#boolean"):
            return t.value == "true"
        if dt.endswith(("#integer", "#int", "#long")):
            return int(t.value)
        if dt.endswith(("#double", "#float", "#decimal")):
            return float(t.value)
        return t.value
    return t.value


def one(path):
    """Run all 14 CQs on one KG, comparing pyoxigraph SPARQL results against the JSON oracle."""
    import json
    import pyoxigraph as ox
    text = read_kg_text(path)
    doc = json.loads(text)
    ctx = doc["@context"]
    ns = ctx["xrdsim"]
    P = pattern_node(doc)

    # Parse JSON-LD -> rdflib Graph -> N-Triples -> in-memory Oxigraph store
    g = graph_of_text(text)
    store = ox.Store()
    store.load(g.serialize(format="nt").encode(), ox.RdfFormat.N_TRIPLES)
    res = {"kg": os.path.basename(path).split(".")[0], "triples": len(g)}
    pre = Q.PREFIXES.format(ns=ns)

    for cq in Q.CQS:
        t0 = time.perf_counter()
        sol = store.query(pre + cq["sparql"])
        vars_ = [v.value for v in sol.variables]
        rows = [tuple(ox_value(s[v]) for v in vars_) for s in sol]
        dt = time.perf_counter() - t0

        # Compare normalized multisets so row ordering does not affect agreement.
        orc = [tuple(expand(x, ctx) for x in r) for r in Q.oracle(cq["id"], P)]
        a = collections.Counter(tuple(Q.norm(x) for x in r) for r in rows)
        b = collections.Counter(tuple(Q.norm(x) for x in r) for r in orc)
        bad = Q.check(cq["id"], rows)
        res[cq["id"]] = {
            "rows": len(rows),
            "agree": a == b,
            "only_sparql": sum((a - b).values()),
            "only_oracle": sum((b - a).values()),
            "seconds": dt,
            "check_failures": len(bad),
            "examples_diff": [str(x) for x in list((a - b).elements())[:2] + list((b - a).elements())[:2]],
            "check_examples": bad[:3],
        }
        if os.environ.get("CQ_KEEP_ROWS"):
            res[cq["id"]]["vars"], res[cq["id"]]["answer"] = vars_, rows[:200]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release")
    ap.add_argument("--kgs", help="a folder of <id>.jsonld.gz instead of --release")
    ap.add_argument("--only")
    ap.add_argument("--sample", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = out_dir(a.out, "e2")

    os.makedirs(os.path.join(out, "queries"), exist_ok=True)
    for cq in Q.CQS:
        with open(os.path.join(out, "queries", f"{cq['id']}.rq"), "w") as f:
            f.write(
                f"# {cq['id']} ({cq['group']}): {cq['question']}\n"
                + Q.PREFIXES.format(ns="https://w3id.org/mds/sim/pxrd/")
                + cq["sparql"]
                + "\n"
            )

    if a.kgs:
        paths = sorted(glob.glob(os.path.join(a.kgs, "*.jsonld*")))
    else:
        paths = [kg_path(a.release, k) for k in ids_of(a.release, a.only, a.sample)]

    os.environ["CQ_KEEP_ROWS"] = "1"
    rows = pmap(one, paths, a.workers, "CQ", every=100)
    errs = [r for r in rows if "_error" in r]
    ok = [r for r in rows if "_error" not in r]

    summ = {"n_kgs": len(paths), "n_errors": len(errs), "errors": errs[:10], "cq": {}}
    for cq in Q.CQS:
        rs = [r[cq["id"]] for r in ok]
        summ["cq"][cq["id"]] = {
            "question": cq["question"],
            "group": cq["group"],
            "kgs_agree": sum(x["agree"] for x in rs),
            "kgs": len(rs),
            "kgs_nonempty": sum(x["rows"] > 0 for x in rs),
            "rows_total": sum(x["rows"] for x in rs),
            "check_failures": sum(x["check_failures"] for x in rs),
            "median_ms": 1e3 * sorted(x["seconds"] for x in rs)[len(rs) // 2] if rs else None,
            "max_ms": 1e3 * max((x["seconds"] for x in rs), default=0),
            "disagreements": [(r["kg"], r[cq["id"]]["examples_diff"]) for r in ok if not r[cq["id"]]["agree"]][:5],
            "check_examples": [(r["kg"], r[cq["id"]]["check_examples"]) for r in ok if r[cq["id"]]["check_failures"]][:5],
        }
    write_json(os.path.join(out, "cq_summary.json"), summ)

    # Save the first KG's answers as tab-separated tables for inspection.
    if ok:
        ex = os.path.join(out, "examples")
        os.makedirs(ex, exist_ok=True)
        r0 = ok[0]
        for cq in Q.CQS:
            x = r0[cq["id"]]
            with open(os.path.join(ex, f"{cq['id']}_{r0['kg']}.tsv"), "w") as f:
                f.write("\t".join(x["vars"]) + "\n")
                for row in x["answer"]:
                    f.write("\t".join(str(v) for v in row) + "\n")

    try:
        import pandas as pd
        flat = [
            {
                "kg": r["kg"],
                "triples": r["triples"],
                **{
                    f"{c['id']}_{k}": r[c["id"]][k]
                    for c in Q.CQS
                    for k in ("rows", "agree", "seconds", "check_failures")
                },
            }
            for r in ok
        ]
        pd.DataFrame(flat).to_parquet(os.path.join(out, "cq_per_kg.parquet"), index=False)
    except Exception as e:
        print("per-KG table not written:", e)

    for k, v in summ["cq"].items():
        print(
            f"  {k:5s} agree {v['kgs_agree']}/{v['kgs']}  non-empty {v['kgs_nonempty']}  rows {v['rows_total']}  "
            f"checks failed {v['check_failures']}  median {v['median_ms']:.1f} ms"
        )
    return 0 if not errs and all(v["kgs_agree"] == v["kgs"] and not v["check_failures"] for v in summ["cq"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
