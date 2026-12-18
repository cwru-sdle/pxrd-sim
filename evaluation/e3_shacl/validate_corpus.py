#!/usr/bin/env python3
"""E3a: re-validate released KGs against SHACL, the OWL type-signature gate, and arithmetic closures.

    python evaluation/e3_shacl/validate_corpus.py --release /path/to/release --xrdsim /path/to/xrdsim --workers 48
    python evaluation/e3_shacl/validate_corpus.py ... --sample 500
    # Sharded execution across nodes, then merge:
    python evaluation/e3_shacl/validate_corpus.py ... --shard 0/4 --out evaluation/results/e3/shard0
    python evaluation/e3_shacl/validate_corpus.py --merge evaluation/results/e3/shard*

Reads each KG back from its released .jsonld.gz file, parses its RDF graph, and runs:
  1. shacl:     xrdkg.shaclfast.Validator (equivalent to pySHACL with RDFS inference) on shapes/xrdsim_shapes.ttl
  2. signature: OWL type-signature gate (ontology/type_signatures.json) proving every individual is covered
                by a HermiT-verified signature
  3. closure:   xrdkg.checks reflection_closure and observed_peak_closure (exact sums/products)

Pass --pyshacl-check N to also cross-check N KGs directly against pySHACL and verify identical violation tuples.
Writes validation.parquet and validation_summary.json to evaluation/results/e3/.
"""
import argparse
import collections
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import (  # noqa: E402
    add_xrdsim_to_path,
    graph_of_text,
    ids_of,
    kg_path,
    out_dir,
    pattern_node,
    pmap,
    read_kg_text,
    write_json,
)

# Per-worker cache of loaded validators and TBox graph
_V = {}


def _setup(root):
    """Lazily initialize the SHACL validator, signature gate, and closure module once per worker."""
    if "v" in _V:
        return _V
    add_xrdsim_to_path(root)
    import rdflib
    from xrdkg.shaclfast import Validator
    from xrdkg.signatures import SignatureGate
    ont = os.path.join(root, "ontology")
    _V["v"] = Validator(os.path.join(root, "shapes", "xrdsim_shapes.ttl"), [os.path.join(ont, "xrdsim.ttl")])
    tb = rdflib.Graph()
    for f in ("xrdsim.ttl", "xrdsim_spacegroups.ttl"):
        if os.path.exists(os.path.join(ont, f)):
            tb.parse(os.path.join(ont, f), format="turtle")
    _V["gate"] = SignatureGate(os.path.join(ont, "type_signatures.json"), tb)
    try:
        from xrdkg import checks as C
        _V["C"] = C
    except Exception as e:
        # xrdkg.checks imports GSAS-II for profile closure; continue with SHACL + signatures if unavailable.
        _V["C"] = None
        _V["C_error"] = repr(e)
    return _V


def one(args):
    """Validate a single KG across SHACL, OWL type signatures, and arithmetic closures."""
    import json
    path, root = args
    V = _setup(root)
    t0 = time.perf_counter()
    text = read_kg_text(path)
    g = graph_of_text(text)
    t1 = time.perf_counter()
    ok, res = V["v"].validate(g)
    t2 = time.perf_counter()
    row = {
        "mp_id": os.path.basename(path).split(".")[0],
        "triples": len(g),
        "shacl_ok": bool(ok),
        "n_violations": len(res),
        "violations": sorted({f"{r[1].split('#')[-1]}|{r[3][:80]}" for r in res})[:10],
        "t_parse": t1 - t0,
        "t_shacl": t2 - t1,
    }
    if V["gate"].ok:
        new, dl_bad = V["gate"].check(g)
        row.update(signature_ok=not new and not dl_bad, n_new_signatures=len(new), n_dl_violations=sum(dl_bad.values()))
    else:
        row.update(signature_ok=None)
    if V["C"] is not None:
        P = pattern_node(json.loads(text))
        rep = V["C"].reflection_closure(P)
        rep.update(V["C"].observed_peak_closure(P))
        fails = V["C"].verdict(rep)
        row.update(
            closure_ok=not fails,
            closure_fails=fails,
            **{f"cl_{k}": float(v) for k, v in rep.items() if isinstance(v, (int, float))},
        )
    row["t_total"] = time.perf_counter() - t0
    return row


def pyshacl_compare(path, root):
    """Verify that shaclfast.Validator reproduces plain pySHACL's exact violation set on one KG."""
    add_xrdsim_to_path(root)
    from xrdkg.shaclfast import Validator, pyshacl_reference
    sh, ont = os.path.join(root, "shapes", "xrdsim_shapes.ttl"), [os.path.join(root, "ontology", "xrdsim.ttl")]
    g = graph_of_text(read_kg_text(path))
    t0 = time.perf_counter()
    _, fast = Validator(sh, ont).validate(g)
    t1 = time.perf_counter()
    _, ref = pyshacl_reference(g, sh, ont)
    t2 = time.perf_counter()
    return {
        "kg": os.path.basename(path),
        "same": fast == ref,
        "n_fast": len(fast),
        "n_ref": len(ref),
        "t_fast": t1 - t0,
        "t_pyshacl": t2 - t1,
    }


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--release")
    ap.add_argument("--xrdsim")
    ap.add_argument("--only")
    ap.add_argument("--sample", type=int)
    ap.add_argument("--shard", help="i/n: validate every n-th KG starting at i (round-robin by size)")
    ap.add_argument("--merge", nargs="+", help="shard output folders to combine into one summary")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pyshacl-check", type=int, default=0, help="also compare N KGs with plain pySHACL")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.merge:
        return merge(a.merge, out_dir(a.out, "e3"))
    if not a.release:
        ap.error("--release is required")
    root = add_xrdsim_to_path(a.xrdsim)
    out = out_dir(a.out, "e3")
    ids = ids_of(a.release, a.only, a.sample)
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        man = pd.read_parquet(os.path.join(a.release, "manifest.parquet"), columns=["mp_id", "kg_bytes"])
        size = dict(zip(man["mp_id"], man["kg_bytes"]))
        # Round-robin by descending byte size balances large low-symmetry KGs across shards.
        ids = sorted(ids, key=lambda k: -size.get(k, 0))[i::n]
        print(f"shard {i}/{n}: {len(ids)} KGs")
    t0 = time.time()
    rows = pmap(one, [(kg_path(a.release, k), root) for k in ids], a.workers, "validate", every=1000)
    errs = [r for r in rows if "_error" in r]
    df = pd.DataFrame([r for r in rows if "_error" not in r])
    df.to_parquet(os.path.join(out, "validation.parquet"), index=False)
    pd.DataFrame(errs or [{"_error": None}]).to_parquet(os.path.join(out, "read_errors.parquet"), index=False)
    summ = summarize(df, errs, len(ids), time.time() - t0)
    if a.pyshacl_check:
        summ["pyshacl_equivalence"] = [pyshacl_compare(kg_path(a.release, k), root) for k in ids[:a.pyshacl_check]]
    write_json(os.path.join(out, "validation_summary.json"), summ)
    print(
        f"SHACL: {summ['shacl_conform']}/{len(df)} conform; signatures: {summ.get('signature_ok')}; "
        f"closures: {summ.get('closure_ok')}; {summ['triples_total']:,} triples"
    )
    return 0 if summ["shacl_conform"] == len(ids) and not errs else 1


def summarize(df, errs, n, wall):
    viol = collections.Counter(v for vs in df["violations"] for v in vs)
    summ = {
        "n": n,
        "n_read_errors": len(errs),
        "read_errors": errs[:20],
        "wall_seconds": wall,
        "shacl_conform": int(df["shacl_ok"].sum()),
        "triples_total": int(df["triples"].sum()),
        "triples_median": float(df["triples"].median()),
        "triples_max": int(df["triples"].max()),
        "violations_by_shape": dict(viol.most_common(50)),
        "seconds_per_kg_median": float(df["t_total"].median()),
    }
    if "signature_ok" in df and df["signature_ok"].notna().any():
        summ["signature_ok"] = int(df["signature_ok"].fillna(False).sum())
    if "closure_ok" in df:
        summ["closure_ok"] = int(df["closure_ok"].sum())
        summ["closure_worst"] = {c[3:]: float(df[c].max()) for c in df.columns if c.startswith("cl_")}
        summ["closure_fails"] = dict(collections.Counter(f for fs in df["closure_fails"] for f in fs))
    else:
        summ["closure_note"] = _V.get("C_error", "closure checks not run")
    return summ


def merge(dirs, out):
    import glob
    import json
    import pandas as pd
    dirs = sorted({d for p in dirs for d in glob.glob(p)})
    df = pd.concat([pd.read_parquet(os.path.join(d, "validation.parquet")) for d in dirs], ignore_index=True)
    errs = []
    for d in dirs:
        p = os.path.join(d, "read_errors.parquet")
        if os.path.exists(p):
            errs += [r for r in pd.read_parquet(p).to_dict("records") if r.get("_error")]
    walls = [json.load(open(os.path.join(d, "validation_summary.json")))["wall_seconds"] for d in dirs]
    dup = int(df["mp_id"].duplicated().sum())
    df.to_parquet(os.path.join(out, "validation.parquet"), index=False)
    summ = summarize(df, errs, len(df) + len(errs), max(walls))
    summ.update(shards=dirs, duplicate_kgs=dup, wall_seconds_per_shard=walls)
    write_json(os.path.join(out, "validation_summary.json"), summ)
    print(
        f"merged {len(dirs)} shards: SHACL {summ['shacl_conform']}/{len(df)}; signatures {summ.get('signature_ok')}; "
        f"closures {summ.get('closure_ok')}; {summ['triples_total']:,} triples; {len(errs)} read errors; {dup} duplicates"
    )
    return 0 if summ["shacl_conform"] == len(df) and not errs and not dup else 1


if __name__ == "__main__":
    sys.exit(main())
