#!/usr/bin/env python3
"""E5a: interventional verification of the KG's causal edges via single-cause do() perturbations.

    export GSASII_PATH=/path/to/GSAS-II    # corpus build (5775)
    python evaluation/e5_causal/interventions.py --release /path/to/release --xrdsim /path/to/xrdsim --sample 200 --workers 32

The ontology defines xrdsim:physicallyDependsOn (super-property of all causal edges)
interventionally: an observable depends on a cause if intervening on the cause changes
the observable. To test this directly against the generative simulator:
  1. Regenerate the canonical pattern for a structure from its spec using a fixed LHS
     design point U[0] and fixed RNG seed.
  2. For each intervenable cause node in the prior, re-run the pipeline under a single-cause
     intervention do(node = value * (1 + 1e-3)) (or value + DELTA[node] for zero-centered
     causes), keeping all other causes and the random noise stream fixed (common random
     numbers) so any observable difference is attributable strictly to the intervention.
  3. Compare empirical change on every reflection observable (position, Gaussian width,
     Lorentzian width, intensity) and observed peak metric (position, height, counts, SNR)
     against reachability in the KG's causal graph:
       TP  changed and predicted by a causal path
       FN  changed with no causal path (missing edge; unsound causal graph)
       FP  predicted path, no observed change (context-specific independence, e.g., size
           -> Gaussian width when size broadening is purely Lorentzian)
       TN  neither changed nor predicted

Pass --with-simulator to also evaluate reachability with xrdsim:simulatorDependsOn edges
(numerical couplings specific to GSAS-II, such as zero/displacement shifts affecting width
or intensity through evaluation at shifted 2-theta).

Writes evaluation/results/e5/interventions.parquet, interventions_rows.pkl, and
interventions_summary.json.
"""
import argparse
import collections
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.dirname(HERE)
sys.path.insert(0, EVAL)
sys.path.insert(0, os.path.join(EVAL, "e2_cq"))
from common import add_xrdsim_to_path, ids_of, out_dir, pmap, write_json  # noqa: E402
from competency_questions import ancestors, causal_edges  # noqa: E402

# Additive steps for causes whose canonical value can be 0 (or where an additive step is physically natural).
DELTA = {
    "zero": 0.001,
    "disp": 1.0,
    "bkg_fluo": 1e-4,
    "bkg_air": 1e-4,
    "readout_sigma": 1.0,
    "mustrain_mx": 0.01,
    "size_mx": -0.01,
    "T_C": 1.0,
}

OBS = {
    "xrdsim:PeakPositionObservable": "position",
    "xrdsim:GaussianWidthObservable": "gaussian_width",
    "xrdsim:LorentzianWidthObservable": "lorentzian_width",
    "xrdsim:IntegratedIntensityObservable": "intensity",
}

OP_FIELDS = {
    "xrdsim:apparentPosition": "op_position",
    "xrdsim:apparentHeightCounts": "op_height",
    "xrdsim:integratedCounts": "op_counts",
    "xrdsim:signalToNoise": "op_snr",
}


def items(kg):
    """Extract all tracked reflection observables and observed-peak metrics from a KG.

    Returns two dicts keyed by (item_key, quantity_name): numeric values and the KG node
    IDs whose causal ancestors predict dependence on each cause.
    """
    val, node = {}, {}
    for r in kg["xrdsim:hasReflection"]:
        m = r["xrdsim:hasMillerIndices"]
        k = (
            "refl",
            r["xrdsim:belongsToPhase"]["@id"].split("Phase_")[1].split("_")[0],
            m["xrdsim:hIndex"],
            m["xrdsim:kIndex"],
            m["xrdsim:lIndex"],
        )
        for o in r["xrdsim:hasObservable"]:
            if o["@type"] in OBS:
                val[(k, OBS[o["@type"]])] = float(o["xrdsim:hasValue"])
                node[(k, OBS[o["@type"]])] = o["@id"]
    for op in kg.get("xrdsim:hasObservedPeak", []):
        k = ("peak", op["xrdsim:peakLabel"])
        for f, q in OP_FIELDS.items():
            val[(k, q)] = float(op[f])
            node[(k, q)] = op["@id"]
    return val, node


def level(name, v):
    """Choose the intervened value for cause `name`: additive step from DELTA or +0.1% relative shift."""
    x = v[name]
    if isinstance(x, (dict, list, str)) or x is None:
        return None
    if name in DELTA:
        return x + DELTA[name]
    if x == 0:
        return None
    return x * (1 + 1e-3)


def one(args):
    """Run baseline + all single-cause do() interventions for one structure."""
    mp, root, eps_rel, with_sim = args
    add_xrdsim_to_path(root)
    import numpy as np
    from xrdkg import spec as SP
    from xrdkg.pipeline import Pipeline, config_seed
    from xrdkg.prior import latin_hypercube

    spec_path = os.path.join(root, "specs", "mp", f"{mp}_B.yaml")
    spec = SP.load(spec_path)
    with tempfile.TemporaryDirectory() as wd:
        pl = Pipeline(spec, wd, check_signatures=False)
        U = latin_hypercube(1, pl.prior.n_dims, config_seed(0, spec.name))
        pid = f"{spec.name}_L000000"

        # Canonical baseline run and precomputed causal ancestor graph
        base = pl.run_one(pid, U[0], 0, 0)
        kg0, v0 = base["kg"], base["values"]
        val0, node0 = items(kg0)
        up = causal_edges(kg0, with_simulator=False)
        up_sim = causal_edges(kg0, with_simulator=True) if with_sim else None
        anc_cache, anc_sim_cache = {}, {}
        cause_id = {c.get("xrdsim:nodeName"): c["@id"] for c in kg0["xrdsim:hasCause"] if c.get("xrdsim:nodeName")}

        rows = []
        for name, n in pl.prior.nodes.items():
            if n.kind == "caglioti":
                rows.append({"mp_id": mp, "node": name, "status": "not intervenable (instrument curve node)"})
                continue
            lev = level(name, v0)
            if lev is None:
                rows.append({"mp_id": mp, "node": name, "status": "no numeric level"})
                continue
            try:
                # Re-run with identical LHS draw U[0] and seed, overriding only `name`.
                res = pl.run_one(pid, U[0], 0, 0, do={name: lev})
            except Exception as e:
                rows.append({"mp_id": mp, "node": name, "status": f"run failed: {type(e).__name__}: {e}"[:200]})
                continue

            val1, _ = items(res["kg"])
            cid = cause_id.get(name)
            for key, x0 in val0.items():
                if key not in val1:
                    # Item moved out of scan range or merged/split out of the peak list.
                    continue
                x1 = val1[key]
                changed = abs(x1 - x0) > 1e-12 + eps_rel * abs(x0)
                nid = node0[key]
                if nid not in anc_cache:
                    anc_cache[nid] = ancestors(up, nid)
                pred = cid is not None and cid in anc_cache[nid]
                row = {
                    "mp_id": mp,
                    "node": name,
                    "kind": n.kind,
                    "status": "ok",
                    "item_kind": key[0][0],
                    "item": "/".join(str(x) for x in key[0][1:]),
                    "quantity": key[1],
                    "changed": changed,
                    "predicted": pred,
                    "rel_change": (x1 - x0) / x0 if x0 else (x1 - x0),
                    "in_kg": cid is not None,
                }
                if with_sim:
                    if nid not in anc_sim_cache:
                        anc_sim_cache[nid] = ancestors(up_sim, nid)
                    row["predicted_with_simulator"] = cid is not None and cid in anc_sim_cache[nid]
                rows.append(row)
            rows.append({
                "mp_id": mp,
                "node": name,
                "status": "items",
                "n_items_lost": sum(k not in val1 for k in val0),
                "n_items_new": sum(k not in val0 for k in val1),
            })
    return rows


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--xrdsim")
    ap.add_argument("--only")
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--eps", type=float, default=1e-9, help="relative change below which a value counts as unchanged")
    ap.add_argument("--with-simulator", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    root = add_xrdsim_to_path(a.xrdsim)
    out = out_dir(a.out, "e5")
    ids = ids_of(a.release, a.only, a.sample, seed=2)
    res = pmap(one, [(k, root, a.eps, a.with_simulator) for k in ids], a.workers, "interventions", every=5)
    rows = [r for rs in res if isinstance(rs, list) for r in rs]
    errs = [r for r in res if isinstance(r, dict)]
    df = pd.DataFrame(rows)

    import pickle
    # Persist raw rows before Parquet conversion so completed runs are preserved if schema coercion fails.
    with open(os.path.join(out, "interventions_rows.pkl"), "wb") as fh:
        pickle.dump({"rows": rows, "errors": errs}, fh)
    try:
        df.astype({c: str for c in df.columns if df[c].dtype == object}).to_parquet(
            os.path.join(out, "interventions.parquet"), index=False
        )
    except Exception as e:
        print("parquet not written (rows are in interventions_rows.pkl):", e)

    d = df[df["status"] == "ok"].copy()
    for c in ("changed", "predicted", "predicted_with_simulator"):
        if c in d:
            d[c] = d[c].astype(bool)

    def conf(x, col="predicted"):
        tp = int((x["changed"] & x[col]).sum())
        fn = int((x["changed"] & ~x[col]).sum())
        fp = int((~x["changed"] & x[col]).sum())
        tn = int((~x["changed"] & ~x[col]).sum())
        return {
            "TP": tp,
            "FN_missing_edge": fn,
            "FP_no_effect": fp,
            "TN": tn,
            "recall_of_effects": tp / (tp + fn) if tp + fn else None,
            "precision_of_paths": tp / (tp + fp) if tp + fp else None,
        }

    summ = {
        "structures": len(ids),
        "errors": errs[:10],
        "overall": conf(d),
        "per_node": {k: conf(g) for k, g in d.groupby("node")},
        "per_quantity": {k: conf(g) for k, g in d.groupby("quantity")},
        "per_node_quantity_FN": {
            f"{a_}|{b_}": int(n)
            for (a_, b_), n in d[d["changed"] & ~d["predicted"]].groupby(["node", "quantity"]).size().items()
        },
        "per_node_quantity_FP": {
            f"{a_}|{b_}": int(n)
            for (a_, b_), n in d[~d["changed"] & d["predicted"]].groupby(["node", "quantity"]).size().items()
        },
        "not_run": df[~df["status"].isin(["ok", "items"])]
        .groupby(["node", "status"])
        .size()
        .reset_index()
        .rename(columns={0: "n"})
        .to_dict("records"),
    }
    if a.with_simulator:
        summ["overall_with_simulator"] = conf(d, "predicted_with_simulator")
    write_json(os.path.join(out, "interventions_summary.json"), summ)
    print("overall:", summ["overall"])
    print("missing edges by node|quantity:", summ["per_node_quantity_FN"])


if __name__ == "__main__":
    sys.exit(main())
