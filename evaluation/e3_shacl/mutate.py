#!/usr/bin/env python3
"""E3b: mutation testing of the SHACL, closure, and OWL signature validators.

    python evaluation/e3_shacl/mutate.py --release /path/to/release --xrdsim /path/to/xrdsim --sample 20 --workers 20

Each of the 21 operators corrupts a single KG in one targeted, seeded way, re-serializes
the mutant with the exact JSON-LD encoding used by the pipeline, and evaluates it under
all three validators:
  - SHACL (+ RDFS) via xrdkg.shaclfast
  - Arithmetic closure checks via xrdkg.checks
  - OWL type-signature gate via xrdkg.signatures

A mutant is "killed" if any validator flags it. Operators M19-M21 (marked "undetectable")
preserve every internal constraint recorded in the KG and therefore establish the boundary
of static validation; catching them requires independent recomputation (E4) or simulation (E5).

Writes evaluation/results/e3/mutation.parquet and mutation_summary.json.
"""
import argparse
import copy
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import (  # noqa: E402
    JSON_LITERAL_PROPS,
    add_xrdsim_to_path,
    graph_of_text,
    ids_of,
    kg_path,
    out_dir,
    pattern_node,
    pmap,
    read_kg_text,
    types,
    write_json,
)
from validate_corpus import _setup  # noqa: E402


def obs(r, cls):
    return next(o for o in r["xrdsim:hasObservable"] if o["@type"] == "xrdsim:" + cls)


def mech(r, cls):
    return [m for m in r["xrdsim:hasMechanism"] if "xrdsim:" + cls in types(m)]


def nonzero(P):
    return [r for r in P["xrdsim:hasReflection"] if not r.get("xrdsim:structureFactorZero")]


def multi_peaks(P):
    return [op for op in P["xrdsim:hasObservedPeak"] if len(op["xrdsim:hasComponent"]) > 1]


# ------------------------------------------------------------------ mutation operators (M01-M21)
# Each operator mutates decoded pattern dict P in place and returns True if applicable to this KG.
def m_pos_range(P, rng):
    obs(rng.choice(nonzero(P)), "PeakPositionObservable")["xrdsim:hasValue"] = 200.0
    return True


def m_shift(P, rng):
    r = rng.choice(nonzero(P))
    z = mech(r, "ZeroPointShift")
    z[0]["xrdsim:shiftMagnitude"] += 0.01
    return True


def m_dspacing(P, rng):
    rng.choice(P["xrdsim:hasReflection"])["xrdsim:hasDSpacing"]["xrdsim:dSpacingValue"] *= 1.01
    return True


def m_hkl_wrong(P, rng):
    # Incrementing h breaks the metric identity 1/d^2 = h^T G* h.
    r = rng.choice(P["xrdsim:hasReflection"])
    m = r["xrdsim:hasMillerIndices"]
    m["xrdsim:hIndex"] += 1
    return True


def m_multiplicity(P, rng):
    r = rng.choice(nonzero(P))
    mech(r, "MultiplicityFactor")[0]["xrdsim:intensityFactor"] += 1
    return True


def m_drop_component(P, rng):
    mp = multi_peaks(P)
    if not mp:
        return False
    op = rng.choice(mp)
    op["xrdsim:hasComponent"].pop(rng.randrange(len(op["xrdsim:hasComponent"])))
    return True


def m_visible_flip(P, rng):
    op = rng.choice(P["xrdsim:hasObservedPeak"])
    op["xrdsim:visibleAboveNoise"] = not op["xrdsim:visibleAboveNoise"]
    return True


def m_size_negative(P, rng):
    for c in P["xrdsim:hasCause"]:
        if c.get("xrdsim:nodeName") == "size_um":
            c["xrdsim:hasValue"] = -abs(c["xrdsim:hasValue"])
            return True
    return False


def m_occupancy(P, rng):
    site = rng.choice([s for ph in P["xrdsim:simulatedFrom"]["xrdsim:hasPhase"] for s in ph["xrdsim:hasAtomicSite"]])
    site["xrdsim:occupancyValue"] = 1.5
    return True


def m_absent_intensity(P, rng):
    z = [r for r in P["xrdsim:hasReflection"] if r.get("xrdsim:structureFactorZero")]
    if not z:
        return False
    obs(rng.choice(z), "IntegratedIntensityObservable")["xrdsim:hasValue"] = 5.0
    return True


def m_drop_sha(P, rng):
    used = P["prov:wasGeneratedBy"]["prov:used"]
    del rng.choice(used)["xrdsim:sha256"]
    return True


def m_gauss_contrib(P, rng):
    rs = [r for r in nonzero(P) if not obs(r, "GaussianWidthObservable")["xrdsim:floorApplied"]]
    m = mech(rng.choice(rs), "InstrumentalBroadening")[0]
    m["xrdsim:gaussianVarianceCentideg2"] *= 1.1
    return True


def m_intensity_factor(P, rng):
    mech(rng.choice(nonzero(P)), "LorentzFactorEffect")[0]["xrdsim:intensityFactor"] *= 1.1
    return True


def m_ka2_elsewhere(P, rng):
    ops = P["xrdsim:hasObservedPeak"]
    if len(ops) < 2:
        return False
    a = rng.choice([op for op in ops if any(c["xrdsim:emissionLine"] == "Kalpha2" for c in op["xrdsim:hasComponent"])])
    b = rng.choice([op for op in ops if op is not a])
    c = next(c for c in a["xrdsim:hasComponent"] if c["xrdsim:emissionLine"] == "Kalpha2")
    a["xrdsim:hasComponent"].remove(c)
    b["xrdsim:hasComponent"].append(c)
    return True


def m_dominant_nonmember(P, rng):
    op = rng.choice(P["xrdsim:hasObservedPeak"])
    members = {c["xrdsim:ofReflection"]["@id"] for c in op["xrdsim:hasComponent"]}
    others = [r["@id"] for r in nonzero(P) if r["@id"] not in members]
    if not others:
        return False
    op["xrdsim:dominantReflection"] = {"@id": rng.choice(others)}
    return True


def m_kg_version(P, rng):
    P["xrdsim:kgVersion"] = "0.1"
    return True


def m_drop_observable(P, rng):
    r = rng.choice(nonzero(P))
    r["xrdsim:hasObservable"] = [o for o in r["xrdsim:hasObservable"] if o["@type"] != "xrdsim:LorentzianWidthObservable"]
    return True


def m_fc2_row(P, rng):
    r = rng.choice(nonzero(P))
    row = r["g2:refListRow"]
    row[9] *= 1.05
    return True


def m_share_redistribute(P, rng):
    # Undetectable statically: component shares still sum to 1 and each line stays in one peak.
    mp = multi_peaks(P)
    if not mp:
        return False
    c = rng.choice(mp)["xrdsim:hasComponent"]
    i, j = rng.sample(range(len(c)), 2)
    d = 0.5 * min(c[i]["xrdsim:componentShare"], 1 - c[j]["xrdsim:componentShare"])
    c[i]["xrdsim:componentShare"] -= d
    c[j]["xrdsim:componentShare"] += d
    return True


def m_apparent_position(P, rng):
    # Undetectable statically: moved within the peak support without violating recorded bounds.
    op = rng.choice(P["xrdsim:hasObservedPeak"])
    lo, hi = op["xrdsim:supportMin2ThetaDeg"], op["xrdsim:supportMax2ThetaDeg"]
    op["xrdsim:apparentPosition"] = lo + 0.25 * (hi - lo)
    return True


def m_wrong_cause_value(P, rng):
    # Undetectable statically: microstrain cause value is doubled while reflection widths stay unchanged.
    for c in P["xrdsim:hasCause"]:
        if c.get("xrdsim:nodeName") == "mustrain":
            c["xrdsim:hasValue"] *= 2
            return True
    return False


OPERATORS = [
    ("M01_position_out_of_range", "2-theta of a reflection set to 200 deg", "PositionRange, PositionClosure", m_pos_range),
    ("M02_shift_magnitude", "zero-point shift of one reflection changed", "ZeroShiftValue, PositionClosure", m_shift),
    ("M03_d_spacing", "d-spacing of one reflection scaled by 1.01", "HKLDConsistency", m_dspacing),
    ("M04_miller_indices", "h of one reflection incremented", "HKLDConsistency", m_hkl_wrong),
    ("M05_multiplicity_factor", "multiplicity factor != multiplicity", "MultiplicityFactorValue, C-int", m_multiplicity),
    ("M06_drop_component", "one component removed from a multi-reflection peak", "share sum, ReflectionInObservedPeak", m_drop_component),
    ("M07_visibility_flip", "visibleAboveNoise flipped", "ObservedPeakShape", m_visible_flip),
    ("M08_negative_size", "crystallite size made negative", "SizeShape", m_size_negative),
    ("M09_occupancy", "site occupancy 1.5", "AtomSiteShape, OccupancyShape", m_occupancy),
    ("M10_absent_intensity", "zero-|F| reflection given intensity", "ZeroIntensityShape", m_absent_intensity),
    ("M11_drop_checksum", "an input file's SHA-256 removed", "GenerationShape", m_drop_sha),
    ("M12_gaussian_contribution", "instrumental Gaussian variance x1.1", "GaussianClosure, C-sig", m_gauss_contrib),
    ("M13_intensity_factor", "Lorentz factor x1.1", "C-int (product; not expressible in SHACL)", m_intensity_factor),
    ("M14_kalpha2_elsewhere", "a K-alpha2 component moved to another peak", "ObservedPeakShape, ReflectionInOnePeak", m_ka2_elsewhere),
    ("M15_dominant_nonmember", "dominant reflection not a member", "ObservedPeakShape", m_dominant_nonmember),
    ("M16_kg_version", "kgVersion changed", "PatternShape", m_kg_version),
    ("M17_drop_observable", "Lorentzian width observable removed", "PeakShape", m_drop_observable),
    ("M18_gsas_row_fc2", "GSAS-II Fc^2 x1.05 in the reflection row", "C-int (vs GSAS-II row)", m_fc2_row),
    ("M19_share_redistribution", "component shares moved between members (sum kept)", "undetectable", m_share_redistribute),
    ("M20_apparent_position", "apparent maximum moved inside the support", "undetectable", m_apparent_position),
    ("M21_cause_value", "microstrain value doubled, widths kept", "undetectable", m_wrong_cause_value),
]


def encode(o):
    """Re-encode JSON-text array fields back into strings before serializing the mutant KG."""
    if isinstance(o, dict):
        return {k: (json.dumps(v, sort_keys=True) if k in JSON_LITERAL_PROPS else encode(v)) for k, v in o.items()}
    if isinstance(o, list):
        return [encode(v) for v in o]
    return o


def judge(V, doc, P):
    """Run SHACL, OWL type-signature gate, and arithmetic closures on a candidate KG."""
    text = json.dumps({"@context": doc["@context"], "@id": doc["@id"], "@graph": [encode(P)]}, indent=1)
    g = graph_of_text(text)
    ok, res = V["v"].validate(g)
    out = {"shacl": not ok, "shapes": sorted({r[1].split("#")[-1] if "#" in r[1] else r[1][-60:] for r in res})[:8]}
    if V["gate"].ok:
        new, dl = V["gate"].check(g)
        out["signature"] = bool(new or dl)
    if V["C"] is not None:
        P2 = pattern_node(json.loads(text))
        try:
            rep = V["C"].reflection_closure(P2)
            rep.update(V["C"].observed_peak_closure(P2))
            out["closure_fails"] = V["C"].verdict(rep)
        except Exception as e:
            # Structural breakage that prevents evaluating a closure counts as a rejection.
            out["closure_fails"] = [f"could not evaluate: {type(e).__name__}: {e}"[:200]]
        out["closure"] = bool(out["closure_fails"])
    return out


def one(args):
    """Evaluate baseline M00_none plus all 21 mutation operators on a single KG."""
    path, root, seed = args
    V = _setup(root)
    doc = json.loads(read_kg_text(path))
    P0 = pattern_node(doc)
    rows = []
    base = judge(V, doc, copy.deepcopy(P0))
    rows.append({"kg": os.path.basename(path).split(".")[0], "op": "M00_none", **base})
    for name, what, expect, fn in OPERATORS:
        rng = random.Random(f"{seed}:{name}:{path}")
        P = copy.deepcopy(P0)
        try:
            applied = fn(P, rng)
        except (IndexError, StopIteration, ValueError):
            applied = False
        if not applied:
            rows.append({"kg": os.path.basename(path).split(".")[0], "op": name, "applied": False})
            continue
        try:
            j = judge(V, doc, P)
        except Exception as e:
            rows.append({
                "kg": os.path.basename(path).split(".")[0],
                "op": name,
                "applied": True,
                "expected": expect,
                "judge_error": f"{type(e).__name__}: {e}"[:300],
            })
            continue
        rows.append({
            "kg": os.path.basename(path).split(".")[0],
            "op": name,
            "applied": True,
            "expected": expect,
            **j,
            "killed": bool(j["shacl"] or j.get("closure") or j.get("signature")),
        })
    return rows


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--xrdsim")
    ap.add_argument("--only")
    ap.add_argument("--sample", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    root = add_xrdsim_to_path(a.xrdsim)
    out = out_dir(a.out, "e3")
    ids = ids_of(a.release, a.only, a.sample, seed=1)
    res = pmap(one, [(kg_path(a.release, k), root, a.seed) for k in ids], a.workers, "mutate", every=5)
    rows = [r for rs in res if isinstance(rs, list) for r in rs]
    errs = [r for r in res if isinstance(r, dict)]
    for e in errs[:5]:
        print("ERROR", e.get("_error"))
    df = pd.DataFrame(rows)
    if df.empty:
        write_json(os.path.join(out, "mutation_summary.json"), {"kgs": len(ids), "errors": errs[:10]})
        print(f"all {len(errs)} KGs failed; first errors above")
        return 1
    if "judge_error" in df:
        for name, msg in df.dropna(subset=["judge_error"])[["op", "judge_error"]].drop_duplicates("op").values:
            print("JUDGE ERROR", name, msg)
    for c in ("shacl", "closure", "signature", "killed", "shapes"):
        if c not in df:
            df[c] = None
    df.to_parquet(os.path.join(out, "mutation.parquet"), index=False)
    summ = {
        "kgs": len(ids),
        "errors": errs[:10],
        "baseline_false_alarms": int(
            df[df["op"] == "M00_none"][["shacl", "closure", "signature"]].fillna(False).any(axis=1).sum()
        ),
        "operators": {},
    }
    for name, what, expect, _ in OPERATORS:
        d = (
            df[(df["op"] == name) & (df["applied"] == True) & df["judge_error"].isna()]  # noqa: E712
            if "judge_error" in df
            else df[(df["op"] == name) & (df["applied"] == True)]  # noqa: E712
        )
        summ["operators"][name] = {
            "mutation": what,
            "expected": expect,
            "applied": len(d),
            "killed": int(d["killed"].fillna(False).sum()) if len(d) else 0,
            "by_shacl": int(d["shacl"].fillna(False).sum()) if len(d) else 0,
            "judge_errors": int(((df["op"] == name) & df["judge_error"].notna()).sum()) if "judge_error" in df else 0,
            "by_closure": int(d["closure"].fillna(False).sum()) if "closure" in d and len(d) else 0,
            "by_signature": int(d["signature"].fillna(False).sum()) if "signature" in d and len(d) else 0,
            "shapes": sorted({s for ss in d["shapes"] if ss is not None for s in ss}) if len(d) else [],
        }
    det = [v for v in summ["operators"].values() if v["expected"] != "undetectable" and v["applied"]]
    summ["kill_rate_detectable"] = sum(v["killed"] for v in det) / max(sum(v["applied"] for v in det), 1)
    write_json(os.path.join(out, "mutation_summary.json"), summ)
    for k, v in summ["operators"].items():
        print(
            f"  {k:28s} killed {v['killed']:3d}/{v['applied']:3d}  shacl {v['by_shacl']:3d}  closure {v['by_closure']:3d}  "
            f"[{v['expected']}]"
        )
    print(
        f"baseline false alarms: {summ['baseline_false_alarms']}; kill rate (detectable operators): "
        f"{summ['kill_rate_detectable']:.3f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
