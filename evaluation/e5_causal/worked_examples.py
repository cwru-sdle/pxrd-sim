#!/usr/bin/env python3
"""E5b: extract worked physical explanations of three peak classes from a KG.

    python evaluation/e5_causal/worked_examples.py --release /path/to/release [--only mp-149,mp-xxx]

For each selected structure, extracts three illustrative cases directly from the KG
(plus CIF symmetry for space-group extinctions):
  A. Overlap:  the visible observed peak composed of the most distinct reflections
               (tie-broken by integrated counts), decomposed into component shares,
               position shifts, broadening mechanisms, and intensity factors
  B. Absent:   (i) a space-group-extinct hkl inside the scan window together with the
               symmetry operation (R, t) where h R = h and h . t is non-integer, and
               (ii) an allowed xrdsim:ZeroIntensityReflection with its KG absence reason
               and atomic sites
  C. Hidden:   the lowest-SNR peak buried under counting noise (SNR < 3), comparing its
               intensity factors against the strongest peak and listing its noise/background
               causes

Writes evaluation/results/e5/examples/<id>.json, <id>.md, and local 2-theta windows
(<id>_A.csv, <id>_C.csv) for plotting.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.dirname(HERE)
sys.path.insert(0, EVAL)
sys.path.insert(0, os.path.join(EVAL, "e4_physics"))
from common import ids_of, kg_path, load_pattern, out_dir, types  # noqa: E402

SHORT = lambda i: i.split(":", 1)[-1] if isinstance(i, str) else i


def hkl(r):
    m = r["xrdsim:hasMillerIndices"]
    return (m["xrdsim:hIndex"], m["xrdsim:kIndex"], m["xrdsim:lIndex"])


def obsv(r, cls):
    return next(o for o in r["xrdsim:hasObservable"] if o["@type"] == "xrdsim:" + cls)["xrdsim:hasValue"]


def causes_of(m):
    """Return short cause names linked to mechanism node m."""
    out = []
    for k in ("xrdsim:causedBy", "xrdsim:causedByFeature", "xrdsim:causedByInstrument", "xrdsim:determinedBy"):
        v = m.get(k)
        for x in (v if isinstance(v, list) else [v] if v else []):
            out.append(SHORT(x["@id"]).rsplit("_mp-", 1)[0])
    return out


def explain_reflection(r):
    """Collect a reflection's position shifts, broadening contributions, and intensity factors."""
    ba = r["xrdsim:hasBraggAngle"]
    pos = obsv(r, "PeakPositionObservable")
    d = {
        "hkl": hkl(r),
        "multiplicity": r["xrdsim:hasMultiplicity"],
        "d_A": r["xrdsim:hasDSpacing"]["xrdsim:dSpacingValue"],
        "position": {
            "value": pos,
            "reference": ba["xrdsim:referenceValue"],
            "bragg_Kalpha1": ba["xrdsim:hasValue"],
            "shifts": [],
        },
        "width": [],
        "intensity": {"value": obsv(r, "IntegratedIntensityObservable"), "factors": []},
    }
    for m in r["xrdsim:hasMechanism"]:
        t = SHORT(types(m)[0])
        if "xrdsim:shiftMagnitude" in m:
            d["position"]["shifts"].append({"mechanism": t, "deg": m["xrdsim:shiftMagnitude"], "causes": causes_of(m)})
        if "xrdsim:gaussianVarianceCentideg2" in m:
            d["width"].append({
                "mechanism": t,
                "gauss_var_cdeg2": m["xrdsim:gaussianVarianceCentideg2"],
                "lorentz_fwhm_cdeg": m["xrdsim:lorentzianFWHMCentideg"],
                "fwhm_contribution_deg": m.get("xrdsim:broadeningContribution"),
                "causes": causes_of(m),
            })
        if "xrdsim:intensityFactor" in m:
            d["intensity"]["factors"].append({"mechanism": t, "factor": m["xrdsim:intensityFactor"], "causes": causes_of(m)})
    return d


def window(release, mp, lo, hi):
    """Slice (2-theta, Bragg, background, noisy counts) over [lo, hi] deg for figure export."""
    z = np.load(os.path.join(release, "patterns", f"{mp}.npz"))
    x = np.linspace(float(z["tth_min"]), float(z["tth_max"]), int(z["n_points"]))
    s = (x >= lo) & (x <= hi)
    return np.column_stack([x[s], z["y_bragg_counts"][s], z["y_background_counts"][s], z["y_noisy_counts"][s]])


def forbidden(release, mp, P):
    """Find the lowest-angle space-group-extinct hkl inside the scan window and the symmetry op killing it."""
    import pandas as pd
    from independent_reflections import laue_ops, structure
    cif = pd.read_parquet(os.path.join(release, "structures.parquet"), filters=[("mp_id", "==", mp)])["cif"].iloc[0]
    st = structure(cif)
    R, T = laue_ops(st)
    G = np.linalg.inv(st.lattice.matrix @ st.lattice.matrix.T)
    lam = next(c["xrdsim:hasValue"] for c in P["xrdsim:hasCause"] if "Wavelength" in str(c.get("@type")))
    t0, t1 = P["xrdsim:scanRange2ThetaMinDeg"], P["xrdsim:scanRange2ThetaMaxDeg"]
    best = None
    for h in np.array([(a, b, c) for a in range(0, 7) for b in range(-6, 7) for c in range(-6, 7)]):
        if not h.any():
            continue
        q2 = float(h @ G @ h)
        sth = lam * math.sqrt(q2) / 2
        if sth >= 1:
            continue
        tth = 2 * math.degrees(math.asin(sth))
        if not (t0 < tth < t1):
            continue
        for r, t in zip(R, T):
            if np.array_equal(h @ r, h):
                ph = float(h @ t)
                if abs(ph - round(ph)) > 1e-6:
                    cand = {
                        "hkl": tuple(int(x) for x in h),
                        "two_theta_Kalpha1": tth,
                        "killed_by": {
                            "rotation": r.tolist(),
                            "translation": [round(float(x), 6) for x in t],
                            "phase_h_dot_t": round(ph, 6),
                        },
                    }
                    if best is None or tth < best["two_theta_Kalpha1"]:
                        best = cand
                    break
    return best


def one(release, mp, out):
    P = load_pattern(kg_path(release, mp))
    refl = {r["@id"]: r for r in P["xrdsim:hasReflection"]}
    ops = P["xrdsim:hasObservedPeak"]
    ex = {"mp_id": mp, "space_group": SHORT(P["xrdsim:simulatedFrom"]["xrdsim:hasPhase"][0]["xrdsim:hasSpaceGroup"]["@id"])}

    # Case A: multi-reflection visible overlap
    vis = [op for op in ops if op["xrdsim:visibleAboveNoise"]]
    nref = lambda op: len({c["xrdsim:ofReflection"]["@id"] for c in op["xrdsim:hasComponent"]})
    if vis:
        A = max(vis, key=lambda op: (nref(op), op["xrdsim:integratedCounts"]))
        ex["A_overlap"] = {
            "peak": A["xrdsim:peakLabel"],
            "apparent_position": A["xrdsim:apparentPosition"],
            "height_counts": A["xrdsim:apparentHeightCounts"],
            "snr": A["xrdsim:signalToNoise"],
            "n_reflections": nref(A),
            "components": [
                {
                    "hkl": hkl(refl[c["xrdsim:ofReflection"]["@id"]]),
                    "line": c["xrdsim:emissionLine"],
                    "share": c["xrdsim:componentShare"],
                    "position": c["xrdsim:componentPosition"],
                }
                for c in sorted(A["xrdsim:hasComponent"], key=lambda c: -c["xrdsim:componentShare"])
            ],
            "reflections": [
                explain_reflection(refl[i])
                for i in dict.fromkeys(c["xrdsim:ofReflection"]["@id"] for c in A["xrdsim:hasComponent"])
            ],
        }
        np.savetxt(
            os.path.join(out, f"{mp}_A.csv"),
            window(release, mp, A["xrdsim:supportMin2ThetaDeg"] - 0.3, A["xrdsim:supportMax2ThetaDeg"] + 0.3),
            delimiter=",",
            header="tth,bragg,background,noisy",
            comments="",
        )

    # Case B: absent reflections (space-group forbidden vs. allowed with |F|^2 = 0)
    try:
        ex["B_forbidden_by_space_group"] = forbidden(release, mp, P)
    except Exception as e:
        ex["B_forbidden_by_space_group"] = {"error": repr(e)}
    z = [r for r in P["xrdsim:hasReflection"] if r.get("xrdsim:structureFactorZero")]
    if z:
        sites = {s["@id"]: s for ph in P["xrdsim:simulatedFrom"]["xrdsim:hasPhase"] for s in ph["xrdsim:hasAtomicSite"]}
        r = z[0]
        ex["B_zero_structure_factor"] = {
            "hkl": hkl(r),
            "bragg_Kalpha1": r["xrdsim:braggPositionKalpha1"],
            "reason": r["xrdsim:absenceReason"],
            "sites": [
                {
                    "label": sites[s["@id"]]["rdfs:label"],
                    "element": sites[s["@id"]]["xrdsim:atomicSpecies"],
                    "xyz": [sites[s["@id"]].get(f"xrdsim:fractional{a}") for a in "XYZ"],
                    "site_symmetry": sites[s["@id"]].get("xrdsim:siteSymmetry"),
                }
                for s in (
                    r["xrdsim:absenceExplainedBy"]
                    if isinstance(r["xrdsim:absenceExplainedBy"], list)
                    else [r["xrdsim:absenceExplainedBy"]]
                )
            ],
        }

    # Case C: peak hidden under counting noise (SNR < 3)
    hid = [op for op in ops if not op["xrdsim:visibleAboveNoise"]]
    if hid:
        C = min(hid, key=lambda op: op["xrdsim:signalToNoise"])
        top = max(ops, key=lambda op: op["xrdsim:integratedCounts"])
        noise = [SHORT(x["@id"]).rsplit("_mp-", 1)[0] for x in C["xrdsim:dependsOnFeature"]]
        ex["C_hidden"] = {
            "peak": C["xrdsim:peakLabel"],
            "snr": C["xrdsim:signalToNoise"],
            "counts": C["xrdsim:integratedCounts"],
            "strongest_peak_counts": top["xrdsim:integratedCounts"],
            "noise_and_background_causes": noise,
            "dominant": explain_reflection(refl[C["xrdsim:dominantReflection"]["@id"]]),
            "strongest_dominant": explain_reflection(refl[top["xrdsim:dominantReflection"]["@id"]]),
        }
        np.savetxt(
            os.path.join(out, f"{mp}_C.csv"),
            window(release, mp, C["xrdsim:supportMin2ThetaDeg"] - 0.3, C["xrdsim:supportMax2ThetaDeg"] + 0.3),
            delimiter=",",
            header="tth,bragg,background,noisy",
            comments="",
        )

    json.dump(ex, open(os.path.join(out, f"{mp}.json"), "w"), indent=1, default=str)
    open(os.path.join(out, f"{mp}.md"), "w").write(markdown(ex))
    return ex


def markdown(ex):
    L = [f"# Worked examples: {ex['mp_id']} ({ex['space_group']})", ""]
    A = ex.get("A_overlap")
    if A:
        L += [
            f"## A. Observed peak {A['peak']} at {A['apparent_position']:.3f} deg: {A['n_reflections']} reflections",
            "",
            "| hkl | line | share | position |",
            "|---|---|---|---|",
        ]
        L += [f"| {c['hkl']} | {c['line']} | {c['share']:.3f} | {c['position']:.4f} |" for c in A["components"]]
        for r in A["reflections"]:
            p = r["position"]
            L += [
                "",
                f"**{r['hkl']}** (m = {r['multiplicity']}, d = {r['d_A']:.5f} A): position {p['value']:.5f} = "
                f"reference {p['reference']:.5f} + " + " + ".join(f"{s['mechanism']} {s['deg']:+.5f}" for s in p["shifts"]),
                "widths: " + "; ".join(
                    f"{w['mechanism']} (var {w['gauss_var_cdeg2']:.3g} cdeg^2, L {w['lorentz_fwhm_cdeg']:.3g} cdeg; "
                    f"causes {', '.join(w['causes'])})"
                    for w in r["width"]
                ),
                "intensity " + f"{r['intensity']['value']:.4g} = " + " x ".join(
                    f"{f['mechanism']} {f['factor']:.4g}" for f in r["intensity"]["factors"]
                ),
            ]
    B = ex.get("B_forbidden_by_space_group")
    if B and "hkl" in B:
        L += [
            "",
            f"## B(i). {B['hkl']} at {B['two_theta_Kalpha1']:.3f} deg is forbidden by the space group",
            f"symmetry operation with h R = h and h.t = {B['killed_by']['phase_h_dot_t']} (non-integer): "
            f"translation {B['killed_by']['translation']}",
        ]
    Z = ex.get("B_zero_structure_factor")
    if Z:
        L += [
            "",
            f"## B(ii). {Z['hkl']} at {Z['bragg_Kalpha1']:.3f} deg is allowed but has |F|^2 = 0",
            Z["reason"],
            "sites: " + "; ".join(f"{s['label']} {s['element']} {s['xyz']} ({s['site_symmetry']})" for s in Z["sites"]),
        ]
    C = ex.get("C_hidden")
    if C:
        L += [
            "",
            f"## C. Observed peak {C['peak']} is under the noise (S/N = {C['snr']:.2f})",
            f"{C['counts']:.4g} counts vs {C['strongest_peak_counts']:.4g} in the strongest peak; noise from "
            + ", ".join(C["noise_and_background_causes"]),
        ]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--only")
    ap.add_argument("--sample", type=int, default=5)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = out_dir(os.path.join(a.out, "examples") if a.out else None, os.path.join("e5", "examples"))
    for mp in ids_of(a.release, a.only, a.sample):
        ex = one(a.release, mp, out)
        print(
            f"{mp}: A={'A_overlap' in ex}  B={bool(ex.get('B_forbidden_by_space_group'))}/{'B_zero_structure_factor' in ex}  "
            f"C={'C_hidden' in ex}"
        )


if __name__ == "__main__":
    sys.exit(main())
