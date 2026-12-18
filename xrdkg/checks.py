"""Numerical closure checks ensuring every KG reproduces what GSAS-II computed.

Each check tests an exact algebraic or profile-level invariant between the KG's
causal attributions, its per-reflection observables, and GSAS-II's outputs:

  C-pos   Position closure: reference 2theta + sum of mechanism shifts equals
          the recorded PeakPositionObservable, which matches GSAS-II's
          reflection position with no unattributed residual.
  C-sig   Gaussian width closure: sum of instrumental, size, and strain Gaussian
          variance contributions equals GSAS-II's ``sig`` (when not floor-clamped).
  C-gam   Lorentzian width closure: sum of instrumental, size, and strain
          Lorentzian FWHM contributions equals GSAS-II's ``gam`` (when not clamped).
  C-int   Intensity closure: product of all intensity factors equals integrated
          counts (counts * deg), and the product excluding ExposureFactor equals
          GSAS-II's ``Icorr * Fc^2``. Zero-|F|^2 reflections (ZeroIntensityReflection)
          omit the factor subgraph and must record exactly 0 integrated intensity.
  C-prof  Profile closure: rebuilding the full Bragg curve from KG observables
          alone via GSAS-II's FCJ pseudo-Voigt function (including K-alpha2)
          reproduces the simulated Bragg counts array.
  C-obs   Observed-peak closure: component area shares sum to 1; height shares
          plus residual "other" shares sum to 1; every non-zero reflection line
          appears in exactly one observed peak with K-alpha1/K-alpha2 grouped
          together; total observed-peak counts equal total reflection counts.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from .gsas import G2pwd


def _types(x):
    """Normalize a JSON-LD ``@type`` field (string or list) to a list."""
    t = x.get("@type")
    return t if isinstance(t, list) else [t]


def reflection_closure(kg: Dict[str, Any]) -> Dict[str, float]:
    """Compute worst-case position, width, and intensity closure errors across all reflections."""
    worst = {"pos_chain": 0.0, "pos_vs_g2": 0.0, "sig_rel": 0.0, "gam_rel": 0.0, "int_rel": 0.0,
             "int_g2_rel": 0.0, "pos_residual_deg": 0.0, "n_refl": 0, "n_floor": 0}
    for r in kg["xrdsim:hasReflection"]:
        obs = {o["@type"]: o for o in r["xrdsim:hasObservable"]}
        row = r["g2:refListRow"]

        # C-pos: additive shift chain vs. recorded position and GSAS-II column 5
        pos_o = obs["xrdsim:PeakPositionObservable"]
        shifts = [d for d in r["xrdsim:hasMechanism"] if "xrdsim:shiftMagnitude" in d]
        tot = pos_o["xrdsim:referenceValue"] + sum(d["xrdsim:shiftMagnitude"] for d in shifts)
        worst["pos_chain"] = max(worst["pos_chain"], abs(tot - pos_o["xrdsim:hasValue"]))
        worst["pos_vs_g2"] = max(worst["pos_vs_g2"], abs(pos_o["xrdsim:hasValue"] - row[5]))
        res = [d for d in shifts if "xrdsim:UnattributedPositionResidual" in _types(d)]
        if res:
            worst["pos_residual_deg"] = max(worst["pos_residual_deg"], abs(res[0]["xrdsim:shiftMagnitude"]))

        # C-sig / C-gam: skip floor-clamped reflections where GSAS-II enforces a 0.001 lower bound
        br = [d for d in r["xrdsim:hasMechanism"] if "xrdsim:gaussianVarianceCentideg2" in d]
        gs = obs["xrdsim:GaussianWidthObservable"]
        gl = obs["xrdsim:LorentzianWidthObservable"]
        if gs["xrdsim:floorApplied"] or gl["xrdsim:floorApplied"]:
            worst["n_floor"] += 1
        else:
            sg = sum(d["xrdsim:gaussianVarianceCentideg2"] for d in br)
            gm = sum(d["xrdsim:lorentzianFWHMCentideg"] for d in br)
            worst["sig_rel"] = max(worst["sig_rel"], abs(sg - row[6]) / row[6])
            worst["gam_rel"] = max(worst["gam_rel"], abs(gm - row[7]) / max(row[7], 1e-12))

        # C-int: zero-|F|^2 reflections carry no intensity-factor subgraph and must have 0 intensity
        if r.get("xrdsim:structureFactorZero"):
            io = obs["xrdsim:IntegratedIntensityObservable"]
            worst["int_rel"] = max(worst["int_rel"], abs(io["xrdsim:hasValue"]) > 0.0)
            worst["n_refl"] += 1
            continue
        facs = [d for d in r["xrdsim:hasMechanism"] if "xrdsim:intensityFactor" in d]
        prod = float(np.prod([d["xrdsim:intensityFactor"] for d in facs]))
        prod_g2 = float(np.prod([d["xrdsim:intensityFactor"] for d in facs if d["@type"] != "xrdsim:ExposureFactor"]))
        io = obs["xrdsim:IntegratedIntensityObservable"]
        worst["int_rel"] = max(worst["int_rel"], abs(prod - io["xrdsim:hasValue"]) / io["xrdsim:hasValue"])
        worst["int_g2_rel"] = max(worst["int_g2_rel"], abs(prod_g2 - row[11] * row[9]) / (row[11] * row[9]),
                                  abs(io["g2:integratedIntensity"] - row[11] * row[9]) / (row[11] * row[9]))
        worst["n_refl"] += 1
    return worst


def profile_from_kg(kg: Dict[str, Any], tth: np.ndarray, shl: float, cut: bool = True) -> np.ndarray:
    """Reconstruct the Bragg profile (counts) strictly from KG observables.

    Uses GSAS-II's Finger-Cox-Jephcoat pseudo-Voigt profile (including K-alpha2
    doublet lines when present). Because KG integrated intensities are in
    counts * deg while GSAS-II normalizes its profile per centidegree, each
    intensity is scaled by 100 before calling ``getFCJVoigt3``.

    Args:
        kg: Decoded pattern KG dictionary.
        tth: 2theta grid in degrees.
        shl: Effective axial-divergence parameter ``SH/L``.
        cut: If True, evaluate each line only over GSAS-II's support window
            (50 FWHM below / 75 FWHM above), matching the stored Bragg array.
            If False, evaluate over the entire grid.
    """
    y = np.zeros_like(tth, dtype=float)
    x = np.ma.getdata(tth)
    for r in kg["xrdsim:hasReflection"]:
        obs = {o["@type"]: o["xrdsim:hasValue"] for o in r["xrdsim:hasObservable"]}
        pos = obs["xrdsim:PeakPositionObservable"]
        sig = obs["xrdsim:GaussianWidthObservable"]
        gam = obs["xrdsim:LorentzianWidthObservable"]
        I = 100.0 * obs["xrdsim:IntegratedIntensityObservable"]
        lines = [(pos, 1.0)]
        for d in r["xrdsim:hasMechanism"]:
            if "xrdsim:KAlphaDoublet" in _types(d):
                lines.append((pos + d["xrdsim:doubletSplitting"], d["xrdsim:kAlpha2IntensityRatio"]))
        for p_, ratio in lines:
            if not cut:
                y += I * ratio * G2pwd.getFCJVoigt3(p_, sig, gam, shl, x)[0]
                continue
            _, fmin, fmax = G2pwd.getWidthsCW(p_, sig, gam, shl)
            i0, i1 = np.searchsorted(x, p_ - fmin), np.searchsorted(x, p_ + fmax)
            if i1 <= i0:
                continue
            y[i0:i1] += I * ratio * G2pwd.getFCJVoigt3(p_, sig, gam, shl, x[i0:i1])[0]
    return y


def profile_closure(kg, tth, y_bragg_counts, shl):
    """Compare the KG-rebuilt Bragg profile against GSAS-II's Bragg counts (C-prof)."""
    yk = profile_from_kg(kg, tth, shl)
    return {"profile_max_abs_rel": float(np.max(np.abs(yk - y_bragg_counts)) / np.max(y_bragg_counts)),
            "profile_rwp": float(np.sqrt(np.sum((yk - y_bragg_counts) ** 2) / np.sum(y_bragg_counts ** 2)))}


def observed_peak_closure(kg) -> Dict[str, float]:
    """Verify area conservation, height-share closure, and line-to-peak partitioning (C-obs)."""
    ops = kg.get("xrdsim:hasObservedPeak", [])
    share_err, seen, area_obs, height_err, peak_of = 0.0, {}, 0.0, 0.0, {}
    for op in ops:
        comps = op["xrdsim:hasComponent"]
        share_err = max(share_err, abs(sum(c["xrdsim:componentShare"] for c in comps) - 1.0))
        hc = op.get("xrdsim:hasHeightContribution", [])
        if hc:
            height_err = max(height_err,
                             abs(sum(c["xrdsim:heightShare"] for c in hc) + op["xrdsim:otherHeightShare"] - 1.0),
                             abs(sum(c["xrdsim:rawHeightShare"] for c in hc) + op["xrdsim:otherRawHeightShare"] - 1.0))
        area_obs += op["xrdsim:integratedCounts"]
        for c in comps:
            k = (c["xrdsim:ofReflection"]["@id"], c["xrdsim:emissionLine"])
            seen[k] = seen.get(k, 0) + 1
            rid = c["xrdsim:ofReflection"]["@id"]
            if peak_of.setdefault(rid, op["@id"]) != op["@id"]:
                # Both K-alpha1 and K-alpha2 lines of one reflection must belong to the same observed peak
                share_err = max(share_err, 1.0)
    area_refl, n_lines = 0.0, 0
    for r in kg["xrdsim:hasReflection"]:
        if r.get("xrdsim:structureFactorZero"):
            continue                                   # Zero-|F|^2 reflections emit no lines
        I = next(o["xrdsim:hasValue"] for o in r["xrdsim:hasObservable"]
                 if o["@type"] == "xrdsim:IntegratedIntensityObservable")
        ka2 = [d for d in r["xrdsim:hasMechanism"] if "xrdsim:KAlphaDoublet" in _types(d)]
        lines = ["Kalpha1", "Kalpha2"] if ka2 else ["single"]
        area_refl += I * (1.0 + (ka2[0]["xrdsim:kAlpha2IntensityRatio"] if ka2 else 0.0))
        for ln in lines:
            n_lines += 1
            if seen.get((r["@id"], ln), 0) != 1:
                # Every active emission line must belong to exactly one observed peak
                share_err = max(share_err, 1.0)
    return {"obs_share_err": share_err, "obs_height_share_err": height_err,
            "obs_area_rel": abs(area_obs - area_refl) / area_refl if area_refl else 0.0,
            "n_observed_peaks": len(ops), "n_lines": n_lines}


# Closure pass tolerances: 1e-9 for algebraic sums/products, 1e-6 for width/profile reconstructions.
TOL = {"pos_chain": 1e-9, "pos_vs_g2": 1e-9, "pos_residual_deg": 1e-9, "sig_rel": 1e-6, "gam_rel": 1e-6,
       "int_rel": 1e-9, "int_g2_rel": 1e-9, "profile_max_abs_rel": 1e-6, "obs_share_err": 1e-9, "obs_area_rel": 1e-9,
       "obs_height_share_err": 1e-9}


def verdict(row: Dict[str, float]) -> List[str]:
    """Return the list of closure check keys that exceeded their tolerance (empty means pass)."""
    return [k for k, t in TOL.items() if k in row and not row[k] <= t]
