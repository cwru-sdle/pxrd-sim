#!/usr/bin/env python3
"""E4b: rebuild the Bragg diffraction profile from KG observables alone and check noise statistics.

    export GSASII_PATH=/path/to/GSAS-II    # provides GSAS-II's FCJ pseudo-Voigt peak function
    python evaluation/e4_physics/profile_closure.py --release R --xrdsim X --workers 48

For each released structure:
  1. Reconstructs the continuous Bragg profile directly from the KG's per-reflection
     observables (2-theta position, Gaussian variance, Lorentzian FWHM, integrated
     intensity, K-alpha2 doublet, and axial-divergence SH/L parameter) via
     xrdkg.checks.profile_closure(), without consulting GSAS-II's crystallographic engine.
  2. Compares the rebuilt Bragg curve to the released float32 y_bragg_counts array
     (relative max error and R_wp).
  3. Verifies non-negativity of y_true = y_bragg + y_background and checks Poisson
     counting dispersion: mean((y_noisy - y_true)^2 / y_true) ~= 1 over bins with y_true > 20.

Writes evaluation/results/e4/profile.parquet and profile_summary.json.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import add_xrdsim_to_path, ids_of, kg_path, load_pattern, out_dir, pmap, write_json  # noqa: E402


def one(args):
    """Rebuild y_bragg_counts from the KG for one structure and compute profile closure + Poisson dispersion."""
    mp, release, root = args
    add_xrdsim_to_path(root)
    from xrdkg import checks as C
    from xrdkg import physics as Ph

    P = load_pattern(kg_path(release, mp))
    z = np.load(os.path.join(release, "patterns", f"{mp}.npz"))
    tth = np.linspace(float(z["tth_min"]), float(z["tth_max"]), int(z["n_points"]))
    yb, ybk, yn = (z[k].astype(float) for k in ("y_bragg_counts", "y_background_counts", "y_noisy_counts"))

    # Read the Finger-Cox-Jephcoat axial asymmetry parameter (SH/L) stored on the asymmetry mechanism.
    shl = next(m["g2:shl"] for r in P["xrdsim:hasReflection"] for m in r["xrdsim:hasMechanism"] if "g2:shl" in m)
    rep = C.profile_closure(P, tth, yb, Ph.effective_shl(shl))

    # Check total intensity positivity and Poisson variance-to-mean ratio (expected ~1.0).
    yt = yb + ybk
    m = yt > 20
    chi = float(np.mean((yn[m] - yt[m]) ** 2 / yt[m])) if m.any() else None
    return {"mp_id": mp, **rep, "y_true_min": float(yt.min()), "poisson_dispersion": chi, "n_points": int(len(tth))}


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--xrdsim")
    ap.add_argument("--only")
    ap.add_argument("--sample", type=int)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    root = add_xrdsim_to_path(a.xrdsim)
    out = out_dir(a.out, "e4")
    ids = ids_of(a.release, a.only, a.sample)
    rows = pmap(one, [(k, a.release, root) for k in ids], a.workers, "profile", every=1000)
    errs = [r for r in rows if "_error" in r]
    df = pd.DataFrame([r for r in rows if "_error" not in r])
    df.to_parquet(os.path.join(out, "profile.parquet"), index=False)
    summ = {
        "n": len(ids),
        "n_errors": len(errs),
        "errors": errs[:20],
        "profile_max_abs_rel_p50_p99_max": [float(df["profile_max_abs_rel"].quantile(p)) for p in (.5, .99, 1.0)],
        "profile_rwp_p50_p99_max": [float(df["profile_rwp"].quantile(p)) for p in (.5, .99, 1.0)],
        "within_1e-6": int((df["profile_max_abs_rel"] <= 1e-6).sum()),
        "y_true_negative": int((df["y_true_min"] < 0).sum()),
        "poisson_dispersion_p01_p50_p99": [float(df["poisson_dispersion"].quantile(p)) for p in (.01, .5, .99)],
    }
    write_json(os.path.join(out, "profile_summary.json"), summ)
    print(summ)


if __name__ == "__main__":
    sys.exit(main())
