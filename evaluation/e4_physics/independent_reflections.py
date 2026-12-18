#!/usr/bin/env python3
"""E4a: independent first-principles verification of reflection physics from the CIF.

    python evaluation/e4_physics/independent_reflections.py --release /path/to/release --workers 48 [--tables both]

Recomputes every crystallographic reflection quantity directly from the input CIF in
structures.parquet using pymatgen + spglib (without GSAS-II reflection code) and compares
against the KG:
  - Reflection set:    all hkl in the scanned 2-theta window, reduced to Laue orbits, minus
                       space-group systematic absences (h R = h with non-integer h . t)
  - Multiplicity:      Laue-orbit cardinality vs. xrdsim:hasMultiplicity
  - d-spacing:         reciprocal metric 1 / sqrt(h^T G* h) vs. xrdsim:dSpacingValue
  - |F(h)|^2:          full-cell structure factor with complex atomic scattering factors
                       f(s) = f0(s) + f' + i f'' and isotropic Debye-Waller attenuation
                       exp(-8 pi^2 U_iso s^2), averaged over the Bijvoet pair (h, -h) to
                       match powder diffraction intensities for acentric crystals with f'' != 0
  - Zero-|F|^2 flags:  m * L * P_pol * |F|^2 <= 1e-12 * max vs. xrdsim:ZeroIntensityReflection
  - Wilson sum rule:   Parseval identity comparing sum_{shell} m |F_static|^2 (from KG) against
                       sum_{h in shell} sum_j occ_j |f_j(s)|^2; ratio -> 1 checks absolute scale

Scattering-factor tables (--tables):
  xraydb  Waasmaier-Kirfel f0 + Chantler f', f'' (independent of GSAS-II; falls back to xray_tables.py)
  gsas    GSAS-II Cromer-Mann / Cromer-Liberman tables via xrdkg.physics (isolates SF code from tables)
  both    evaluate both tables side-by-side

Writes evaluation/results/e4/reflections.parquet and reflections_summary.json.
"""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from common import add_xrdsim_to_path, ids_of, kg_path, load_pattern, out_dir, pmap, write_json  # noqa: E402

HC_EV_A = 12398.419843  # Planck constant * c in eV * angstrom


def _el(sym):
    import re
    return re.match(r"[A-Z][a-z]?", str(sym)).group(0)


class Tables:
    """Atomic scattering-factor provider returning complex f(s) = f0(s) + f' + i f''."""

    def __init__(self, kind, lam):
        self.kind, self.lam, self.cache = kind, lam, {}
        if kind == "gsas":
            from xrdkg import physics as Ph
            self.Ph = Ph

    def f(self, el, s):
        """Evaluate f(s) = f0(s) + f' + i f'' on array s = sin(theta)/lambda (1/angstrom)."""
        if el not in self.cache:
            if self.kind == "xraydb":
                try:
                    import xraydb
                except ImportError:
                    # Fall back to the bundled Waasmaier-Kirfel / Chantler tables in xray_tables.py.
                    xraydb = None
                if xraydb is not None:
                    e = HC_EV_A / self.lam
                    self.cache[el] = (
                        lambda s_, el=el: np.asarray(xraydb.f0(el, s_), float),
                        float(xraydb.f1_chantler(el, e)),
                        float(xraydb.f2_chantler(el, e)),
                    )
                else:
                    import xray_tables as XT
                    lam = min(XT.CHANTLER, key=lambda w: abs(w - self.lam))
                    if abs(lam - self.lam) > 1e-5:
                        raise ValueError(f"no f', f'' tabulated for wavelength {self.lam}")
                    a, b, c = XT.WK[el]
                    fp, fpp = XT.CHANTLER[lam][el]
                    self.cache[el] = (
                        lambda s_, a=a, b=b, c=c: sum(ai * np.exp(-bi * np.asarray(s_, float) ** 2) for ai, bi in zip(a, b)) + c,
                        fp,
                        fpp,
                    )
            else:
                fp, fpp = self.Ph.fprime(el, self.lam)
                self.cache[el] = (lambda s_, el=el: np.asarray(self.Ph.f0(el, s_), float), float(fp), float(fpp))
        f0, fp, fpp = self.cache[el]
        return f0(s) + fp + 1j * fpp


def structure(cif_text):
    """Parse conventional unit cell from CIF text without coordinate snapping."""
    from pymatgen.io.cif import CifParser
    import io
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # frac_tolerance=0 prevents pymatgen from snapping coordinates near 1/3 or 2/3,
        # which can move an atom off a special mirror plane (e.g., R3m misread as R3).
        try:
            parser = CifParser(io.StringIO(cif_text), frac_tolerance=0.0)
        except TypeError:
            parser = CifParser(io.StringIO(cif_text))
        st = parser.parse_structures(primitive=False, symmetrized=False)[0]
    return st


def laue_ops(st, symprec=1e-4):
    """Extract space-group rotation matrices R and fractional translations T via spglib."""
    import spglib
    cell = (st.lattice.matrix, st.frac_coords, [s.specie.Z for s in st])
    sym = spglib.get_symmetry(cell, symprec=symprec)
    R, T = sym["rotations"], sym["translations"]
    return R, T


def orbit(h, R):
    """Generate the Laue-equivalent hkl orbit (point-group rotations on row vector h, plus Friedel -h)."""
    hs = {tuple(int(x) for x in h @ r) for r in R}
    return hs | {tuple(-x for x in t) for t in hs}


def extinct(h, R, T):
    """Return True if h is systematically extinct by any centering, screw axis, or glide plane.

    A symmetry operation (R, t) leaves h invariant when h R = h; if h . t is non-integer,
    the phase factor exp(2 pi i h . t) != 1 forces F(h) = 0 identically.
    """
    for r, t in zip(R, T):
        if np.array_equal(h @ r, h):
            ph = float(h @ t)
            if abs(ph - round(ph)) > 1e-6:
                return True
    return False


def one(args):
    """Recompute reflection set, multiplicities, d-spacings, |F|^2, zero flags, and Wilson ratio for one KG."""
    path, cif, tables_kinds, root = args
    if root:
        add_xrdsim_to_path(root)
    P = load_pattern(path)
    ph = P["xrdsim:simulatedFrom"]["xrdsim:hasPhase"]
    if len(ph) != 1:
        return {"mp_id": os.path.basename(path).split(".")[0], "skip": "multi-phase"}
    ph = ph[0]
    mp = os.path.basename(path).split(".")[0]
    lam = next(
        c["xrdsim:hasValue"]
        for c in P["xrdsim:hasCause"]
        if "xrdsim:Wavelength" in str(c.get("@type")) or "SimulatedWavelength" in str(c.get("@type"))
    )
    pola = next((float(c["xrdsim:hasValue"]) for c in P["xrdsim:hasCause"] if "BeamPolarization" in str(c.get("@type"))), 0.5)

    st = structure(cif)
    cell_kg = np.array(ph["xrdsim:cellParameters"], float)
    cell_cif = np.array(list(st.lattice.abc) + list(st.lattice.angles))
    row = {"mp_id": mp, "n_sites_cell": len(st), "cell_maxdiff": float(np.max(np.abs(cell_kg - cell_cif)))}
    R, T = laue_ops(st)
    row["n_ops"] = len(R)

    # Reciprocal metric tensor G* = (A A^T)^{-1} in 1/angstrom^2 so 1/d^2 = h^T G* h.
    G = np.linalg.inv(st.lattice.matrix @ st.lattice.matrix.T)
    uiso = {}
    for s in ph["xrdsim:hasAtomicSite"]:
        uiso.setdefault(_el(s["xrdsim:atomicSpecies"]), set()).add(round(s["xrdsim:uIsoValue"], 10))
    row["uiso_per_element_unique"] = all(len(v) == 1 for v in uiso.values())
    U = {k: next(iter(v)) for k, v in uiso.items()}
    els = [_el(s.specie.symbol if hasattr(s.specie, "symbol") else s.specie) for s in st]
    occ = np.array([s.species.num_atoms if hasattr(s, "species") else 1.0 for s in st])
    X = st.frac_coords

    # Index KG reflections by canonical representative (lexicographic minimum of the Laue orbit).
    kg = {}
    for r in P["xrdsim:hasReflection"]:
        m = r["xrdsim:hasMillerIndices"]
        h = (m["xrdsim:hIndex"], m["xrdsim:kIndex"], m["xrdsim:lIndex"])
        key = min(orbit(np.array(h), R))
        kg[key] = {
            "h": h,
            "m": r["xrdsim:hasMultiplicity"],
            "d": r["xrdsim:hasDSpacing"]["xrdsim:dSpacingValue"],
            "fc2": r["g2:refListRow"][9],
            "zero": bool(r.get("xrdsim:structureFactorZero")),
            "tth": r["xrdsim:braggPositionKalpha1"],
            "static": next(
                (mm["xrdsim:intensityFactor"] for mm in r["xrdsim:hasMechanism"] if "StaticStructureFactor" in str(mm.get("@type"))),
                None,
            ),
        }

    # Enumerate all reciprocal lattice points inside the scanned shell [smin, smax].
    t0, t1 = P["xrdsim:scanRange2ThetaMinDeg"], P["xrdsim:scanRange2ThetaMaxDeg"]
    smin, smax = math.sin(math.radians(t0 / 2)) / lam, math.sin(math.radians(t1 / 2)) / lam
    dmin = 1 / (2 * smax)
    hmax = [int(np.linalg.norm(a) / dmin) + 1 for a in st.lattice.matrix]
    rng = [np.arange(-n, n + 1) for n in hmax]
    H = np.stack(np.meshgrid(*rng, indexing="ij"), -1).reshape(-1, 3)
    H = H[np.any(H != 0, axis=1)]
    s_all = 0.5 * np.sqrt(np.einsum("ij,jk,ik->i", H, G, H))  # s = sin(theta)/lambda = 1/(2d)
    shell = (s_all >= smin) & (s_all <= smax)
    Hs, ss = H[shell], s_all[shell]

    # Reduce to unique allowed Laue orbits and compare reflection sets + multiplicities.
    mine, seen = {}, set()
    for h in Hs:
        t = tuple(int(x) for x in h)
        if t in seen:
            continue
        orb = orbit(h, R)
        seen |= orb
        if extinct(h, R, T):
            continue
        mine[min(orb)] = {"m": len(orb), "d": 1 / math.sqrt(float(h @ G @ h)), "h": t}

    # Reflections within 0.5 deg of scan edges can enter/leave due to zero-point or displacement shifts.
    edge = lambda d: min(abs(2 * math.degrees(math.asin(min(lam / (2 * d), 1))) - x) for x in (t0, t1)) < 0.5
    miss = [k for k in mine if k not in kg]
    extra = [k for k in kg if k not in mine]
    row.update(
        n_refl_kg=len(kg),
        n_refl_mine=len(mine),
        n_missing=sum(not edge(mine[k]["d"]) for k in miss),
        n_missing_edge=sum(edge(mine[k]["d"]) for k in miss),
        n_extra=sum(not edge(kg[k]["d"]) for k in extra),
        n_extra_edge=sum(edge(kg[k]["d"]) for k in extra),
        missing_examples=str([mine[k]["h"] for k in miss[:3]]),
        extra_examples=str([kg[k]["h"] for k in extra[:3]]),
    )
    common_ = [k for k in mine if k in kg]
    row["mult_mismatch"] = sum(mine[k]["m"] != kg[k]["m"] for k in common_)
    row["d_maxrel"] = max((abs(mine[k]["d"] - kg[k]["d"]) / kg[k]["d"] for k in common_), default=0.0)

    # Independent structure-factor calculation:
    #   F(+h) = sum_j occ_j * f_j(s) * exp(-8 pi^2 U_j s^2) * exp(+2 pi i h . x_j)
    #   F(-h) = sum_j occ_j * f_j(s) * exp(-8 pi^2 U_j s^2) * exp(-2 pi i h . x_j)
    # In powder diffraction, h and -h coincide at the exact same 2-theta, so the observable
    # intensity is proportional to the Bijvoet mean 0.5 * (|F(+h)|^2 + |F(-h)|^2) (which differs
    # from |F(+h)|^2 whenever the crystal is non-centrosymmetric and f'' != 0). F0p/F0m omit the
    # Debye-Waller factor to check the static structure factor recorded separately in the KG.
    for kind in tables_kinds:
        tb = Tables(kind, lam)
        hk = np.array([mine[k]["h"] for k in common_], float)
        s = np.array([1 / (2 * mine[k]["d"]) for k in common_])
        Fp, Fm, F0p, F0m = (np.zeros(len(hk), complex) for _ in range(4))
        for el in sorted(set(els)):
            idx = [i for i, e in enumerate(els) if e == el]
            f = tb.f(el, s)
            dw = np.exp(-8 * math.pi ** 2 * U.get(el, 0.0) * s * s)
            ph_p = np.exp(2j * math.pi * hk @ X[idx].T) @ occ[idx]
            ph_m = np.exp(-2j * math.pi * hk @ X[idx].T) @ occ[idx]
            Fp += f * dw * ph_p
            Fm += f * dw * ph_m
            F0p += f * ph_p
            F0m += f * ph_m
        f2 = 0.5 * (np.abs(Fp) ** 2 + np.abs(Fm) ** 2)
        f2s = 0.5 * (np.abs(F0p) ** 2 + np.abs(F0m) ** 2)
        g2 = np.array([kg[k]["fc2"] for k in common_], float)
        st_kg = np.array([kg[k]["static"] if kg[k]["static"] is not None else 0.0 for k in common_], float)
        top = max(g2.max(), 1e-30)
        strong = g2 > 0.01 * top
        rel = np.abs(f2 - g2) / np.where(g2 > 0, g2, 1)
        row[f"{kind}_F2_maxdiff_of_max"] = float(np.max(np.abs(f2 - g2)) / top)
        row[f"{kind}_F2_rel_strong_median"] = float(np.median(rel[strong])) if strong.any() else None
        row[f"{kind}_F2_rel_strong_max"] = float(np.max(rel[strong])) if strong.any() else None
        has_st = np.array([kg[k]["static"] is not None for k in common_])
        if has_st.any():
            row[f"{kind}_F2static_rel_strong_max"] = (
                float(np.max(np.abs(f2s - st_kg)[has_st & strong] / st_kg[has_st & strong]))
                if (has_st & strong).any()
                else None
            )

        # Match the KG's zero-|F|^2 criterion: icorr * fc2 <= 1e-12 * max(icorr * fc2) (xrdkg/kg.py).
        # Phase scale S and cell volume V cancel within a single-phase pattern, leaving
        # icorr_rel = m * L * P_pol with L = 1 / (2 sin^2(th) cos(th)) and P_pol = (1-pola) cos^2(2th) + pola.
        m_arr = np.array([mine[k]["m"] for k in common_], float)
        sin_th = np.clip(lam * s, 1e-12, 1.0 - 1e-12)
        cos_th = np.sqrt(1.0 - sin_th * sin_th)
        cos_2th = 1.0 - 2.0 * sin_th * sin_th
        lorentz = 1.0 / (2.0 * sin_th * sin_th * cos_th)
        pol_fac = (1.0 - pola) * cos_2th * cos_2th + pola
        i_rel = m_arr * lorentz * pol_fac * f2
        zero_mine = i_rel <= 1e-12 * max(float(i_rel.max()) if len(i_rel) else 0.0, 1e-30)
        zero_kg = np.array([kg[k]["zero"] for k in common_])
        row[f"{kind}_zero_agree"] = int(np.sum(zero_mine == zero_kg))
        row[f"{kind}_zero_disagree"] = int(np.sum(zero_mine != zero_kg))
        row["n_zero_kg"] = int(zero_kg.sum())

        # Wilson / Parseval sum rule over all reciprocal lattice points in the scanned shell:
        #   sum_{h in shell} |F_static(h)|^2  ~=  sum_{h in shell} sum_j occ_j |f_j(s_h)|^2
        # Cross-terms exp(2 pi i h . (x_j - x_k)) average out over a large shell, so the ratio
        # approaches 1 and validates the absolute normalization of the KG's static |F|^2 values.
        if has_st.any():
            num = sum(kg[k]["m"] * (kg[k]["static"] or 0.0) for k in common_ if not kg[k]["zero"])
            den = 0.0
            for el in sorted(set(els)):
                n_el = float(sum(occ[i] for i, e in enumerate(els) if e == el))
                den += n_el * float(np.sum(np.abs(tb.f(el, ss)) ** 2))
            row[f"{kind}_wilson_ratio"] = num / den if den else None
            row["n_lattice_points_shell"] = int(len(ss))
    return row


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--xrdsim", help="needed for --tables gsas/both")
    ap.add_argument("--only")
    ap.add_argument("--sample", type=int)
    ap.add_argument("--tables", default="xraydb", choices=["xraydb", "gsas", "both"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    kinds = ["xraydb", "gsas"] if a.tables == "both" else [a.tables]
    root = add_xrdsim_to_path(a.xrdsim) if "gsas" in kinds else None
    out = out_dir(a.out, "e4")
    ids = ids_of(a.release, a.only, a.sample)
    cifs = pd.read_parquet(os.path.join(a.release, "structures.parquet"), columns=["mp_id", "cif"]).set_index("mp_id")["cif"]
    rows = pmap(one, [(kg_path(a.release, k), cifs[k], kinds, root) for k in ids], a.workers, "reflections", every=1000)
    errs = [r for r in rows if "_error" in r]
    df = pd.DataFrame([r for r in rows if "_error" not in r])
    for e in errs[:5]:
        print("ERROR", e["_error"])
    if df.empty:
        write_json(os.path.join(out, "reflections_summary.json"), {"n": len(ids), "n_errors": len(errs), "errors": errs[:20]})
        print(f"all {len(errs)} structures failed; first errors above")
        return 1
    df.to_parquet(os.path.join(out, "reflections.parquet"), index=False)
    q = lambda c, p: float(df[c].quantile(p)) if c in df and df[c].notna().any() else None
    summ = {
        "n": len(ids),
        "n_errors": len(errs),
        "errors": errs[:20],
        "cell_mismatch_gt_1e-4": int((df["cell_maxdiff"] > 1e-4).sum()),
        "reflection_sets_identical": int(((df["n_missing"] == 0) & (df["n_extra"] == 0)).sum()),
        "missing_total": int(df["n_missing"].sum()),
        "extra_total": int(df["n_extra"].sum()),
        "edge_missing_total": int(df["n_missing_edge"].sum()),
        "edge_extra_total": int(df["n_extra_edge"].sum()),
        "multiplicity_mismatch_structures": int((df["mult_mismatch"] > 0).sum()),
        "d_maxrel_max": q("d_maxrel", 1.0),
        "zero_reflections_total": int(df["n_zero_kg"].sum()),
    }
    for k in kinds:
        summ[k] = {
            "F2_rel_strong_median_p50": q(f"{k}_F2_rel_strong_median", .5),
            "F2_rel_strong_max_p50": q(f"{k}_F2_rel_strong_max", .5),
            "F2_rel_strong_max_p99": q(f"{k}_F2_rel_strong_max", .99),
            "F2_maxdiff_of_max_p99": q(f"{k}_F2_maxdiff_of_max", .99),
            "zero_disagree_total": int(df[f"{k}_zero_disagree"].sum()),
            "wilson_ratio_p01_p50_p99": [q(f"{k}_wilson_ratio", p) for p in (.01, .5, .99)],
        }
    write_json(os.path.join(out, "reflections_summary.json"), summ)
    print(summ)


if __name__ == "__main__":
    sys.exit(main())
