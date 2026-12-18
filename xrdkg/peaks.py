"""Observed peak extraction following standard powder-diffraction analyst conventions.

While individual Bragg reflections carry physical causation, analysts and powder databases
(pdCIF, RRUFF/AMS, ICDD) report one observed peak per resolvable K-alpha1 (or single-line)
maximum. Each reflection's K-alpha2 line is attached to its parent reflection's peak as a
satellite component rather than listed as an independent peak.

Summary of definitions:
- component: one emission line of a non-zero reflection (area in counts * deg, evaluated with
  GSAS-II's Finger-Cox-Jephcoat pseudo-Voigt profile). Reflections with |F|^2 = 0 produce no
  component and remain absent reflections in the KG.
- primary profile (Y1): sum of K-alpha1 (or monochromatic) components, matching an idealized
  K-alpha2-stripped pattern.
- full profile (Y): sum of all emission lines (noise-free Bragg pattern).
- candidate maxima and grouping: local maxima of Y1 (prominence > 1e-6 * max(Y1)), plus rising
  scan boundaries. Adjacent candidates merge into one peak when the separating dip is both
  below 3 * counting noise at the minimum and shallower than half the lower maximum (shoulder).
- membership and identifier: reflections join the group whose support contains their K-alpha1
  position (K-alpha2 follows its parent). The peak ID is the reflection with the largest
  K-alpha1 area (symmetry-coincident ties within 1e-9 relative are broken by larger (h, k, l)).
- apparent vs raw quantities: apparent position, height, and FWHM are measured on Y1 (sub-grid
  two-stage parabola and half-maximum crossings); raw maximum is the peak of unstripped Y
  inside the support. Height shares are reported at both points for every line > 0.1%.
- uncertainty: single-peak Fisher information on the pattern grid (known background) giving
  Cramer-Rao standard uncertainties for rigid peak shift and integrated area.
- asymmetry offset: for each reflection, the shift of its isolated K-alpha1 profile maximum
  relative to its Bragg angle caused by axial divergence (SH/L).
"""
from __future__ import annotations

import numpy as np

from . import physics as P
from .gsas import G2pwd

PRIMARY_LINES = ("single", "Kalpha1")
SHARE_MIN = 1e-3
TOP_DROP = 1e-4          # refinement window drop (~100x GSAS-II's ~1e-6 profile evaluation noise)


def _vertex(xs, ys, j):
    """Sub-grid maximum from the parabola passing through grid points j-1, j, j+1."""
    if j <= 0 or j >= len(ys) - 1:
        return float(xs[j]), float(ys[j])
    y0, y1, y2 = float(ys[j - 1]), float(ys[j]), float(ys[j + 1])
    den = y0 - 2.0 * y1 + y2
    if den >= 0.0:
        return float(xs[j]), y1
    d = 0.5 * (y0 - y2) / den
    if abs(d) > 0.5:
        return float(xs[j]), y1
    return float(xs[j] + d * (xs[j + 1] - xs[j])), y1 - 0.25 * (y0 - y2) * d


def _lsq_vertex(xs, ys):
    """Vertex of a least-squares quadratic fit over the peak-top window."""
    xm = float(np.mean(xs))
    c2, c1, c0 = np.polyfit(np.asarray(xs) - xm, ys, 2)
    if c2 >= 0.0:
        return None
    t = -c1 / (2.0 * c2)
    return xm + float(t), float(c0 - c1 * c1 / (4.0 * c2))


def _top_window(w_eff, step, drop=TOP_DROP):
    return min(max(np.sqrt(drop) * w_eff, 1e-7), step)


def _line(c, shl, x):
    """Evaluate one emission line's FCJ pseudo-Voigt profile (counts) at 2theta points `x`.

    `getFCJVoigt3` returns profile density normalized per centidegree, so multiplying
    area (counts * deg) by 100 yields counts. Because `getFCJVoigt3` returns 0 for a
    length-1 array, single-point queries are paired with a dummy neighbor.
    """
    x = np.atleast_1d(np.asarray(x, float))
    if len(x) == 1:
        return c["area"] * 100.0 * np.atleast_1d(G2pwd.getFCJVoigt3(c["pos"], c["sig"], c["gam"], shl,
                                                                     np.array([x[0], x[0] + 1e-6]))[0])[:1]
    return c["area"] * 100.0 * G2pwd.getFCJVoigt3(c["pos"], c["sig"], c["gam"], shl, x)[0]


def _sum_profile(comps, shl, x):
    x = np.atleast_1d(np.asarray(x, float))
    y = np.zeros(len(x))
    for c in comps:
        y += _line(c, shl, x)
    return y


def components_of(sim, count_scale, settings):
    """Build all non-zero emission line components (K-alpha1/2 or single) from GSAS-II's RefList."""
    ins = settings["instrument"]
    shl = P.effective_shl(ins["SH/L"])
    out = []
    # row[11] is Icorr and row[9] is |F_calc|^2; dividing by 100 converts centideg area to deg area
    amax = max((count_scale * row[11] * row[9] / 100.0 for rl in sim.refl.values() for row in rl), default=0.0)
    for key, rl in sim.refl.items():
        for row in rl:
            hkl = tuple(int(x) for x in row[:3])
            base = f"{key}_" + "_".join(str(x) for x in hkl).replace("-", "m")
            area = count_scale * row[11] * row[9] / 100.0
            if not area > 1e-12 * amax:
                continue                                   # |F|^2 = 0: systematic or accidental absence
            sig, gam = max(row[6], 0.001), max(row[7], 0.001)
            if "Lam2" in ins:
                k2 = ins["I(L2)/I(L1)"]
                out.append(dict(base=base, hkl=hkl, line="Kalpha1", pos=row[5], sig=sig, gam=gam, area=area))
                out.append(dict(base=base, hkl=hkl, line="Kalpha2", pos=P.ka2_position(row[5], ins["Lam1"], ins["Lam2"]),
                                sig=sig, gam=gam, area=area * k2))
            else:
                out.append(dict(base=base, hkl=hkl, line="single", pos=row[5], sig=sig, gam=gam, area=area))
    return out, shl


def _refine_top(f, x, i, step, prom):
    """Two-stage sub-grid maximum of profile `f` near grid index `i`: dense bracket scan
    followed by a local least-squares parabola over the top curvature window."""
    NL = 81
    xs = np.linspace(x[i - 1], x[i + 1], NL)
    ys = f(xs)
    first = _vertex(xs, ys, int(np.argmax(ys)))
    c2 = np.polyfit(xs - xs.mean(), ys, 2)[0]
    w_eff = np.sqrt(first[1] / -c2) if c2 < 0 and first[1] > 0 else step
    drop = min(TOP_DROP, 0.5 * prom / first[1]) if first[1] > 0 else TOP_DROP
    win = _top_window(w_eff, step, drop)
    xt = np.linspace(first[0] - win, first[0] + win, 41)
    v = _lsq_vertex(xt, f(xt))
    return v if v is not None and abs(v[0] - first[0]) <= win else first


def _fwhm(f, x, Y, lo, hi, pos, height):
    """Direct FWHM from left and right half-maximum crossings of the primary profile inside [lo, hi]."""
    half = 0.5 * height
    sup = np.where((x >= lo) & (x <= hi))[0]
    if len(sup) < 3:
        return float("nan")
    xs, ys = x[sup], Y[sup]
    L = np.where((ys[:-1] < half) & (ys[1:] >= half) & (xs[1:] <= pos))[0]
    R = np.where((ys[:-1] >= half) & (ys[1:] < half) & (xs[:-1] >= pos))[0]
    if not (len(L) and len(R)):
        return float("nan")
    l0, r0 = sup[L[-1]], sup[R[0]]
    NC = 21
    xa = np.linspace(x[l0], x[l0 + 1], NC)
    xb = np.linspace(x[r0], x[r0 + 1], NC)
    ya, yb = f(xa), f(xb)
    jl = np.where((ya[:-1] < half) & (ya[1:] >= half))[0]
    jr = np.where((yb[:-1] >= half) & (yb[1:] < half))[0]
    if not (len(jl) and len(jr)):
        return float("nan")
    a_, b_ = jl[-1], jr[0]
    x_l = xa[a_] + (half - ya[a_]) * (xa[a_ + 1] - xa[a_]) / (ya[a_ + 1] - ya[a_])
    x_r = xb[b_] + (half - yb[b_]) * (xb[b_ + 1] - xb[b_]) / (yb[b_ + 1] - yb[b_])
    return float(x_r - x_l)


TIE_REL = 1e-9


def dominant(lines):
    """Select the identifying reflection of a peak: largest K-alpha1 area.

    Symmetry-coincident reflections (such as trigonal R-3m 3 0 3 and 3 0 -3) have areas
    equal up to floating-point round-off (within TIE_REL); ties break deterministically
    by larger (h, k, l) and then phase key.
    """
    amax = max(c["area"] for c in lines)
    tied = [c for c in lines if c["area"] >= amax * (1.0 - TIE_REL)]
    return max(tied, key=lambda c: (tuple(c["hkl"]), c["base"]))


def observed_peaks(sim, count_scale, settings, y_bkg_counts, readout_sigma):
    """Group Bragg components into observable peaks and compute per-reflection FCJ asymmetry offsets."""
    from scipy.signal import find_peaks
    x = np.ma.getdata(sim.tth).astype(float)
    comps, shl = components_of(sim, count_scale, settings)
    if not comps or len(x) < 3:
        return [], {}
    step = x[1] - x[0]
    prim = [c for c in comps if c["line"] in PRIMARY_LINES]
    # Cache each line on the grid wherever it exceeds 1e-10 of its own maximum (well below
    # both the 1e-6 peak prominence threshold and GSAS-II's ~1e-6 line-shape quadrature noise).
    win = {}
    Y1, Y = np.zeros(len(x)), np.zeros(len(x))
    for c in comps:
        yl = _line(c, shl, x)
        nz = np.where(yl > 1e-10 * yl.max())[0] if yl.max() > 0 else np.zeros(0, int)
        i0, i1 = (int(nz[0]), int(nz[-1]) + 1) if len(nz) else (0, 0)
        win[id(c)] = (i0, i1, yl[i0:i1].copy())
        Y[i0:i1] += yl[i0:i1]
        if c["line"] in PRIMARY_LINES:
            Y1[i0:i1] += yl[i0:i1]

    def on_grid(cs, sl):
        out = np.zeros(sl.stop - sl.start)
        for c in cs:
            i0, i1, yl = win[id(c)]
            a, b = max(i0, sl.start), min(i1, sl.stop)
            if a < b:
                out[a - sl.start:b - sl.start] += yl[a - i0:b - i0]
        return out

    def near_lines(cs, i0_, i1_):
        """Lines whose cached support overlaps grid indices [i0_, i1_]."""
        return [c for c in cs if win[id(c)][0] <= i1_ and win[id(c)][1] > i0_]

    NEAR_DEG = 0.5

    def local(cs, grid):
        """Evaluate profile `cs` at arbitrary off-grid points: exact FCJ evaluation for lines
        within NEAR_DEG, plus linear interpolation of the smooth far-tail residual."""
        def f(xs):
            xs = np.atleast_1d(np.asarray(xs, float))
            c0 = 0.5 * (xs.min() + xs.max())
            near_ = [c for c in cs if abs(c["pos"] - c0) < NEAR_DEG]
            i0 = max(int(np.searchsorted(x, xs.min())) - 2, 0)
            i1 = min(int(np.searchsorted(x, xs.max())) + 3, len(x))
            far = grid[i0:i1] - on_grid(near_, slice(i0, i1))
            return _sum_profile(near_, shl, xs) + np.interp(xs, x[i0:i1], far)
        return f

    def at_index(c, i):
        i0, i1, yl = win[id(c)]
        return yl[i - i0] if i0 <= i < i1 else 0.0
    if Y1.max() <= 0:
        return [], {}
    # Expected 1-sigma counting + readout noise per bin (counts)
    noise = np.sqrt(np.clip(Y, 0, None) + np.clip(y_bkg_counts, 0, None) + readout_sigma ** 2)

    # Candidate local maxima on the K-alpha2-stripped primary profile
    idx = [int(i) for i in find_peaks(Y1, prominence=1e-6 * Y1.max())[0]]
    edge = set()
    if Y1[0] > Y1[1]:
        edge.add(0)
    if Y1[-1] > Y1[-2]:
        edge.add(len(Y1) - 1)
    idx = sorted(set(idx) | edge)

    # Merge neighboring candidates when the dip between them is unresolvable (< 3 sigma) and shallow
    groups = [[i] for i in idx]
    changed = True
    while changed and len(groups) > 1:
        changed = False
        for g in range(len(groups) - 1):
            a, b = groups[g], groups[g + 1]
            ia, ib = max(a, key=lambda j: Y1[j]), max(b, key=lambda j: Y1[j])
            lo_, hi_ = (ia, ib) if ia < ib else (ib, ia)
            jm = lo_ + int(np.argmin(Y1[lo_:hi_ + 1]))
            lower = min(Y1[ia], Y1[ib])
            dip = lower - Y1[jm]
            if dip < 3.0 * noise[jm] and dip < 0.5 * lower:
                groups[g:g + 2] = [a + b]
                changed = True
                break

    # Partition the scan range at the primary-profile minima between consecutive peak groups
    tops = [max(g, key=lambda j: Y1[j]) for g in groups]
    cuts = [x[0] - 1e-9]
    cut_idx = [0]
    for ta, tb in zip(tops[:-1], tops[1:]):
        jm = ta + int(np.argmin(Y1[ta:tb + 1]))
        cuts.append(x[jm])
        cut_idx.append(jm)
    cuts.append(x[-1] + 1e-9)
    cut_idx.append(len(x) - 1)

    # Assign reflections by K-alpha1 position; K-alpha2 satellites inherit their reflection's group
    group_of = {}
    for c in prim:
        k = int(np.searchsorted(cuts, c["pos"], side="right") - 1)
        group_of[c["base"]] = min(max(k, 0), len(groups) - 1)

    # Full-profile maxima (used to locate the unstripped raw maximum and visible K-alpha2 maxima)
    fidx = [int(i) for i in find_peaks(Y, prominence=1e-6 * Y.max())[0]]

    peaks = []
    for k, top in enumerate(tops):
        lo, hi = cuts[k], cuts[k + 1]
        members = [c for c in comps if group_of.get(c["base"]) == k]
        if not members:
            continue
        mprim = [c for c in members if c["line"] in PRIMARY_LINES]
        truncated = top in edge
        # Prominence on the primary profile relative to the higher separating valley
        sides = ([cut_idx[k]] if k > 0 else []) + ([cut_idx[k + 1]] if k < len(tops) - 1 else [])
        col = max(sides, key=lambda j: Y1[j]) if sides else top
        base_ = float(Y1[col]) if sides else 0.0
        if truncated:
            pos, height = float(x[top]), float(Y1[top])
        else:
            pos, height = _refine_top(local(prim, Y1), x, top, step, max(Y1[top] - base_, 1e-30))
        prom = float(height - base_)
        fw = float("nan") if truncated else _fwhm(local(prim, Y1), x, Y1, lo, hi, pos, height)
        # Raw maximum of the unstripped pattern inside this peak's support
        inside = [i for i in fidx if lo <= x[i] < hi]
        if inside:
            ir = max(inside, key=lambda i: Y[i])
            raw_pos, raw_h = _refine_top(local(comps, Y), x, ir, step, max(Y[ir] - base_, 1e-30)) \
                if 0 < ir < len(x) - 1 else (float(x[ir]), float(Y[ir]))
        else:
            raw_pos, raw_h = pos, float(local(comps, Y)([pos])[0])
        b_at = float(np.interp(raw_pos, x, y_bkg_counts))
        snr = raw_h / np.sqrt(raw_h + b_at + readout_sigma ** 2)
        # Fractional height contributions at the apparent (stripped) and raw (unstripped) maxima
        ip_, ir_ = int(np.clip(np.searchsorted(x, pos), 0, len(x) - 1)), int(np.clip(np.searchsorted(x, raw_pos), 0, len(x) - 1))
        near = [c for c in comps if win[id(c)][0] <= max(ip_, ir_) + 1 and win[id(c)][1] > min(ip_, ir_) - 1]

        def value_at(c, xq):
            # Exact evaluation within 0.5 deg; interpolate smooth far tails
            if abs(c["pos"] - xq) < 0.5:
                return float(_line(c, shl, xq)[0])
            i0, i1, yl = win[id(c)]
            return float(np.interp(xq, x[i0:i1], yl)) if i1 > i0 else 0.0
        p_at = {id(c): value_at(c, pos) for c in near}
        r_at = {id(c): value_at(c, raw_pos) for c in near}
        y1p = sum(p_at[id(c)] for c in near if c["line"] in PRIMARY_LINES) or 1.0
        yr = sum(r_at.values()) or 1.0
        contrib = []
        for c in near:
            hs = p_at[id(c)] / y1p if c["line"] in PRIMARY_LINES else 0.0
            rs = r_at[id(c)] / yr
            if hs > SHARE_MIN or rs > SHARE_MIN:
                contrib.append({"base": c["base"], "line": c["line"], "heightShare": hs, "rawHeightShare": rs,
                                "member": group_of.get(c["base"]) == k})
        contrib.sort(key=lambda d: -d["rawHeightShare"])
        other_h = 1.0 - sum(d["heightShare"] for d in contrib)
        other_r = 1.0 - sum(d["rawHeightShare"] for d in contrib)
        # Fisher information for rigid position shift and total area under known background:
        # I_pos = sum (dG/dx)^2 / var_i,  I_amp = sum (G/A)^2 / var_i
        sup = np.where((x >= lo) & (x <= hi))[0]
        G = on_grid(members, slice(int(sup[0]), int(sup[-1]) + 1)) if len(sup) else np.zeros(0)
        var = noise[sup] ** 2
        dG = np.gradient(G, x[sup]) if len(sup) > 2 else np.zeros_like(G)
        I_pos = float(np.sum(dG ** 2 / var))
        tot = sum(c["area"] for c in members)
        I_amp = float(np.sum((G / tot) ** 2 / var)) if tot > 0 else 0.0
        dom = dominant(mprim or members)
        maxima = []
        for i in inside:
            cs_ = [c for c in comps if abs(c['pos'] - x[i]) < NEAR_DEG] or comps
            vmax = max(at_index(c, i) for c in cs_)
            at = max([c for c in cs_ if at_index(c, i) >= vmax * (1.0 - TIE_REL)],
                     key=lambda c: (tuple(c["hkl"]), c["line"] == "Kalpha1", c["base"]))
            vx, vy = _vertex(x, Y, i)
            maxima.append({"position": vx, "height": vy, "base": at["base"], "line": at["line"],
                           "member": group_of.get(at["base"]) == k})
        members.sort(key=lambda c: (-c["area"], c["line"]))
        peaks.append({
            "id": dom["base"], "truncated": bool(truncated),
            "position": pos, "height": height, "fwhm": fw,
            "raw_position": raw_pos, "raw_height": raw_h,
            "area": tot, "area_primary": sum(c["area"] for c in mprim),
            "snr": float(snr), "prominence": prom,
            "resolved": bool(prom >= 3.0 * noise[col]),
            "single": len({c["base"] for c in members}) == 1,
            "reflections": sorted({c["base"] for c in members}),
            "range": (float(max(lo, x[0])), float(min(hi, x[-1]))),
            "u_position": (1.0 / np.sqrt(I_pos)) if I_pos > 0 else float("inf"),
            "u_area": (1.0 / np.sqrt(I_amp)) if I_amp > 0 else float("inf"),
            "components": [{"base": c["base"], "line": c["line"], "pos": c["pos"], "area": c["area"],
                            "share": c["area"] / tot if tot > 0 else 0.0,
                            "satellite": c["line"] == "Kalpha2"} for c in members],
            "contributions": contrib, "other_share": max(other_h, 0.0), "other_raw_share": max(other_r, 0.0),
            "maxima": maxima})
    # Per-reflection FCJ axial-divergence asymmetry shift: apparent K-alpha1 maximum minus Bragg angle
    asym = {}
    for c in prim:
        if c["base"] in asym:
            continue
        _, fmin, fmax = G2pwd.getWidthsCW(c["pos"], c["sig"], c["gam"], shl)
        xc = np.linspace(c["pos"] - fmin, c["pos"] + fmax, 4001)
        yc = G2pwd.getFCJVoigt3(c["pos"], c["sig"], c["gam"], shl, xc)[0]
        j = int(np.argmax(yc))
        fw = P.tch(P.sig_to_fwhm_deg(c["sig"]), c["gam"] / 100.0)[0]
        h = fw / 400.0
        lo, hi = xc[max(j - 1, 0)], xc[min(j + 1, len(xc) - 1)]
        xl = np.linspace(lo, hi, max(3, int(np.ceil((hi - lo) / h)) + 1))
        yl = G2pwd.getFCJVoigt3(c["pos"], c["sig"], c["gam"], shl, xl)[0]
        p1 = _vertex(xl, yl, int(np.argmax(yl)))[0]
        a = _top_window(0.55 * fw, fw)
        xt = np.linspace(p1 - a, p1 + a, 41)
        v = _lsq_vertex(xt, G2pwd.getFCJVoigt3(c["pos"], c["sig"], c["gam"], shl, xt)[0])
        asym[c["base"]] = (v[0] if v is not None and abs(v[0] - p1) <= a else p1) - c["pos"]
    return peaks, asym
