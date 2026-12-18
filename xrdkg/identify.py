"""Noise-induced parameter uncertainties and truth-centered Rietveld identifiability.

Provides two complementary analyses of what a noisy powder pattern can resolve:

- ``peak_uncertainties``: Per-reflection standard uncertainties on position,
  Gaussian variance, Lorentzian FWHM, and integrated intensity computed from
  the single-peak Fisher information matrix under the pattern's Poisson +
  readout variance. Neighboring peak overlap is ignored, so these values serve
  as noise-floor lower bounds whenever reflections overlap.
- ``refine_at_truth``: Per-pattern identifiability via a one-cycle GSAS-II
  Rietveld refinement initialized at the exact ground-truth parameters on the
  background-subtracted noisy pattern (weighted by ``1 / variance``). Extracts
  the unscaled Fisher covariance from GSAS-II's truth-centered Hessian, flags
  strongly correlated cause pairs (``|r| >= R_CONFOUND``) as
  ``ConfoundingRelation`` nodes, and evaluates each cause's observability.
"""
from __future__ import annotations

import copy
import math
import re
from typing import Any, Dict

import numpy as np

from . import physics as P
from .gsas import G2pwd, quiet

R_CONFOUND = 0.8          # |correlation| at or above which two causes are flagged as confounded
REL_UNOBSERVABLE = 0.5    # sigma / |value| at or above which a strictly positive cause is unobservable
FRAC_UNOBSERVABLE = 0.25  # sigma / prior_width at or above which a zero-crossing cause is unobservable


def _profile(pos, sig, gam, shl, x, ka2):
    """Evaluate a unit-area FCJ pseudo-Voigt peak (plus K-alpha2 line if present) over its support."""
    _, fmin, fmax = G2pwd.getWidthsCW(pos, sig, gam, shl)
    y = np.zeros_like(x)
    lines = [(pos, 1.0)]
    if ka2:
        lines.append((P.ka2_position(pos, ka2[0], ka2[1]), ka2[2]))
    for p_, ratio in lines:
        i0, i1 = np.searchsorted(x, p_ - fmin), np.searchsorted(x, p_ + fmax)
        if i1 > i0:
            y[i0:i1] += ratio * G2pwd.getFCJVoigt3(p_, sig, gam, shl, x[i0:i1])[0]
    return y


def peak_uncertainties(r, count_scale, var, spec, sim) -> Dict[Any, Dict[str, float]]:
    """Compute single-peak Cramér-Rao standard uncertainties for each reflection's observables."""
    ins = r.settings["instrument"]
    shl = P.effective_shl(ins["SH/L"])
    ka2 = (ins["Lam1"], ins["Lam2"], ins["I(L2)/I(L1)"]) if "Lam2" in ins else None
    x = np.ma.getdata(r.tth)
    out = {}
    for key, rl in r.refl.items():
        for row in rl:
            hkl = tuple(int(v) for v in row[:3])
            pos, sig, gam = row[5], max(row[6], 1e-3), max(row[7], 1e-3)
            I = count_scale * row[11] * row[9]
            f0 = _profile(pos, sig, gam, shl, x, ka2)
            mask = f0 > 0
            if mask.sum() < 4 or I <= 0:
                continue
            # Central-difference Jacobian wrt (pos, sig, gam, I) for Fisher matrix F = J^T W J
            hp, hs, hg = 1e-4, 1e-3 * sig, 1e-3 * gam
            J = np.stack([
                I * (_profile(pos + hp, sig, gam, shl, x, ka2) - _profile(pos - hp, sig, gam, shl, x, ka2)) / (2 * hp),
                I * (_profile(pos, sig + hs, gam, shl, x, ka2) - _profile(pos, sig - hs, gam, shl, x, ka2)) / (2 * hs),
                I * (_profile(pos, sig, gam + hg, shl, x, ka2) - _profile(pos, sig, gam - hg, shl, x, ka2)) / (2 * hg),
                f0], axis=1)[mask]
            w = 1.0 / var[mask]
            F = J.T @ (J * w[:, None])
            cov = np.linalg.pinv(F)
            sd = np.sqrt(np.clip(np.diag(cov), 0, None))
            fwhm_deg = P.tch(P.sig_to_fwhm_deg(sig), gam / 100.0)[0]
            # A reflection is determinable when its integrated counts exceed 3 sigma and its
            # position uncertainty is smaller than its own FWHM; otherwise the numbers are kept
            # for completeness with determinable=False.
            detectable = bool(I > 3.0 * sd[3] and sd[0] < fwhm_deg)
            # GSAS-II profiles are normalized per centidegree, so sd[3] is in counts * cdeg;
            # divide by 100 to match the KG's integrated intensity unit (counts * deg).
            out[(key, hkl)] = {"Pos": float(sd[0]), "GWidth": float(sd[1]), "LWidth": float(sd[2]),
                               "Int": float(sd[3] / 100.0), "detectable": detectable}
    return out


# ---------------------------------------------------------------------------
def _cell_covariance(vary, C, values, cell_blocks, names):
    """Transform reciprocal-metric ``A0..A5`` covariances into physical cell parameters.

    GSAS-II refines symmetry-constrained reciprocal metric tensor components
    ``A_j``. We project those rows/columns of ``C`` through the pseudoinverse of
    the Jacobian ``dA/dcell`` so identifiability and correlations are reported
    directly on each phase's lattice-parameter cause nodes (``a, b, c, beta, ...``).
    """
    from .gsas import G2lat
    idx_ax = {"a": 0, "b": 1, "c": 2, "alpha": 3, "beta": 4, "gamma": 5}
    keep = list(range(len(vary)))
    new_names, rows = [], []
    for pidx, lat, cell, (cs, setting, unique) in cell_blocks:
        aj = [i for i, n in enumerate(vary) if re.fullmatch(rf"{pidx}::A[0-5]", n)]
        if not aj or not lat:
            continue
        jA = [int(vary[i][-1]) for i in aj]
        axes = list(lat)
        J = np.zeros((len(aj), len(axes)))
        for c_, ax in enumerate(axes):
            # Perturb one independent cell axis while enforcing crystal-system constraints
            # (e.g. cubic a moves b and c; rhombohedral alpha moves beta and gamma).
            h = 1e-6 * abs(cell[idx_ax[ax]])
            cp = P.constrained_cell(cell, {ax: cell[idx_ax[ax]] + h}, cs, setting, unique)
            cm = P.constrained_cell(cell, {ax: cell[idx_ax[ax]] - h}, cs, setting, unique)
            Ap, Am = G2lat.cell2A(cp), G2lat.cell2A(cm)
            J[:, c_] = [(Ap[j] - Am[j]) / (2 * h) for j in jA]
        Jp = np.linalg.pinv(J)                       # d cell / d A (exact inverse when square)
        for c_, ax in enumerate(axes):
            row = np.zeros(len(vary))
            row[aj] = Jp[c_]
            rows.append(row)
            nm = f"{pidx}::cell:{ax}"
            new_names.append(nm)
            names[nm] = lat[ax]
            values[nm] = cell[idx_ax[ax]]
        keep = [i for i in keep if i not in aj]
    if not rows:
        return vary, C, values
    M = np.vstack([np.eye(len(vary))[keep]] + rows)
    return [vary[i] for i in keep] + new_names, M @ C @ M.T, values


def _strain_magnitude(vary, C, values, strain_blocks, names):
    """Collapse a phase's Stephens anisotropic strain coefficients into one scalar magnitude.

    Individual Stephens quartic terms ``S_i`` are often poorly conditioned on
    their own even when the overall broadening is well determined. We project
    their covariance block onto the direction-averaged isotropic-equivalent
    microstrain ``mu_eff`` where ``mu_eff^2 = sum_i a_i S_i`` and ``a_i`` is the
    spherical average of ``term_i(h) / (h^T G* h)^2`` (reducing to exact
    ``mu^2`` for isotropic strain).
    """
    from .gsas import G2lat, G2spc
    from . import physics as P_
    keep = list(range(len(vary)))
    rows, new_names = [], []
    for pidx, node, sgd, cell, coeffs in strain_blocks:
        ij = [i for i, n in enumerate(vary) if re.fullmatch(rf"{pidx}:0:Mustrain;\d+", n)]
        if not ij:
            continue
        A = G2lat.cell2A(list(cell))
        dirs = P_.fibonacci_directions(600)
        a = np.zeros(len(coeffs))
        for h in dirs:
            q = A[0]*h[0]**2 + A[1]*h[1]**2 + A[2]*h[2]**2 + A[3]*h[0]*h[1] + A[4]*h[0]*h[2] + A[5]*h[1]*h[2]
            a += np.array(G2spc.MustrainCoeff(h, sgd), float) / q ** 2
        a /= len(dirs)
        S = np.array([values[vary[i]] for i in ij], float)            # true coefficients
        jj = [int(vary[i].split(";")[1]) for i in ij]
        mu2 = float(np.dot(a[jj], S))
        if not mu2 > 0.0:
            raise ValueError(f"isotropic-equivalent microstrain^2 = {mu2} at the true coefficients")
        mu = math.sqrt(mu2)
        row = np.zeros(len(vary))
        row[ij] = a[jj] / (2.0 * mu)                  # d mu / d S_i
        rows.append(row)
        nm = f"{pidx}:0:Mustrain;magnitude"
        new_names.append(nm)
        names[nm] = node
        values[nm] = mu
        keep = [i for i in keep if i not in ij]
    if not rows:
        return vary, C, values
    M = np.vstack([np.eye(len(vary))[keep]] + rows)
    return [vary[i] for i in keep] + new_names, M @ C @ M.T, values


def _true_values(vary, sim, ip, sp, haps, cells, atoms):
    """Read each varied GSAS-II parameter's exact ground-truth value prior to refinement.

    GSAS-II's reported ``variables`` array contains post-step values perturbed by
    the noise realization (~1 sigma), whereas observability ratios and the
    Stephens magnitude Jacobian must be evaluated at the true state.
    """
    from .gsas import G2lat
    key_of = {ph.id: k for k, ph in sim.phases.items()}
    out = {}
    for n in vary:
        pid, hid, name = n.split(":", 2)
        if pid == "":                                            # histogram parameter
            if name in ip:
                out[n] = float(ip[name][1])
            elif name in sp:
                out[n] = float(sp[name][0])
            continue
        k = key_of[int(pid)]
        if hid == "":                                            # phase parameter
            if re.fullmatch(r"A[0-5]", name):
                out[n] = float(G2lat.cell2A(list(cells[k][1:7]))[int(name[1])])
            elif name.startswith("AUiso:"):
                out[n] = float(atoms[k][int(name.split(":")[1])][0])
            elif name.startswith("Afrac:"):
                out[n] = float(atoms[k][int(name.split(":")[1])][1])
            continue
        hap = haps[k]                                            # histogram-and-phase parameter
        if name in ("Size;i", "Size;mx"):
            out[n] = float(hap["Size"][1][0 if name.endswith(";i") else 2])
        elif name in ("Mustrain;i", "Mustrain;mx"):
            out[n] = float(hap["Mustrain"][1][0 if name.endswith(";i") else 2])
        elif re.fullmatch(r"Mustrain;\d+", name):
            out[n] = float(hap["Mustrain"][4][int(name.split(";")[1])])
        elif name == "Scale":
            out[n] = float(hap["Scale"][0])
        elif name == "MD":
            out[n] = float(hap["Pref.Ori."][1])
    missing = [n for n in vary if n not in out]
    if missing:
        raise KeyError(f"no true value for GSAS-II parameters {missing}")
    return out


def refine_at_truth(sim, spec, v, r, y_noisy, y_bkg_counts, count_scale, var) -> Dict[str, Any]:
    """Compute truth-centered Fisher covariance via one GSAS-II refinement cycle, then restore state."""
    raw = spec.raw
    h = sim.hist
    data = h.data["data"][1]
    saved_data = [np.array(a, copy=True) for a in data[:3]]
    saved_hap = {k: copy.deepcopy(ph.data["Histograms"][sim.hname]) for k, ph in sim.phases.items()}
    saved_ip = copy.deepcopy(h.data["Instrument Parameters"][0])
    saved_sp = copy.deepcopy(h.data["Sample Parameters"])
    saved_cells = {k: list(ph.data["General"]["Cell"]) for k, ph in sim.phases.items()}
    saved_atoms = {k: [(a.uiso, a.occupancy, list(a.data[a.cx:a.cx + 3])) for a in ph.atoms()]
                   for k, ph in sim.phases.items()}

    yobs = (y_noisy - y_bkg_counts) / count_scale
    w = count_scale ** 2 / var
    data[1][:] = yobs
    data[2][:] = w

    # Map each refined GSAS-II parameter name back to its causal node in the prior
    names: Dict[str, str] = {}
    pat = raw["pattern"]
    # By default, the instrument response (U, V, W, X, Y) is held fixed at its calibrated value.
    # Refining U..Y simultaneously with isotropic size and strain is mathematically collinear in
    # GSAS-II (size: 1/cos^2 = 1 + tan^2 -> U+W, 1/cos -> X; strain: tan^2 -> U, tan -> Y),
    # unless explicitly requested via `identifiability: {instrument: unknown}`.
    instrument_unknown = (raw.get("identifiability") or {}).get("instrument") == "unknown"
    ins_flags = ["U", "V", "W", "X", "Y"] if instrument_unknown else []
    if instrument_unknown:
        for k in "UVWXY":
            names[f":0:{k}"] = pat["caglioti"]
    if isinstance(pat.get("zero"), str):
        ins_flags.append("Zero")
        names[":0:Zero"] = pat["zero"]
    if raw["instrument"]["type"] == "bragg-brentano":
        sp_flags = ["Scale"]
        if isinstance(pat.get("displacement_um"), str):
            sp_flags.append("Shift")
            names[":0:Shift"] = pat["displacement_um"]
        if isinstance(pat.get("transparency"), str):
            sp_flags.append("Transparency")
            names[":0:Transparency"] = pat["transparency"]
    else:
        sp_flags = ["Scale"]
    cell_blocks = []          # (phase id, {axis: node}, cell, symmetry) for A -> cell transform
    strain_blocks = []        # (phase id, node, SGData, cell, Stephens coeffs) for strain magnitude
    for i, p in enumerate(raw["phases"]):
        ph = sim.phases[p["key"]]
        pidx = ph.id
        ph.set_refinements({"Cell": True})
        lat = {ax: nm for ax, nm in p["cell"].items() if isinstance(nm, str)}
        cell_blocks.append((pidx, lat, list(r.settings["phases"][p["key"]]["cell"]),
                            (p["crystal_system"],) + sim.cell_setting(p)))
        hap = ph.data["Histograms"][sim.hname]
        hap["Size"][2][0] = isinstance(p["size"]["iso_um"], str)
        if isinstance(p["size"]["iso_um"], str):
            names[f"{pidx}:0:Size;i"] = p["size"]["iso_um"]
        if isinstance(p["size"].get("lgmix"), str):
            hap["Size"][2][2] = True
            names[f"{pidx}:0:Size;mx"] = p["size"]["lgmix"]
        if p["strain"]["model"] == "generalized":
            hap["Mustrain"][5] = [True] * len(hap["Mustrain"][4])
            for j_ in range(len(hap["Mustrain"][4])):
                names[f"{pidx}:0:Mustrain;{j_}"] = p["strain"]["iso"]
            strain_blocks.append((pidx, p["strain"]["iso"], sim.sg[p["key"]],
                                  list(r.settings["phases"][p["key"]]["cell"]), list(hap["Mustrain"][4])))
        else:
            hap["Mustrain"][2][0] = isinstance(p["strain"]["iso"], str)
            if isinstance(p["strain"]["iso"], str):
                names[f"{pidx}:0:Mustrain;i"] = p["strain"]["iso"]
        if isinstance(p["strain"].get("lgmix"), str):
            hap["Mustrain"][2][2] = True
            names[f"{pidx}:0:Mustrain;mx"] = p["strain"]["lgmix"]
        if p.get("texture") and isinstance(p["texture"].get("r"), str):
            hap["Pref.Ori."][2] = True
            names[f"{pidx}:0:MD"] = p["texture"]["r"]
        if len(raw["phases"]) > 1 and isinstance(p.get("phase_scale"), str):
            hap["Scale"][1] = True
            names[f"{pidx}:0:Scale"] = p["phase_scale"]
        for ai, a in enumerate(ph.atoms()):
            flags = ""
            if a.label in (p.get("uiso") or {}) and isinstance(p["uiso"][a.label], str):
                flags += "U"
                names[f"{pidx}::AUiso:{ai}"] = p["uiso"][a.label]
            if a.label in (p.get("occupancy") or {}) and isinstance(p["occupancy"][a.label], str):
                flags += "F"
                names[f"{pidx}::Afrac:{ai}"] = p["occupancy"][a.label]
            a.refinement_flags = flags
    h.set_refinements({"Instrument Parameters": ins_flags, "Sample Parameters": sp_flags})
    try:
        # On noisy data, a trial Levenberg-Marquardt step can briefly push Stephens quartic
        # coefficients negative (triggering a sqrt warning). We ignore trial-point values:
        # GSAS-II's covariance comes from the Hessian at the start of the cycle (the truth),
        # and all downstream formulas use the saved ground-truth parameter values.
        with quiet(), np.errstate(invalid="ignore"):
            sim.gpx.data["Controls"]["data"]["max cyc"] = 1
            sim.gpx.do_refinements([{}])
        cov = sim.gpx["Covariance"]["data"]
        vary = list(cov["varyList"])
        rv = cov.get("Rvals", {}) or {}
        # GSAS-II scales its covariance matrix by GOF^2 from the post-step residual chi^2;
        # divide out GOF^2 to recover the exact expected-weight Fisher inverse inv(H).
        gof = float(rv.get("GOF", float("nan")))
        if not np.isfinite(gof) or gof <= 0:
            raise RuntimeError(f"identifiability refinement: GSAS-II returned GOF = {gof}")
        C = np.array(cov["covMatrix"], float) / gof ** 2
        values = _true_values(vary, sim, saved_ip, saved_sp, saved_hap, saved_cells, saved_atoms)
        # Directions truncated by GSAS-II's SVD pseudoinverse (SVD0 > 0) have zero variance in C
        # and correspond to unidentifiable/degenerate parameter combinations, not tight constraints.
        svd0 = int(rv.get("SVD0", 0) or 0)
        dg = np.diag(C)
        degenerate = {vary[i] for i in range(len(vary)) if not dg[i] > 0}
        if svd0 > 0:
            s_ = np.sqrt(np.where(dg > 0, dg, 1.0))
            ev, U = np.linalg.eigh(C / np.outer(s_, s_))
            for k_ in range(min(svd0, len(vary))):
                degenerate |= {vary[i] for i in range(len(vary)) if abs(U[i, k_]) >= 0.1}
        degenerate_nodes = {names[n] for n in degenerate if names.get(n)}
        # Sanity check on _true_values: one noisy least-squares step from truth should move each
        # non-degenerate parameter by O(1) standard deviations (a misaligned mapping spikes huge).
        post = dict(zip(vary, cov.get("variables", [])))
        z = [abs(post[n] - values[n]) / math.sqrt(dg[i]) for i, n in enumerate(vary)
             if n in post and dg[i] > 0 and n not in degenerate]
        step_sigma_max = float(max(z)) if z else 0.0
        vary, C, values = _cell_covariance(vary, C, values, cell_blocks, names)
        vary, C, values = _strain_magnitude(vary, C, values, strain_blocks, names)
        sd = np.sqrt(np.clip(np.diag(C), 0, None))
        Rm = C / np.outer(np.where(sd > 0, sd, 1), np.where(sd > 0, sd, 1))
        res = {"method": (f"Fisher covariance at the true values (GSAS-II Hessian, expected weights, not "
                          f"rescaled by the fit's GOF), |r| >= {R_CONFOUND}; "
                          f"instrument {'refined (unknown)' if instrument_unknown else 'fixed at calibration'}; "
                          "reciprocal-cell covariance transformed to cell parameters"),
               "varyList": vary, "confounded": [], "observability": {}, "svd_dropped": svd0,
               "degenerate": sorted(degenerate_nodes), "step_over_sigma_max": step_sigma_max}
        node_of = [names.get(n) for n in vary]
        seen = set()
        for i in range(len(vary)):
            for j in range(i + 1, len(vary)):
                a, b = node_of[i], node_of[j]
                if a and b and a != b and abs(Rm[i, j]) >= R_CONFOUND:
                    key = tuple(sorted((a, b)))
                    if key not in seen:
                        seen.add(key)
                        res["confounded"].append({"a": key[0], "b": key[1], "r": float(Rm[i, j]),
                                                  "params": [vary[i], vary[j]]})
        per_node: Dict[str, list] = {}
        for i, n in enumerate(vary):
            node = node_of[i]
            val = values.get(n)
            if node and val not in (None, 0):
                per_node.setdefault(node, []).append({"param": n, "rel": float(sd[i] / abs(val))})
        for node in degenerate_nodes:
            res["observability"][node] = {"degenerate": True, "observable": False, "fully_observable": False,
                                          "rel": None, "rel_max": None, "params": [], "prior_range_fraction": None}
        for node, lst in per_node.items():
            if node in degenerate_nodes:
                continue
            rels = [x["rel"] for x in lst]
            ns = raw["nodes"].get(node, {})
            frac = None
            # For causes whose prior spans zero (zero offset, displacement, transparency, LGmix),
            # sigma / |value| blows up near zero; measure observability as sigma / prior_width
            # instead. Strictly positive causes (size, microstrain, lattice, U_iso) use sigma / |value|.
            if ns.get("kind") == "sample" and len(lst) == 1 and "range" in ns:
                lo, hi = (float(x) for x in ns["range"])
                if lo <= 0.0 <= hi:
                    i = vary.index(lst[0]["param"])
                    scale = P.TRANSPARENCY_G2_PER_CM if lst[0]["param"].endswith(":Transparency") else 1.0
                    frac = float(sd[i] / scale / (hi - lo))
            if frac is not None:
                obs = full = frac < FRAC_UNOBSERVABLE
            else:
                # Multi-parameter causes (IRF U..Y, Stephens terms, cell A0..A5): observable if at
                # least one component is constrained, fully observable if all components are.
                obs, full = min(rels) < REL_UNOBSERVABLE, max(rels) < REL_UNOBSERVABLE
            res["observability"][node] = {"rel": min(rels), "rel_max": max(rels), "params": lst,
                                          "prior_range_fraction": frac,
                                          "observable": obs, "fully_observable": full}
        return res
    finally:
        # Restore the GSAS-II project in place so subsequent simulations remain unaffected
        data[0][:], data[1][:], data[2][:] = saved_data
        for k, ph in sim.phases.items():
            ph.data["Histograms"][sim.hname] = saved_hap[k]
            ph.data["General"]["Cell"][:] = saved_cells[k]
            for a, (u0, o0, xyz) in zip(ph.atoms(), saved_atoms[k]):
                a.uiso, a.occupancy = u0, o0
                a.data[a.cx:a.cx + 3] = xyz
                a.refinement_flags = ""
            ph.set_refinements({"Cell": False})
        h.data["Instrument Parameters"][0] = saved_ip
        h.data["Sample Parameters"] = saved_sp
        sim.gpx.data["Controls"]["data"]["max cyc"] = 3
