"""N-phase GSAS-II powder diffraction simulator for a single parameter set.

A GSAS-II project is initialized once per configuration and reused across runs by
overwriting only the sampled or fixed parameters. GSAS-II's own polynomial background
is disabled so that Bragg scattering comes cleanly from GSAS-II while physical background
sources (Compton, TDS, air scatter, fluorescence) and counting noise are added externally
in `background.py` with explicit causal attribution.

For structure-factor attribution, |F|^2 is recomputed after stripping effects listed in
`structure_factor_steps` (e.g. Debye-Waller, site occupancy) and turning them back on
sequentially, yielding the static |F|^2 and the multiplicative factor of each effect.
"""
from __future__ import annotations

import copy
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from . import physics as P
from .gsas import G2elem, G2lat, G2sc, G2spc, quiet
from .spec import SystemSpec

# Column layout of GSAS-II's powder reflection table (RefList, shape (n_refl, 15)):
#   0..2: Miller indices (h, k, l)        3: reflection multiplicity
#   4: d-spacing (A)                      5: 2theta position (deg, incl. zero & shifts)
#   6: Gaussian variance sig (cdeg^2)     7: Lorentzian FWHM gam (cdeg)
#   8: |F_obs|^2                          9: |F_calc|^2 (Bijvoet mean in GSAS-II <= 5823)
#  10: phase angle                       11: intensity correction Icorr (LP, mult, V, PO, scale)
#  12: preferred orientation factor      13: transmission factor        14: extinction factor
REFL_COLS = ["h", "k", "l", "mult", "d", "pos", "sig", "gam", "Fosq", "Fcsq",
             "phase", "Icorr", "Prfo", "Trans", "ExtP"]


@dataclass
class SimResult:
    tth: np.ndarray
    y_bragg: np.ndarray
    refl: Dict[str, np.ndarray]                    # phase key -> RefList (n, 15)
    fc2_steps: Dict[str, List[np.ndarray]]         # phase key -> [static |F|^2, after step 1, ...]
    settings: Dict[str, Any]                       # exact values written into GSAS-II
    sgdata: Dict[str, Any] = field(default_factory=dict)
    gmat: Dict[str, Any] = field(default_factory=dict)
    cell_mass: Dict[str, float] = field(default_factory=dict)


class Simulator:
    def __init__(self, spec: SystemSpec, workdir: str | None = None):
        self.spec = spec
        self.raw = spec.raw
        self.workdir = workdir or tempfile.mkdtemp(prefix="xrdkg_")
        os.makedirs(self.workdir, exist_ok=True)
        ins = self.raw["instrument"]
        lo, hi = ins["tth_range"]
        npts = int(round((hi - lo) / ins["tth_step"])) + 1
        with quiet():
            self.gpx = G2sc.G2Project(newgpx=os.path.join(self.workdir, f"{spec.name}.gpx"))
            self.phases = {}
            for p in self.raw["phases"]:
                self.phases[p["key"]] = self.gpx.add_phase(spec.file(p["cif"]), phasename=p["key"], fmthint="CIF")
            self.hist = self.gpx.add_simulated_powder_histogram(
                "sim", spec.file(ins["instprm"]), lo, hi, Npoints=npts,
                phases=list(self.phases.values()), scale=1.0)
        h = self.hist.data
        # Zero out GSAS-II's internal Chebyshev background so ycalc is pure Bragg intensity
        h["Background"][0] = ["chebyschev-1", False, 1, 0.0]
        h["Sample Parameters"]["Type"] = ("Bragg-Brentano" if ins["type"] == "bragg-brentano"
                                          else "Debye-Scherrer")
        if ins.get("gonio_radius_mm"):
            h["Sample Parameters"]["Gonio. radius"] = float(ins["gonio_radius_mm"])
        self.hname = self.hist.name
        self.sg = {k: ph.data["General"]["SGData"] for k, ph in self.phases.items()}
        self.validation = {k: self._validate_phase(p) for k, p in ((p["key"], p) for p in self.raw["phases"])}
        self.base_atoms = {k: [(a.label, a.uiso, a.occupancy) for a in ph.atoms()]
                           for k, ph in self.phases.items()}

    _SYS = {"cubic": "cubic", "hexagonal": "hexagonal", "trigonal": "trigonal", "tetragonal": "tetragonal",
            "orthorhombic": "orthorhombic", "monoclinic": "monoclinic", "triclinic": "triclinic"}

    def _validate_phase(self, p):
        """Check that the spec and CIF match on atom labels, U_iso coverage, crystal system,
        cell setting (trigonal hexagonal vs rhombohedral, monoclinic unique axis), free cell
        parameters, and Stephens Laue-class term count.

        Anisotropic displacement parameters (U_ij) in the CIF are converted to isotropic ('I')
        because the causal model parameterizes isotropic U_iso.
        """
        ph = self.phases[p["key"]]
        labels = [a.label for a in ph.atoms()]
        if len(set(labels)) != len(labels):
            raise ValueError(f"{p['key']}: duplicate atom labels in {p['cif']}: {labels}")
        uiso, occ = p.get("uiso") or {}, p.get("occupancy") or {}
        unknown = (set(uiso) | set(occ)) - set(labels)
        if unknown:
            raise ValueError(f"{p['key']}: spec names atoms {sorted(unknown)} that {p['cif']} does not have "
                             f"(CIF labels: {labels})")
        uncovered = set(labels) - set(uiso)
        if uncovered and p.get("uiso_default") != "cif":
            raise ValueError(f"{p['key']}: atoms {sorted(uncovered)} have no U_iso assignment in the spec "
                             f"(add them, or set uiso_default: cif to keep the CIF values deliberately)")
        sgd = self.sg[p["key"]]
        cs = p["crystal_system"]
        setting, unique = self.cell_setting(p)
        # GSAS-II tags a trigonal space group on rhombohedral axes with SGSys == 'rhombohedral'
        want_sys = "rhombohedral" if (cs == "trigonal" and setting == "rhombohedral") else self._SYS.get(cs, cs)
        if sgd["SGSys"] != want_sys:
            raise ValueError(f"{p['key']}: spec crystal_system {cs!r} (setting {setting or unique!r}) but the "
                             f"CIF's space group is {sgd['SGSys']!r} ({sgd['SpGrp']})")
        if cs == "monoclinic" and (sgd.get("SGUniq") or "b") != unique:
            raise ValueError(f"{p['key']}: spec unique_axis {unique!r} but the CIF's space group "
                             f"{sgd['SpGrp']} is {sgd.get('SGUniq')!r}-unique")
        need = set(P.lattice_axes(cs, setting, unique))
        if set(p["cell"]) != need:
            raise ValueError(f"{p['key']}: a {cs} cell ({setting or unique + '-unique'}) has the free parameters "
                             f"{sorted(need)}; the spec names {sorted(p['cell'])}")
        if p["strain"]["model"] == "generalized":
            n_terms = len(G2spc.MustrainNames(sgd))
            if len(p["strain"]["anisotropy"]) != n_terms:
                raise ValueError(f"{p['key']}: Laue class {sgd['SGLaue']} has {n_terms} Stephens terms "
                                 f"{list(G2spc.MustrainNames(sgd))}; the spec gives "
                                 f"{len(p['strain']['anisotropy'])} anisotropy factors")
        converted = []
        for a in ph.atoms():
            if a.adp_flag != "I":
                a.data[a.cia] = "I"
                converted.append(a.label)
        return {"labels": labels, "anisotropic_adp_converted": converted}

    def _val(self, x, v):
        return v[x] if isinstance(x, str) else x

    @staticmethod
    def cell_setting(p):
        """Return (trigonal_setting, monoclinic_unique_axis) from a phase block.
        Defaults to hexagonal axes for trigonal and unique axis b for monoclinic."""
        setting = p.get("setting", "hexagonal" if p["crystal_system"] == "trigonal" else None)
        if p["crystal_system"] == "trigonal" and setting not in ("hexagonal", "rhombohedral"):
            raise ValueError(f"{p['key']}: trigonal setting must be hexagonal or rhombohedral, got {setting!r}")
        unique = p.get("unique_axis", "b")
        if unique not in ("a", "b", "c"):
            raise ValueError(f"{p['key']}: unique_axis must be a, b or c, got {unique!r}")
        return setting, unique

    def _cell(self, p, v):
        c = self.phases[p["key"]].data["General"]["Cell"]
        setting, unique = self.cell_setting(p)
        cell = P.full_cell(p["crystal_system"], {ax: self._val(x, v) for ax, x in p["cell"].items()},
                           setting, unique)
        c[1:7] = cell
        c[7] = float(G2lat.calc_V(G2lat.cell2A(cell)))
        return cell

    def _iso_stephens(self, mu, SGData, cell):
        """Exact isotropic-equivalent Stephens microstrain coefficients S_HKL.

        Because the isotropic quartic mu^2 * (h^T G* h)^2 lies strictly in the span of
        the Laue-allowed Stephens basis functions, linear least squares recovers S_HKL
        exactly (unlike GSAS-II's Muiso2Shkl, which uses numerical minimization and
        returns NaN at mu = 0).
        """
        A = G2lat.cell2A(list(cell))
        H = P.fibonacci_directions(120)
        M = np.array([G2spc.MustrainCoeff(h, SGData) for h in H], float)
        q = np.array([A[0] * h[0] ** 2 + A[1] * h[1] ** 2 + A[2] * h[2] ** 2 + A[3] * h[0] * h[1]
                      + A[4] * h[0] * h[2] + A[5] * h[1] * h[2] for h in H])
        rhs = mu * mu * q * q
        S, *_ = np.linalg.lstsq(M, rhs, rcond=None)
        if mu > 0 and np.max(np.abs(M @ S - rhs) / rhs) > 1e-9:
            raise RuntimeError("isotropic microstrain is not in the span of the Stephens terms")
        return [float(x) for x in S]

    def _strain_coeffs(self, p, v, cell):
        """Build generalized (Stephens) microstrain coefficients from an isotropic baseline
        scaled by per-term anisotropy factors.

        If the scaled quartic becomes non-positive along any direction on the sphere, the
        anisotropy factors are bisected toward 1 (isotropy) by the largest lambda in (0, 1]
        that keeps the minimum quartic above 1e-3 of the isotropic minimum.
        """
        s = p["strain"]
        iso = self._val(s["iso"], v)
        sgd = self.sg[p["key"]]
        base = self._iso_stephens(iso, sgd, cell)
        facs = [float(self._val(f, v)) for f in s["anisotropy"]]
        dirs = P.fibonacci_directions(2000)
        iso_min = P.stephens_min(base, sgd, dirs) if iso > 0 else 0.0

        def eff(lmb):
            return [b * (1.0 + lmb * (f - 1.0)) for b, f in zip(base, facs)]
        lmb = 1.0
        if iso > 0 and P.stephens_min(eff(1.0), sgd, dirs) <= 1e-3 * iso_min:
            lo_, hi_ = 0.0, 1.0
            for _ in range(40):
                mid = 0.5 * (lo_ + hi_)
                if P.stephens_min(eff(mid), sgd, dirs) > 1e-3 * iso_min:
                    lo_ = mid
                else:
                    hi_ = mid
            lmb = lo_
        return eff(lmb), base, lmb

    def apply(self, v: Dict[str, Any]) -> Dict[str, Any]:
        """Write one parameter set `v` into the GSAS-II project and return a snapshot
        of the applied phase, instrument, and sample settings."""
        st: Dict[str, Any] = {"phases": {}}
        for p in self.raw["phases"]:
            key = p["key"]
            ph = self.phases[key]
            hap = ph.data["Histograms"][self.hname]
            rec: Dict[str, Any] = {}
            rec["cell"] = self._cell(p, v)
            sz = p["size"]
            hap["Size"][0] = sz["model"]
            hap["Size"][1][0] = float(self._val(sz["iso_um"], v))
            if sz["model"] == "uniaxial":
                hap["Size"][1][1] = float(self._val(sz["axial_um"], v))
                hap["Size"][3] = list(sz["axis"])
            hap["Size"][1][2] = float(self._val(sz.get("lgmix", 0.0), v))
            rec["size"] = {"model": sz["model"], "iso_um": hap["Size"][1][0], "axial_um": hap["Size"][1][1],
                           "axis": list(hap["Size"][3]), "lgmix": hap["Size"][1][2]}
            mu = p["strain"]
            hap["Mustrain"][0] = mu["model"]
            hap["Mustrain"][1][0] = float(self._val(mu["iso"], v))
            hap["Mustrain"][1][2] = float(self._val(mu.get("lgmix", 0.0), v))
            rec["strain"] = {"model": mu["model"], "iso": hap["Mustrain"][1][0], "lgmix": hap["Mustrain"][1][2]}
            if mu["model"] == "uniaxial":
                hap["Mustrain"][1][1] = float(self._val(mu["axial"], v))
                hap["Mustrain"][3] = list(mu["axis"])
                rec["strain"].update(axial=hap["Mustrain"][1][1], axis=list(mu["axis"]))
            if mu["model"] == "generalized":
                coeffs, base, lmb = self._strain_coeffs(p, v, rec["cell"])
                hap["Mustrain"][4] = list(coeffs)          # copy: GSAS-II mutates this list in place
                hap["Mustrain"][5] = [False] * len(coeffs)
                rec["strain"].update(coeffs=list(coeffs), iso_coeffs=list(base), anisotropy_shrink=lmb,
                                     names=list(G2spc.MustrainNames(self.sg[key])))
            # March-Dollase preferred orientation ('MD'): r = 1 random, r < 1 platy, r > 1 needle
            tex = p.get("texture")
            hap["Pref.Ori."][0] = "MD"
            if tex:
                hap["Pref.Ori."][1] = float(self._val(tex["r"], v))
                hap["Pref.Ori."][3] = list(tex["axis"])
            else:
                hap["Pref.Ori."][1] = 1.0
            rec["texture"] = {"r": hap["Pref.Ori."][1], "axis": list(hap["Pref.Ori."][3]), "modelled": bool(tex)}
            hap["Scale"] = [float(self._val(p.get("phase_scale", 1.0), v)), False]
            rec["phase_scale"] = hap["Scale"][0]
            rec["atoms"] = {}
            for a in ph.atoms():
                lab = a.label
                if lab in (p.get("uiso") or {}):
                    a.uiso = float(self._val(p["uiso"][lab], v))
                if lab in (p.get("occupancy") or {}):
                    a.occupancy = float(self._val(p["occupancy"][lab], v))
                rec["atoms"][lab] = {"uiso": a.uiso, "occupancy": a.occupancy, "element": a.element,
                                     "mult": float(a.data[a.cs + 1]), "xyz": [float(x) for x in a.data[a.cx:a.cx + 3]]}
            st["phases"][key] = rec

        pat = self.raw["pattern"]
        ip = self.hist.data["Instrument Parameters"][0]
        cag = v[pat["caglioti"]]
        for k in "UVWXY":
            ip[k][1] = float(cag[k])
        ip["Zero"][1] = float(self._val(pat.get("zero", 0.0), v))
        lamk = self.spec.lam_key
        ip[lamk][1] = float(self._val(pat["wavelength"], v)) if pat.get("wavelength") else ip[lamk][1]
        if "shl" in pat:
            ip["SH/L"][1] = float(self._val(pat["shl"], v))
        sp = self.hist.data["Sample Parameters"]
        if self.raw["instrument"]["type"] == "bragg-brentano":
            sp["Shift"] = [float(self._val(pat.get("displacement_um", 0.0), v)), False]
            # Spec holds physical 1/mu_eff (cm); GSAS-II expects 100x that value
            sp["Transparency"] = [P.TRANSPARENCY_G2_PER_CM * float(self._val(pat.get("transparency", 0.0), v)), False]
        sp["Scale"] = [1.0, False]
        st["instrument"] = {k: float(ip[k][1]) for k in ip if isinstance(ip[k], list) and
                            isinstance(ip[k][1], (int, float))}
        st["instrument"]["Type"] = ip["Type"][0]
        st["sample"] = {"type": sp["Type"], "gonio_radius_mm": float(sp["Gonio. radius"]),
                        "shift_um": float(sp.get("Shift", [0.0])[0]),
                        "transparency": float(sp.get("Transparency", [0.0])[0]),          # GSAS-II units
                        "inv_mu_cm": float(sp.get("Transparency", [0.0])[0]) / P.TRANSPARENCY_G2_PER_CM,
                        "displace_x_um": float(sp.get("DisplaceX", [0.0])[0]),
                        "displace_y_um": float(sp.get("DisplaceY", [0.0])[0])}
        self._verify(st, v)
        return st

    def _verify(self, st, v):
        """Read back GSAS-II's internal state and confirm it matches the values recorded for the KG."""
        for p in self.raw["phases"]:
            key = p["key"]
            ph = self.phases[key]
            rec = st["phases"][key]
            if not np.allclose(ph.data["General"]["Cell"][1:7], rec["cell"], rtol=0, atol=1e-12):
                raise RuntimeError(f"{key}: GSAS-II cell differs from the intended cell")
            for a in ph.atoms():
                want_u = p.get("uiso", {}).get(a.label)
                if isinstance(want_u, str) and abs(a.uiso - float(v[want_u])) > 1e-15:
                    raise RuntimeError(f"{key}/{a.label}: Uiso {a.uiso} != node {want_u} = {v[want_u]}")
                want_o = (p.get("occupancy") or {}).get(a.label)
                if isinstance(want_o, str) and abs(a.occupancy - float(v[want_o])) > 1e-15:
                    raise RuntimeError(f"{key}/{a.label}: occupancy {a.occupancy} != node {want_o} = {v[want_o]}")
                if a.adp_flag != "I":
                    raise RuntimeError(f"{key}/{a.label}: anisotropic ADP left in place")

    def _compute(self):
        # Empty refinement cycle evaluates the calculated pattern and reflection table with all parameters fixed
        with quiet():
            self.gpx.do_refinements([{}])
        refl = {}
        for name, d in self.hist.reflections().items():
            refl[name] = np.array(d["RefList"], dtype=float).copy()
        return refl

    def run(self, v: Dict[str, Any]) -> SimResult:
        settings = self.apply(v)
        refl = self._compute()
        tth = np.asarray(self.hist.getdata("x"), float).copy()
        y = np.asarray(self.hist.getdata("ycalc"), float).copy()

        # Sequential |F|^2 attribution: turn off all listed structure-factor effects, then
        # re-enable them one by one to isolate each effect's multiplicative contribution.
        steps = self.raw.get("structure_factor_steps", [])
        fc2 = {k: [] for k in refl}
        saved = {k: [(a.uiso, a.occupancy) for a in ph.atoms()] for k, ph in self.phases.items()}
        present = {s["effect"] for s in steps}
        unknown = present - {"occupancy", "debye_waller"}
        if unknown:
            raise ValueError(f"unsupported structure-factor effects {unknown}")

        def set_state(n_on):
            on = {s["effect"] for s in steps[:n_on]}
            for p in self.raw["phases"]:
                ph = self.phases[p["key"]]
                occ_atoms = set((p.get("occupancy") or {}).keys())
                for a, (u0, o0) in zip(ph.atoms(), saved[p["key"]]):
                    a.uiso = 0.0 if ("debye_waller" in present and "debye_waller" not in on) else u0
                    off = "occupancy" in present and "occupancy" not in on and a.label in occ_atoms
                    a.occupancy = 1.0 if off else o0

        for n_on in range(len(steps)):
            set_state(n_on)
            r = self._compute()
            for k in refl:
                if not np.array_equal(r[k][:, :3], refl[k][:, :3]):
                    raise RuntimeError(f"{k}: reflection list changed between structure-factor runs")
                fc2[k].append(r[k][:, 9].copy())
        set_state(len(steps))
        for k in refl:
            fc2[k].append(refl[k][:, 9].copy())
        gm, mass = {}, {}
        for key, ph in self.phases.items():
            gm[key] = G2lat.cell2Gmat(settings["phases"][key]["cell"])[0]
            mass[key] = float(sum(a.data[a.cs + 1] * a.occupancy * G2elem.GetAtomInfo(a.element)["Mass"]
                                  for a in ph.atoms()))
        return SimResult(tth, y, refl, fc2, settings, self.sg, gm, mass)
