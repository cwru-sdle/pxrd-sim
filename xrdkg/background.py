"""Physical background components and counting noise added outside GSAS-II.

Background sources fall into two categories:

1. Sample diffuse scattering, evaluated on GSAS-II's absolute Bragg scale via
   `physics.DIFFUSE_SCALE` (validated by the Q-shell sum rule), with no free amplitude:
   - `compton`: incoherent electron scattering (composition and wavelength).
   - `tds`: first-order Einstein thermal diffuse scattering (composition and U_iso).

2. Instrument and sample-environment scattering, parameterized by an amplitude node
   defined as a fraction of the configuration's reference-state Bragg maximum so that
   perturbing sample properties (size, strain, temperature) leaves these sources unchanged:
   - `air`: low-angle primary-beam air scatter, exp(-2theta / w).
   - `holder_hump` / `amorphous_hump`: amorphous capillary or holder scattering using
     independent-atom self scattering plus one Debye pair term.
   - `fluorescence`: isotropic characteristic X-ray emission, gated on or off by whether
     the incident beam ionizes a shell whose line passes through the air path and exceeds
     the detector's lower energy discriminator (amplitude itself is a free level rather
     than computed from fluorescence yields).
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from . import physics as P

SOURCE_CLASS = {
    "air": "xrdsim:AirScatter",
    "compton": "xrdsim:ComptonScattering",
    "holder_hump": "xrdsim:SampleHolderScatter",
    "amorphous_hump": "xrdsim:AmorphousHump",
    "fluorescence": "xrdsim:FluorescenceBackground",
    "tds": "xrdsim:ThermalDiffuseScattering",
}
SOURCE_SHAPE_LAW = {
    "air": "xrdsim:AirScatterDecayShape",
    "compton": "xrdsim:IncoherentScatteringFunction",
    "holder_hump": "xrdsim:AmorphousDebyeScattering",
    "amorphous_hump": "xrdsim:AmorphousDebyeScattering",
    "fluorescence": "xrdsim:FlatBackgroundShape",
    "tds": "xrdsim:EinsteinTDSModel",
}
PHYSICAL = {"compton", "tds"}


def components(spec_raw: Dict[str, Any], v: Dict[str, Any], tth: np.ndarray, settings: Dict[str, Any],
               lam_key: str, ref_ymax: float) -> List[Dict[str, Any]]:
    """Compute each configured background component in GSAS-II pattern units along with
    its causal metadata (contributing phases, U_iso/occupancy nodes, or fluorescence lines)."""
    ins = settings["instrument"]
    lam = ins[lam_key]
    x = np.ma.getdata(tth).astype(float)
    pol = P.polarization_array(x, ins["Polariz."], ins.get("Azimuth", 0.0))
    # For a K-alpha doublet, both lines produce diffuse scatter. Because Compton and TDS
    # vary smoothly over the ~0.004 A doublet splitting, K-alpha2 simply scales the diffuse
    # intensity by 1 + I(L2)/I(L1).
    lines = 1.0 + (ins.get("I(L2)/I(L1)", 0.0) if "Lam2" in ins else 0.0)
    e_kev = P.energy_kev(lam)
    det_min = float(spec_raw["instrument"]["detect_min_kev"])
    out = []
    for src in spec_raw["pattern"].get("background", []):
        kind = src["source"]
        shp = src.get("shape", {}) or {}
        info: Dict[str, Any] = {"source": kind, "class": SOURCE_CLASS[kind], "shape_law": SOURCE_SHAPE_LAW[kind],
                                "shape": dict(shp), "physical": kind in PHYSICAL}
        if kind in PHYSICAL:
            if "amplitude" in src:
                raise ValueError(f"background source {kind!r} is computed from physics; remove its amplitude node")
            y = np.zeros_like(x)
            info["phases"], info["uiso_nodes"], info["occ_nodes"] = [], [], []
            for p in spec_raw["phases"]:
                ps = settings["phases"][p["key"]]
                atoms = ps["atoms"].values()
                if kind == "compton":
                    comp = P.composition_per_cell((a["element"], a["mult"], a["occupancy"]) for a in atoms)
                    per_cell = P.incoherent_per_cell(x, lam, comp)
                else:
                    sites = [(a["element"], a["mult"] * a["occupancy"], a["uiso"]) for a in atoms]
                    per_cell = P.tds_per_cell(x, lam, sites)
                    info["uiso_nodes"] += [nm for nm in (p.get("uiso") or {}).values() if isinstance(nm, str)]
                # Convert electron units per cell to GSAS-II pattern units (see physics.DIFFUSE_SCALE)
                y += P.DIFFUSE_SCALE / lam ** 3 * ps["phase_scale"] * per_cell * pol * lines
                info["phases"].append(p["key"])
                # Site occupancies alter the number of scattering atoms per unit cell
                info["occ_nodes"] += [nm for nm in (p.get("occupancy") or {}).values() if isinstance(nm, str)]
            info["uiso_nodes"] = list(dict.fromkeys(info["uiso_nodes"]))
            info["occ_nodes"] = list(dict.fromkeys(info["occ_nodes"]))
            info["amplitude_node"] = None
        else:
            amp = float(v[src["amplitude"]])
            info["amplitude_node"] = src["amplitude"]
            info["level"] = amp
            if kind == "air":
                f = P.bkg_air(x, shp["width_deg"])
            elif kind in ("holder_hump", "amorphous_hump"):
                f = P.amorphous_debye(x, lam, shp["R"], shp["U"], tuple(shp.get("elements", ("Si", "O", "O"))))
            elif kind == "fluorescence":
                elements = sorted({a["element"] for p in spec_raw["phases"]
                                   for a in settings["phases"][p["key"]]["atoms"].values()})
                if "air_path_mm" not in spec_raw["instrument"]:
                    raise ValueError("a fluorescence source needs instrument.air_path_mm "
                                     "(specimen-to-detector air path of the fluorescence photons)")
                air_mm = float(spec_raw["instrument"]["air_path_mm"])
                lines_ = P.fluorescence_lines(elements, e_kev, det_min, air_mm)
                info["lines"] = lines_
                info["incident_energy_kev"] = e_kev
                info["detect_min_kev"] = det_min
                info["air_path_mm"] = air_mm
                info["gate"] = 1.0 if any(l_["counted"] for l_ in lines_) else 0.0
                f = P.bkg_flat(x) * info["gate"]
            else:
                raise ValueError(kind)
            y = amp * ref_ymax * f
        info["array"] = y
        info["max"] = float(y.max()) if len(y) else 0.0
        out.append(info)
    return out


def noisy(y_true: np.ndarray, readout_sigma: float, seed: int) -> np.ndarray:
    """Apply Poisson photon-counting statistics plus additive Gaussian detector readout noise."""
    rng = np.random.default_rng(seed)
    return rng.poisson(np.clip(y_true, 0, None)).astype(float) + rng.normal(0.0, readout_sigma, y_true.shape)
