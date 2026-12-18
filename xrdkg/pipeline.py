"""End-to-end single-pattern pipeline.

Connects the structural causal prior, GSAS-II forward simulation, physical and
empirical background models, counting/readout noise, Fisher-information
uncertainty and optional Rietveld identifiability analysis, KG serialization,
numerical closure checks, and the OWL consistency signature gate.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, Optional

import numpy as np

from . import background as B
from . import checks as C
from . import identify as I
from . import physics as P
from .gsas import version as g2version
from .kg import KGBuilder
from .peaks import observed_peaks
from .signatures import SignatureGate
from .simulate import Simulator

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TBOX_FILES = [os.path.join(HERE, "ontology", f) for f in
              ("xrdsim.ttl", "xrdsim_spacegroups.ttl")]
SIGNATURES = os.path.join(HERE, "ontology", "type_signatures.json")


def config_seed(seed: int, name: str) -> int:
    """Derive a deterministic design seed for a configuration from ``(seed, name)``.

    Hashing the configuration name prevents different benchmark configurations
    from reusing identical Latin-hypercube design rows under the same base seed.
    """
    return int(hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()[:8], 16)


def noise_seed(seed: int, name: str, row: int) -> int:
    """Derive the deterministic RNG seed for counting and readout noise on design row ``row``.

    Counterfactual interventions on the same anchor row pass the same ``row`` index
    so they share common random numbers and differ only through the intervened cause.
    """
    return int(hashlib.sha256(f"{seed}:{name}:noise:{row}".encode()).hexdigest()[:8], 16) % (2 ** 31)


class Pipeline:
    """Runs individual simulated powder-XRD patterns and validates their KGs."""

    def __init__(self, spec, workdir=None, check_signatures=True):
        self.spec = spec
        self.prior = spec.prior()
        self.sim = Simulator(spec, workdir)
        self.kgb = KGBuilder(spec, self.prior)
        self.g2v = g2version()
        self.gate = None
        if check_signatures:
            import rdflib
            tb = rdflib.Graph()
            for f in TBOX_FILES:
                tb.parse(f, format="turtle")
            # Fast OWL 2 DL consistency gate: every individual's type signature must be
            # covered by a signature already proved satisfiable under HermiT, avoiding a
            # full reasoner invocation per generated KG.
            self.gate = SignatureGate(SIGNATURES, tb)
        # Calibrate the exposure scale against the configuration's reference state (the
        # midpoint u = 0.5 of the prior hypercube). Keeping ref_ymax fixed across all
        # draws guarantees that the exposure node represents incident flux x time x sample
        # amount alone, independent of how specimen microstructure attenuates peak heights.
        v_ref, _ = self.prior.forward(np.full(self.prior.n_dims, 0.5))
        self.ref_ymax = float(self.sim.run(v_ref).y_bragg.max())

    def run_one(self, pid: str, u: np.ndarray, seed: int, row: int, do: Optional[Dict[str, float]] = None,
                intervention: Optional[Dict[str, Any]] = None, identifiability: bool = False,
                outdir: Optional[str] = None) -> Dict[str, Any]:
        """Simulate one pattern, build its KG, run closure/consistency checks, and optionally save."""
        v, tr = self.prior.forward(u, do=do)
        r = self.sim.run(v)
        st = r.settings
        bkg = B.components(self.spec.raw, v, r.tth, st, self.spec.lam_key, self.ref_ymax)
        nz = self.spec.raw["pattern"]["noise"]
        count_scale = float(v[nz["counts_max"]]) / self.ref_ymax
        y_bkg = np.sum([b["array"] for b in bkg], axis=0) if bkg else np.zeros_like(r.y_bragg)
        y_true = count_scale * (r.y_bragg + y_bkg)
        nseed = noise_seed(seed, self.spec.name, row)
        sigma_r = float(v[nz["readout_sigma"]])
        y_noisy = B.noisy(y_true, sigma_r, nseed)
        var = np.clip(y_true, 0, None) + sigma_r ** 2

        per_refl = I.peak_uncertainties(r, count_scale, var, self.spec, self.sim)
        noise_info = {"exposure_node": nz["counts_max"], "readout_node": nz["readout_sigma"],
                      "count_scale": count_scale, "seed": nseed, "per_reflection": per_refl,
                      "ref_ymax": self.ref_ymax}
        ops, asym = observed_peaks(r, count_scale, st, count_scale * y_bkg, sigma_r)
        extras = {"gsas_version": self.g2v, "seed": seed, "row": row, "intervention": intervention,
                  "config_seed": config_seed(seed, self.spec.name), "observed_peaks": ops,
                  "asymmetry_offsets": asym}
        if identifiability:
            extras["identifiability"] = I.refine_at_truth(self.sim, self.spec, v, r, y_noisy, y_bkg * count_scale,
                                                          count_scale, var)
        extras["pattern_data"] = {"xrdsim:file": "pattern.npz", "xrdsim:xAxis": "2theta_deg",
                                  "xrdsim:arrays": "tth, y_bragg_counts, y_background_counts, y_true_counts, y_noisy_counts; "
                                                   "the same four as *_norm, scaled so the noise-free pattern's maximum is 100 "
                                                   "(norm_factor = 100 / max(y_true_counts))",
                                  "xrdsim:wavelength": st["instrument"][self.spec.lam_key], "xrdsim:points": int(len(r.tth))}
        kg = self.kgb.build(pid, v, tr, r, bkg, noise_info, extras)

        # Verify numerical closure between GSAS-II outputs and KG attribution/observables
        rep = C.reflection_closure(kg)
        rep.update(C.profile_closure(kg, r.tth, count_scale * r.y_bragg, P.effective_shl(st["instrument"]["SH/L"])))
        rep.update(C.observed_peak_closure(kg))
        rep["fails"] = C.verdict(rep)

        from .kg import to_jsonld
        # allow_nan=False guarantees no NaN/Inf silently corrupts a serialized KG
        text = json.dumps(to_jsonld(kg, pid), indent=1, default=_json_default, allow_nan=False)
        if self.gate is not None and self.gate.ok:
            # Validate the exact serialized JSON-LD text via load_graph_text so named-graph
            # triples are properly unpacked (plain rdflib.Graph().parse would yield 0 triples).
            from .kgio import load_graph_text
            g = load_graph_text(text)
            if len(g) == 0:
                raise RuntimeError("signature gate: the KG text parsed to 0 triples")
            new, dl_bad = self.gate.check(g)
            rep["new_signatures"] = len(new)
            rep["dl_violations"] = sum(dl_bad.values())
            if new:
                rep["fails"].append("unverified_type_signature")
                rep["unverified_examples"] = sorted(set(new.values()))[:5]
            if dl_bad:
                rep["fails"].append("owl_dl_violation")

        if outdir:
            d = os.path.join(outdir, pid)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "kg.jsonld"), "w") as f:
                f.write(text)
            # Store both raw counts (primary, since Poisson variance lives in counts) and
            # normalized arrays sharing one scale factor so Bragg, background, true, and
            # noisy curves remain directly comparable.
            nf = 100.0 / float(np.max(y_true))
            np.savez_compressed(os.path.join(d, "pattern.npz"), tth=r.tth, y_bragg_counts=count_scale * r.y_bragg,
                                y_background_counts=count_scale * y_bkg, y_true_counts=y_true,
                                y_noisy_counts=y_noisy, wavelength=st["instrument"][self.spec.lam_key],
                                noise_seed=nseed, norm_factor=nf,
                                y_bragg_norm=nf * count_scale * r.y_bragg, y_background_norm=nf * count_scale * y_bkg,
                                y_true_norm=nf * y_true, y_noisy_norm=nf * y_noisy)
        return {"kg": kg, "report": rep, "values": v, "sim": r, "bkg": bkg, "y_true": y_true, "y_noisy": y_noisy,
                "count_scale": count_scale}


def _json_default(o):
    """JSON encoder hook for NumPy scalars, arrays, and booleans."""
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))
