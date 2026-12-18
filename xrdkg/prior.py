"""Forward-sampled causal prior DAG for powder diffraction parameters.

A system spec declares nodes in topological order. Supported node kinds:
- `sample`: drawn from a distribution using one unit-hypercube coordinate (Latin hypercube).
- `fixed`: constant parameter value.
- `expr`: Python arithmetic expression over earlier nodes (restricted to math helpers).
- `lattice`: reference cell parameter multiplied by a sequence of (1 + strain) steps;
  each step records its physical mechanism, causes, and law for the KG position chain.
- `debye`: isotropic atomic displacement U_iso (A^2) from the Debye model at temperature T
  (in degC, converted to K) plus an optional static disorder term.
- `caglioti`: instrument Gaussian variance and Lorentzian FWHM curves sampled at fixed
  2theta anchor angles as multipliers on the base instrument, then inverted to (U, V, W, X, Y)
  with rejection resampling if either curve goes negative across the scan window.

Each node carries its ontology class, unit, KG role, and provenance source so the KG writer
and simulator stay in lockstep. Interventions via `forward(u, do={name: value})` clamp `name`
and recompute only its descendants while holding all other draws fixed on the same `u`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from . import physics as P

_SAFE = {k: getattr(math, k) for k in ("sqrt", "exp", "log", "log10", "sin", "cos", "tan", "pi")}
_SAFE.update(min=min, max=max, abs=abs, clip=lambda x, a, b: min(max(x, a), b))


def latin_hypercube(n, dims, seed):
    """Stratified Latin-hypercube design in [0, 1)^dims with `n` points."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, dims))
    for d in range(dims):
        perm = rng.permutation(n)
        out[:, d] = (perm + rng.random(n)) / n
    return out


@dataclass
class Node:
    name: str
    kind: str
    spec: Dict[str, Any]
    dim: Optional[int] = None           # unit-hypercube coordinate index (sample / caglioti nodes)

    @property
    def causes(self) -> List[str]:
        return list(self.spec.get("causes", []))

    @property
    def params(self) -> List[str]:
        return list(self.spec.get("params", []))

    @property
    def parents(self) -> List[str]:
        """All upstream nodes read by this node (causes, parameters, and step inputs)."""
        ps = self.causes + self.params
        for st in self.spec.get("steps", []):
            ps += st.get("causes", []) + st.get("params", [])
        for k in ("reference", "T", "theta_D", "static"):
            v = self.spec.get(k)
            if isinstance(v, str):
                ps.append(v)
        for k in ("mults_gauss", "mults_lorentz"):
            ps += [m for m in self.spec.get(k, []) if isinstance(m, str)]
        return list(dict.fromkeys(ps))


class CausalPrior:
    def __init__(self, spec_nodes: Dict[str, Dict[str, Any]], instrument_base: Dict[str, float]):
        self.nodes: Dict[str, Node] = {}
        dim = 0
        for name, s in spec_nodes.items():
            n = Node(name, s["kind"], s)
            if n.kind == "sample":
                n.dim = dim
                dim += 1
            if n.kind == "caglioti":
                n.dim = dim               # extra coordinate seeds rejection resampling deterministically
                dim += 1
            self.nodes[name] = n
        self.n_dims = dim
        self.inst = instrument_base
        for n in self.nodes.values():
            for p in n.parents:
                if p not in self.nodes:
                    raise KeyError(f"node {n.name!r} reads unknown node {p!r}")
                if list(self.nodes).index(p) >= list(self.nodes).index(n.name):
                    raise ValueError(f"node {n.name!r} reads {p!r}, which comes later")
        # Width multipliers may be rewritten if a Caglioti redraw occurs, so disallow other consumers
        for n in self.nodes.values():
            if n.kind == "caglioti":
                mults = {m for m in n.spec["mults_gauss"] + n.spec["mults_lorentz"] if isinstance(m, str)}
                for o in self.nodes.values():
                    if o is not n and mults & set(o.parents):
                        raise ValueError(f"{o.name!r} reads instrument multipliers {sorted(mults & set(o.parents))}")

    def descendants(self, name: str) -> List[str]:
        """Return all downstream nodes reachable from `name`, in topological order."""
        out, frontier = set(), {name}
        while frontier:
            nxt = {n.name for n in self.nodes.values() if set(n.parents) & frontier} - out
            out |= nxt
            frontier = nxt
        return [n for n in self.nodes if n in out]

    def forward(self, u: np.ndarray, do: Optional[Dict[str, float]] = None):
        """Evaluate every node in topological order, returning `(values, trace)`."""
        do = do or {}
        v: Dict[str, Any] = {}
        trace: Dict[str, Any] = {}
        for name, n in self.nodes.items():
            if name in do:
                v[name] = do[name]
                if n.kind == "lattice":
                    trace[name] = self._lattice(n, v, override=do[name])
                elif n.kind == "debye":
                    s = n.spec
                    T_K = self._get(s["T"], v) + 273.15
                    trace[name] = {"debye": None, "static": None, "T_K": T_K, "intervened": True}
                elif n.kind == "caglioti":
                    raise ValueError("intervene on the instrument through its width multipliers, not on the IRF node")
                continue
            s = n.spec
            if n.kind == "sample":
                v[name] = self._draw(s, float(u[n.dim]))
            elif n.kind == "fixed":
                v[name] = s["value"]
            elif n.kind == "expr":
                v[name] = float(eval(s["expr"], {"__builtins__": {}}, {**_SAFE, **v}))
            elif n.kind == "lattice":
                tr = self._lattice(n, v)
                v[name], trace[name] = tr["final"], tr
            elif n.kind == "debye":
                T_K = self._get(s["T"], v) + 273.15
                deb = P.debye_uiso(T_K, self._get(s["theta_D"], v), s["mass_amu"])
                stat = self._get(s.get("static", 0.0), v)
                v[name] = deb + stat
                trace[name] = {"debye": deb, "static": stat, "T_K": T_K}
            elif n.kind == "caglioti":
                out = self._caglioti(n, v, float(u[n.dim]))
                trace[name] = out
                if out["attempts"] > 1:
                    # Write back accepted multipliers so the KG records the exact values GSAS-II used
                    used = list(zip(n.spec["mults_gauss"], out["mults_gauss"])) + \
                        list(zip(n.spec["mults_lorentz"], out["mults_lorentz"]))
                    for nm, val in used:
                        if isinstance(nm, str):
                            if nm in do:
                                raise ValueError(f"do({nm}) gives a negative instrument width; choose another level")
                            v[nm] = float(val)
                            trace.setdefault("__redrawn", []).append(nm)
                for k in "UVWXY":
                    v[f"{name}_{k}"] = out[k]
                v[name] = out
            else:
                raise ValueError(f"unknown node kind {n.kind!r}")
        return v, trace

    @staticmethod
    def _get(x, v):
        return v[x] if isinstance(x, str) else float(x)

    @staticmethod
    def _draw(s, u):
        lo, hi = (float(x) for x in s["range"])   # PyYAML parses unquoted scientific notation like 1.0e3 as str
        d = s.get("dist", "uniform")
        if d == "uniform":
            return lo + (hi - lo) * u
        if d == "loguniform":
            return math.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * u)
        if d == "choice":
            opts = s["options"]
            return opts[min(int(u * len(opts)), len(opts) - 1)]
        raise ValueError(d)

    def _lattice(self, n, v, override=None):
        """Apply sequential lattice strains: a_final = a_ref * prod_i (1 + strain_i).

        When an intervention overrides the lattice node directly, the upstream steps are
        preserved and a final `intervention` step bridges to the clamped value.
        """
        s = n.spec
        ref = self._get(s["reference"], v)
        val, steps = ref, []
        for st in s.get("steps", []):
            strain = float(eval(st["strain"], {"__builtins__": {}}, {**_SAFE, **v}))
            new = val * (1.0 + strain)
            steps.append({"mechanism": st["mechanism"], "strain": strain, "before": val, "after": new,
                          "causes": st.get("causes", []), "params": st.get("params", []),
                          "law": st["law"], "shift_class": st["shift_class"]})
            val = new
        if override is not None and abs(override - val) > 0:
            steps.append({"mechanism": "intervention", "strain": override / val - 1.0, "before": val,
                          "after": override, "causes": [n.name], "params": [],
                          "law": "xrdsim:InterventionAssignment", "shift_class": "xrdsim:InterventionShift"})
            val = override
        return {"reference": ref, "steps": steps, "final": val}

    def _caglioti(self, n, v, u_extra):
        """Scale the base instrument's Gaussian variance and Lorentzian FWHM at fixed 2theta
        anchors, invert to Caglioti (U, V, W) and Lorentzian (X, Y), and reject any curve where
        sig <= 0 or gam < 0 inside `check_range`. Redraws are seeded from `u_extra` so the
        mapping remains a deterministic function of `u`."""
        s = n.spec
        base = self.inst
        tg, tl = s["angles_gauss"], s["angles_lorentz"]
        lo, hi = s["check_range"]
        grid = np.linspace(lo, hi, 400)
        base_sig = [P.instrument_sig_gam(t, base["U"], base["V"], base["W"], base["X"], base["Y"])[0] for t in tg]
        base_gam = [P.instrument_sig_gam(t, base["U"], base["V"], base["W"], base["X"], base["Y"])[1] for t in tl]
        gam_floor = s.get("lorentz_floor_cdeg", 0.0)
        mg = [self._get(m, v) for m in s["mults_gauss"]]
        ml = [self._get(m, v) for m in s["mults_lorentz"]]
        rng = np.random.default_rng(int(u_extra * 2**31))
        for attempt in range(200):
            sig = [b * m for b, m in zip(base_sig, mg)]
            gam = [max(b, gam_floor) * m for b, m in zip(base_gam, ml)]
            U, V, W = P.solve_UVW(tg, sig)
            X, Y = P.solve_XY(tl, gam)
            sg = [P.instrument_sig_gam(t, U, V, W, X, Y) for t in grid]
            if min(a for a, _ in sg) > 0 and min(b for _, b in sg) >= 0:
                return {"U": U, "V": V, "W": W, "X": X, "Y": Y, "attempts": attempt + 1,
                        "angles_gauss": tg, "sig_points": sig, "angles_lorentz": tl, "gam_points": gam,
                        "mults_gauss": mg, "mults_lorentz": ml}
            rg, rl = s["redraw_gauss"], s["redraw_lorentz"]
            mg = list(rng.uniform(rg[0], rg[1], len(tg)))
            ml = list(rng.uniform(rl[0], rl[1], len(tl)))
        raise RuntimeError("no valid instrument curve after 200 draws")

    def intervention_levels(self, name: str, n_levels: int):
        """Return `do(name)` test values: midpoint quantiles for sample nodes, or the
        explicit `levels` list declared in the spec for derived nodes."""
        s = self.nodes[name].spec
        if "levels" in s:
            return list(s["levels"])
        if self.nodes[name].kind != "sample":
            raise ValueError(f"{name}: derived node without explicit levels")
        qs = (np.arange(n_levels) + 0.5) / n_levels
        return [self._draw(s, q) for q in qs]
