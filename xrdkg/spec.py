"""System specification loader: YAML configuration files paired with CIFs and GSAS-II `.instprm`."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any, Dict

import yaml

from .prior import CausalPrior


def read_instprm(path: str) -> Dict[str, Any]:
    """Parse a GSAS-II `.instprm` key:value instrument parameter file into a dict."""
    out: Dict[str, Any] = {}
    with open(path) as fh:
        lines = fh.read().splitlines()
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for item in line.split(";"):
            if ":" in item:
                k, v = item.split(":", 1)
                try:
                    out[k.strip()] = float(v)
                except ValueError:
                    out[k.strip()] = v.strip()
    return out


@dataclass
class SystemSpec:
    path: str
    raw: Dict[str, Any]
    root: str

    @property
    def name(self) -> str:
        return self.raw["configuration"]

    def file(self, rel: str) -> str:
        return rel if os.path.isabs(rel) else os.path.join(self.root, rel)

    @property
    def instprm(self) -> Dict[str, Any]:
        return read_instprm(self.file(self.raw["instrument"]["instprm"]))

    @property
    def lam_key(self) -> str:
        # Lab X-ray doublets use Lam1/Lam2; monochromatic synchrotron/neutron files use Lam
        return "Lam1" if "Lam1" in self.instprm else "Lam"

    def prior(self) -> CausalPrior:
        return CausalPrior(self.raw["nodes"], self.instprm)

    def node(self, name: str) -> Dict[str, Any]:
        return self.raw["nodes"][name]

    def digest(self) -> str:
        """Short SHA-256 fingerprint over the merged spec, instrument file, and all phase CIFs."""
        h = hashlib.sha256(json.dumps(self.raw, sort_keys=True, default=str).encode())
        files = [self.raw["instrument"]["instprm"]] + [p["cif"] for p in self.raw["phases"]]
        for f in files:
            with open(self.file(f), "rb") as fh:
                h.update(fh.read())
        return h.hexdigest()[:16]


def _merge(base, over):
    """Recursive dict merge for spec inheritance (`extends`): None deletes a key; non-dicts replace."""
    out = dict(base)
    for k, v in over.items():
        if v is None:
            out.pop(k, None)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _read(path):
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    if "extends" in raw:
        base = _read(os.path.join(os.path.dirname(path), raw.pop("extends")))
        raw = _merge(base, raw)
    return raw


def load(path: str, root: str | None = None) -> SystemSpec:
    """Load a YAML spec (resolving `extends` and asset paths relative to project `root`)
    and validate its causal prior graph."""
    raw = _read(path)
    # Asset paths (CIFs, instprm) resolve against the project root: by default the parent of the
    # spec's directory; nested specs (e.g. specs/mp/...) declare `root: ../..`.
    if root is None and "root" in raw:
        root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), raw.pop("root")))
    raw.pop("root", None)
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(path)))
    spec = SystemSpec(path, raw, root)
    spec.prior()                       # validates topological order and node references
    return spec
