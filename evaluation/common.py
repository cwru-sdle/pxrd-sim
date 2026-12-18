"""Shared I/O and execution helpers for the XRDSim evaluation suite (E1-E5).

All evaluation scripts accept --release pointing to a corpus release directory
(containing kgs/, patterns/, manifest.parquet, and structures.parquet) and,
where the ontology or pipeline code is needed, --xrdsim (falling back to
$XRDSIM_ROOT or the repository root). Outputs go to --out (default:
evaluation/results/<check>/) as summary JSON files and per-structure Parquet
tables.
"""
from __future__ import annotations

import concurrent.futures as cf
import gzip
import json
import os
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
NS = "https://w3id.org/mds/sim/pxrd/"  # Persistent namespace
OLD_NS = NS


def xrdsim_root(arg: Optional[str] = None) -> str:
    """Resolve the XRDSim repository root containing xrdkg/ and ontology/."""
    candidates = [
        arg,
        os.environ.get("XRDSIM_ROOT"),
        os.path.dirname(HERE),
        os.path.join(os.path.dirname(HERE), "xrdsim"),
    ]
    for d in filter(None, candidates):
        if os.path.exists(os.path.join(d, "xrdkg", "kg.py")) or os.path.exists(os.path.join(d, "ontology", "xrdsim.ttl")):
            return os.path.abspath(d)
    raise SystemExit("xrdsim code not found: pass --xrdsim or set XRDSIM_ROOT")


def add_xrdsim_to_path(arg: Optional[str] = None) -> str:
    """Prepend the resolved XRDSim root to sys.path and return it."""
    root = xrdsim_root(arg)
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def kg_path(release: str, mp_id: str) -> str:
    return os.path.join(release, "kgs", f"{mp_id}.jsonld.gz")


def read_kg_text(path: str) -> str:
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return f.read()


def load_doc(path: str) -> Dict[str, Any]:
    return json.loads(read_kg_text(path))


# Array-valued fields serialized as JSON strings so the RDF stays OWL 2 DL
JSON_LITERAL_PROPS = [
    "xrdsim:cellParameters",
    "xrdsim:shapeParameters",
    "xrdsim:gaussianVarianceAnglesDeg",
    "xrdsim:curveGaussianVarianceCentideg2",
    "xrdsim:lorentzianAnglesDeg",
    "xrdsim:curveLorentzianFWHMCentideg",
    "g2:refListRow",
    "g2:stephensCoefficients",
    "g2:isotropicEquivalentCoefficients",
    "g2:parameterUncertainties",
]


def _decode(o):
    """Recursively parse JSON-encoded array literals back into Python lists/dicts."""
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            if k in JSON_LITERAL_PROPS and isinstance(v, str):
                try:
                    v = json.loads(v)
                except ValueError:
                    pass
            out[k] = _decode(v)
        return out
    if isinstance(o, list):
        return [_decode(v) for v in o]
    return o


def pattern_node(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Return the root SimulatedPattern node with JSON-text array fields decoded
    (matching the nested dict layout returned by xrdkg.kgio.load_pattern)."""
    nodes = [n for n in doc["@graph"] if "xrdsim:hasReflection" in n] if "@graph" in doc else [doc]
    if len(nodes) != 1:
        raise ValueError(f"expected one pattern node, found {len(nodes)}")
    return _decode(nodes[0])


def load_pattern(path: str) -> Dict[str, Any]:
    return pattern_node(load_doc(path))


def graph_of_text(text: str):
    """Parse a JSON-LD named-graph KG into a flat rdflib.Graph of its triples.

    A plain rdflib.Graph().parse() ignores triples inside a named @graph block,
    so we parse via Dataset first and project all quads into a single Graph.
    """
    import rdflib
    ds = rdflib.Dataset()
    ds.parse(data=text, format="json-ld")
    g = rdflib.Graph()
    for s, p, o, _c in ds.quads((None, None, None, None)):
        g.add((s, p, o))
    return g


def types(x: Dict[str, Any]) -> List[str]:
    t = x.get("@type")
    return t if isinstance(t, list) else [t]


def manifest(release: str):
    import pandas as pd
    return pd.read_parquet(os.path.join(release, "manifest.parquet"))


def ids_of(release: str, only: Optional[str] = None, sample: Optional[int] = None, seed: int = 0) -> List[str]:
    """Select structure IDs from --only (comma list or newline-delimited file)
    or from manifest.parquet, optionally taking a seeded random subset."""
    if only:
        if os.path.exists(only):
            return [l.strip() for l in open(only) if l.strip()]
        return [k for k in only.split(",") if k]
    ids = sorted(manifest(release)["mp_id"])
    if sample and sample < len(ids):
        import numpy as np
        rng = np.random.default_rng(seed)
        ids = sorted(rng.choice(ids, sample, replace=False).tolist())
    return ids


def pmap(fn: Callable, items: Iterable, workers: int, desc: str = "", every: int = 2000, processes: bool = True):
    """Evaluate fn over items in parallel while preserving input order.

    Exceptions are captured as {"_error": ..., "_item": ...} dicts so a single
    bad input is surfaced in the summary rather than silently skipped.
    """
    items = list(items)
    out = [None] * len(items)
    t0 = time.time()
    Ex = cf.ProcessPoolExecutor if processes and workers > 1 else cf.ThreadPoolExecutor
    with Ex(max(workers, 1)) as ex:
        futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for n, f in enumerate(cf.as_completed(futs), 1):
            i = futs[f]
            try:
                out[i] = f.result()
            except Exception as e:
                out[i] = {"_error": f"{type(e).__name__}: {e}"[:300], "_item": str(items[i])}
            if n % every == 0 or n == len(items):
                print(f"  {desc} {n}/{len(items)}  {time.time() - t0:.0f} s", flush=True)
    return out


def out_dir(arg: Optional[str], check: str) -> str:
    d = arg or os.path.join(HERE, "results", check)
    os.makedirs(d, exist_ok=True)
    return d


def write_json(path: str, obj: Any):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("wrote", path)
