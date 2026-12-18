"""Utilities for reading serialized xrdsim JSON-LD knowledge graphs.

Each KG file is stored as a single JSON-LD named graph:
    {"@context": ..., "@id": ".../graph/{patternId}", "@graph": [<pattern node>]}

Array- and object-valued fields listed in ``JSON_LITERAL_PROPS`` (cell
parameters, GSAS-II reflection rows, profile curves, etc.) are serialized as
JSON text inside ``xsd:string`` literals so the RDF graph stays within OWL 2 DL.
``load_pattern`` decodes those string fields back into native Python containers
so downstream code sees the exact nested-dict structure constructed in memory.

Example:
    from xrdkg.kgio import load_pattern, load_graph
    pattern = load_pattern("out/cfg/cfg_L000001")   # directory or kg.jsonld path
    g = load_graph("out/cfg/cfg_L000001/kg.jsonld") # rdflib.Graph of all triples
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict

from .kg import JSON_LITERAL_PROPS


def _path(p: str) -> str:
    """Resolve a pattern directory to its ``kg.jsonld`` file, or pass a file path through."""
    return os.path.join(p, "kg.jsonld") if os.path.isdir(p) else p


def _decode(o):
    """Recursively decode JSON-encoded string literals for keys in ``JSON_LITERAL_PROPS``."""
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


def pattern_of(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Return the decoded pattern node from a loaded named-graph KG document."""
    if "@graph" in doc:
        nodes = [n for n in doc["@graph"] if "xrdsim:hasReflection" in n]
        if len(nodes) != 1:
            raise ValueError(f"expected one pattern node in the graph, found {len(nodes)}")
        return _decode(nodes[0])
    return _decode(doc)


def load_document(path: str) -> Dict[str, Any]:
    """Load the raw JSON-LD document from a pattern directory or file path."""
    with open(_path(path)) as f:
        return json.load(f)


def load_pattern(path: str) -> Dict[str, Any]:
    """Load and decode the pattern node from a pattern directory or ``kg.jsonld`` file."""
    return pattern_of(load_document(path))


def load_graph(path: str):
    """Parse a named-graph JSON-LD file into a flat ``rdflib.Graph``.

    Parsing a named-graph JSON-LD document directly into a plain ``rdflib.Graph``
    drops the named graph's contents (yielding 0 triples). We parse via
    ``rdflib.Dataset`` first and copy every quad's triple into the returned graph.
    """
    import rdflib
    ds = rdflib.Dataset()
    ds.parse(_path(path), format="json-ld")
    g = rdflib.Graph()
    for s, p, o, _c in ds.quads((None, None, None, None)):
        g.add((s, p, o))
    return g


def load_graph_text(text: str):
    """Parse a JSON-LD named-graph string into a flat ``rdflib.Graph`` (see ``load_graph``)."""
    import rdflib
    ds = rdflib.Dataset()
    ds.parse(data=text, format="json-ld")
    g = rdflib.Graph()
    for s, p, o, _c in ds.quads((None, None, None, None)):
        g.add((s, p, o))
    return g
