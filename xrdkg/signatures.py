"""Type-signature gate for fast OWL 2 DL consistency checking without per-KG HermiT runs.

In an ABox over BFO + CCO + MDS + ``xrdsim``, an individual can trigger an OWL
inconsistency only through the combination of classes and property domains,
ranges, and datatypes attached to it. We summarize each individual by its
*type signature*:
  - every asserted ``rdf:type`` class,
  - ``(p some Thing)`` for each outgoing ``xrdsim:`` object property ``p``,
  - ``(inverse(q) some Thing)`` for each incoming ``xrdsim:`` object property ``q``,
  - ``(d some <datatype>)`` for each ``xrdsim:`` datatype property assertion.

Offline verification proves every signature in ``ontology/type_signatures.json``
satisfiable under HermiT against the full ontology stack. At generation time,
``SignatureGate`` extracts each individual's signature, checks for OWL 2 DL
object/datatype property misuse, and verifies that every signature is a subset
of a pre-verified signature (sound by OWL monotonicity).
"""
from __future__ import annotations

import collections
import json
import os
from typing import Dict, Iterable, Set, Tuple

import rdflib
from rdflib import Literal
from rdflib.namespace import OWL, RDF, RDFS, XSD

XS = "https://w3id.org/mds/sim/pxrd/"
G2 = "https://w3id.org/mds/sim/pxrd/gsas2#"
SKIP_P = {RDFS.label, RDFS.comment, RDFS.seeAlso}

Sig = Tuple[Tuple[str, ...], ...]


def vocabulary(tbox: rdflib.Graph):
    """Return ``(object_properties, datatype_properties)`` declared in the ``xrdsim:`` namespace."""
    ops = {p for p in tbox.subjects(RDF.type, OWL.ObjectProperty) if str(p).startswith(XS)}
    dps = {p for p in tbox.subjects(RDF.type, OWL.DatatypeProperty) if str(p).startswith(XS)}
    return ops, dps


def _dt(o: Literal):
    """Resolve the effective RDF datatype IRI of a literal (defaulting to ``xsd:string``)."""
    if o.datatype is not None:
        return o.datatype
    return RDF.langString if o.language else XSD.string


def signatures(g: rdflib.Graph, ops, dps):
    """Extract per-individual type signatures and OWL 2 DL property-kind violations.

    Returns ``(Counter{signature: count}, {signature: example_iri}, Counter{dl_violation: count})``.
    Annotation properties (``rdfs:label``, ``rdfs:comment``, ``g2:*``) carry no
    logical axioms and are skipped.
    """
    per = collections.defaultdict(set)
    dl_bad = collections.Counter()
    for s, p, o in g:
        if p in SKIP_P:
            continue
        if p == RDF.type:
            per[s].add(("type", str(o)))
            continue
        ps = str(p)
        if not ps.startswith(XS) or ps.startswith(G2):
            continue                                   # g2:* are annotation properties
        if p in ops and isinstance(o, Literal):
            if o.datatype != RDF.JSON:
                dl_bad[f"object property with literal: {ps.split('/')[-1]}"] += 1
            continue
        if p in dps and not isinstance(o, Literal):
            dl_bad[f"datatype property with IRI/blank: {ps.split('/')[-1]}"] += 1
            continue
        if isinstance(o, Literal):
            if o.datatype == RDF.JSON:
                continue
            per[s].add(("data", ps, str(_dt(o))))
        else:
            per[s].add(("out", ps))
            per[o].add(("in", ps))
    sigs, example = collections.Counter(), {}
    for ind, feats in per.items():
        key = tuple(sorted(feats))
        sigs[key] += 1
        example.setdefault(key, str(ind))
    return sigs, example, dl_bad


class SignatureGate:
    """Fast lookup gate against HermiT-verified type signatures (``ontology/type_signatures.json``)."""

    def __init__(self, path: str, tbox: rdflib.Graph):
        self.path = path
        self.ok: Set[Sig] = set()
        if os.path.exists(path):
            with open(path) as fh:
                sig = json.load(fh)["signatures"]
            self.ok = {tuple(tuple(f) for f in s) for s in sig}
        self.ops, self.dps = vocabulary(tbox)

    def covered(self, key: Sig) -> bool:
        """Check whether ``key`` is equal to or a subset of any HermiT-verified signature.

        Because a signature represents a conjunction of OWL class expressions
        and OWL is monotonic, any sub-conjunction of a satisfiable signature is
        guaranteed satisfiable (e.g., a cause node generated without the
        optional identifiability pass carries strictly fewer data properties).
        """
        if key in self.ok:
            return True
        ks = set(key)
        return any(ks <= set(o) for o in self.ok)

    def check(self, g: rdflib.Graph):
        """Return ``(unverified_signatures, dl_violations)`` for all individuals in ``g``."""
        sigs, example, dl_bad = signatures(g, self.ops, self.dps)
        new = {k: example[k] for k in sigs if not self.covered(k)}
        return new, dl_bad
