#!/usr/bin/env python3
"""E1d: build a synthetic ABox covering every corpus type signature for HermiT.

    python evaluation/e1_ontology/prove_signatures.py --xrdsim /path/to/xrdsim [--kgs samples/kgs]

A KG individual's type signature (see xrdkg/signatures.py) summarizes its asserted
classes together with existential restrictions (p some Thing) for outgoing object
properties, (inverse(p) some Thing) for incoming object properties, and
(d some <datatype>) for datatype assertions. Because the XRDSim TBox has no
nominals or number restrictions that couple distinct individuals in a way not
captured by these signatures, creating one fresh named individual per signature
and checking consistency with HermiT proves that every KG whose individuals have
covered signatures is OWL-consistent with the TBox.

Reads ontology/type_signatures.json and optionally augments it with signatures
extracted directly from KGs in --kgs. Writes signatures_abox.ttl and signatures.json.
"""
import argparse
import glob
import json
import os
import sys

import rdflib
from rdflib import BNode, URIRef
from rdflib.namespace import OWL, RDF, RDFS

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import add_xrdsim_to_path, graph_of_text, out_dir, read_kg_text, write_json  # noqa: E402


def restriction(g, p, filler, inverse=False):
    """Add an owl:Restriction (p some filler, or inverse(p) some filler) to g."""
    r = BNode()
    g.add((r, RDF.type, OWL.Restriction))
    if inverse:
        ip = BNode()
        g.add((ip, OWL.inverseOf, URIRef(p)))
        g.add((r, OWL.onProperty, ip))
    else:
        g.add((r, OWL.onProperty, URIRef(p)))
    g.add((r, OWL.someValuesFrom, filler))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xrdsim")
    ap.add_argument("--kgs", help="folder of KGs whose signatures are added")
    ap.add_argument("--out")
    a = ap.parse_args()
    root = add_xrdsim_to_path(a.xrdsim)
    out = out_dir(a.out, "e1")

    sigs = set()
    jp = os.path.join(root, "ontology", "type_signatures.json")
    if os.path.exists(jp):
        sigs |= {tuple(tuple(f) for f in s) for s in json.load(open(jp))["signatures"]}
    n_json = len(sigs)
    if a.kgs:
        from xrdkg.signatures import signatures, vocabulary
        tb = rdflib.Graph().parse(os.path.join(root, "ontology", "xrdsim.ttl"))
        ops, dps = vocabulary(tb)
        for f in sorted(glob.glob(os.path.join(a.kgs, "*.jsonld*"))):
            s_, _, _ = signatures(graph_of_text(read_kg_text(f)), ops, dps)
            sigs |= set(s_)
    if not sigs:
        raise SystemExit("no signatures: need ontology/type_signatures.json or --kgs")

    g = rdflib.Graph()
    ns = "https://w3id.org/mds/sim/pxrd/signature-proof/"
    g.add((URIRef(ns), RDF.type, OWL.Ontology))
    for i, sig in enumerate(sorted(sigs)):
        ind = URIRef(f"{ns}sig{i:05d}")
        g.add((ind, RDF.type, OWL.NamedIndividual))
        for f in sig:
            if f[0] == "type":
                g.add((ind, RDF.type, URIRef(f[1])))
            elif f[0] == "out":
                g.add((ind, RDF.type, restriction(g, f[1], OWL.Thing)))
            elif f[0] == "in":
                g.add((ind, RDF.type, restriction(g, f[1], OWL.Thing, inverse=True)))
            elif f[0] == "data":
                g.add((ind, RDF.type, restriction(g, f[1], URIRef(f[2]))))

    path = os.path.join(out, "signatures_abox.ttl")
    g.serialize(path, format="turtle")
    write_json(
        os.path.join(out, "signatures.json"),
        {"signatures": len(sigs), "from_json": n_json, "added_from_kgs": len(sigs) - n_json, "abox": path},
    )
    print(f"{len(sigs)} signatures -> {path}; now reason over it with the TBox (run_reasoner.sh)")


if __name__ == "__main__":
    main()
