#!/usr/bin/env python3
"""E1b: ontology term counts, documentation coverage, and alignment metrics.

    python evaluation/e1_ontology/ontology_metrics.py --xrdsim /path/to/xrdsim

Tallies XRDSim classes, properties, and named individuals; checks rdfs:label and
definition (skos:definition / IAO_0000115) coverage; verifies that every XRDSim class
reaches a BFO 2020 class along rdfs:subClassOf (via CCO when cco.ttl is available);
and counts coreCIF/pdCIF and MDS-Onto alignment axioms.
Writes evaluation/results/e1/ontology_metrics.json.
"""
import argparse
import collections
import os
import sys

import rdflib
from rdflib.namespace import OWL, RDF, RDFS, SKOS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import OLD_NS, NS, out_dir, write_json, xrdsim_root  # noqa: E402

IAO_DEF = rdflib.URIRef("http://purl.obolibrary.org/obo/IAO_0000115")
BFO = "http://purl.obolibrary.org/obo/BFO_"
CCO = "https://www.commoncoreontologies.org/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xrdsim")
    ap.add_argument("--out")
    a = ap.parse_args()
    root = xrdsim_root(a.xrdsim)
    ont = os.path.join(root, "ontology")

    g = rdflib.Graph().parse(os.path.join(ont, "xrdsim.ttl"))
    sg_path = os.path.join(ont, "xrdsim_spacegroups.ttl")
    sg = rdflib.Graph().parse(sg_path) if os.path.exists(sg_path) else rdflib.Graph()
    ns = next((n for n in (NS, OLD_NS) if any(str(s).startswith(n) for s in g.subjects(RDF.type, OWL.Class))), NS)

    # Exclude GSAS-II extension terms (/gsas2#) so counts reflect core XRDSim vocabulary.
    mine = lambda t: isinstance(t, rdflib.URIRef) and str(t).startswith(ns) and "/gsas2#" not in str(t)

    kinds = {
        "classes": OWL.Class,
        "object_properties": OWL.ObjectProperty,
        "datatype_properties": OWL.DatatypeProperty,
        "annotation_properties": OWL.AnnotationProperty,
        "named_individuals": OWL.NamedIndividual,
    }
    terms = {k: sorted({s for s in g.subjects(RDF.type, t) if mine(s)}) for k, t in kinds.items()}
    res = {
        "namespace": ns,
        "triples": len(g),
        "spacegroup_module_triples": len(sg),
        "counts": {k: len(v) for k, v in terms.items()},
    }

    # Documentation coverage (rdfs:label and skos:definition / IAO definition)
    doc = {}
    for k, ts in terms.items():
        lab = sum(1 for t in ts if g.value(t, RDFS.label) is not None)
        dfn = sum(1 for t in ts if g.value(t, SKOS.definition) is not None or g.value(t, IAO_DEF) is not None)
        doc[k] = {"n": len(ts), "label": lab, "definition": dfn}
    res["documentation"] = doc

    # Upper-ontology reachability: walk named rdfs:subClassOf edges through XRDSim + CCO to BFO.
    cco_path = os.environ.get("CCO_TTL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "imports", "cco.ttl"))
    up = rdflib.Graph()
    up += g
    if os.path.exists(cco_path):
        up.parse(cco_path)
    sup = collections.defaultdict(set)
    for c, d in up.subject_objects(RDFS.subClassOf):
        if isinstance(d, rdflib.URIRef):
            sup[c].add(d)
    top = collections.Counter()
    orphans = []
    for c in terms["classes"]:
        seen, st, hit = set(), [c], set()
        while st:
            x = st.pop()
            for y in sup.get(x, ()):
                if y in seen:
                    continue
                seen.add(y)
                if str(y).startswith(BFO):
                    hit.add(str(y))
                st.append(y)
        if hit:
            top["reaches_BFO"] += 1
        else:
            orphans.append(str(c).replace(ns, "xrdsim:"))
        if any(str(y).startswith(CCO) for y in seen):
            top["reaches_CCO"] += 1
    res["upper_alignment"] = {
        "classes": len(terms["classes"]),
        **top,
        "cco_loaded": os.path.exists(cco_path),
        "not_reaching_BFO": orphans[:50],
        "n_not_reaching_BFO": len(orphans),
    }

    # CIF dictionary mapping and MDS-Onto alignment coverage
    opt = lambda f: rdflib.Graph().parse(os.path.join(ont, f)) if os.path.exists(os.path.join(ont, f)) else rdflib.Graph()
    cif = opt("xrdsim_cif_mapping.ttl")
    kind = collections.Counter()
    matched = set()
    for p in ("cifExactMatch", "cifCloseMatch", "cifConflict"):
        for s, o in cif.subject_objects(rdflib.URIRef(ns + p)):
            kind[p] += 1
            matched.add(s)
    by_kind = {k: sum(1 for t in v if t in matched) for k, v in terms.items()}
    mds = opt("xrdsim_mds_alignment.ttl")
    res["cif_mapping"] = {"matches": dict(kind), "terms_matched": len(matched), "terms_matched_by_kind": by_kind}
    res["mds_alignment"] = {
        "equivalentClass": len(list(mds.subject_objects(OWL.equivalentClass))),
        "closeMatch": len(list(mds.subject_objects(SKOS.closeMatch))),
        "subPropertyOf": len(list(mds.subject_objects(RDFS.subPropertyOf))),
    }
    hdr = g.value(None, RDF.type, OWL.Ontology)
    res["header"] = {
        str(p).rsplit("/", 1)[-1].rsplit("#", 1)[-1]: str(o)
        for p, o in g.predicate_objects(hdr)
        if p not in (RDF.type,)
    }

    write_json(os.path.join(out_dir(a.out, "e1"), "ontology_metrics.json"), res)
    for k, v in doc.items():
        print(f"  {k:22s} {v['n']:5d}  label {v['label']:5d}  definition {v['definition']:5d}")
    print("  classes reaching BFO:", top["reaches_BFO"], "/", len(terms["classes"]))


if __name__ == "__main__":
    main()
