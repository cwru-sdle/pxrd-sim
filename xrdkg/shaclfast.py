"""Fast SHACL validator matching ``pyshacl.validate(..., inference="rdfs")``.

On xrdsim KGs, stock pySHACL spends most of its runtime in two places:
generic ``owlrl`` RDFS closure over KG + ontology, and evaluating each
``sh:sparql`` constraint one focus node at a time in rdflib's SPARQL engine.
This validator mirrors ``shapes/xrdsim_shapes.ttl`` with identical results
while running several times faster by splitting validation into three stages:

1. **RDFS materialization**: mixes the ontology into the KG with pySHACL's own
   ``inoculate()`` helper (matching ``ont_graph`` semantics), then materializes
   the RDFS entailments that SHACL targets and constraints can observe
   (``rdfs:subPropertyOf``, ``rdfs:domain``, ``rdfs:range``, and transitive
   ``rdfs:subClassOf`` chains) directly in Python.
2. **Core SHACL constraints**: strips ``sh:sparql`` constraints from the shapes
   graph and validates all core constraints once via ``pyshacl.validate`` with
   ``inference="none"`` on the materialized graph.
3. **Batched SPARQL constraints in Oxigraph**: loads the materialized graph
   into an in-memory ``pyoxigraph.Store`` and evaluates each ``sh:sparql``
   constraint in a single query by passing all target focus nodes in a
   ``VALUES ?this { ... }`` block (equivalent to SHACL 1.0 §5.3.1 pre-binding
   for triple patterns, ``FILTER``s, and ``$this``-grouped sub-SELECTs).

Example:
    from xrdkg.shaclfast import Validator
    v = Validator("shapes/xrdsim_shapes.ttl", ["ontology/xrdsim.ttl"])
    conforms, results = v.validate(kg_graph)
"""
from __future__ import annotations

import collections
from typing import Iterable, List, Set, Tuple

import rdflib
from rdflib.namespace import OWL, RDF, RDFS, SH

# (focus node, source shape, constraint component, result message)
Result = Tuple[str, str, str, str]


def _result(rg, r) -> Result:
    """Extract one ``sh:ValidationResult`` as a normalized tuple.

    Blank-node property shapes get different internal labels across runs, so we
    identify them stably by their ``sh:resultPath``.
    """
    shape = rg.value(r, SH.sourceShape)
    if isinstance(shape, rdflib.BNode):
        shape = "property shape on " + str(rg.value(r, SH.resultPath))
    return (str(rg.value(r, SH.focusNode)), str(shape), str(rg.value(r, SH.sourceConstraintComponent)),
            str(rg.value(r, SH.resultMessage)))


class Validator:
    """SHACL validator that pre-indexes ontology closures and batches SPARQL shapes in Oxigraph."""

    def __init__(self, shapes_path: str, ontology_paths: Iterable[str]):
        self.shapes = rdflib.Graph().parse(shapes_path, format="turtle")
        self.ont = rdflib.Graph()
        for p in ontology_paths:
            self.ont.parse(p, format="turtle")
        self._index_ontology()
        self._split_shapes()

    # ---------------------------------------------------------------- ontology closure tables
    def _index_ontology(self):
        """Precompute transitive subClassOf/subPropertyOf ancestors plus domain and range maps."""
        sub = collections.defaultdict(set)
        for c, d in self.ont.subject_objects(RDFS.subClassOf):
            if isinstance(d, rdflib.URIRef):
                sub[c].add(d)
        self.class_anc = {}

        def anc(c, seen=None):
            if c in self.class_anc:
                return self.class_anc[c]
            out, st = set(), [c]
            while st:
                x = st.pop()
                for y in sub.get(x, ()):
                    if y not in out:
                        out.add(y)
                        st.append(y)
            self.class_anc[c] = out
            return out
        self._anc = anc
        psub = collections.defaultdict(set)
        for p, q in self.ont.subject_objects(RDFS.subPropertyOf):
            if isinstance(q, rdflib.URIRef):
                psub[p].add(q)
        self.prop_anc = {}
        for p in set(psub):
            out, st = set(), [p]
            while st:
                x = st.pop()
                for y in psub.get(x, ()):
                    if y not in out:
                        out.add(y)
                        st.append(y)
            self.prop_anc[p] = out
        self.domain = collections.defaultdict(set)
        self.range = collections.defaultdict(set)
        for p, c in self.ont.subject_objects(RDFS.domain):
            if isinstance(c, rdflib.URIRef):
                self.domain[p].add(c)
        for p, c in self.ont.subject_objects(RDFS.range):
            if isinstance(c, rdflib.URIRef):
                self.range[p].add(c)

    def materialize(self, data: rdflib.Graph) -> rdflib.Graph:
        """Mix the ontology into ``data`` via pySHACL's ``inoculate()`` and materialize RDFS entailments."""
        from pyshacl.rdfutil.inoculate import inoculate
        g = rdflib.Graph()
        g += data
        g = inoculate(g, self.ont)
        new = []
        for s, p, o in list(g):
            ps = {p} | self.prop_anc.get(p, set())
            for q in ps:
                if q != p:
                    new.append((s, q, o))
                for c in self.domain.get(q, ()):
                    new.append((s, RDF.type, c))
                if not isinstance(o, rdflib.Literal):
                    for c in self.range.get(q, ()):
                        new.append((o, RDF.type, c))
        for t in new:
            g.add(t)
        # Expand rdf:type assertions up the subClassOf hierarchy after domain/range typing
        types = list(g.subject_objects(RDF.type))
        for s, c in types:
            for a in self._anc(c):
                g.add((s, RDF.type, a))
        return g

    # ---------------------------------------------------------------- shapes
    def _split_shapes(self):
        """Separate core SHACL shapes from ``sh:sparql`` constraints for Oxigraph batching."""
        sh = self.shapes
        self.core = rdflib.Graph()
        self.core += sh
        self.sparql = []
        prefixes = {}
        for decl in sh.objects(None, SH.declare):
            pfx, ns = sh.value(decl, SH.prefix), sh.value(decl, SH.namespace)
            if pfx is not None and ns is not None:
                prefixes[str(pfx)] = str(ns)
        self.prefix_text = "".join(f"PREFIX {k}: <{v}>\n" for k, v in prefixes.items())
        for shape, cons in list(sh.subject_objects(SH.sparql)):
            self.core.remove((shape, SH.sparql, cons))
            q = str(sh.value(cons, SH.select))
            msg = sh.value(cons, SH.message)
            targets = {"class": list(sh.objects(shape, SH.targetClass)),
                       "subjectsOf": list(sh.objects(shape, SH.targetSubjectsOf)),
                       "objectsOf": list(sh.objects(shape, SH.targetObjectsOf)),
                       "node": list(sh.objects(shape, SH.targetNode))}
            self.sparql.append({"shape": shape, "query": q, "message": str(msg) if msg is not None else "",
                                "targets": targets})

    # ---------------------------------------------------------------- validation
    def validate(self, data: rdflib.Graph):
        """Validate ``data`` and return ``(conforms, results)`` matching ``pyshacl_reference``."""
        import pyoxigraph as ox
        import pyshacl
        g = self.materialize(data)
        results: Set[Result] = set()
        conforms_core, rg, _ = pyshacl.validate(g, shacl_graph=self.core, inference="none", advanced=True,
                                                allow_warnings=True)
        for r in rg.subjects(RDF.type, SH.ValidationResult):
            results.add(_result(rg, r))
        store = ox.Store()
        store.load(g.serialize(format="nt").encode(), ox.RdfFormat.N_TRIPLES)

        def ox_term(t):
            return f"<{t}>" if isinstance(t, rdflib.URIRef) else f"_:{t}"
        for c in self.sparql:
            T = c["targets"]
            focus = set()
            for cl in T["class"]:
                focus |= set(g.subjects(RDF.type, cl))
            for p in T["subjectsOf"]:
                focus |= set(g.subjects(p, None))
            for p in T["objectsOf"]:
                focus |= {o for o in g.objects(None, p) if not isinstance(o, rdflib.Literal)}
            focus |= set(T["node"])
            focus = [f for f in focus if isinstance(f, rdflib.URIRef)]
            if not focus:
                continue
            # Inject all target focus nodes via VALUES ?this so Oxigraph evaluates the constraint once
            q = c["query"].replace("$this", "?this")
            i = q.index("{", q.upper().index("WHERE"))
            values = "VALUES ?this { " + " ".join(ox_term(f) for f in focus) + " }\n"
            q = self.prefix_text + q[:i + 1] + "\n" + values + q[i + 1:]
            for row in store.query(q):
                this = row["this"]
                results.add((this.value, str(c["shape"]), str(SH.SPARQLConstraintComponent), c["message"]))
        return (not results), results


def pyshacl_reference(data: rdflib.Graph, shapes_path: str, ontology_paths: Iterable[str]):
    """Run unmodified pySHACL with ``inference="rdfs"`` as a ground-truth reference."""
    import pyshacl
    sh = rdflib.Graph().parse(shapes_path, format="turtle")
    ont = rdflib.Graph()
    for p in ontology_paths:
        ont.parse(p, format="turtle")
    conforms, rg, _ = pyshacl.validate(data, shacl_graph=sh, ont_graph=ont, inference="rdfs", advanced=True,
                                       allow_warnings=True)
    out: Set[Result] = set()
    for r in rg.subjects(RDF.type, SH.ValidationResult):
        out.add(_result(rg, r))
    return conforms, out
