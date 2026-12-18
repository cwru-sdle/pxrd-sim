"""E2: competency questions (CQs) for the XRDSim ontology as SPARQL queries with JSON oracles.

Every CQ is evaluated along two independent paths on each KG:
  1. SPARQL execution against the parsed RDF triples in pyoxigraph.
  2. An independent Python oracle traversing the raw JSON-LD tree directly.

Because the two paths share only the input file, multiset agreement verifies both
that the ontology vocabulary expresses each question cleanly and that the JSON-LD
context/serialization preserves the pipeline's intended semantics. Additional
physical invariants are checked in check() (e.g., CQ1 component shares sum to 1,
CQ3 reference + shifts equals peak position, CQ7 hidden peaks have SNR < 3).

SPARQL templates use PREFIX xrdsim:, instantiated with each KG's own @context
namespace at query time.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

PREFIXES = """PREFIX xrdsim: <{ns}>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX prov: <http://www.w3.org/ns/prov#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
"""

HKL = "?r xrdsim:hasMillerIndices ?mi . ?mi xrdsim:hIndex ?h ; xrdsim:kIndex ?k ; xrdsim:lIndex ?l ."

# Property path traversing upstream along every physical causal edge (sub-properties of
# physicallyDependsOn and inverse contributesTo) for reachability queries (CQ8).
UPSTREAM = ("(xrdsim:dependsOnFeature|xrdsim:hasComponent|xrdsim:hasHeightContribution|xrdsim:shapedBy|"
            "xrdsim:causedBy|xrdsim:causedByFeature|xrdsim:causedByInstrument|"
            "xrdsim:determinedBy|^xrdsim:contributesTo)")

OBS_CLASSES = [
    "PeakPositionObservable",
    "GaussianWidthObservable",
    "LorentzianWidthObservable",
    "IntegratedIntensityObservable",
]

CQS: List[Dict[str, Any]] = [
    {"id": "CQ1", "group": "peak composition",
     "question": "Which reflections (hkl) and emission lines make up each observed peak, and what share of the peak's integrated counts does each contribute?",
     "sparql": f"""SELECT ?label ?h ?k ?l ?line ?share WHERE {{
  ?op a xrdsim:ObservedPeak ; xrdsim:peakLabel ?label ; xrdsim:hasComponent ?c .
  ?c xrdsim:ofReflection ?r ; xrdsim:emissionLine ?line ; xrdsim:componentShare ?share .
  {HKL} }}"""},
    {"id": "CQ2", "group": "peak composition",
     "question": "Which observed peaks are made of more than one reflection (overlaps an analyst cannot resolve), and of how many?",
     "sparql": """SELECT ?label (COUNT(DISTINCT ?r) AS ?n) WHERE {
  ?op a xrdsim:ObservedPeak ; xrdsim:peakLabel ?label ; xrdsim:hasComponent/xrdsim:ofReflection ?r .
} GROUP BY ?label HAVING (COUNT(DISTINCT ?r) > 1)"""},
    {"id": "CQ3", "group": "position",
     "question": "Where is each reflection, and how does its position decompose into the reference position and the shifts of each mechanism (lattice, wavelength, instrument)?",
     "sparql": f"""SELECT ?h ?k ?l ?pos ?ref (SUM(?s) AS ?shifts) (COUNT(?c) AS ?n) WHERE {{
  ?r a xrdsim:DiffractionPeak ; xrdsim:hasObservable ?o ; xrdsim:hasBraggAngle ?ba .
  ?o a xrdsim:PeakPositionObservable ; xrdsim:hasValue ?pos ; xrdsim:referenceValue ?ref .
  {{ ?c xrdsim:contributesTo ?o ; xrdsim:shiftMagnitude ?s }} UNION {{ ?c xrdsim:contributesTo ?ba ; xrdsim:shiftMagnitude ?s }}
  {HKL} }} GROUP BY ?h ?k ?l ?pos ?ref"""},
    {"id": "CQ4", "group": "width",
     "question": "Which mechanisms and causes broaden each reflection, and how much Gaussian variance and Lorentzian width does each add?",
     "sparql": f"""SELECT ?h ?k ?l ?mech ?cause ?gvar ?lfwhm WHERE {{
  ?r a xrdsim:DiffractionPeak ; xrdsim:hasObservable ?o . ?o a xrdsim:GaussianWidthObservable .
  ?m xrdsim:contributesTo ?o ; a ?mech ; xrdsim:gaussianVarianceCentideg2 ?gvar ; xrdsim:lorentzianFWHMCentideg ?lfwhm .
  FILTER (?mech IN (xrdsim:InstrumentalBroadening, xrdsim:SizeBroadening, xrdsim:StrainBroadening))
  OPTIONAL {{ ?m xrdsim:causedByFeature|xrdsim:causedByInstrument ?cn . ?cn xrdsim:nodeName ?cause }}
  {HKL} }}"""},
    {"id": "CQ5", "group": "intensity",
     "question": "Which factors multiply into each reflection's integrated intensity, and what is each factor's value?",
     "sparql": f"""SELECT ?h ?k ?l ?mech ?f WHERE {{
  ?r a xrdsim:DiffractionPeak ; xrdsim:hasObservable ?o . ?o a xrdsim:IntegratedIntensityObservable .
  ?m xrdsim:contributesTo ?o ; xrdsim:intensityFactor ?f ; a ?mech .
  {HKL} }}"""},
    {"id": "CQ6", "group": "absence",
     "question": "Which allowed reflections have zero structure factor, why, and which atom sites explain it?",
     "sparql": f"""SELECT ?h ?k ?l ?reason ?site WHERE {{
  ?r a xrdsim:ZeroIntensityReflection ; xrdsim:absenceReason ?reason ; xrdsim:absenceExplainedBy ?s .
  ?s rdfs:label ?site . {HKL} }}"""},
    {"id": "CQ7", "group": "noise",
     "question": "Which observed peaks are hidden under the counting noise (signal-to-noise below 3), and which reflection dominates each?",
     "sparql": f"""SELECT ?label ?snr ?h ?k ?l WHERE {{
  ?op a xrdsim:ObservedPeak ; xrdsim:visibleAboveNoise false ; xrdsim:signalToNoise ?snr ;
      xrdsim:peakLabel ?label ; xrdsim:dominantReflection ?r . {HKL} }}"""},
    {"id": "CQ8", "group": "causal reach",
     "question": "Which observables of which reflections does the crystallite size act on, directly or through intermediate quantities?",
     "sparql": f"""SELECT DISTINCT ?h ?k ?l ?otype WHERE {{
  ?cause xrdsim:nodeName "size_um" .
  ?r a xrdsim:DiffractionPeak ; xrdsim:hasObservable ?o . ?o a ?otype .
  FILTER (?otype IN ({", ".join("xrdsim:" + c for c in OBS_CLASSES)}))
  ?o {UPSTREAM}+ ?cause . {HKL} }}"""},
    {"id": "CQ9", "group": "causes",
     "question": "What are the causes of the pattern, with their value, unit (QUDT), causal status and the source of the value?",
     "sparql": """SELECT ?name ?value ?unit ?status ?source WHERE {
  ?p a xrdsim:SimulatedPattern ; xrdsim:hasCause ?c . ?c xrdsim:nodeName ?name ; xrdsim:causalStatus ?status .
  OPTIONAL { ?c xrdsim:hasValue ?value } OPTIONAL { ?c xrdsim:unitIRI ?unit } OPTIONAL { ?c xrdsim:source ?source } }"""},
    {"id": "CQ10", "group": "provenance",
     "question": "Which software (and version) generated the pattern, from which input files (with checksums)?",
     "sparql": """SELECT ?kind ?name ?value WHERE {
  ?p a xrdsim:SimulatedPattern ; prov:wasGeneratedBy ?a .
  { ?a prov:wasAssociatedWith ?x . ?x rdfs:label ?name ; xrdsim:softwareVersion ?value . BIND ("agent" AS ?kind) }
  UNION
  { ?a prov:used ?x . ?x rdfs:label ?name ; xrdsim:sha256 ?value . BIND ("input" AS ?kind) } }"""},
    {"id": "CQ11", "group": "background",
     "question": "Which background sources are present, how many counts does each add at most, and which law gives its shape?",
     "sparql": """SELECT ?b ?max ?law WHERE {
  ?p a xrdsim:SimulatedPattern ; xrdsim:hasBackgroundSource ?b . ?b xrdsim:maxCounts ?max ; xrdsim:shapeLaw ?law }"""},
    {"id": "CQ12", "group": "background",
     "question": "Which characteristic (fluorescence) lines of the specimen's elements does the beam excite, and why is each line counted or not?",
     "sparql": """SELECT ?el ?line ?ionized ?above ?trans ?counted WHERE {
  ?f xrdsim:hasCharacteristicLine ?x . ?x xrdsim:emittingElement ?el ; xrdsim:lineDesignation ?line ;
     xrdsim:ionizedByBeam ?ionized ; xrdsim:aboveDetectionThreshold ?above ; xrdsim:airTransmission ?trans ;
     xrdsim:countedByDetector ?counted }"""},
    {"id": "CQ13", "group": "laws",
     "question": "Which physical laws and models govern the mechanisms of the pattern, and how many mechanism instances use each?",
     "sparql": """SELECT ?law (COUNT(DISTINCT ?m) AS ?n) WHERE { ?m xrdsim:governedBy ?law } GROUP BY ?law"""},
    {"id": "CQ14", "group": "peak composition",
     "question": "How far is each observed peak's apparent maximum from the Bragg (K-alpha1) position of its dominant reflection?",
     "sparql": """SELECT ?label ?app ?bragg WHERE {
  ?op a xrdsim:ObservedPeak ; xrdsim:peakLabel ?label ; xrdsim:apparentPosition ?app ; xrdsim:dominantReflection ?r .
  ?r xrdsim:braggPositionKalpha1 ?bragg }"""},
]


# ------------------------------------------------------------------ independent JSON-tree oracles
def _t(x):
    t = x.get("@type")
    return t if isinstance(t, list) else [t]


def _hkl(r):
    m = r["xrdsim:hasMillerIndices"]
    return (m["xrdsim:hIndex"], m["xrdsim:kIndex"], m["xrdsim:lIndex"])


def _obs(r, cls):
    return next(o for o in r["xrdsim:hasObservable"] if o["@type"] == "xrdsim:" + cls)


def _as_list(v):
    return v if isinstance(v, list) else ([] if v is None else [v])


def oracle(cq: str, P: Dict[str, Any]) -> List[tuple]:
    """Compute the expected answer tuples for one CQ directly from the decoded JSON-LD pattern node."""
    refl = {r["@id"]: r for r in P["xrdsim:hasReflection"]}
    ops = P.get("xrdsim:hasObservedPeak", [])
    causes = {c["@id"]: c for c in P["xrdsim:hasCause"]}
    if cq == "CQ1":
        return [(op["xrdsim:peakLabel"], *_hkl(refl[c["xrdsim:ofReflection"]["@id"]]), c["xrdsim:emissionLine"],
                 c["xrdsim:componentShare"]) for op in ops for c in op["xrdsim:hasComponent"]]
    if cq == "CQ2":
        out = []
        for op in ops:
            n = len({c["xrdsim:ofReflection"]["@id"] for c in op["xrdsim:hasComponent"]})
            if n > 1:
                out.append((op["xrdsim:peakLabel"], n))
        return out
    if cq == "CQ3":
        out = []
        for r in P["xrdsim:hasReflection"]:
            o = _obs(r, "PeakPositionObservable")
            ba = r["xrdsim:hasBraggAngle"]["@id"]
            sh = [m["xrdsim:shiftMagnitude"] for m in r["xrdsim:hasMechanism"] if "xrdsim:shiftMagnitude" in m
                  and any(t["@id"] in (o["@id"], ba) for t in _as_list(m.get("xrdsim:contributesTo")))]
            if sh:
                out.append((*_hkl(r), o["xrdsim:hasValue"], o["xrdsim:referenceValue"], sum(sh), len(sh)))
        return out
    if cq == "CQ4":
        out = []
        for r in P["xrdsim:hasReflection"]:
            for m in r["xrdsim:hasMechanism"]:
                if m["@type"] in ("xrdsim:InstrumentalBroadening", "xrdsim:SizeBroadening", "xrdsim:StrainBroadening"):
                    cs = _as_list(m.get("xrdsim:causedByFeature")) + _as_list(m.get("xrdsim:causedByInstrument"))
                    names = [causes[c["@id"]].get("xrdsim:nodeName") for c in cs if c["@id"] in causes] or [None]
                    for nm in names:
                        out.append((*_hkl(r), "xrdsim:" + m["@type"].split(":")[1], nm,
                                    m["xrdsim:gaussianVarianceCentideg2"], m["xrdsim:lorentzianFWHMCentideg"]))
        return out
    if cq == "CQ5":
        return [(*_hkl(r), "xrdsim:" + t.split(":")[1], m["xrdsim:intensityFactor"])
                for r in P["xrdsim:hasReflection"] for m in r["xrdsim:hasMechanism"] if "xrdsim:intensityFactor" in m
                for t in _t(m)]
    if cq == "CQ6":
        sites = {s["@id"]: s["rdfs:label"] for ph in P["xrdsim:simulatedFrom"]["xrdsim:hasPhase"]
                 for s in ph["xrdsim:hasAtomicSite"]}
        return [(*_hkl(r), r["xrdsim:absenceReason"], sites[s["@id"]]) for r in P["xrdsim:hasReflection"]
                if r.get("xrdsim:structureFactorZero") for s in _as_list(r["xrdsim:absenceExplainedBy"])]
    if cq == "CQ7":
        return [(op["xrdsim:peakLabel"], op["xrdsim:signalToNoise"], *_hkl(refl[op["xrdsim:dominantReflection"]["@id"]]))
                for op in ops if not op["xrdsim:visibleAboveNoise"]]
    if cq == "CQ8":
        return causal_reach(P, "size_um")
    if cq == "CQ9":
        out = []
        for c in P["xrdsim:hasCause"]:
            if "xrdsim:nodeName" in c and "xrdsim:causalStatus" in c:
                u = c.get("xrdsim:unitIRI", {}).get("@id") if isinstance(c.get("xrdsim:unitIRI"), dict) else None
                out.append((c["xrdsim:nodeName"], c.get("xrdsim:hasValue"), u, c["xrdsim:causalStatus"], c.get("xrdsim:source")))
        return out
    if cq == "CQ10":
        a = P["prov:wasGeneratedBy"]
        return ([("agent", x["rdfs:label"], x["xrdsim:softwareVersion"]) for x in a["prov:wasAssociatedWith"]]
                + [("input", x["rdfs:label"], x["xrdsim:sha256"]) for x in a["prov:used"]])
    if cq == "CQ11":
        out = []
        for b in P.get("xrdsim:hasBackgroundSource", []):
            n = causes.get(b["@id"])
            if n is not None and "xrdsim:maxCounts" in n:
                out.append((b["@id"], n["xrdsim:maxCounts"], n["xrdsim:shapeLaw"]["@id"]))
        return out
    if cq == "CQ12":
        return [(x["xrdsim:emittingElement"], x["xrdsim:lineDesignation"], x["xrdsim:ionizedByBeam"],
                 x["xrdsim:aboveDetectionThreshold"], x["xrdsim:airTransmission"], x["xrdsim:countedByDetector"])
                for c in P["xrdsim:hasCause"] for x in c.get("xrdsim:hasCharacteristicLine", [])]
    if cq == "CQ13":
        import collections
        cnt = collections.defaultdict(set)

        def walk(o):
            if isinstance(o, dict):
                if "xrdsim:governedBy" in o:
                    # Include blank nodes (e.g., lattice-chain steps) by object identity.
                    for l_ in _as_list(o["xrdsim:governedBy"]):
                        cnt[l_["@id"]].add(o.get("@id") or id(o))
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(P)
        return [(k, len(v)) for k, v in cnt.items()]
    if cq == "CQ14":
        return [(op["xrdsim:peakLabel"], op["xrdsim:apparentPosition"],
                 refl[op["xrdsim:dominantReflection"]["@id"]]["xrdsim:braggPositionKalpha1"]) for op in ops]
    raise KeyError(cq)


# ------------------------------------------------------------------ causal graph traversal (CQ8 & E5)
# Effect -> cause predicates in the JSON-LD tree; contributesTo points in the opposite direction
# (mechanism -> observable) and is inverted in causal_edges().
UP_KEYS = (
    "xrdsim:dependsOnFeature",
    "xrdsim:hasComponent",
    "xrdsim:hasHeightContribution",
    "xrdsim:shapedBy",
    "xrdsim:causedBy",
    "xrdsim:causedByFeature",
    "xrdsim:causedByInstrument",
    "xrdsim:determinedBy",
)


def causal_edges(P: Dict[str, Any], with_simulator: bool = False):
    """Build an adjacency map {effect_id: set(cause_ids)} across all nodes in the KG tree.

    When with_simulator=True, also includes xrdsim:simulatorDependsOn edges that capture
    numerical couplings specific to GSAS-II's implementation.
    """
    import collections
    up = collections.defaultdict(set)
    keys = UP_KEYS + (("xrdsim:simulatorDependsOn",) if with_simulator else ())

    def walk(o):
        if isinstance(o, dict):
            i = o.get("@id")
            if i is not None:
                for k in keys:
                    for t in _as_list(o.get(k)):
                        if isinstance(t, dict) and "@id" in t:
                            up[i].add(t["@id"])
                for t in _as_list(o.get("xrdsim:contributesTo")):
                    if isinstance(t, dict):
                        up[t["@id"]].add(i)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(P)
    return up


def ancestors(up, start):
    """Return all upstream node IDs reachable from start via depth-first traversal."""
    seen, st = set(), [start]
    while st:
        x = st.pop()
        for y in up.get(x, ()):
            if y not in seen:
                seen.add(y)
                st.append(y)
    return seen


def causal_reach(P, node_name, with_simulator=False):
    """Return all (h, k, l, observable_class) affected by the named cause in the KG."""
    cause = next(c["@id"] for c in P["xrdsim:hasCause"] if c.get("xrdsim:nodeName") == node_name)
    up = causal_edges(P, with_simulator)
    out = set()
    for r in P["xrdsim:hasReflection"]:
        for o in r["xrdsim:hasObservable"]:
            if o["@type"].split(":")[1] in OBS_CLASSES and cause in ancestors(up, o["@id"]):
                out.add((*_hkl(r), "xrdsim:" + o["@type"].split(":")[1]))
    return sorted(out)


# ------------------------------------------------------------------ physical sanity assertions
def check(cq: str, rows: List[tuple]) -> List[str]:
    """Verify physical identities on SPARQL answers beyond SPARQL-vs-oracle agreement."""
    bad = []
    if cq == "CQ3":
        for h, k, l, pos, ref, sh, n in rows:
            if abs(ref + sh - pos) > 1e-9:
                bad.append(f"({h} {k} {l}): reference + shifts = {ref + sh:.12f} != position {pos:.12f}")
    if cq == "CQ1":
        import collections
        tot = collections.defaultdict(float)
        for label, h, k, l, line, share in rows:
            tot[label] += share
        bad += [f"peak {p}: shares sum to {s}" for p, s in tot.items() if abs(s - 1) > 1e-9]
    if cq == "CQ7":
        bad += [f"peak {r[0]}: SNR {r[1]} >= 3 but not visible" for r in rows if r[1] >= 3]
    return bad


def norm(v):
    """Normalize a single cell value for float-tolerant multiset comparison."""
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, int):
        return float(v)
    if isinstance(v, float):
        return float(f"{v:.10g}") if math.isfinite(v) else str(v)
    return str(v)
