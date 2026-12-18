# PXRD-Sim Evaluation Suite (E1–E5)

This directory contains the scripts and summary outputs for the five evaluation suites (E1–E5) reported in the paper. Each script reads the released corpus (`--release`: `kgs/`, `patterns/`, `manifest.parquet`, `structures.parquet`) and the PXRD-Sim codebase and ontology (`--xrdsim` or `$XRDSIM_ROOT`), writing summary JSON/TSV files and per-structure Parquet tables to `results/<check>/`.

Lightweight summary JSON and TSV files used for the paper's tables are committed under `results/`. The full corpus archives (KGs, diffractograms, manifest, and structures) are archived on OSF at https://doi.org/10.17605/OSF.IO/G364T.

## Evaluation Matrix

| Claim | Check | Script | External Dependencies |
|---|---|---|---|
| Ontology is logically consistent with BFO 2020, CCO, and MDS-Onto, and released KGs are OWL-consistent with it | **E1a** HermiT classification on TBox module combinations and consistency on type signatures + sample KGs | `e1_ontology/run_reasoner.sh` | Java 11+, ROBOT (auto-downloaded) |
| Ontology is documented and grounded in upper/domain vocabularies | **E1b** Label/definition coverage, BFO reachability for every class, CIF and MDS-Onto mapping counts | `e1_ontology/ontology_metrics.py` | `rdflib` |
| Ontology meets community quality, FAIR, and task-fitness criteria | **E1c** OntoCheck: OOPS! pitfalls, FOOPS! FAIR checks, OQuaRE, recall/precision, conceptual and structural fitness | `e1_ontology/run_ontocheck.py` | `pip install git+https://github.com/cwru-sdle/OntoCheck` |
| Ontology answers its competency questions accurately | **E2** 14 SPARQL competency questions verified against an independent JSON-tree oracle and physical closure assertions | `e2_cq/run_cq.py` | `pyoxigraph` |
| Every released KG conforms to SHACL, OWL signatures, and arithmetic closures | **E3a** SHACL (+ RDFS), OWL type-signature gate, arithmetic closure checks, and release SHA-256 verification | `e3_shacl/validate_corpus.py`, `e3_shacl/verify_release.py` | `xrdkg`, `pyshacl` |
| Validation catches corrupted KGs and clarifies its detection boundary | **E3b** 21 mutation operators (18 detectable, 3 self-consistent) scored across SHACL, closure, and signature validators | `e3_shacl/mutate.py` | `xrdkg` |
| Diffraction physics matches first-principles calculation | **E4a** Reflection set, multiplicities, d-spacing, Bijvoet-averaged `|F|^2` (two scattering-factor tables), zero-`|F|` flags, and Wilson/Parseval sum rule recomputed from CIF without GSAS-II | `e4_physics/independent_reflections.py` | `pymatgen`, `spglib`, `xraydb` (optional; bundled fallback in `xray_tables.py`) |
| Released Bragg profile is reproducible from KG observables alone | **E4b** Bragg counts rebuilt from KG observables vs. released counts, plus Poisson noise dispersion check | `e4_physics/profile_closure.py` | GSAS-II (peak shape function) |
| Causal edges reflect true interventional dependence | **E5a** Single-cause `do()` interventions on the generative pipeline vs. KG causal reachability (TP / missing edges / context-specific no-effect paths) | `e5_causal/interventions.py` | GSAS-II 5775 |
| Individual peaks can be explained down to physical causes | **E5b** Worked examples: multi-reflection overlap, space-group-forbidden and zero-`|F|` reflections, and noise-hidden peak | `e5_causal/worked_examples.py` | `pymatgen`, `spglib` |

## Included Summary Results

The `results/` folder includes the lightweight summary outputs corresponding to the paper:

- `results/e1/`: `summary.json`, `ontology_metrics.json`, `metrics.tsv`, `signatures.json`
- `results/e2/`: `cq_summary.json`
- `results/e3/`: `validation_summary.json`, `mutation_summary.json`, `release_checksums.json`
- `results/e4/`: `reflections_summary.json`
- `results/e4b/`: `profile_summary.json`
- `results/e5/`: `interventions_summary.json`

## Reproducing

```bash
pip install rdflib pyshacl pyoxigraph pymatgen spglib xraydb pandas pyarrow pyyaml
pip install "git+https://github.com/cwru-sdle/OntoCheck"

export XRDSIM_ROOT=/path/to/pxrd-sim
export RELEASE=/path/to/corpus_mp/release
export GSASII_PATH=/path/to/GSAS-II

# Run a fast smoke pass on small samples first, then the full suite:
bash evaluation/run_all.sh quick
bash evaluation/run_all.sh
```

Pinned SHA-256 hashes for the external ontology imports (ROBOT, BFO 2020, CCO, and MDS-Onto X-ray module) are recorded in `e1_ontology/imports/versions.sha256`.
