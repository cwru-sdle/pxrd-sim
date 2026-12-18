# PXRD-Sim

PXRD-Sim is an OWL 2 DL ontology, SHACL validation suite, and forward-simulation pipeline that pairs
simulated powder X-ray diffraction (PXRD) patterns with causal knowledge graphs (KGs). Starting from
a crystal structure (CIF) and an instrument specification, PXRD-Sim simulates a laboratory Cu Kα
Bragg–Brentano diffractogram with GSAS-II, adds calibrated background, exposure scaling, and Poisson
counting noise, extracts observed peaks, and serializes a JSON-LD knowledge graph linking each
observed peak to its constituent reflections and decomposing every reflection's position, Gaussian
and Lorentzian widths, and integrated intensity into individual physical mechanisms, governing laws,
and underlying structural, microstructural, and instrumental causes.

## Live resources

- **Interactive Web Portal (Explore, Query, Build a Dataset, Download):** https://cwrusdle.bitbucket.io/pxrdsim/
- **Ontology & Persistent Namespace:** https://w3id.org/mds/sim/pxrd/ (prefix `xrdsim:`)
- **Released Corpus Archive (76,254 structures, 33.5 GB, SHA-256 verified):** https://doi.org/10.17605/OSF.IO/G364T (`pxrd-sim-corpus/`)
- **Public Read-Only SPARQL Endpoint (7.02 billion triples, QLever):** https://pxrdsim-sparql-1011666496155.us-east1.run.app/sparql

## Repository layout

```text
pxrd-sim/
├── xrdkg/                   # Forward-simulation, peak-analysis, KG construction, and validation package
├── ontology/                # PXRD-Sim v1.0.0 OWL 2 DL ontology, alignments, space groups, and JSON schemas
├── shapes/                  # SHACL validation shapes (xrdsim_shapes.ttl)
├── specs/                   # Canonical laboratory spec (mp_B_base.yaml) and parameter variation ranges
├── instprm/                 # LaB6-calibrated Cu Kα Bragg–Brentano GSAS-II instrument parameter file
├── evaluation/              # E1–E5 verification scripts (reasoning, CQs, SHACL/mutation, physics, causal)
├── mp_download.py           # Materials Project REST helper for drawing IDs and downloading CIFs
├── mp_spec.py               # Standardizes a CIF (spglib + GSAS-II check) and writes a canonical YAML spec
├── run.py                   # Runs one YAML spec (canonical, representative, LHS, or intervention modes)
├── corpus_mp.py             # End-to-end CIF → spec → GSAS-II + KG → SHACL + packed archive driver
├── make_dataset.py          # Generates custom parameter-varied datasets and KGs from a JSON recipe
├── pyproject.toml           # Python package metadata and dependencies
├── requirements.txt         # Core Python dependency floors
├── CITATION.cff             # Citation metadata
├── LICENSE                  # BSD 3-Clause license (software)
└── LICENSE-DATA.md          # CC BY 4.0 license (ontology, SHACL shapes, and corpus)
```

## Installation and GSAS-II requirement

Python 3.10 or newer is required. Install the package in editable mode (add `[eval]` if you plan to
run the E1–E5 evaluation scripts):

```bash
pip install -e .
# or, with evaluation extras (pyoxigraph, xraydb):
pip install -e ".[eval]"
```

You can also install the core dependencies directly via `pip install -r requirements.txt`.

### GSAS-II dependency and Bijvoet-pair note

PXRD-Sim relies on an external installation of [GSAS-II](https://advancedphotonsource.github.io/GSAS-II-tutorials/)
and locates it through the `GSASII_PATH` environment variable (pointing either to the directory
containing `GSASIIscriptable.py` or to the parent directory of the `GSASII` package):

```bash
export GSASII_PATH=/path/to/GSAS-II
```

**GSAS-II version requirement (build 5775):** For non-centrosymmetric crystal structures, a powder
diffraction line superposes both Bijvoet mates $\mathbf{h}$ and $-\mathbf{h}$, so its effective
$|F|^2$ is the mean of the two mates. GSAS-II releases up to v5.6.0 (build 5823) compute this
Bijvoet-pair mean; starting with commit `f7f540b` (4 January 2026), GSAS-II switched powder $|F|^2$
to a single mate. Use a build that computes the Bijvoet mean (the released 76,254-structure corpus
and evaluation results were generated with **GSAS-II build 5775**) so that simulated intensities and
KGs for non-centrosymmetric phases match the physics checks and published corpus.

## Quickstart

### 1. Simulate one CIF to a diffractogram and causal KG

To run the full checked pipeline (spglib standardization, GSAS-II cell-expansion check, canonical
simulation, type-signature gate, closure checks, SHACL validation, and packed output) on one or more
CIF files:

```bash
export GSASII_PATH=/path/to/GSAS-II
mkdir -p corpus/cifs
cp /path/to/mp-149.cif corpus/cifs/mp-149.cif

python corpus_mp.py --cifs corpus/cifs --out corpus/kgs
# Writes:
#   corpus/kgs/packed/kgs/mp-149.jsonld.gz
#   corpus/kgs/packed/patterns/mp-149.npz
```

To inspect the intermediate YAML spec or run `run.py` directly (for example in `canonical`,
`representative`, `lhs`, or `interventions` mode):

```bash
python mp_spec.py --cif corpus/cifs/mp-149.cif --id mp-149 --provenance "Materials Project mp-149"
python run.py specs/mp/mp-149_B.yaml --mode canonical --out out/
```

### 2. Generate a custom parameter-varied dataset

`make_dataset.py` draws Latin-hypercube designs over selected physical causes (crystallite size,
microstrain, lattice lengths and angles, texture, zero shift, displacement, background, exposure;
accepted bounds are defined in `specs/variation_ranges.yaml`) and simulates every pattern on a
user-specified $2\theta$ grid with its paired causal KG and tabular labels:

```bash
python make_dataset.py my_dataset.recipe.json --dry-run
python make_dataset.py my_dataset.recipe.json --out my_dataset --workers 8 --arrays

# Optional: simulate using your own GSAS-II instrument parameter file (.instprm)
python make_dataset.py my_dataset.recipe.json --instprm /path/to/your.instprm --gonio-radius-mm 240 --out my_dataset
```

Each run writes gzipped KGs (`kgs/`), compressed float32 patterns (`patterns/`), per-pattern ground
truth (`labels_*.parquet`), node/edge tables (`tables/`), and optionally stacked arrays (`arrays.npz`).
Interrupted runs skip completed patterns automatically, and `--shard i/n` splits large recipes across
parallel jobs.

### 3. Reproduce the E1–E5 evaluation checks

The `evaluation/` directory contains the verification suite reported in the paper:

| Suite | Scope |
|---|---|
| **E1** | OWL 2 DL reasoning (HermiT via ROBOT) over module combinations and KGs, ontology metrics, and OntoCheck quality/FAIR checks |
| **E2** | 14 competency questions executed as SPARQL queries against an independent JSON oracle and physical assertions |
| **E3** | Full-corpus SHACL (+ RDFS), OWL type-signature gate, and closure checks (`validate_corpus.py`), plus 21-operator mutation testing (`mutate.py`) |
| **E4** | Independent CIF-to-reflection physics verification without GSAS-II (`independent_reflections.py`) and Bragg-profile reconstruction closure (`profile_closure.py`) |
| **E5** | Causal `do()` interventions on every generative cause (`interventions.py`) and worked physical diagnostic examples (`worked_examples.py`) |

With the released corpus unpacked at `$RELEASE` and the repository at `$XRDSIM_ROOT`:

```bash
export XRDSIM_ROOT=$(pwd)
export RELEASE=/path/to/pxrdsim_corpus
export GSASII_PATH=/path/to/GSAS-II

# Smoke test on small samples, then full evaluation
bash evaluation/run_all.sh quick
bash evaluation/run_all.sh
```

See `evaluation/README.md` for per-script options and external tool requirements (Java/ROBOT for E1a
and `OntoCheck` for E1c).

## Ontology and SHACL overview

The `ontology/` and `shapes/` directories contain the complete v1.0.0 vocabulary and validation
artifacts (OWL 2 DL, blank-node free across all PXRD-Sim modules; persistent namespace
`https://w3id.org/mds/sim/pxrd/`, shorthand prefix `xrdsim:`):

- `ontology/xrdsim.ttl` — Core PXRD-Sim v1.0.0 ontology aligned to BFO 2020 and Common Core Ontologies
  (CCO). Simulated physical quantities are typed as information content entities (`Simulated*`)
  rather than qualities of a physical specimen, preserving ontological consistency when merged with
  BFO 2020 and CCO.
- `ontology/xrdsim_spacegroups.ttl` — All 230 crystallographic space groups with symmetry metadata
  and systematic-absence reflection conditions.
- `ontology/xrdsim_cif_mapping.ttl` — String annotations mapping PXRD-Sim terms to IUCr coreCIF and
  pdCIF data names (`cifExactMatch`, `cifCloseMatch`, `cifConflict`).
- `ontology/xrdsim_mds_alignment.ttl` — Separate alignment module linking PXRD-Sim classes and
  relations to MDS-Onto (`owl:equivalentClass` where BFO categories match; `skos:closeMatch` where
  BFO categories differ).
- `ontology/mds_xray.ttl` — Bundled MDS Synchrotron X-ray Ontology (v1.0.1) used for standalone
  alignment and consistency checking.
- `ontology/xrdsim_deprecated.ttl` — Deprecated terms retained for backward traceability.
- `ontology/simulated_value_classes.json` & `ontology/type_signatures.json` — Machine-readable
  class index and verified property domain/range signatures enforced by the KG writer at runtime.
- `shapes/xrdsim_shapes.ttl` — SHACL shapes validated against every generated knowledge graph.

## License and citation

- **Software** (`xrdkg/`, `evaluation/`, and top-level CLI scripts): BSD 3-Clause License — see
  [LICENSE](LICENSE).
- **Ontology, SHACL shapes, and corpus** (`ontology/`, `shapes/`, released KGs and patterns):
  Creative Commons Attribution 4.0 International (CC BY 4.0) — see
  [LICENSE-DATA.md](LICENSE-DATA.md).
- Crystal structures are derived from the [Materials Project](https://materialsproject.org) (CC BY
  4.0; Jain et al., *APL Mater.* **1**, 011002, 2013). Patterns are simulated with GSAS-II (Toby &
  Von Dreele, *J. Appl. Cryst.* **46**, 544–549, 2013), which is not redistributed here.

If you use PXRD-Sim in your work, please cite the software, ontology, and corpus using the metadata in
[CITATION.cff](CITATION.cff) (released corpus DOI: https://doi.org/10.17605/OSF.IO/G364T).
