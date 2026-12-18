# Licence of the ontology, shapes and corpus

The PXRD-Sim ontology (`ontology/`), SHACL shapes (`shapes/`), and the corpus (knowledge graphs
`kgs/`, patterns `patterns/`, `manifest.parquet`, `structures.parquet`) are licensed under the
**Creative Commons Attribution 4.0 International licence (CC BY 4.0)**:
https://creativecommons.org/licenses/by/4.0/

Attribution: cite the PXRD-Sim paper and the OSF corpus repository (`https://doi.org/10.17605/OSF.IO/G364T`; see `CITATION.cff`).

The crystal structures were obtained from the **Materials Project** (https://materialsproject.org),
which distributes its data under CC BY 4.0. Cite: A. Jain et al., "Commentary: The Materials
Project: A materials genome approach to accelerating materials innovation", APL Materials 1,
011002 (2013), https://doi.org/10.1063/1.4812323. Each structure keeps its Materials Project id
(`mp_id`) and the provenance of every KG names its input CIF with its SHA-256.

The patterns were simulated with **GSAS-II** (B. H. Toby and R. B. Von Dreele, J. Appl. Cryst. 46,
544-549 (2013), https://doi.org/10.1107/S0021889813003531), which is not redistributed here.

The software in `xrdkg/`, `evaluation/`, and the top-level scripts is licensed
under the BSD 3-Clause licence (`LICENSE`).
