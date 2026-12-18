#!/usr/bin/env python3
"""Generate a custom XRD training dataset (patterns + KGs) from a JSON recipe.

Examples:
    python make_dataset.py recipe.json --out my_dataset --workers 8
    python make_dataset.py recipe.json --dry-run                      # validate & preview draws, no GSAS-II
    python make_dataset.py recipe.json --out my_dataset --shard 3/10  # one of 10 parallel jobs (same --out)

For each structure in the recipe, this script loads the structure's corpus spec
and CIF from `structures.parquet` and:
  1. converts every cause listed in `vary` into a `kind: sample` draw (uniform
     or log-uniform over the requested range), leaving all other causes at
     their canonical values;
  2. sets the requested 2-theta grid directly on the instrument (patterns are
     simulated natively on that grid, not resampled, because peak shapes and
     counting noise depend on step size);
  3. runs rows 0..N-1 of the configuration's Latin-hypercube design through the
     full pipeline (GSAS-II, background, exposure, Poisson noise, KG, closure
     checks, type-signature gate), matching `run.py --mode lhs`.

Every pattern is a deterministic function of (recipe, structure, row). Note
that a Latin-hypercube design of size N is not a prefix of a larger design, so
choose `patterns_per_structure` up front.

Outputs:
  kgs/<pattern>.jsonld.gz      gzipped causal KG
  patterns/<pattern>.npz       float32 counts (y_bragg_counts, y_background_counts,
                               y_noisy_counts) plus tth_min, tth_max, n_points,
                               wavelength, noise_seed, norm_factor
  labels_<tag>.parquet         one row per pattern: structure, design row, every
                               causal node value (targets), and status
  tables/<config>_<row>/       per-reflection and per-peak KG node/edge tables
  arrays.npz                   (with --arrays) stacked tth, y_noisy_counts, y_true_counts
  recipe.json, README.md

Resume behavior: any pattern whose `kgs/<pattern>.jsonld.gz` already exists is
skipped, so interrupted runs resume cleanly. Failed patterns do not write files
(unless `--keep-failed`) and are retried automatically on rerun.

Recipe JSON schema:
  {"xrdsim_recipe": 1, "name": "...", "structures": ["mp-...", ...],
   "patterns_per_structure": 100, "seed": 0, "design": "latin_hypercube",
   "grid": {"tth_min": 18, "tth_max": 120, "tth_step": 0.01},
   "vary": {"size_um": {"dist": "loguniform", "range": [0.02, 0.5]},
            "mustrain": {"dist": "uniform", "range": [0, 3000]},
            "lattice_lengths": {"dist": "uniform", "relative": [-0.02, 0.02]},
            "lattice_angles": {"dist": "uniform", "delta_deg": [-1, 1]}},
   "source": {"structures": "https://<host>/structures.parquet"}}
Allowed causes and checked ranges are defined in `specs/variation_ranges.yaml`.

GSAS-II note: use a build matching the corpus (up to v5.6.0/5823, where powder
|F|^2 for non-centrosymmetric structures uses the Bijvoet mean) so generated
KGs agree with corpus KGs.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
RANGES = os.path.join(ROOT, "specs", "variation_ranges.yaml")
BASE_SPEC = os.path.join(ROOT, "specs", "mp_B_base.yaml")
LENGTHS, ANGLES = ("a", "b", "c"), ("alpha", "beta", "gamma")


# ------------------------------------------------------------------------------------------ recipe
def load_ranges():
    import yaml
    with open(RANGES) as f:
        return yaml.safe_load(f)


def _read_instprm(path):
    """Parse numeric key:value entries from a GSAS-II .instprm file."""
    vals = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            k, v = line.split(":", 1)
            try:
                vals[k.strip()] = float(v.strip())
            except ValueError:
                pass
    return vals


def recipe_digest(r, instprm=None, gonio_radius_mm=None):
    """Short hash of the simulation-determining recipe fields (excludes cosmetic name/source)."""
    keep = {k: r[k] for k in ("structures", "patterns_per_structure", "seed", "design", "grid", "vary") if k in r}
    if instprm:
        keep["instprm_sha256"] = hashlib.sha256(open(instprm, "rb").read()).hexdigest()
    if gonio_radius_mm is not None:
        keep["gonio_radius_mm"] = float(gonio_radius_mm)
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:8]


def validate(r, rng, allow_outside=False, custom_instprm=False):
    """Validate a recipe against specs/variation_ranges.yaml; return a list of error messages."""
    bad = []
    if r.get("xrdsim_recipe") != 1:
        bad.append("not an XRDSim recipe (needs \"xrdsim_recipe\": 1)")
    if not r.get("structures"):
        bad.append("no structures")
    n = r.get("patterns_per_structure")
    if not isinstance(n, int) or n < 1:
        bad.append("patterns_per_structure must be a positive integer")
    if r.get("design", "latin_hypercube") != "latin_hypercube":
        bad.append("design: only latin_hypercube is supported")
    if not isinstance(r.get("seed", 0), int):
        bad.append("seed must be an integer")
    g, gl = r.get("grid", {}), rng["grid"]
    try:
        lo, hi, st = float(g["tth_min"]), float(g["tth_max"]), float(g["tth_step"])
        lims = [0.0, 180.0] if (custom_instprm or allow_outside) else gl["limits"]
        if not (lims[0] <= lo < hi <= lims[1]) or (custom_instprm and lo <= 0.0):
            bad.append(f"grid: 2theta must lie within {lims} deg, min below max")
        elif st <= 0 or (hi - lo) / st + 1 > gl["max_points"]:
            bad.append(f"grid: step must be positive and give at most {gl['max_points']} points")
        elif abs((hi - lo) / st - round((hi - lo) / st)) > 1e-6:
            bad.append("grid: (tth_max - tth_min) must be a whole number of steps")
    except (KeyError, TypeError, ValueError):
        bad.append("grid needs tth_min, tth_max, tth_step")
    for name, v in (r.get("vary") or {}).items():
        if name in ("lattice_lengths", "lattice_angles"):
            key, lim = ("relative", rng["lattice"]["lengths"]["limits"]) if name == "lattice_lengths" \
                else ("delta_deg", rng["lattice"]["angles"]["limits"])
            span = v.get(key)
        elif name in rng["causes"]:
            span, lim = v.get("range"), rng["causes"][name]["limits"]
        else:
            bad.append(f"vary: {name!r} cannot be varied (see specs/variation_ranges.yaml)")
            continue
        if not (isinstance(span, (list, tuple)) and len(span) == 2 and all(isinstance(x, (int, float)) for x in span)
                and span[0] < span[1]):
            bad.append(f"vary {name}: needs a range [low, high] with low < high")
            continue
        d = v.get("dist", "uniform")
        if d not in ("uniform", "loguniform"):
            bad.append(f"vary {name}: dist must be uniform or loguniform")
        if d == "loguniform" and span[0] <= 0:
            bad.append(f"vary {name}: a log-uniform range must be positive")
        if not allow_outside and (span[0] < lim[0] - 1e-12 or span[1] > lim[1] + 1e-12):
            bad.append(f"vary {name}: {list(span)} goes outside the checked range {lim} "
                       "(--allow-outside-limits to run it anyway)")
    return bad


# ------------------------------------------------------------------------------------------ structures
def structures(recipe, ids, path=None, cache=None):
    """Load {mp_id: (spec_yaml, cif)} from a local structures.parquet or cached remote URL."""
    import pandas as pd
    if not path:
        url = (recipe.get("source") or {}).get("structures")
        if not url:
            raise SystemExit("no structures.parquet: pass --structures or --release (the recipe names no source)")
        cache = cache or os.path.join(os.path.expanduser("~"), ".cache", "xrdsim")
        os.makedirs(cache, exist_ok=True)
        path = os.path.join(cache, "structures_" + hashlib.sha256(url.encode()).hexdigest()[:10] + ".parquet")
        if not os.path.exists(path):
            print(f"downloading {url} -> {path}", flush=True)
            # Atomic rename prevents a partial download from poisoning the local cache.
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)
    df = pd.read_parquet(path, columns=["mp_id", "spec_yaml", "cif"], filters=[("mp_id", "in", list(ids))])
    got = {k: (s, c) for k, s, c in zip(df["mp_id"], df["spec_yaml"], df["cif"])}
    missing = [k for k in ids if k not in got]
    if missing:
        raise SystemExit(f"{len(missing)} structures are not in {path}: {missing[:5]}")
    return got


def _num(x):
    return float(x) if isinstance(x, str) else x          # PyYAML reads '1.0e3' as a string


def material_spec(mp_id, spec_yaml, cif, recipe, work, instprm=None, gonio_radius_mm=None):
    """Apply recipe overrides (2-theta grid + sampled causes + optional custom instprm) to a material's corpus spec.

    Flattens `extends: ../mp_B_base.yaml` and writes absolute CIF / instprm
    paths into `work/specs/` so worker processes can load the spec from any
    working directory.
    """
    import yaml
    from xrdkg import spec as SP
    raw = yaml.safe_load(spec_yaml)
    if raw.pop("extends", None):
        raw = SP._merge(SP._read(BASE_SPEC), raw)
    raw.pop("root", None)
    os.makedirs(os.path.join(work, "cifs"), exist_ok=True)
    os.makedirs(os.path.join(work, "specs"), exist_ok=True)
    for i, ph in enumerate(raw["phases"]):
        p = os.path.join(work, "cifs", f"{mp_id}_{i}.cif")
        with open(p, "w") as f:
            f.write(cif)
        ph["cif"] = p
    ins = raw["instrument"]
    g = recipe["grid"]
    lo, hi = float(g["tth_min"]), float(g["tth_max"])
    ins["tth_range"] = [lo, hi]
    ins["tth_step"] = float(g["tth_step"])
    nodes = raw["nodes"]
    if instprm:
        ins["instprm"] = os.path.abspath(instprm)
        ip_vals = _read_instprm(ins["instprm"])
        ip_name = os.path.basename(ins["instprm"])
        if "Zero" in ip_vals and "zero" in nodes:
            nodes["zero"]["value"] = ip_vals["Zero"]
            nodes["zero"]["source"] = f"custom instprm: {ip_name}"
        if "SH/L" in ip_vals and "shl" in nodes:
            nodes["shl"]["value"] = ip_vals["SH/L"]
            nodes["shl"]["source"] = f"custom instprm: {ip_name}"
        if "inst" in nodes:
            nodes["inst"]["angles_gauss"] = [lo, 0.5 * (lo + hi), hi]
            nodes["inst"]["angles_lorentz"] = [lo, hi]
            nodes["inst"]["check_range"] = [lo, hi]
            nodes["inst"]["label"] = f"Instrument response function ({ip_name})"
    elif not os.path.isabs(ins["instprm"]):
        ins["instprm"] = os.path.join(ROOT, ins["instprm"])
    if gonio_radius_mm is not None:
        ins["gonio_radius_mm"] = float(gonio_radius_mm)
        ins["air_path_mm"] = float(gonio_radius_mm)
    tag = recipe_digest(recipe, instprm=instprm, gonio_radius_mm=gonio_radius_mm)
    varied = []

    def draw(name, lo, hi, dist, why):
        """Convert a fixed canonical node into a sampled prior node while keeping provenance."""
        node = nodes[name]
        old = _num(node.get("value"))
        new = {k: v for k, v in node.items() if k not in ("value", "kind")}
        new.update(kind="sample", dist=dist, range=[float(lo), float(hi)],
                   source=f"dataset recipe {tag}: {why}; canonical value {old} ({node.get('source', '')})")
        nodes[name] = new
        varied.append({"node": name, "dist": dist, "range": [float(lo), float(hi)], "canonical": old})

    # Convert recipe-varied causes into sampled nodes; lattice_lengths and
    # lattice_angles expand onto whichever free cell parameters exist for this crystal system.
    for name, v in (recipe.get("vary") or {}).items():
        d = v.get("dist", "uniform")
        if name == "lattice_lengths":
            for ax in LENGTHS:
                if f"{ax}_ref" in nodes:
                    ref = _num(nodes[f"{ax}_ref"]["value"])
                    lo, hi = v["relative"]
                    draw(f"{ax}_ref", ref * (1 + lo), ref * (1 + hi), d,
                         f"{d} within {lo:+.4g} to {hi:+.4g} of the reference cell")
        elif name == "lattice_angles":
            for ax in ANGLES:
                if f"{ax}_ref" in nodes:
                    ref = _num(nodes[f"{ax}_ref"]["value"])
                    lo, hi = v["delta_deg"]
                    draw(f"{ax}_ref", ref + lo, ref + hi, d, f"{d} within {lo:+g} to {hi:+g} deg of the reference cell")
        else:
            if name not in nodes:
                raise ValueError(f"{mp_id}: the spec has no cause {name!r}")
            if nodes[name].get("kind") != "fixed":
                raise ValueError(f"{mp_id}: {name!r} is not a fixed cause in the corpus spec (kind {nodes[name].get('kind')})")
            draw(name, *v["range"], d, f"{d} over {v['range']}")
    raw["configuration"] = f"{mp_id}_D{tag}"
    raw["description"] = f"{raw.get('description', mp_id)}; dataset recipe {tag} ({recipe.get('name', '')})"
    path = os.path.join(work, "specs", f"{raw['configuration']}.yaml")
    with open(path, "w") as f:
        f.write(f"# written by make_dataset.py from the corpus spec of {mp_id} and recipe {tag}\n")
        yaml.safe_dump(raw, f, sort_keys=False, width=200)
    return path, varied


# ------------------------------------------------------------------------------------------ running
def pack(out, pid, d):
    """Atomically pack one pattern's KG (.jsonld.gz) and float32 counts (.npz).

    Renames the pattern archive first and the KG archive last so the existence
    of `kgs/<pid>.jsonld.gz` guarantees both files are complete on disk.
    """
    raw = open(os.path.join(d, "kg.jsonld"), "rb").read()
    kg = os.path.join(out, "kgs", f"{pid}.jsonld.gz")
    with open(kg + ".part", "wb") as f:
        with gzip.GzipFile(fileobj=f, mode="wb", compresslevel=9, mtime=0) as z:
            z.write(raw)
    z = np.load(os.path.join(d, "pattern.npz"))
    tth = z["tth"]
    pat = os.path.join(out, "patterns", f"{pid}.npz")
    np.savez_compressed(pat + ".part.npz", tth_min=float(tth[0]), tth_max=float(tth[-1]), n_points=len(tth),
                        y_bragg_counts=z["y_bragg_counts"].astype("<f4"),
                        y_background_counts=z["y_background_counts"].astype("<f4"),
                        y_noisy_counts=z["y_noisy_counts"].astype("<f4"),
                        wavelength=z["wavelength"], noise_seed=z["noise_seed"], norm_factor=z["norm_factor"])
    os.replace(pat + ".part.npz", pat)
    os.replace(kg + ".part", kg)               # commit KG last: its presence marks the pattern done
    return {"kg_sha256": hashlib.sha256(raw).hexdigest(), "kg_gz_bytes": os.path.getsize(kg),
            "pattern_bytes": os.path.getsize(pat)}


def run_task(args):
    """Simulate rows [r0, r1) for one structure inside a single worker process.

    Amortizes GSAS-II project initialization across the chunk and skips rows
    whose packed KG already exists (enabling safe resume after interruption).
    """
    spec_path, mp_id, r0, r1, n_total, seed, out, gate, validate_kg, keep_failed = args
    from xrdkg import spec as SP
    from xrdkg.pipeline import Pipeline, config_seed
    from xrdkg.prior import latin_hypercube
    from xrdkg.tables import kg_tables, write_tables
    spec = SP.load(spec_path, root=ROOT)
    todo = [r for r in range(r0, r1) if not os.path.exists(os.path.join(out, "kgs", f"{spec.name}_L{r:06d}.jsonld.gz"))]
    if not todo:
        return []
    work = os.path.join(out, "_work", f"{spec.name}_{r0:06d}")
    rows, tables = [], []
    try:
        pl = Pipeline(spec, os.path.join(work, "_gsas"), check_signatures=gate)
        U = latin_hypercube(n_total, pl.prior.n_dims, config_seed(seed, spec.name))
    except Exception as e:
        shutil.rmtree(work, ignore_errors=True)
        return [{"pattern_id": f"{spec.name}_L{r:06d}", "mp_id": mp_id, "row": r,
                 "status": f"error: setup: {type(e).__name__}: {e}"[:400]} for r in todo]
    for r in todo:
        pid = f"{spec.name}_L{r:06d}"
        row = {"pattern_id": pid, "mp_id": mp_id, "row": r}
        t0 = time.time()
        try:
            res = pl.run_one(pid, U[r], seed, r, outdir=work)
            row.update({k: float(x) for k, x in res["values"].items()
                        if isinstance(x, (int, float, np.floating, np.integer)) and not isinstance(x, bool)})
            fails = res["report"].get("fails") or []
            row["status"] = "ok" if not fails else "closure failed: " + "; ".join(map(str, fails))[:300]
            d = os.path.join(work, pid)
            if validate_kg and not fails:
                import subprocess
                p = subprocess.run([sys.executable, "-m", "xrdkg.validate", os.path.join(d, "kg.jsonld")],
                                   capture_output=True, text=True, cwd=ROOT)
                if p.returncode:
                    row["status"] = "SHACL failed: " + (p.stdout + p.stderr).strip().splitlines()[-1][:300]
            if row["status"] == "ok" or keep_failed:
                row.update(pack(out, pid, d))
                tables.append(kg_tables(res["kg"]))
            shutil.rmtree(d, ignore_errors=True)
        except Exception as e:
            row["status"] = f"error: {type(e).__name__}: {e}"[:400]
        row["seconds"] = time.time() - t0
        rows.append(row)
    if tables:
        write_tables(tables, os.path.join(out, "tables", f"{spec.name}_{todo[0]:06d}"))
    shutil.rmtree(work, ignore_errors=True)
    return rows


def write_arrays(out, labels):
    """Stack all passing patterns' noisy and noise-free counts into one arrays.npz."""
    ok = labels[labels["status"] == "ok"].sort_values("pattern_id")
    if ok.empty:
        return
    ys, yt, tth = [], [], None
    for pid in ok["pattern_id"]:
        z = np.load(os.path.join(out, "patterns", f"{pid}.npz"))
        t = np.linspace(float(z["tth_min"]), float(z["tth_max"]), int(z["n_points"]))
        if tth is None:
            tth = t
        ys.append(z["y_noisy_counts"])
        yt.append(z["y_bragg_counts"] + z["y_background_counts"])
    np.savez_compressed(os.path.join(out, "arrays.npz"), tth=tth.astype("<f8"), y_noisy_counts=np.stack(ys),
                        y_true_counts=np.stack(yt), pattern_id=np.array(ok["pattern_id"].tolist()))
    print(f"arrays.npz: {len(ys)} patterns x {len(tth)} points")


README = """# XRDSim dataset {name}

Made by make_dataset.py from recipe {tag} (recipe.json): {n_struct} structures x {n} patterns, the
causes below drawn by a Latin-hypercube design (seed {seed}), every other cause at the corpus's
canonical value. Grid: 2theta {tmin} to {tmax} deg, step {step} ({points} points), simulated on that grid.

Varied: {varied}

* kgs/<pattern>.jsonld.gz: the causal KG of each pattern (XRDSim ontology), as in the corpus.
* patterns/<pattern>.npz: float32 counts (y_bragg_counts, y_background_counts, y_noisy_counts) and
  tth_min, tth_max, n_points, wavelength, noise_seed, norm_factor. tth = linspace(tth_min, tth_max,
  n_points); y_true_counts = y_bragg_counts + y_background_counts.
* labels_*.parquet: one row per pattern: structure, design row, status, and the value of every node
  of the causal model (drawn causes and what follows from them), the regression targets.
* tables/: node and edge tables of the KGs (per reflection and per observed peak), for training
  peak by peak.

Patterns with status other than "ok" failed the pipeline's checks and have no files unless
--keep-failed was given. Rerunning the same recipe gives the same patterns.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recipe")
    ap.add_argument("--out", help="dataset folder (default: the recipe's name)")
    ap.add_argument("--structures", help="a local structures.parquet (default: --release's, else the recipe's URL)")
    ap.add_argument("--release", help="a local corpus release folder (its structures.parquet)")
    ap.add_argument("--instprm", help="custom GSAS-II .instprm instrument parameter file (overrides corpus LaB6 Cu Ka)")
    ap.add_argument("--gonio-radius-mm", type=float, help="goniometer radius in mm (default: 337.0)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--chunk", type=int, default=25, help="patterns per task (one GSAS-II setup per task)")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th task, starting at i (one per cluster job)")
    ap.add_argument("--arrays", action="store_true", help="also write arrays.npz (all patterns in one array)")
    ap.add_argument("--validate", action="store_true", help="SHACL-validate every KG (slower)")
    ap.add_argument("--keep-failed", action="store_true", help="keep the files of patterns that fail a check")
    ap.add_argument("--allow-outside-limits", action="store_true")
    ap.add_argument("--no-signature-gate", action="store_true",
                    help="skip the type-signature gate (only if it rejects patterns you have checked)")
    ap.add_argument("--dry-run", action="store_true", help="validate, write the specs, print the first draws; no GSAS-II")
    a = ap.parse_args()

    recipe = json.load(open(a.recipe))
    r_ins = recipe.get("instrument") or {}
    instprm = a.instprm or r_ins.get("instprm")
    gonio_r = a.gonio_radius_mm if a.gonio_radius_mm is not None else r_ins.get("gonio_radius_mm")
    if instprm:
        instprm = os.path.abspath(instprm)
        if not os.path.isfile(instprm):
            raise SystemExit(f"--instprm file not found: {instprm}")
    rng = load_ranges()
    bad = validate(recipe, rng, a.allow_outside_limits, custom_instprm=bool(instprm))
    if bad:
        raise SystemExit("recipe problems:\n  " + "\n  ".join(bad))
    tag, ids = recipe_digest(recipe, instprm=instprm, gonio_radius_mm=gonio_r), list(dict.fromkeys(recipe["structures"]))
    n, seed = int(recipe["patterns_per_structure"]), int(recipe.get("seed", 0))
    out = os.path.abspath(a.out or recipe.get("name") or f"xrdsim_dataset_{tag}")
    for sub in ("kgs", "patterns", "_specs"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    with open(os.path.join(out, "recipe.json"), "w") as f:
        json.dump(recipe, f, indent=1)
    path = a.structures or (os.path.join(a.release, "structures.parquet") if a.release else None)
    st = structures(recipe, ids, path)

    if instprm:
        ip_vals = _read_instprm(instprm)
        lam = ip_vals.get("Lam1", ip_vals.get("Lam"))
        print(f"  custom instrument: {instprm}" + (f" (gonio_radius={gonio_r} mm)" if gonio_r is not None else ""))
        if lam is not None and abs(lam - 1.540593) > 0.01:
            print(f"  note: wavelength is {lam:.5f} A (corpus transparency nodes in structures.parquet were precomputed for Cu Ka 1.54059 A)")

    specs, varied = {}, {}
    for k in ids:
        specs[k], varied[k] = material_spec(k, *st[k], recipe, os.path.join(out, "_specs"),
                                            instprm=instprm, gonio_radius_mm=gonio_r)
    print(f"recipe {tag}: {len(ids)} structures x {n} patterns = {len(ids) * n} patterns -> {out}")
    print("  varied: " + (", ".join(f"{v['node']} {v['dist']} {[round(x, 6) for x in v['range']]}"
                                    for v in varied[ids[0]]) or "nothing (every pattern is the canonical one)")
          + (f"  ({ids[0]})" if len(ids) > 1 else ""))

    if a.dry_run:
        from xrdkg import spec as SP
        from xrdkg.pipeline import config_seed
        from xrdkg.prior import latin_hypercube
        for k in ids[:3]:
            sp = SP.load(specs[k], root=ROOT)
            pr = sp.prior()
            U = latin_hypercube(n, pr.n_dims, config_seed(seed, sp.name))
            names = [v["node"] for v in varied[k]] or [nm for nm in pr.nodes if pr.nodes[nm].kind == "fixed"][:4]
            print(f"  {sp.name}: {pr.n_dims} drawn dimensions; first rows:")
            for r in range(min(3, n)):
                vals, _ = pr.forward(U[r])
                print("    row", r, ", ".join(f"{nm}={vals[nm]:.6g}" for nm in names))
        print(f"dry run: specs in {out}/_specs/specs; nothing simulated")
        return 0

    try:
        from xrdkg.gsas import version
        print(f"  GSAS-II {version()} (the corpus used 5775; builds newer than 5823 differ for non-centrosymmetric "
              "structures)")
    except Exception as e:
        raise SystemExit(f"GSAS-II not found ({e}): set GSASII_PATH (README.md)")

    # Split (structure, row-range) work into fixed-size chunks and stride across shards.
    tasks = [(specs[k], k, r0, min(r0 + a.chunk, n), n, seed, out, not a.no_signature_gate, a.validate, a.keep_failed)
             for k in ids for r0 in range(0, n, a.chunk)]
    i, m = map(int, a.shard.split("/"))
    tasks = tasks[i::m]
    shard_tag = "0" if m == 1 else f"{i}of{m}"
    t0, rows = time.time(), []
    import multiprocessing as mp
    with mp.Pool(a.workers) as pool:
        for k, res in enumerate(pool.imap_unordered(run_task, tasks), 1):
            rows += res
            done = sum(r["status"] == "ok" for r in rows)
            print(f"  {k}/{len(tasks)} tasks, {len(rows)} patterns this run ({done} ok), {time.time() - t0:.0f} s", flush=True)

    # Merge new rows into this shard's label parquet, replacing any retried pattern IDs.
    import pandas as pd
    lab_path = os.path.join(out, f"labels_{shard_tag}.parquet")
    old = pd.read_parquet(lab_path) if os.path.exists(lab_path) else None
    new = pd.DataFrame(rows)
    labels = new if old is None else pd.concat([old[~old["pattern_id"].isin(new.get("pattern_id", []))], new])
    if not labels.empty:
        labels.sort_values("pattern_id").to_parquet(lab_path, index=False)
    nbad = int((new["status"] != "ok").sum()) if len(new) else 0
    try:
        os.rmdir(os.path.join(out, "_work"))                # empty once every task has cleaned up
    except OSError:
        pass
    with open(os.path.join(out, "README.md"), "w") as f:
        g = recipe["grid"]
        f.write(README.format(name=recipe.get("name", tag), tag=tag, n_struct=len(ids), n=n, seed=seed,
                              tmin=g["tth_min"], tmax=g["tth_max"], step=g["tth_step"],
                              points=int(round((g["tth_max"] - g["tth_min"]) / g["tth_step"])) + 1,
                              varied=", ".join(f"{v['node']} ({v['dist']} {v['range']})" for v in varied[ids[0]])
                              or "nothing"))
    if a.arrays and m == 1 and not labels.empty:
        write_arrays(out, labels)
    print(f"done: {len(new)} patterns run, {nbad} not ok, {time.time() - t0:.0f} s -> {out}")
    if nbad:
        print("  not ok:", new.loc[new["status"] != "ok", ["pattern_id", "status"]].head(5).to_string(index=False))
    return 1 if nbad else 0


if __name__ == "__main__":
    sys.exit(main())
