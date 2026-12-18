#!/usr/bin/env python3
"""Build the canonical-state Materials Project corpus: one pattern + KG per CIF.

Examples:
    python corpus_mp.py --cifs corpus/cifs --out corpus/kgs
    python corpus_mp.py --cifs corpus/cifs --out corpus/kgs --only mp-149,mp-2534
    python corpus_mp.py --cifs corpus/cifs --out corpus/kgs --shard 0/8 --tag s0

Stages run for each <id>.cif in --cifs:
  spec   mp_spec.py: ITA-standardize the structure, verify GSAS-II round-trip
         expansion, and write specs/mp/<id>_B.yaml.
  run    run.py --mode canonical: simulate the pattern in GSAS-II and emit the
         causal KG (running closure checks and the type-signature gate).
  check  SHACL-validate the KG (xrdkg.validate), then pack outputs atomically
         into <out>/packed/kgs/<id>.jsonld.gz and <out>/packed/patterns/<id>.npz
         (float32 counts) and clean up scratch directories.

Failed structures keep only their failure reason in manifest_<tag>.json (which
also records SHA-256 checksums for all packed outputs). Exits 0 only if every
structure in the shard passes.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
STEP_TIMEOUT = None      # set from --step-timeout in main()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sh(cmd, log, timeout=None):
    """Run one subprocess step from the repo root.

    Only records full stdout/stderr to the shard log when a step fails so
    large corpus runs do not accumulate multi-gigabyte logs. Timeouts return
    exit code 124.
    """
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=timeout)
        rc, out = r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        rc, out = 124, out + f"\nTimeoutError: step exceeded {timeout} s"
    with open(log, "a") as f:
        f.write("$ " + " ".join(cmd) + "\n" + (out + "\n" if rc else ""))
    return rc, out


def pack(out, k, kg_path):
    """Pack one validated KG and pattern atomically, then remove its working dir.

    Writes both outputs to temporary `.part` files before `os.replace` so an
    interrupted job never leaves truncated artifacts. Gzip uses `mtime=0` for
    byte-reproducible archives; the SHA-256 of the uncompressed JSON-LD is
    stored in the manifest. Derived pattern arrays are omitted to save space:
        tth            = np.linspace(tth_min, tth_max, n_points)
        y_true_counts  = y_bragg_counts + y_background_counts
        *_norm         = norm_factor * <counts array>
    """
    import gzip
    import numpy as np
    kdir, pdir = os.path.join(out, "packed", "kgs"), os.path.join(out, "packed", "patterns")
    os.makedirs(kdir, exist_ok=True)
    os.makedirs(pdir, exist_ok=True)
    raw = open(kg_path, "rb").read()
    kg_gz = os.path.join(kdir, f"{k}.jsonld.gz")
    with open(kg_gz + ".part", "wb") as f:
        with gzip.GzipFile(fileobj=f, mode="wb", compresslevel=9, mtime=0) as z:   # mtime=0: reproducible bytes
            z.write(raw)
    os.replace(kg_gz + ".part", kg_gz)
    z = np.load(os.path.join(os.path.dirname(kg_path), "pattern.npz"))
    tth = z["tth"]
    if np.abs(tth - np.linspace(tth[0], tth[-1], len(tth))).max() > 1e-9:
        raise RuntimeError("2theta grid is not uniform: cannot store it as (min, max, n)")
    pat = os.path.join(pdir, f"{k}.npz")
    np.savez_compressed(pat + ".part.npz", tth_min=float(tth[0]), tth_max=float(tth[-1]), n_points=len(tth),
                        y_bragg_counts=z["y_bragg_counts"].astype("<f4"),
                        y_background_counts=z["y_background_counts"].astype("<f4"),
                        y_noisy_counts=z["y_noisy_counts"].astype("<f4"),
                        wavelength=z["wavelength"], noise_seed=z["noise_seed"], norm_factor=z["norm_factor"])
    os.replace(pat + ".part.npz", pat)
    info = {"kg": os.path.relpath(kg_gz, out), "pattern": os.path.relpath(pat, out),
            "kg_sha256": hashlib.sha256(raw).hexdigest(), "kg_gz_bytes": os.path.getsize(kg_gz),
            "pattern_bytes": os.path.getsize(pat), "pattern_sha256": sha(pat)}
    shutil.rmtree(os.path.join(out, f"{k}_B"), ignore_errors=True)
    return info


def main():
    global STEP_TIMEOUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifs", required=True, help="directory of <id>.cif files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", help="comma-separated ids: process exactly these (no directory scan)")
    ap.add_argument("--shard", default="0/1", help="i/n: this run takes ids i, i+n, i+2n, ...")
    ap.add_argument("--stage", default="all", choices=["all", "spec", "run", "check"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", help="name of this run's log and manifest (default shard_i_of_n); "
                                  "concurrent runs writing to one --out need distinct tags")
    ap.add_argument("--no-pack", action="store_true", help="keep the full working files instead of packing")
    ap.add_argument("--keep-gsas", action="store_true", help="keep each structure's GSAS-II project files")
    ap.add_argument("--step-timeout", type=int, default=0,
                    help="seconds one step of one structure may take before it is recorded as failed (0 = no limit)")
    a = ap.parse_args()
    a.out, a.cifs = os.path.abspath(a.out), os.path.abspath(a.cifs)   # subprocesses run with cwd=ROOT
    STEP_TIMEOUT = a.step_timeout or None

    if a.only:
        ids = [k for k in a.only.split(",") if k]
        missing = [k for k in ids if not os.path.exists(os.path.join(a.cifs, k + ".cif"))]
        if missing:
            raise SystemExit(f"no CIF for {missing[:5]} in {a.cifs}")
    else:
        ids = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(a.cifs, "*.cif")))
        if not ids:
            raise SystemExit(f"no .cif files in {a.cifs}")
    # Deterministic strided sharding balances runtime across workers regardless of ID ordering.
    i, n = map(int, a.shard.split("/"))
    ids = ids[i::n]
    os.makedirs(a.out, exist_ok=True)
    tag = a.tag or f"shard_{i}_of_{n}"
    log = os.path.join(a.out, f"{tag}.log")
    status = {k: {"spec": None, "run": None, "check": None} for k in ids}
    t0 = time.time()
    print(f"shard {i}/{n}: {len(ids)} ids", flush=True)

    if a.stage in ("all", "spec"):
        for k in ids:
            rc, out = sh([PY, "mp_spec.py", "--cif", os.path.join(a.cifs, k + ".cif"), "--id", k,
                          "--provenance", f"Materials Project {k}"], log, STEP_TIMEOUT)
            status[k]["spec"] = "ok" if rc == 0 else "FAIL: " + out.strip().splitlines()[-1][:160]
            print(f"  spec {k}: {status[k]['spec']}", flush=True)

    if a.stage in ("all", "run"):
        for k in ids:
            if status[k]["spec"] not in (None, "ok"):
                continue
            spec = os.path.join("specs", "mp", f"{k}_B.yaml")
            rc, out = sh([PY, "run.py", spec, "--mode", "canonical", "--out", a.out, "--seed", str(a.seed)], log,
                         STEP_TIMEOUT)
            status[k]["run"] = "ok" if rc == 0 else "FAIL: " + out.strip().splitlines()[-1][:160]
            if rc and not a.no_pack:
                shutil.rmtree(os.path.join(a.out, f"{k}_B"), ignore_errors=True)
            elif not a.keep_gsas:      # GSAS-II project files are scratch; the spec rebuilds them
                shutil.rmtree(os.path.join(a.out, f"{k}_B", "_gsas"), ignore_errors=True)
            print(f"  run  {k}: {status[k]['run']}", flush=True)

    if a.stage in ("all", "check"):
        manifest = {}
        for k in ids:
            if status[k]["run"] not in (None, "ok") or status[k]["spec"] not in (None, "ok"):
                continue
            kgs = glob.glob(os.path.join(a.out, f"{k}_B", "*", "kg.jsonld"))
            if len(kgs) != 1 or not os.path.exists(os.path.join(os.path.dirname(kgs[0]), "pattern.npz")):
                status[k]["check"] = f"FAIL: expected exactly one KG + pattern.npz, found {len(kgs)}"
                print(f"  check {k}: {status[k]['check']}", flush=True)
                continue
            kg = kgs[0]
            rc, out = sh([PY, "-m", "xrdkg.validate", kg], log, STEP_TIMEOUT)
            m = re.search(r"\((\d+) triples", out)
            n_tr = int(m.group(1)) if m else -1
            problem = (f"SHACL timed out after {STEP_TIMEOUT} s" if rc == 124 else
                       "SHACL: " + next((l for l in out.splitlines() if l.startswith("FAIL")), out.strip()[-120:])[:120]
                       if rc else "0 triples" if n_tr == 0 else None)
            status[k]["check"] = "ok" if not problem else "FAIL: " + problem
            if a.no_pack:
                d = os.path.dirname(kg)
                manifest[k] = {"kg": os.path.relpath(kg, a.out), "kg_sha256": sha(kg),
                               "pattern_sha256": sha(os.path.join(d, "pattern.npz"))}
            elif problem:
                shutil.rmtree(os.path.join(a.out, f"{k}_B"), ignore_errors=True)
            else:
                try:
                    manifest[k] = pack(a.out, k, kg)
                except Exception as e:
                    status[k]["check"] = f"FAIL: packing: {type(e).__name__}: {e}"[:200]
            if k in manifest:
                manifest[k].update(triples=n_tr, spec_sha256=sha(os.path.join(ROOT, "specs", "mp", f"{k}_B.yaml")))
            print(f"  check {k}: {status[k]['check']}  ({n_tr} triples)", flush=True)
        sys.path.insert(0, ROOT)
        try:
            from xrdkg.gsas import version
            gv = version()
        except Exception:
            gv = "unknown"
        json.dump({"gsas_version": gv, "seed": a.seed, "shard": a.shard, "patterns": manifest, "status": status},
                  open(os.path.join(a.out, f"manifest_{tag}.json"), "w"), indent=1)

    bad = {k: s for k, s in status.items() if any(x and x != "ok" for x in s.values())}
    print(f"\nshard {i}/{n}: {len(ids)} ids, {len(bad)} failed, {time.time() - t0:.0f} s")
    for k, s in bad.items():
        print("  FAILED", k, {x: y for x, y in s.items() if y and y != "ok"})
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
