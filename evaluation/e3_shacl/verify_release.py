#!/usr/bin/env python3
"""E3: verify byte-for-byte SHA-256 integrity of every released KG and pattern file.

    python evaluation/e3_shacl/verify_release.py --release /path/to/release --workers 38

During corpus generation, each KG passed closures, the OWL type-signature gate, and
SHACL before being written, and manifest.parquet recorded the SHA-256 digest of both
the uncompressed JSON-LD text and the pattern .npz archive. Recomputing both hashes
across the entire release proves that the released files match the exact artifacts
that passed generation-time validation.

Writes evaluation/results/e3/release_checksums.json.
"""
import argparse
import gzip
import hashlib
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import out_dir, pmap, write_json  # noqa: E402


def _sha(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(1 << 20), b""):
        h.update(b)
    return h.hexdigest()


def one(args):
    """Check the uncompressed KG and raw pattern SHA-256 digests for one manifest row."""
    release, row = args
    r = {"mp_id": row["mp_id"]}
    for key, opener in (("kg", gzip.open), ("pattern", open)):
        p = os.path.join(release, row[key])
        if not os.path.exists(p):
            r[key] = "missing"
            continue
        try:
            with opener(p, "rb") as f:
                r[key] = "ok" if _sha(f) == row[f"{key}_sha256"] else "mismatch"
        except Exception as e:
            # Truncated or corrupted gzip/file stream
            r[key] = f"unreadable: {e!r}"[:200]
    return r


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    man = pd.read_parquet(
        os.path.join(a.release, "manifest.parquet"),
        columns=["mp_id", "kg", "kg_sha256", "pattern", "pattern_sha256"],
    )
    t0 = time.time()
    rows = pmap(one, [(a.release, r) for r in man.to_dict("records")], a.workers, "checksum", every=5000)
    bad = [r for r in rows if "_error" in r or r.get("kg") != "ok" or r.get("pattern") != "ok"]
    summ = {
        "n": len(man),
        "kg_ok": sum(r.get("kg") == "ok" for r in rows),
        "pattern_ok": sum(r.get("pattern") == "ok" for r in rows),
        "n_bad": len(bad),
        "bad": bad[:100],
        "wall_seconds": time.time() - t0,
    }
    out = out_dir(a.out, "e3")
    write_json(os.path.join(out, "release_checksums.json"), summ)
    print(
        f"{summ['kg_ok']}/{len(man)} KGs and {summ['pattern_ok']}/{len(man)} patterns match the manifest; "
        f"{len(bad)} bad; {summ['wall_seconds']:.0f} s"
    )
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
