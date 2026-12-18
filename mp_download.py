"""Materials Project REST helper: sample structure IDs and download CIFs.

Uses plain REST calls (requests + pymatgen) instead of mp-api so it runs in
older Python environments (such as GSAS-II's conda env). Requires MP_API_KEY.

Example:
    import os
    from mp_download import draw_ids, download_cifs

    key = os.environ["MP_API_KEY"]
    ids = draw_ids(key, n=100, seed=0, max_sites=40, max_elements=4, stable_only=True)
    download_cifs(key, ids, "corpus/cifs")
"""
import collections
import os
import random

API = "https://api.materialsproject.org/materials/summary/"


def _get(api_key, params, tries=8):
    """Execute one summary API request with exponential backoff.

    Retries on HTTP 429 (rate limit), 5xx server errors, timeouts, and dropped
    connections (wait capped at 300 s) so long downloads survive transient
    outages. Fails fast on permanent 4xx errors (e.g. invalid API key).
    """
    import time
    import requests
    for k in range(tries):
        try:
            r = requests.get(API, params=params, headers={"X-API-KEY": api_key}, timeout=(20, 120))
        except requests.RequestException as e:
            err = f"{type(e).__name__}: {e}"
        else:
            if r.status_code == 200:
                return r.json()["data"]
            if r.status_code not in (429, 500, 502, 503, 504):
                raise SystemExit(f"Materials Project API: HTTP {r.status_code}: {r.text[:300]}")
            err = f"HTTP {r.status_code}"
        wait = min(300, 5 * 2 ** k)
        print(f"  API call failed ({err}); retry {k + 1}/{tries} in {wait} s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"Materials Project API: gave up after {tries} tries ({err})")


def draw_ids(api_key, n, seed, max_sites, max_elements, stable_only):
    """Page through matching Materials Project entries and draw n IDs stratified
    round-robin across space groups so rare space groups are well represented.
    """
    params = {"nsites_min": 1, "nsites_max": max_sites, "nelements_min": 1, "nelements_max": max_elements,
              "_fields": "material_id,symmetry", "_limit": 1000}
    if stable_only:
        params["is_stable"] = "true"
    docs, skip = [], 0
    while True:
        page = _get(api_key, dict(params, _skip=skip))
        docs += page
        if len(page) < 1000:
            break
        skip += 1000
    by_sg = collections.defaultdict(list)
    for d in docs:
        try:
            by_sg[int(d["symmetry"]["number"])].append(str(d["material_id"]))
        except Exception:
            continue
    if not by_sg:
        raise SystemExit("Materials Project returned no structures for these filters")

    # Shuffle within each space group and cycle across groups one draw at a time.
    rng = random.Random(seed)
    for v in by_sg.values():
        rng.shuffle(v)
    groups = sorted(by_sg)
    rng.shuffle(groups)
    chosen = []
    while len(chosen) < n and any(by_sg.values()):
        for g in groups:
            if by_sg[g] and len(chosen) < n:
                chosen.append(by_sg[g].pop())
    print(f"{len(docs)} candidate structures in {len(groups)} space groups; drew {len(chosen)}")
    return sorted(chosen)


def download_cifs(api_key, ids, cif_dir):
    """Fetch structures in batches of 50 and write one CIF per ID.

    Each file is written to `<id>.cif.part` and atomically renamed into place
    so an interrupted download never leaves a partial CIF behind. Any batch
    that still fails after retries is logged and skipped so callers can filter
    out existing files and rerun to fetch only the missing IDs.
    """
    import time
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifWriter
    os.makedirs(cif_dir, exist_ok=True)
    got, failed, t0 = 0, [], time.time()
    for i in range(0, len(ids), 50):
        chunk = ids[i:i + 50]
        try:
            docs = _get(api_key, {"material_ids": ",".join(chunk), "_fields": "material_id,structure", "_limit": 50})
        except RuntimeError as e:
            print(f"  skipped {len(chunk)} structures: {e}", flush=True)
            failed += chunk
            continue
        for d in docs:
            path = os.path.join(cif_dir, str(d["material_id"]) + ".cif")
            CifWriter(Structure.from_dict(d["structure"])).write_file(path + ".part")
            os.replace(path + ".part", path)
            got += 1
        if (i // 50) % 20 == 0 or i + 50 >= len(ids):
            print(f"  {min(i + 50, len(ids))}/{len(ids)} requested, {got} written, {time.time() - t0:.0f} s",
                  flush=True)
    print(f"downloaded {got} of {len(ids)} structures -> {cif_dir}" +
          (f" ({len(failed)} skipped after retries: rerun to fetch them)" if failed else ""), flush=True)
