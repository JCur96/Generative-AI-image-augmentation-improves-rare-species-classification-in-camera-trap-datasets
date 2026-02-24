#!/usr/bin/env python3
"""
iNaturalist quick downloader:
- Fetch N observations with arbitrary filters
- Save metadata to CSV/JSON (with image URLs)
- Optionally download images

Examples:
  # 1) Get 100 fox observations in the UK to CSV
  python inat_fetch.py --n 100 --meta csv --out foxes.csv \
      --param taxon_id=42051 --param place_id=6853 --param quality_grade=research

  # 2) Same, but JSON
  python inat_fetch.py --n 100 --meta json --out foxes.json \
      --param taxon_id=42051 --param place_id=6853

  # 3) Download images only (original size where possible)
  python inat_fetch.py --n 200 --images --dest ./inat_images \
      --param taxon_id=42051 --param photos=true

  # 4) Both metadata + images
  python inat_fetch.py --n 300 --meta csv --out obs.csv --images --dest ./imgs \
      --param taxon_id=42051 --param d1=2024-01-01 --param d2=2024-12-31
"""

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import requests

BASE_URL = "https://api.inaturalist.org/v1/observations"
MAX_PER_PAGE = 200
USER_AGENT = "inat-quick-dl/1.0 (+https://www.inaturalist.org)"


def parse_params(param_kvs: List[str]) -> Dict[str, str]:
    """Parse --param key=value pairs into a dict, with minimal type coercion."""
    out: Dict[str, str] = {}
    for kv in param_kvs or []:
        if "=" not in kv:
            raise ValueError(f"--param must be key=value, got: {kv}")
        k, v = kv.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def request_json(url: str, params: Dict[str, str], max_retries: int = 5, timeout: int = 30):
    """GET JSON with simple retry/backoff on 429/5xx."""
    backoff = 1.0
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(max_retries):
        r = requests.get(url, params=params, timeout=timeout, headers=headers)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)
            continue
        # Hard failure
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    raise RuntimeError(f"Failed after {max_retries} retries (last status: {r.status_code})")


def normalize_photo_url(url: str) -> str:
    """
    iNat photo URLs often include a size placeholder like 'square', 'small', 'medium', 'large', 'original'.
    We try to upgrade to 'original' when present; if not, return as-is.
    """
    if not url:
        return url
    return re.sub(r"/(square|small|medium|large)\.", r"/original.", url)


def extract_record(obs: dict) -> dict:
    """Flatten a few handy fields and collect image URLs."""
    coords = None
    geo = obs.get("geojson") or {}   # if None, becomes {}
    if isinstance(geo, dict) and geo.get("coordinates"):
    # print(obs)
    # if obs.get("geojson", {}).get("coordinates"):
        # [lon, lat]
        # coords = obs["geojson"]["coordinates"]
        coords = geo["coordinates"]
    elif obs.get("location"):
        try:
            lat, lon = map(float, obs["location"].split(","))
            coords = [lon, lat]
        except Exception:
            coords = None

    photos = obs.get("photos", []) or []
    photo_urls = [normalize_photo_url(p.get("url", "")) for p in photos if p.get("url")]

    taxon = obs.get("taxon") or {}
    rec = {
        "observation_id": obs.get("id"),
        "uuid": obs.get("uuid"),
        "observed_on": obs.get("observed_on"),
        "time_observed_at": obs.get("time_observed_at"),
        "created_at": obs.get("created_at"),
        "updated_at": obs.get("updated_at"),
        "quality_grade": obs.get("quality_grade"),
        "captive_cultivated": obs.get("captive_cultivated"),
        "user_login": (obs.get("user") or {}).get("login"),
        "taxon_id": taxon.get("id"),
        "taxon_name": taxon.get("name"),
        "taxon_rank": taxon.get("rank"),
        "iconic_taxon_name": taxon.get("iconic_taxon_name"),
        "latitude": coords[1] if coords else None,
        "longitude": coords[0] if coords else None,
        "place_guess": obs.get("place_guess"),
        "image_urls": ";".join(photo_urls),
        "num_images": len(photo_urls),
    }
    return rec


def fetch_observations(n: int, params: Dict[str, str]) -> List[dict]:
    """Fetch up to N observations with given params (paged)."""
    results: List[dict] = []
    page = int(params.get("page", 1))
    per_page = min(int(params.get("per_page", MAX_PER_PAGE)), MAX_PER_PAGE)

    # Ensure we always request photos if the user plans to download images later
    # (we won't force it, but it's useful to remind: user can pass --param photos=true)
    while len(results) < n:
        page_params = dict(params)
        page_params.update({"page": page, "per_page": per_page})
        payload = request_json(BASE_URL, page_params)
        batch = payload.get("results", []) or []
        if not batch:
            break
        results.extend(batch)
        page += 1
    return results[:n]


def write_csv(path: Path, rows: Iterable[dict]):
    fieldnames = [
        "observation_id", "uuid", "observed_on", "time_observed_at", "created_at",
        "updated_at", "quality_grade", "captive_cultivated", "user_login",
        "taxon_id", "taxon_name", "taxon_rank", "iconic_taxon_name",
        "latitude", "longitude", "place_guess", "image_urls", "num_images",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_json(path: Path, objs: List[dict]):
    with path.open("w", encoding="utf-8") as f:
        json.dump(objs, f, ensure_ascii=False, indent=2)


def download_one(url: str, dest_dir: Path, prefix: str = "") -> Tuple[str, bool, str]:
    """Download one image, returning (filename, ok, error)."""
    try:
        os.makedirs(dest_dir, exist_ok=True)
        # Derive a filename from URL
        name = url.split("/")[-1]
        if "?" in name:
            name = name.split("?", 1)[0]
        if prefix:
            name = f"{prefix}_{name}"
        target = dest_dir / name

        if target.exists():
            return (str(target), True, "exists")

        with requests.get(url, stream=True, timeout=60, headers={"User-Agent": USER_AGENT}) as r:
            r.raise_for_status()
            with open(target, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 14):
                    if chunk:
                        f.write(chunk)
        return (str(target), True, "")
    except Exception as e:
        return ("", False, str(e))


def download_images(records: List[dict], dest_dir: Path, max_workers: int = 8) -> Tuple[int, int]:
    """Download all images referenced by records. Returns (ok, fail) counts."""
    tasks = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for rec in records:
            obs_id = rec.get("observation_id")
            urls = [u for u in (rec.get("image_urls") or "").split(";") if u]
            for i, u in enumerate(urls):
                prefix = f"obs{obs_id}_p{i+1}"
                tasks.append(ex.submit(download_one, u, dest_dir, prefix))
        ok = 0
        fail = 0
        for fut in as_completed(tasks):
            _, success, _ = fut.result()
            ok += 1 if success else 0
            fail += 0 if success else 1
    return ok, fail


def main():
    ap = argparse.ArgumentParser(description="Quick iNaturalist fetcher")
    ap.add_argument("--n", type=int, required=True, help="Number of observations to fetch")
    ap.add_argument("--param", action="append", default=[], help="API param as key=value (repeatable)")
    ap.add_argument("--meta", choices=["csv", "json"], help="Write metadata to CSV or JSON")
    ap.add_argument("--out", help="Path to metadata output file")
    ap.add_argument("--images", action="store_true", help="Download images referenced by observations")
    ap.add_argument("--dest", help="Destination directory for images")
    ap.add_argument("--threads", type=int, default=8, help="Max parallel downloads for images")
    args = ap.parse_args()

    if args.meta and not args.out:
        ap.error("--out is required when --meta is used")
    if args.images and not args.dest:
        ap.error("--dest is required when --images is used")

    params = parse_params(args.param)

    # Sensible defaults
    params.setdefault("per_page", str(MAX_PER_PAGE))
    params.setdefault("order_by", "created_at")
    params.setdefault("order", "desc")

    # Fetch
    print(f"Fetching up to {args.n} observations...", file=sys.stderr)
    obs = fetch_observations(args.n, params)
    print(f"Fetched {len(obs)} observations", file=sys.stderr)

    # Normalize for output
    records = [extract_record(o) for o in obs]

    # Metadata output
    if args.meta:
        out_path = Path(args.out)
        if args.meta == "csv":
            write_csv(out_path, records)
        else:
            write_json(out_path, records)
        print(f"Wrote metadata to {out_path}", file=sys.stderr)

    # Image download
    if args.images:
        dest_dir = Path(args.dest)
        ok, fail = download_images(records, dest_dir, args.threads)
        print(f"Downloaded images: {ok} ok, {fail} failed", file=sys.stderr)

    # Helpful final hint
    if not any([args.meta, args.images]):
        print(
            "Tip: Use --meta csv --out file.csv to save metadata, "
            "or --images --dest ./imgs to download images.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
