"""
STEP 3: SELECT PHOTOS (3a) AND DOWNLOAD THEM (3b)

Usage (run from the folder dataset/):
    python build_dataset.py select                                               # 3a: select photos, no download
    python build_dataset.py select --species "Cygnus olor" "Botaurus minutus"    # only these species (quick test)
    python build_dataset.py download                                             # 3b: download photos

Needs: pip install pillow requests pandas

download needs the environment variable OBSERVER_SALT (secret text used for pseudonymising observers).
PowerShell: $env:OBSERVER_SALT = "your secret text"   (use the same text every time)

3a select:
    Input:
        photo_counts.csv
    Output:
        selection.csv
    Rules:
        - one photo per observation (the first photo with an allowed licence)
        - licences allowed: CC0, CC BY, CC BY-NC (checked on the photo itself)
        - at most --max-per-observer photos (default 10) per observer within a species
        - European photos are taken first, then the rest of the world
        - up to --per-species photos (default 300) per species
        - random result pages (seed 42)

3b download:
    Input:
        selection.csv
    Output:
        images/<species>/<observation>_<photo>.jpg      (longest side max 512px by default, override with --max-side;
                                                         JPEG quality 90)
        dataset_metadata.csv   (observers pseudonymised, no author names)
        attribution.csv        (author names and licences, needed to credit the photos; do not publish)
        download_failed.csv    (only if some photos could not be downloaded)

Both stages can be interrupted and started again; finished work is kept.
GBIF does not allow paging beyond ~100 000 records, so for very common species
the random result pages are taken from the first 100 000 records of the result list.
"""
import argparse
import hashlib
import io
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

# GBIF occurrence search configuration.
OCCURRENCE_URL = "https://api.gbif.org/v1/occurrence/search"
INAT_DATASET_KEY = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"
COL_CHECKLIST_KEY = "7ddf754f-d193-4cc9-b351-99906754a03b"

# Pagination and photo selection parameters.
PAGE_SIZE = 50
MAX_OFFSET = 99_000
MAX_PAGES_PER_PASS = 60
SEED = 42
DEFAULT_PER_SPECIES = 300

# Secret used for observer pseudonymisation.
OBSERVER_SALT = os.environ.get("OBSERVER_SALT")

# Output file and image directory.
SELECTION_FILE = "selection.csv"
IMAGE_DIR = "images"

# Photo licences accepted for dataset construction.
ALLOWED_LICENCES = {
    "publicdomain/zero": "CC0",
    "licenses/by": "CC BY",
    "licenses/by-nc": "CC BY-NC",
}

# Extract supported licence types from Creative Commons URLs.
LICENCE_PATTERN = re.compile(r"creativecommons\.org/(publicdomain/zero|licenses/by-nc|licenses/by)/")


# =============================== SELECT ===============================


def get_page(session, col_key: str, offset: int, limit: int, extra: dict, retries: int = 5) -> dict:
    """
    Retrieve a page of iNaturalist observations containing still images
    for a given species using the GBIF occurrence search API.
    Retry failed requests using exponential backoff.
    Return an empty result if all attempts fail.
    """
    # Combine common search filters with pagination and additional query parameters.
    params = {"datasetKey": INAT_DATASET_KEY, "mediaType": "StillImage",
              "taxonKey": col_key, "checklistKey": COL_CHECKLIST_KEY,
              "limit": limit, "offset": offset, **extra}

    for attempt in range(retries):
        try:
            response = session.get(OCCURRENCE_URL, params=params, timeout=60)
            response.raise_for_status()
            return response.json()
        except Exception:
            if attempt == retries - 1:
                return {"count": 0, "results": []}
            time.sleep(2 ** attempt)


def licence_name(url: str):
    match = LICENCE_PATTERN.search(url or "")
    return ALLOWED_LICENCES[match.group(1)] if match else None


def pick_photo(record: dict):
    """First still image of an observation that has an allowed licence."""
    for media in record.get("media", []):
        name = licence_name(media.get("license"))
        if media.get("type") == "StillImage" and media.get("identifier") and name:
            return media, name
    return None, None


def fill_species(session, species: pd.Series, extra: dict, chosen: list,
                 per_species: int, max_per_observer: int, rng: random.Random) -> None:
    """Add photos to `chosen` from random result pages until the target is reached."""
    total = get_page(session, species["col_key"], 0, 1, extra).get("count", 0)
    offsets = list(range(0, min(total, MAX_OFFSET + PAGE_SIZE), PAGE_SIZE))
    rng.shuffle(offsets)

    seen = {row["gbif_id"] for row in chosen}
    per_observer = {}
    for row in chosen:
        per_observer[row["observer"]] = per_observer.get(row["observer"], 0) + 1

    for offset in offsets[:MAX_PAGES_PER_PASS]:
        if len(chosen) >= per_species:
            return
        page = get_page(session, species["col_key"], offset, PAGE_SIZE, extra)
        for record in page.get("results", []):
            if len(chosen) >= per_species:
                return
            gbif_id = record.get("key")
            observer = record.get("recordedBy") or "unknown"
            media, licence = pick_photo(record)
            if gbif_id in seen or media is None or per_observer.get(observer, 0) >= max_per_observer:
                continue
            seen.add(gbif_id)
            per_observer[observer] = per_observer.get(observer, 0) + 1
            chosen.append({
                "col_key": species["col_key"], "latin_name": species["latin_name"],
                "polish_name": species["polish_name"], "tier": species["tier"],
                "gbif_id": gbif_id, "occurrence_id": record.get("occurrenceID"),
                "observer": observer, "country": record.get("countryCode"),
                "continent": record.get("continent"), "event_date": record.get("eventDate"),
                "latitude": record.get("decimalLatitude"), "longitude": record.get("decimalLongitude"),
                "photo_url": media["identifier"], "licence": licence,
                "creator": media.get("creator"),
            })
        time.sleep(0.2)  # be polite to the API


def select_photos(args) -> None:
    counts = pd.read_csv(args.input, dtype={"col_key": str})
    counts = counts[counts["n_all"] > 0]
    if args.species:
        counts = counts[counts["latin_name"].isin(args.species)]

    # Photos chosen earlier are kept. Column "target" = the limit that was used for the species,
    # so that a species which has fewer photos than the limit (not enough observations)
    # is not searched again with the same limit, but is topped up when the limit is raised.
    done = pd.DataFrame()
    if os.path.exists(SELECTION_FILE):
        done = pd.read_csv(SELECTION_FILE, dtype={"col_key": str})
    if len(done):
        if "target" not in done.columns:
            done["target"] = DEFAULT_PER_SPECIES
        done["target"] = done["target"].fillna(DEFAULT_PER_SPECIES).astype(int)
    rows_by_species = {}
    for row in (done.to_dict("records") if len(done) else []):
        rows_by_species.setdefault(row["col_key"], []).append(row)

    def needs_work(key: str) -> bool:
        existing = rows_by_species.get(key, [])
        if not existing:
            return True
        return len(existing) < args.per_species and existing[0]["target"] < args.per_species

    todo = [species for _, species in counts.iterrows() if needs_work(species["col_key"])]
    print(f"Species to process: {len(todo)} (already complete for this limit: {len(counts) - len(todo)})")

    session = requests.Session()
    session.headers["User-Agent"] = "bachelor-thesis-bird-species-script"

    for i, species in enumerate(todo, 1):
        key = species["col_key"]
        chosen = rows_by_species.get(key, [])
        before = len(chosen)
        # same seed as in the first run for a new species; a different one when topping up,
        # so that other result pages are visited
        rng = random.Random(f"{SEED}-{key}" if before == 0 else f"{SEED}-{key}-{before}")
        # pass 1: Europe, pass 2: the whole world (already chosen observations are skipped)
        fill_species(session, species, {"continent": "EUROPE"}, chosen,
                     args.per_species, args.max_per_observer, rng)
        fill_species(session, species, {}, chosen,
                     args.per_species, args.max_per_observer, rng)
        for row in chosen:
            row["target"] = args.per_species
        rows_by_species[key] = chosen
        all_rows = [row for rows in rows_by_species.values() for row in rows]
        pd.DataFrame(all_rows).to_csv(SELECTION_FILE, index=False, encoding="utf-8-sig")
        print(f"  {i}/{len(todo)} {species['latin_name']}: {len(chosen)} photos (+{len(chosen) - before})")

    all_rows = [row for rows in rows_by_species.values() for row in rows]
    if all_rows:
        print_selection_summary(pd.DataFrame(all_rows), args.per_species)


def print_selection_summary(selection: pd.DataFrame, per_species: int) -> None:
    summary = selection.groupby("latin_name").agg(
        photos=("photo_url", "size"),
        observers=("observer", "nunique"),
        europe=("continent", lambda s: int((s == "EUROPE").sum())),
        poland=("country", lambda s: int((s == "PL").sum())),
    )
    short = summary[summary["photos"] < per_species].sort_values("photos")
    print(f"\nSpecies: {len(summary)}   photos: {len(selection)}   "
          f"from Europe: {(selection['continent'] == 'EUROPE').mean():.0%}   "
          f"from Poland: {(selection['country'] == 'PL').mean():.1%}")
    print(f"Species with fewer than {per_species} photos: {len(short)}")
    print(short.head(40).to_string())
    print("\nLicences:", selection["licence"].value_counts().to_dict())
    print(f"Saved: {SELECTION_FILE}")


# =============================== DOWNLOAD ===============================


def photo_id(url: str) -> str:
    match = re.search(r"/photos/(\d+)/", url)
    return match.group(1) if match else hashlib.sha1(url.encode()).hexdigest()[:12]


def candidate_urls(url: str, size: str) -> list:
    """Smaller version first (same extension as the original), original as fallback."""
    if size == "original":
        return [url]
    return [re.sub(r"/original\.", f"/{size}.", url), url]


def species_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def download_one(row: dict, size: str, max_side: int, session) -> tuple:
    from PIL import Image

    folder = os.path.join(IMAGE_DIR, species_slug(row["latin_name"]))
    path = os.path.join(folder, f"{row['gbif_id']}_{photo_id(row['photo_url'])}.jpg")
    if os.path.exists(path):
        return path, None
    os.makedirs(folder, exist_ok=True)

    error = "no candidate url"
    for url in candidate_urls(row["photo_url"], size):
        for attempt in range(3):
            try:
                response = session.get(url, timeout=60)
                if response.status_code in (403, 404):
                    error = f"HTTP {response.status_code}"
                    break  # try the next candidate
                response.raise_for_status()
                image = Image.open(io.BytesIO(response.content)).convert("RGB")
                image.thumbnail((max_side, max_side))
                image.save(path, "JPEG", quality=90)
                return path, None
            except Exception as e:
                error = type(e).__name__
                time.sleep(2 ** attempt)
    return None, error


def download_photos(args) -> None:
    if not OBSERVER_SALT:
        raise SystemExit("Set the OBSERVER_SALT environment variable first.")

    selection = pd.read_csv(SELECTION_FILE, dtype={"col_key": str})
    if args.species:
        selection = selection[selection["latin_name"].isin(args.species)]
    rows = selection.to_dict("records")
    print(f"Photos to download: {len(rows)}")

    session = requests.Session()
    session.headers["User-Agent"] = "bachelor-thesis-bird-species-script"
    paths, failed = {}, []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download_one, r, args.size, args.max_side, session) for r in rows]
        for i, (row, future) in enumerate(zip(rows, futures), 1):
            path, error = future.result()
            if path:
                paths[(row["gbif_id"], row["photo_url"])] = path
            else:
                failed.append({**row, "error": error})
            if i % 200 == 0:
                print(f"  {i}/{len(rows)}   failed so far: {len(failed)}")

    selection["file_path"] = [paths.get((r["gbif_id"], r["photo_url"])) for r in rows]
    ok = selection.dropna(subset=["file_path"]).copy()

    # metadata without names: observers are replaced by a salted hash
    ok["observer_id"] = ok["observer"].map(
        lambda name: hashlib.sha1((OBSERVER_SALT + str(name)).encode()).hexdigest()[:10])
    ok[["file_path", "col_key", "latin_name", "tier", "gbif_id", "observer_id", "country",
        "continent", "event_date", "licence"]].to_csv(
        "dataset_metadata.csv", index=False, encoding="utf-8-sig")
    # names are needed to credit the authors (CC BY, CC BY-NC); do not publish without need
    ok[["file_path", "creator", "licence", "photo_url", "occurrence_id"]].to_csv(
        "attribution.csv", index=False, encoding="utf-8-sig")
    if failed:
        pd.DataFrame(failed).to_csv("download_failed.csv", index=False, encoding="utf-8-sig")

    print(f"\nDownloaded: {len(ok)}   failed: {len(failed)}")
    print("Saved: dataset_metadata.csv, attribution.csv" + (", download_failed.csv" if failed else ""))


# =============================== MAIN ===============================


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("select", help="choose photos (no download)")
    s.add_argument("--input", default="photo_counts.csv")
    s.add_argument("--per-species", type=int, default=DEFAULT_PER_SPECIES,
                   help="photos per species; a higher value than before only adds missing photos")
    s.add_argument("--max-per-observer", type=int, default=10)
    s.add_argument("--species", nargs="+", help="Latin names (default: all species)")
    s.set_defaults(func=select_photos)

    d = sub.add_parser("download", help="download the selected photos")
    d.add_argument("--size", default="large", help="iNaturalist size: large, medium or original")
    d.add_argument("--max-side", type=int, default=512, help="longest side after resizing, in px")
    d.add_argument("--workers", type=int, default=6)
    d.add_argument("--species", nargs="+", help="Latin names (default: all in selection.csv)")
    d.set_defaults(func=download_photos)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()