"""
Step 3 (pilot): list photo records for a few species. NO images are downloaded.

Usage:
    python pilot_records.py                         # default pilot species
    python pilot_records.py --per-species 100       # fewer records per species
    python pilot_records.py --species "Cygnus olor" "Botaurus minutus"

Input:  photo_counts.csv (output of count_photos.py)
Output: pilot_records.csv   one row per photo, with observer, licence of the
                            photo itself, country, date and the file URL

Records are taken from random pages of the GBIF result list (fixed seed), so
that a species is not represented only by the first observers in the list.
GBIF does not allow paging beyond ~100 000 records, so for the most common
species the sample comes from the first 100 000 records only.
"""
import argparse
import random
import time

import pandas as pd
import requests

OCCURRENCE_URL = "https://api.gbif.org/v1/occurrence/search"
INAT_DATASET_KEY = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"  # iNaturalist Research-grade Observations
COL_CHECKLIST_KEY = "7ddf754f-d193-4cc9-b351-99906754a03b"  # Catalogue of Life XR
PAGE_SIZE = 50
MAX_OFFSET = 99_000  # GBIF limit for deep paging
SEED = 42

# Latin names chosen to cover very common, medium and rare species.
DEFAULT_SPECIES = [
    "Cygnus olor", "Parus major", "Turdus merula", "Passer domesticus",
    "Botaurus minutus", "Acrocephalus paludicola", "Falco biarmicus",
    "Emberiza aureola", "Zapornia pusilla", "Anser erythropus",
    "Vanellus gregarius", "Melanocorypha bimaculata", "Hydrobates pelagicus",
    "Anarhynchus atrifrons", "Numenius tenuirostris", "Cecropis rufula",
]


def get_page(session, col_key: str, offset: int, limit: int, retries: int = 5) -> dict:
    """One page of occurrences with still images (retries with backoff)."""
    params = {"datasetKey": INAT_DATASET_KEY, "mediaType": "StillImage",
              "taxonKey": col_key, "checklistKey": COL_CHECKLIST_KEY,
              "limit": limit, "offset": offset}
    for attempt in range(retries):
        try:
            response = session.get(OCCURRENCE_URL, params=params, timeout=60)
            response.raise_for_status()
            return response.json()
        except Exception:
            if attempt == retries - 1:
                return {"count": 0, "results": [], "error": True}
            time.sleep(2 ** attempt)


def page_offsets(total: int, wanted: int, rng: random.Random) -> list:
    """Offsets of the pages to fetch: all of them for small species, random ones otherwise."""
    usable = min(total, MAX_OFFSET + PAGE_SIZE)
    all_offsets = list(range(0, usable, PAGE_SIZE))
    pages_needed = -(-wanted // PAGE_SIZE)
    if len(all_offsets) <= pages_needed:
        return all_offsets
    return sorted(rng.sample(all_offsets, pages_needed))


def photo_rows(record: dict, species: pd.Series) -> list:
    """One row per still image of an occurrence record."""
    rows = []
    for media in record.get("media", []):
        if media.get("type") != "StillImage" or not media.get("identifier"):
            continue
        rows.append({
            "col_key": species["col_key"],
            "latin_name": species["latin_name"],
            "polish_name": species["polish_name"],
            "tier": species["tier"],
            "gbif_id": record.get("key"),
            "occurrence_id": record.get("occurrenceID"),
            "observer": record.get("recordedBy"),
            "country": record.get("countryCode"),
            "event_date": record.get("eventDate"),
            "latitude": record.get("decimalLatitude"),
            "longitude": record.get("decimalLongitude"),
            "media_url": media.get("identifier"),
            "media_license": media.get("license"),
            "media_creator": media.get("creator"),
            "media_rights_holder": media.get("rightsHolder"),
        })
    return rows


def collect_species(session, species: pd.Series, wanted: int, rng: random.Random) -> list:
    first = get_page(session, species["col_key"], 0, 1)
    total = first.get("count", 0)
    rows = []
    for offset in page_offsets(total, wanted, rng):
        page = get_page(session, species["col_key"], offset, PAGE_SIZE)
        for record in page.get("results", []):
            rows.extend(photo_rows(record, species))
        time.sleep(0.2)  # be polite to the API
    return rows


def print_summary(records: pd.DataFrame, counts: pd.DataFrame) -> None:
    print("\n=== PER SPECIES ===")
    summary = records.groupby("latin_name").agg(
        photos=("media_url", "size"),
        observers=("observer", "nunique"),
        poland=("country", lambda s: int((s == "PL").sum())),
        missing_observer=("observer", lambda s: int(s.isna().sum())),
    )
    print(counts[["latin_name", "n_all"]].set_index("latin_name").join(summary, how="inner")
          .sort_values("n_all").to_string())

    print("\n=== LICENCE OF THE PHOTOS ===")
    print(records["media_license"].value_counts(dropna=False).to_string())

    print("\n=== TOP COUNTRIES ===")
    print(records["country"].value_counts(dropna=False).head(10).to_string())

    dup = records.duplicated("media_url").sum()
    print(f"\nDuplicated photo URLs: {dup}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="photo_counts.csv")
    parser.add_argument("--output", default="pilot_records.csv")
    parser.add_argument("--per-species", type=int, default=300)
    parser.add_argument("--species", nargs="+", default=DEFAULT_SPECIES,
                        help="Latin names of the pilot species")
    args = parser.parse_args()

    counts = pd.read_csv(args.input)
    chosen = counts[counts["latin_name"].isin(args.species)]
    missing = set(args.species) - set(chosen["latin_name"])
    if missing:
        print(f"WARNING: not found in {args.input}: {sorted(missing)}")

    session = requests.Session()
    session.headers["User-Agent"] = "bachelor-thesis-bird-species-script"
    rng = random.Random(SEED)

    rows = []
    for i, (_, species) in enumerate(chosen.iterrows(), 1):
        print(f"  {i}/{len(chosen)} {species['latin_name']}")
        rows.extend(collect_species(session, species, args.per_species, rng))

    records = pd.DataFrame(rows)
    if records.empty:
        print("No records found.")
        return
    print_summary(records, counts)
    records.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {args.output} ({len(records)} photos)")


if __name__ == "__main__":
    main()