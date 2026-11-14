"""
STEP 2: COUNT AVAILABLE PHOTOS PER SPECIES (iNaturalist RESEARCH-GRADE VIA GBIF)

Usage (run from the folder dataset/):
    python count_photos.py                  # all species in species.csv
    python count_photos.py --limit 5        # quick test on the first 5 species

Input:
    species.csv:
        output of prepare_species.py species.txt --col, needs the column col_key

Output:
    photo_counts.csv
    photo_cache.json

Counts are numbers of OBSERVATIONS with at least one still image, so the number
of images is equal or higher. Three counts are collected per species:
    n_all     all licenses (for statistics only; do NOT use for training)
    n_open    licenses allowed for the dataset: CC0, CC BY, CC BY-NC
    n_poland  observations from Poland (any license)
"""
import argparse
import json
import os
import time

import pandas as pd
import requests

GBIF_OCCURRENCE_URL = "https://api.gbif.org/v1/occurrence/search"
INAT_DATASET_KEY = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"  # iNaturalist Research-grade Observations
COL_CHECKLIST_KEY = "7ddf754f-d193-4cc9-b351-99906754a03b"  # Catalogue of Life XR (same as in prepare_species.py)
OPEN_LICENSES = ["CC0_1_0", "CC_BY_4_0", "CC_BY_NC_4_0"]
CACHE_FILE = "photo_cache.json"

# Bins used in the summary (number of observations with open license)
BINS = [-1, 0, 49, 199, 499, float("inf")]
BIN_LABELS = ["0", "1-49", "50-199", "200-499", "500+"]


def occurrence_count(session, params: dict, retries: int = 5):
    """ Return the number of matching occurrences (None on repeated failure). """
    # checklistKey tells GBIF that taxonKey is a Catalogue of Life identifier.
    query = {"datasetKey": INAT_DATASET_KEY, "mediaType": "StillImage", "limit": 0,
             "checklistKey": COL_CHECKLIST_KEY, **params}
    for attempt in range(retries):
        try:
            response = session.get(GBIF_OCCURRENCE_URL, params=query, timeout=30)
            response.raise_for_status()
            return response.json()["count"]
        except Exception:
            if attempt == retries - 1:
                return None
            time.sleep(2 ** attempt)


def collect_counts(df: pd.DataFrame) -> pd.DataFrame:
    cache = {}
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, encoding="utf-8") as f:
            cache = json.load(f)

    session = requests.Session()
    session.headers["User-Agent"] = "bachelor-thesis-bird-species-script"

    rows = []
    for i, key in enumerate(df["col_key"].astype(str), 1):
        cached = cache.get(key)
        # Reuse cached results unless an earlier request failed.
        if cached is None or any(v is None for v in cached.values()):
            cached = {
                "n_all": occurrence_count(session, {"taxonKey": key}),
                "n_open": occurrence_count(session, {"taxonKey": key, "license": OPEN_LICENSES}),
                "n_poland": occurrence_count(session, {"taxonKey": key, "country": "PL"}),
            }
            cache[key] = cached
            time.sleep(0.2)
        rows.append(cached)

        if i % 25 == 0:
            print(f"  {i}/{len(df)}")
            with open(CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(cache, f)

    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f)

    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def print_summary(df: pd.DataFrame) -> None:
    failed = df[df[["n_all", "n_open", "n_poland"]].isna().any(axis=1)]
    if len(failed):
        print(f"\nWARNING: {len(failed)} species have missing counts (network errors). "
              "Run the script again to retry them.")

    ok = df.dropna(subset=["n_open"]).copy()
    ok["bin"] = pd.cut(ok["n_open"], bins=BINS, labels=BIN_LABELS)

    print("\n=== SPECIES BY NUMBER OF OPEN-LICENSE OBSERVATIONS, PER TIER ===")
    table = pd.crosstab(ok["tier"], ok["bin"]).reindex(columns=BIN_LABELS, fill_value=0)
    print(table.to_string())

    print("\n=== MEDIAN / MIN / MAX n_open PER TIER ===")
    print(ok.groupby("tier")["n_open"].agg(["median", "min", "max"]).to_string())

    print("\n=== SPECIES WITH FEWER THAN 50 OPEN-LICENSE OBSERVATIONS ===")
    few = ok[ok["n_open"] < 50].sort_values("n_open")
    print(f"{len(few)} species")
    print(few[["latin_name", "polish_name", "tier", "n_open", "n_all", "n_poland"]]
          .to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="species.csv")
    parser.add_argument("--output", default="photo_counts.csv")
    parser.add_argument("--limit", type=int, default=None,
                        help="only process the first N species (for testing)")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    missing = df["col_key"].isna().sum()
    if missing:
        print(f"WARNING: {missing} species have no col_key and are skipped.")
    df = df.dropna(subset=["col_key"])
    if args.limit:
        df = df.head(args.limit)

    print(f"Counting photos for {len(df)} species...")
    result = collect_counts(df)
    print_summary(result)

    result.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
