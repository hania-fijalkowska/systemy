"""
STEP 2: COUNT AVAILABLE PHOTO OBSERVATIONS PER SPECIES (iNaturalist Research-grade Observations via GBIF)

Usage (run from the dataset/ directory):
    python count_photos.py                  # all species in species.csv

Options:
    --input PATH     path to the input species file (default: species.csv)
    --output PATH    path to the output CSV file (default: photo_counts.csv)
    --limit N        only process the first N species (default: no limit) - quick test
    --help, -h       display help and available options

Input:
    species.csv:
        output of prepare_species.py --col
            containing the col_key column

Output:
    photo_counts.csv - species table with observation counts.
    photo_cache.json - cached observation counts.

Counts are numbers of OBSERVATIONS with at least one still image, so the number
of images is equal or higher.

Three counts are collected per species:
    n_all    - observations regardless of license
    n_open   - observations with selected record licenses:
               CC0, CC BY, CC BY-NC
    n_poland - observations from Poland (any license)

These counts are used for preliminary photo availability analysis.
Individual photo licenses are verified during the photo selection stage.
"""
import argparse
import json
import os
import time

import pandas as pd
import requests


# =============================== CONFIGURATION ===============================


# GBIF API endpoint for occurrence search.
GBIF_OCCURRENCE_URL = "https://api.gbif.org/v1/occurrence/search"

# iNaturalist Research-grade Observations dataset identifier.
INAT_DATASET_KEY = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"

# Checklist identifier used for occurrence searches based on COL XR taxonomy.
COL_CHECKLIST_KEY = "7ddf754f-d193-4cc9-b351-99906754a03b"

# Licenses included in the preliminary dataset availability analysis.
OPEN_LICENSES = ["CC0_1_0", "CC_BY_4_0", "CC_BY_NC_4_0"]

# Local cache file for observation counts.
CACHE_FILE = "photo_cache.json"

# Observation count intervals and labels used in the statistical summary.
BINS = [-1, 0, 49, 199, 499, float("inf")]
BIN_LABELS = ["0", "1-49", "50-199", "200-499", "500+"]


def occurrence_count(session, params: dict, retries: int = 5):
    """
    Count matching iNaturalist observations containing still images using the GBIF occurrence search API.
    Retry failed requests using exponential backoff (1, 2, 4, 8 seconds).
    Return None if all attempts fail.
    """
    # Combine common search filters with additional query parameters.
    # Use limit=0 to retrieve the count without individual records.
    query = {
        "datasetKey": INAT_DATASET_KEY,
        "mediaType": "StillImage",
        "limit": 0,
        "checklistKey": COL_CHECKLIST_KEY,
        **params
    }

    # Retry failed API requests using exponential backoff.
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
    """
    Collect observation counts for each species using COL identifiers.
    Return the species table extended with three additional columns:
    n_all, n_open and n_poland.
    """
    # Load previously cached observation counts if available.
    cache = {}
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, encoding="utf-8") as f:
            cache = json.load(f)

    session = requests.Session()
    session.headers["User-Agent"] = "bachelor-thesis-bird-species-script"

    # Store observation counts for each species.
    rows = []
    for i, key in enumerate(df["col_key"].astype(str), 1):
        cached = cache.get(key)

        # Fetch observation counts if cached results are missing or contain failed requests.
        if cached is None or any(v is None for v in cached.values()):
            cached = {
                "n_all": occurrence_count(session, {"taxonKey": key}),
                "n_open": occurrence_count(session, {"taxonKey": key, "license": OPEN_LICENSES}),
                "n_poland": occurrence_count(session, {"taxonKey": key, "country": "PL"}),
            }
            cache[key] = cached
            time.sleep(0.2)

        rows.append(cached)

        # Display progress and save the cache every 25 processed species.
        if i % 25 == 0:
            print(f"  {i}/{len(df)}")
            with open(CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(cache, f)

    # Save the final cache.
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f)

    # Extend the original species table with observation count columns.
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def print_summary(df: pd.DataFrame) -> None:
    """
    Print a summary of observation availability per tier
    and identify species with missing or low observation counts.
    """
    # Identify species with at least one missing observation count.
    failed = df[df[["n_all", "n_open", "n_poland"]].isna().any(axis=1)]
    if len(failed):
        print(f"\nWARNING: {len(failed)} species have missing counts (network errors). "
              "Run the script again to retry them.")

    # Exclude species with missing n_open values.
    ok = df.dropna(subset=["n_open"]).copy()

    # Assign each species to an observation count interval.
    ok["bin"] = pd.cut(ok["n_open"], bins=BINS, labels=BIN_LABELS)

    # Count species in each observation count interval for each tier.
    print("\n=== SPECIES BY NUMBER OF OPEN-LICENSE OBSERVATIONS, PER TIER ===")
    table = pd.crosstab(ok["tier"], ok["bin"]).reindex(columns=BIN_LABELS, fill_value=0)
    print(table.to_string())

    # Calculate the median, minimum and maximum n_open values for each tier.
    print("\n=== MEDIAN / MIN / MAX n_open PER TIER ===")
    print(ok.groupby("tier")["n_open"].agg(["median", "min", "max"]).to_string())

    # Identify species with fewer than 50 open-license observations
    # and sort them by observation count in ascending order.
    print("\n=== SPECIES WITH FEWER THAN 50 OPEN-LICENSE OBSERVATIONS ===")
    few = ok[ok["n_open"] < 50].sort_values("n_open")
    print(f"{len(few)} species")
    print(few[["latin_name", "polish_name", "tier", "n_open", "n_all", "n_poland"]]
          .to_string(index=False))


# =============================== MAIN ===============================


def main() -> None:
    # Configure and parse command-line arguments.
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="species.csv",
                        help="input species file (default: species.csv)")
    parser.add_argument("--output", default="photo_counts.csv",
                        help="output CSV path (default: photo_counts.csv)")
    parser.add_argument("--limit", type=int, default=None,
                        help="only process the first N species (default: no limit)")
    args = parser.parse_args()

    # Load the species table and exclude species without COL identifiers.
    df = pd.read_csv(args.input, dtype={"col_key": str})
    missing = df["col_key"].isna().sum()
    if missing:
        print(f"WARNING: {missing} species have no col_key and are skipped.")
    df = df.dropna(subset=["col_key"])

    # Optionally limit the number of processed species for testing.
    if args.limit:
        df = df.head(args.limit)

    # Collect observation counts and display summary statistics.
    print(f"Counting photos for {len(df)} species...")
    result = collect_counts(df)
    print_summary(result)

    # Save the extended species table to a CSV file.
    result.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
