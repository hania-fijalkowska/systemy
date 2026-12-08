"""
STEP 1: PREPARE THE TABLE OF BIRD SPECIES RECORDED IN POLAND

This script processes a tab-separated list of bird species,
assigns species to occurrence tiers, determines their breeding
status and generates summary statistics.

Optionally, it retrieves Catalogue of Life (COL) taxon
identifiers using the GBIF species matching API.

Usage (run from the dataset/ directory):
    python prepare_species.py
    python prepare_species.py --col

Options:
    --input PATH            path to the input species file (default: species.txt)
    --output PATH           path to the output CSV file (default: species.csv)
    --col                   fetch Catalogue of Life identifiers (default: disabled)
    --help, -h              display help and available options

Input:
    species.txt - tab-separated file containing:
        id, latin_name, polish_name, category, status

Output:
    species.csv - processed species table
    col_cache.json - cached API responses (with --col only)

COL identifiers are used in the subsequent stage of
bird image collection.
"""
import argparse
import json
import os
import re
import time
from collections import Counter

import pandas as pd


# =============================== CONFIGURATION ===============================


# Regular expression for extracting individual occurrence status symbols.
# Parenthesized symbols, such as "(l)", are treated as single tokens.
STATUS_TOKEN = re.compile(r"\(\w\)|\w")


# =============================== PARSING ===============================


def parse_status(raw: str) -> dict:
    """
    Parse a species occurrence status into individual tokens,
    separating current and former status symbols.
    """
    tokens = STATUS_TOKEN.findall((raw or "").strip())

    # Current status symbols (without parentheses).
    active = [t for t in tokens if not t.startswith("(")]

    # Former status symbols (originally enclosed in parentheses).
    former = [t[1] for t in tokens if t.startswith("(")]

    return {"tokens": tokens, "active": active, "former": former}


def assign_tier(category: str, status_raw: str) -> int:
    """
    Assign a species to one of three occurrence tiers:

    Tier 1: breeding (L, l) or regularly occurring (P)
    Tier 2: rare visitors (Z)
    Tier 3: exceptional (z) and all category B (historical) species
    """
    # All category B species are assigned to Tier 3.
    if category == "B":
        return 3

    # Consider only current status symbols.
    active = parse_status(status_raw)["active"]

    if any(t in ("L", "l", "P") for t in active):
        return 1
    if "Z" in active:
        return 2

    # Tier 3 if none of the above conditions is met.
    return 3


def breeding_status(status_raw: str) -> str:
    """
    Determine the current breeding status of a species
    based on its occurrence status symbols.
    """
    # Consider only current status symbols.
    active = parse_status(status_raw)["active"]

    if "L" in active:
        return "breeding >100 pairs"

    if "l" in active:
        return "breeding <=100 pairs"

    return "non-breeding"  # Species without a current breeding symbol are classified as non-breeding.


def load_species(path: str) -> pd.DataFrame:
    """
    Load the source species list and enrich it with additional columns:
    tier, breeding, search_name, genus
    """
    # Read the tab-separated source file.
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        dtype=str,
        keep_default_na=False,
        names=["id", "latin_name", "polish_name", "category", "status"],
    )

    # Remove leading and trailing whitespace from all column values.
    for col in df.columns:
        df[col] = df[col].str.strip()

    # Assign a tier to each species based on its category and occurrence status.
    df["tier"] = [assign_tier(c, s) for c, s in zip(df["category"], df["status"])]

    # Determine the current breeding status of each species.
    df["breeding"] = df["status"].apply(breeding_status)

    # Create a search name for each species by removing form suffixes
    # (e.g. "forma urbana") from the original scientific name.
    df["search_name"] = df["latin_name"].str.replace(r"\s+forma\s+\w+$", "", regex=True)

    # Extract the genus from the first word of the search name.
    df["genus"] = df["search_name"].str.split().str[0]

    return df


# =============================== STATISTICS ===============================


def print_statistics(df: pd.DataFrame) -> None:
    """
    Print summary statistics for the species list.
    """
    # Count occurrences of individual status symbols, including both current and former statuses.
    symbols = Counter(
        t for s in df["status"]
        for t in parse_status(s)["tokens"]
    )

    print(f"\nLoaded {len(df)} species.\n")

    print("=== CATEGORIES ===")
    print(df["category"].value_counts().sort_index().to_string())

    print("\n=== STATUSES (combinations) ===")
    print(df["status"].value_counts().sort_index().to_string())

    print("\n=== STATUSES (single symbols) ===")
    for symbol, count in sorted(symbols.items()):
        print(f"{symbol}: {count}")

    print("\n=== TIERS ===")
    print(df["tier"].value_counts().sort_index().to_string())

    print("\n=== TOP 10 GENERA ===")
    print(df["genus"].value_counts().head(10).to_string())


# =============================== CATALOGUE OF LIFE ===============================

# GBIF API endpoint for taxonomic name matching.
COL_URL = "https://api.gbif.org/v2/species/match"

# Checklist identifier used for COL XR matching.
COL_CHECKLIST_KEY = "7ddf754f-d193-4cc9-b351-99906754a03b"

# Local file containing previously retrieved API responses.
COL_CACHE_FILE = "col_cache.json"

# Alternative scientific names used when the original list name cannot be matched in COL.
COL_NAME_OVERRIDES = {
    "Anarhynchus atrifrons": "Charadrius atrifrons",
}


def load_cache(path: str) -> dict:
    """
    Load previously retrieved taxonomic matching responses.
    Return an empty cache if the file does not exist.
    """
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict, path: str) -> None:
    """
    Save taxonomic matching responses to a local JSON file,
    so they can be reused in subsequent runs.
    """
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)


def request_json(session, url: str, params: dict, retries: int = 5) -> dict:
    """
    Send an HTTP GET request and retrieve the JSON response.
    Retry failed requests using exponential backoff (1, 2, 4, 8 seconds).
    Return error information if all attempts fail.
    """
    for attempt in range(retries):
        try:
            # Send an HTTP GET request with the specified parameters.
            response = session.get(url, params=params, timeout=30)

            # Raise an exception if an HTTP error occurs.
            response.raise_for_status()

            # Decode the JSON response and return the result.
            return response.json()

        except Exception as e:
            # Return error information if the final attempt fails.
            if attempt == retries - 1:
                return {"error": type(e).__name__}

            # Increase the waiting time exponentially between attempts.
            time.sleep(2 ** attempt)


def col_match(session, name: str) -> dict:
    """
    Prepare a request to match a scientific species name against the COL checklist using the GBIF API.
    """
    return request_json(
        session, COL_URL,
        {
            "scientificName": name,
            "checklistKey": COL_CHECKLIST_KEY,
            "kingdom": "Animalia",
            "rank": "SPECIES"
        },
    )


def parse_col(data: dict) -> dict:
    """ Extract the accepted COL taxon from a species/match v2 response. """
    # Handle failed API requests and preserve error information.
    if "error" in data:
        return {
            "col_key": None,
            "col_name": None,
            "col_status": data["error"],
            "col_match_type": "ERROR"
        }

    # Extract the matched taxon or use an empty dictionary if unavailable.
    usage = data.get("usage") or {}

    # Use the accepted taxon when available to resolve taxonomic synonyms.
    # Otherwise, use the originally matched taxon.
    accepted = data.get("acceptedUsage") or usage

    # Retrieve the taxonomic match type, defaulting to NONE if unavailable.
    match_type = (data.get("diagnostics") or {}).get("matchType", "NONE")

    # Reject matches where neither the matched nor the accepted taxon has species rank.
    if usage.get("rank") != "SPECIES" and accepted.get("rank") != "SPECIES":
        match_type = "HIGHERRANK" if usage else "NONE"

    # Extract relevant taxonomic information.
    # Retain COL identifiers only for exact and fuzzy matches.
    return {
        "col_key": accepted.get("key") if match_type in ("EXACT", "FUZZY") else None,
        "col_name": accepted.get("canonicalName") or accepted.get("name"),
        "col_status": usage.get("status"),
        "col_match_type": match_type,
    }


def add_col_keys(df: pd.DataFrame, session=None) -> pd.DataFrame:
    """
    Enrich the species table with additional columns:
    col_key, col_name, col_status, col_match_type, needs_review
    """
    # Create an HTTP session if none was provided.
    if session is None:
        import requests  # imported here to support offline mode.
        session = requests.Session()
        session.headers["User-Agent"] = "bachelor-thesis-bird-species-script"

    # Load previously cached API responses.
    cache = load_cache(COL_CACHE_FILE)

    # Store parsed taxonomic information for each species.
    rows = []

    # Iterate over species search names, counting from 1.
    for i, name in enumerate(df["search_name"], 1):

        # Use an alternative scientific name for COL matching if defined.
        lookup = COL_NAME_OVERRIDES.get(name, name)

        # Check whether the API response is already stored in the cache.
        data = cache.get(lookup)

        # Request data if no cached response exists or if the previous request failed.
        if data is None or "error" in data:
            data = col_match(session, lookup)
            cache[lookup] = data  # Store the API response in the cache.
            time.sleep(0.2)  # Limit the frequency of API requests.

        # Parse the API response and append the resulting dictionary to the list of taxonomic matching results.
        rows.append(parse_col(data))

        # Display progress and save the cache every 50 processed species.
        if i % 50 == 0:
            print(f"  {i}/{len(df)}")
            save_cache(cache, COL_CACHE_FILE)

    # Save the final cache after processing all species.
    save_cache(cache, COL_CACHE_FILE)

    # Convert the list of taxonomic results into a DataFrame
    # and concatenate it with the original species table by columns.
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)

    # Flag species with non-exact matches or missing COL identifiers for manual verification.
    out["needs_review"] = (out["col_match_type"] != "EXACT") | out["col_key"].isna()

    return out


def print_col_report(df: pd.DataFrame) -> None:
    """
    Print a summary of Catalogue of Life matching results
    and identify records requiring manual verification.
    """
    # Display the number of occurrences of each COL match type.
    print("\n=== CATALOGUE OF LIFE ===")
    print(df["col_match_type"].value_counts().to_string())

    # Select species that require manual verification.
    bad = df[df["needs_review"]]

    # Count repeated COL identifiers, excluding missing values.
    duplicated = int(df["col_key"].dropna().duplicated().sum())
    print(f"Without a usable COL id: {len(bad)}; duplicated COL ids: {duplicated}")

    # Display detailed information about species requiring verification.
    if len(bad):
        print(bad[["latin_name", "col_match_type", "col_name"]].to_string(index=False))

    # Identify exact matches where the accepted COL name differs from the species search name.
    changed = df[(df["col_match_type"] == "EXACT") & (df["search_name"] != df["col_name"])]

    # Display differences in scientific names.
    print(f"\nList name differs from the accepted COL name: {len(changed)}")

    if len(changed):
        print(changed[["search_name", "col_name", "col_status"]].to_string(index=False))


# =============================== MAIN ===============================


def main() -> None:
    # Configure and parse command-line arguments.
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="species.txt",
                        help="tab-separated species file (default: species.txt)")
    parser.add_argument("--col", action="store_true",
                        help="fetch Catalogue of Life identifiers (default: disabled)")
    parser.add_argument("--output", default="species.csv",
                        help="output CSV path (default: species.csv)")
    args = parser.parse_args()

    # Load and preprocess the species list and display summary statistics.
    df = load_species(args.input)
    print_statistics(df)

    # Perform optional Catalogue of Life matching and report the results.
    if args.col:
        print("\nFetching Catalogue of Life identifiers...")
        df = add_col_keys(df)
        print_col_report(df)

    # Save the processed species table to a CSV file.
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
