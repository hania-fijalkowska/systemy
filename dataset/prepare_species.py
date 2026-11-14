"""
STEP 1: PREPARE THE TABLE OF BIRD SPECIES RECORDED IN POLAND

Usage (run from the folder dataset/):
    python prepare_species.py species.txt            # parsing + statistics (offline)
    python prepare_species.py species.txt --col      # + Catalogue of Life identifiers

Input:
    species.txt:
        tab-separated text file species.txt with columns:
        id | latin_name | polish_name | category (A/B/C) | status

Output:
    species.csv
    col_cache.json

With --col, each species gets a Catalogue of Life (COL) identifier, found with
the GBIF species/match v2 API. COL identifiers are used for the photo search,
because GBIF occurrence search works on the COL checklist.
"""
import argparse
import json
import os
import re
import time
from collections import Counter

import pandas as pd

# Regular expression for extracting individual status symbols.
# Parenthesized symbols, such as "(l)", are treated as single tokens.
STATUS_TOKEN = re.compile(r"\(\w\)|\w")


# =============================== PARSING ===============================


def parse_status(raw: str) -> dict:
    """ Split a species status into all, active and former status symbols. """
    tokens = STATUS_TOKEN.findall((raw or "").strip())
    # Current status symbols (without parentheses).
    active = [t for t in tokens if not t.startswith("(")]
    # Former status symbols (originally enclosed in parentheses).
    former = [t[1] for t in tokens if t.startswith("(")]
    return {"tokens": tokens, "active": active, "former": former}


def assign_tier(category: str, status_raw: str) -> int:
    """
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
    """ Determine the breeding category based on current status symbols. """
    active = parse_status(status_raw)["active"]
    if "L" in active:
        return "breeding >100 pairs"
    if "l" in active:
        return "breeding <=100 pairs"
    return "non-breeding"


def load_species(path: str) -> pd.DataFrame:
    """ Load the species list and prepare additional columns for analysis. """
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        dtype=str,
        keep_default_na=False,
        names=["id", "latin_name", "polish_name", "category", "status"],
    )

    # Remove leading and trailing whitespace from all columns.
    for col in df.columns:
        df[col] = df[col].str.strip()

    df["tier"] = [assign_tier(c, s) for c, s in zip(df["category"], df["status"])]
    df["breeding"] = df["status"].apply(breeding_status)

    # Name used for database lookups (drops suffixes such as "forma urbana").
    df["search_name"] = df["latin_name"].str.replace(r"\s+forma\s+\w+$", "", regex=True)

    # Genus is the first word of the scientific name.
    df["genus"] = df["search_name"].str.split().str[0]
    return df


# =============================== STATISTICS ===============================


def print_statistics(df: pd.DataFrame) -> None:
    """ Print summary statistics for the species list. """
    # Count individual status symbols, including those in combined statuses.
    symbols = Counter(t for s in df["status"] for t in parse_status(s)["tokens"])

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


COL_URL = "https://api.gbif.org/v2/species/match"  # match against any checklist
COL_CHECKLIST_KEY = "7ddf754f-d193-4cc9-b351-99906754a03b"  # Catalogue of Life XR
COL_CACHE_FILE = "col_cache.json"

# Names to look up instead of the list name when COL does not recognise the list name.
COL_NAME_OVERRIDES = {
    "Anarhynchus atrifrons": "Charadrius atrifrons",
}


def load_cache(path: str) -> dict:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)


def request_json(session, url: str, params: dict, retries: int = 5) -> dict:
    """ GET with retries and exponential backoff (1, 2, 4, 8 s). """
    for attempt in range(retries):
        try:
            response = session.get(url, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except Exception as e:  # network error, timeout, HTTP error
            if attempt == retries - 1:
                return {"error": type(e).__name__}
            time.sleep(2 ** attempt)


def col_match(session, name: str) -> dict:
    return request_json(
        session, COL_URL,
        {"scientificName": name, "checklistKey": COL_CHECKLIST_KEY,
         "kingdom": "Animalia", "rank": "SPECIES"},
    )


def parse_col(data: dict) -> dict:
    """ Extract the accepted COL taxon from a species/match v2 response. """
    if "error" in data:
        return {"col_key": None, "col_name": None, "col_status": data["error"],
                "col_match_type": "ERROR"}
    usage = data.get("usage") or {}
    accepted = data.get("acceptedUsage") or usage  # synonym -> accepted taxon
    match_type = (data.get("diagnostics") or {}).get("matchType", "NONE")
    if usage.get("rank") != "SPECIES" and accepted.get("rank") != "SPECIES":
        match_type = "HIGHERRANK" if usage else "NONE"  # genus/family, not a species
    return {
        "col_key": accepted.get("key") if match_type in ("EXACT", "FUZZY") else None,
        "col_name": accepted.get("canonicalName") or accepted.get("name"),
        "col_status": usage.get("status"),
        "col_match_type": match_type,
    }


def add_col_keys(df: pd.DataFrame, session=None) -> pd.DataFrame:
    """ Add Catalogue of Life columns (col_*) to the species table. """
    if session is None:
        import requests  # imported here so offline mode does not need the library
        session = requests.Session()
        session.headers["User-Agent"] = "bachelor-thesis-bird-species-script"

    cache = load_cache(COL_CACHE_FILE)

    rows = []
    for i, name in enumerate(df["search_name"], 1):
        lookup = COL_NAME_OVERRIDES.get(name, name)
        data = cache.get(lookup)
        # cached results are reused, except earlier network errors
        if data is None or "error" in data:
            data = col_match(session, lookup)
            cache[lookup] = data
            time.sleep(0.2)  # be polite to the API
        rows.append(parse_col(data))

        if i % 50 == 0:
            print(f"  {i}/{len(df)}")
            save_cache(cache, COL_CACHE_FILE)

    save_cache(cache, COL_CACHE_FILE)

    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out["needs_review"] = (out["col_match_type"] != "EXACT") | out["col_key"].isna()
    return out


def print_col_report(df: pd.DataFrame) -> None:
    print("\n=== CATALOGUE OF LIFE ===")
    print(df["col_match_type"].value_counts().to_string())

    bad = df[df["needs_review"]]
    duplicated = int(df["col_key"].dropna().duplicated().sum())
    print(f"Without a usable COL id: {len(bad)}; duplicated COL ids: {duplicated}")
    if len(bad):
        print(bad[["latin_name", "col_match_type", "col_name"]].to_string(index=False))

    changed = df[(df["col_match_type"] == "EXACT") & (df["search_name"] != df["col_name"])]
    print(f"\nList name differs from the accepted COL name: {len(changed)}")
    if len(changed):
        print(changed[["search_name", "col_name", "col_status"]].to_string(index=False))


# =============================== MAIN ===============================


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="?", default="species.txt",
                        help="tab-separated species file (default: species.txt)")
    parser.add_argument("--col", action="store_true",
                        help="fetch Catalogue of Life identifiers")
    parser.add_argument("--output", default="species.csv", help="output CSV path")
    args = parser.parse_args()

    df = load_species(args.input)
    print_statistics(df)

    if args.col:
        print("\nFetching Catalogue of Life identifiers...")
        df = add_col_keys(df)
        print_col_report(df)

    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
