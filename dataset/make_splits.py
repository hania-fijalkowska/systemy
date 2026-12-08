"""
STEP 4: SPLIT THE PHOTOS INTO TRAINING, VALIDATION AND TEST SETS

Usage (run from the dataset/ directory):
    python make_splits.py

Options:
    --input PATH             path to the input metadata file (default: dataset_metadata.csv)
    --output PATH               path to the output CSV file (default: splits.csv)
    --ratios TRAIN VAL TEST     target split ratios (default: 0.7 0.15 0.15)
    --seed SEED                 random seed for ordering observers with equal photo counts (default: 42)
    --exclude [SPECIES ...]     species left out of the split (default: "Anarhynchus atrifrons")
    --help, -h                  display help and available options

Input:
    dataset_metadata.csv
        output of build_dataset.py download

Output:
    splits.csv
        one row per photo, column "split" is train / val / test

The split is done separately for every species. All photos of one observer
within a species go to the same set, so the model is never tested on photos
by a person whose photos of that species it has seen during training.
(There is one photo per observation, so photos of one observation cannot be
separated either.) The sets are filled so that their sizes are as close as
possible to the requested ratios.

The split is deterministic: the same input and the same --seed give the same
result. Species listed in --exclude are left out of the output.
"""
import argparse
import random

import pandas as pd


# =============================== CONFIGURATION ===============================


# Dataset split names.
SPLITS = ["train", "val", "test"]

# Species excluded from the dataset split by default.
DEFAULT_EXCLUDED = ["Anarhynchus atrifrons"]

# Random seed for reproducible observer assignment.
SEED = 42

# Warn if a species has fewer photos than this in any split.
MIN_PHOTOS_WARNING = 5

# Columns included in the output CSV file.
OUTPUT_COLUMNS = ["file_path", "col_key", "latin_name", "tier", "observer_id",
                  "country", "continent", "split"]


def split_species(group: pd.DataFrame, ratios: list, rng: random.Random) -> dict:
    """
    Assign observers of a single species to training, validation
    and test sets while keeping all photos of each observer together.
    Return a dictionary mapping observer IDs to split names.
    """
    # Count photos taken by each observer within the species.
    sizes = group.groupby("observer_id").size()

    # Process observers with the largest photo counts first, using a random order among observers with equal counts.
    observers = list(sizes.index)
    rng.shuffle(observers)
    observers.sort(key=lambda o: -sizes[o])

    # Calculate target photo counts and initialise current counts.
    total = len(group)
    target = {name: ratio * total for name, ratio in zip(SPLITS, ratios)}
    current = {name: 0 for name in SPLITS}

    # Assign each observer to the split with the largest relative deficit.
    assignment = {}
    for observer in observers:
        name = max(SPLITS, key=lambda s: (target[s] - current[s]) / target[s])
        assignment[observer] = name
        current[name] += int(sizes[observer])
    return assignment


def print_report(df: pd.DataFrame, ratios: list) -> None:
    """
    Print dataset split statistics and verify that observers
    do not appear in multiple splits within the same species.
    """
    # Display actual photo counts and proportions compared to the requested ratios.
    print("\n=== PHOTOS PER SET ===")
    counts = df["split"].value_counts().reindex(SPLITS)
    for name, ratio in zip(SPLITS, ratios):
        print(f"{name:<6}{counts[name]:>8}   {counts[name] / len(df):.1%}   (requested {ratio:.0%})")

    # Count photos per species in each split and report the minimum counts.
    per_species = df.groupby(["latin_name", "split"]).size().unstack(fill_value=0).reindex(columns=SPLITS)
    print(f"\nSpecies: {len(per_species)}")
    print("Smallest number of photos of one species in a set:")
    print(per_species.min().to_string())

    # Identify species with fewer than the minimum number of photos in any split.
    few = per_species[(per_species < MIN_PHOTOS_WARNING).any(axis=1)]
    if len(few):
        print(f"\nWARNING: species with fewer than {MIN_PHOTOS_WARNING} photos in some set:")
        print(few.to_string())

    # Verify that each observer is assigned to a single split within a species.
    print("\n=== CHECK: ONE SET PER OBSERVER WITHIN A SPECIES ===")
    sets_per_observer = df.groupby(["col_key", "observer_id"])["split"].nunique()
    print(f"Observers present in more than one set of the same species: {int((sets_per_observer > 1).sum())}")

    # Display the geographical distribution of photos in each split.
    print("\n=== PHOTOS FROM POLAND AND EUROPE PER SET ===")
    summary = df.groupby("split").agg(
        photos=("file_path", "size"),
        poland=("country", lambda s: int((s == "PL").sum())),
        europe=("continent", lambda s: int((s == "EUROPE").sum())),
    ).reindex(SPLITS)
    print(summary.to_string())


# =============================== MAIN ===============================


def main() -> None:
    # Configure and parse command-line arguments.
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="dataset_metadata.csv",
                        help="input metadata file (default: dataset_metadata.csv)")
    parser.add_argument("--output", default="splits.csv",
                        help="output CSV path (default: splits.csv)")
    parser.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.15, 0.15],
                        metavar=("TRAIN", "VAL", "TEST"),
                        help="target split ratios (default: 0.7 0.15 0.15)")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="random seed (default: 42)")
    parser.add_argument("--exclude", nargs="*", default=DEFAULT_EXCLUDED,
                        help="Latin names of species left out of the split")
    args = parser.parse_args()

    # Validate the requested split ratios.
    if min(args.ratios) <= 0 or abs(sum(args.ratios) - 1) > 1e-6:
        parser.error("ratios must be positive and sum to 1")

    # Load dataset metadata and remove excluded species.
    df = pd.read_csv(args.input, dtype={"col_key": str, "observer_id": str})
    unknown = set(args.exclude) - set(df["latin_name"])
    if unknown:
        print(f"WARNING: excluded species not found in {args.input}: {sorted(unknown)}")
    df = df[~df["latin_name"].isin(args.exclude)].copy()
    print(f"Photos: {len(df)}   species: {df['col_key'].nunique()}   "
          f"excluded: {len(args.exclude)} species")

    # Split each species independently while keeping observer groups together.
    df["split"] = None
    for col_key, group in df.groupby("col_key"):
        rng = random.Random(f"{args.seed}-{col_key}")
        assignment = split_species(group, args.ratios, rng)
        df.loc[group.index, "split"] = group["observer_id"].map(assignment)

    # Display split statistics and save the resulting table.
    print_report(df, args.ratios)
    df[OUTPUT_COLUMNS].to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
    