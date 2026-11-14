"""
STEP 4: SPLIT THE PHOTOS INTO TRAINING, VALIDATION AND TEST SETS

Usage (run from the folder dataset/):
    python make_splits.py

Options (the values below are the defaults, so they do not need to be given):
    --ratios 0.7 0.15 0.15            sizes of train / val / test
    --seed 42                         seed of the random order of equally large observers
    --exclude "Anarhynchus atrifrons" species left out of the split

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

SPLITS = ["train", "val", "test"]
DEFAULT_EXCLUDED = ["Anarhynchus atrifrons"]
SEED = 42
MIN_PHOTOS_WARNING = 5   # warn when a set has fewer photos of a species than this

OUTPUT_COLUMNS = ["file_path", "col_key", "latin_name", "tier", "observer_id",
                  "country", "continent", "split"]


def split_species(group: pd.DataFrame, ratios: list, rng: random.Random) -> dict:
    """Return {observer_id: split name} for the photos of one species."""
    sizes = group.groupby("observer_id").size()
    observers = list(sizes.index)
    rng.shuffle(observers)                           # random order among equal sizes
    observers.sort(key=lambda o: -sizes[o])          # stable sort: largest observers first

    total = len(group)
    target = {name: ratio * total for name, ratio in zip(SPLITS, ratios)}
    current = {name: 0 for name in SPLITS}
    assignment = {}
    for observer in observers:
        # the set that is furthest below its target (relative to the target)
        name = max(SPLITS, key=lambda s: (target[s] - current[s]) / target[s])
        assignment[observer] = name
        current[name] += int(sizes[observer])
    return assignment


def print_report(df: pd.DataFrame, ratios: list) -> None:
    print("\n=== PHOTOS PER SET ===")
    counts = df["split"].value_counts().reindex(SPLITS)
    for name, ratio in zip(SPLITS, ratios):
        print(f"{name:<6}{counts[name]:>8}   {counts[name] / len(df):.1%}   (requested {ratio:.0%})")

    per_species = df.groupby(["latin_name", "split"]).size().unstack(fill_value=0).reindex(columns=SPLITS)
    print(f"\nSpecies: {len(per_species)}")
    print("Smallest number of photos of one species in a set:")
    print(per_species.min().to_string())

    few = per_species[(per_species < MIN_PHOTOS_WARNING).any(axis=1)]
    if len(few):
        print(f"\nWARNING: species with fewer than {MIN_PHOTOS_WARNING} photos in some set:")
        print(few.to_string())

    print("\n=== CHECK: ONE SET PER OBSERVER WITHIN A SPECIES ===")
    sets_per_observer = df.groupby(["col_key", "observer_id"])["split"].nunique()
    print(f"Observers present in more than one set of the same species: {int((sets_per_observer > 1).sum())}")

    print("\n=== PHOTOS FROM POLAND AND EUROPE PER SET ===")
    summary = df.groupby("split").agg(
        photos=("file_path", "size"),
        poland=("country", lambda s: int((s == "PL").sum())),
        europe=("continent", lambda s: int((s == "EUROPE").sum())),
    ).reindex(SPLITS)
    print(summary.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", default="dataset_metadata.csv")
    parser.add_argument("--output", default="splits.csv")
    parser.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.15, 0.15],
                        metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--exclude", nargs="*", default=DEFAULT_EXCLUDED,
                        help="Latin names of species left out of the split")
    args = parser.parse_args()

    if min(args.ratios) <= 0 or abs(sum(args.ratios) - 1) > 1e-6:
        parser.error("ratios must be positive and sum to 1")

    # strings, so that identifiers made of digits only are not turned into numbers
    df = pd.read_csv(args.metadata, dtype={"col_key": str, "observer_id": str})
    unknown = set(args.exclude) - set(df["latin_name"])
    if unknown:
        print(f"WARNING: excluded species not found in {args.metadata}: {sorted(unknown)}")
    df = df[~df["latin_name"].isin(args.exclude)].copy()
    print(f"Photos: {len(df)}   species: {df['col_key'].nunique()}   "
          f"excluded: {len(args.exclude)} species")

    df["split"] = None
    for col_key, group in df.groupby("col_key"):
        rng = random.Random(f"{args.seed}-{col_key}")
        assignment = split_species(group, args.ratios, rng)
        df.loc[group.index, "split"] = group["observer_id"].map(assignment)

    print_report(df, args.ratios)
    df[OUTPUT_COLUMNS].to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()