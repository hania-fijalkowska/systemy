"""
Error analysis of a predictions file (written by zero_shot_bioclip.py or by a later model).

Usage:
    python analyze_predictions.py zero_shot_test_t1.csv
    python analyze_predictions.py zero_shot_test_t1.csv --top 20

Input:  predictions CSV with columns file_path, latin_name, pred_top1, correct_top1
        dataset_metadata.csv (optional, for accuracy by year of the photo)
Prints: most frequent confusions, species with the lowest accuracy, accuracy by year.
"""
import argparse
import os

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions")
    parser.add_argument("--metadata", default="dataset_metadata.csv")
    parser.add_argument("--top", type=int, default=15, help="rows to print in the first two tables")
    parser.add_argument("--min-year-photos", type=int, default=100,
                        help="years with fewer photos are not printed")
    args = parser.parse_args()

    d = pd.read_csv(args.predictions)
    d["true"] = d["latin_name"].str.replace(r"\s+forma\s+\w+$", "", regex=True)
    print(f"Photos: {len(d)}   top-1 accuracy: {d['correct_top1'].mean():.1%}")

    print("\n=== MOST FREQUENT CONFUSIONS (true species -> model's answer) ===")
    errors = d[~d["correct_top1"]]
    confusions = errors.groupby(["true", "pred_top1"]).size().sort_values(ascending=False)
    print(confusions.head(args.top).to_string())

    print("\n=== SPECIES WITH THE LOWEST TOP-1 ACCURACY ===")
    per_species = d.groupby("true")["correct_top1"].agg(accuracy="mean", photos="size")
    print(per_species.sort_values("accuracy").head(args.top).to_string())
    print(f"\nSpecies with accuracy 0%: {int((per_species['accuracy'] == 0).sum())}   "
          f"above 90%: {int((per_species['accuracy'] > 0.9).sum())}   of {len(per_species)}")

    if os.path.exists(args.metadata):
        meta = pd.read_csv(args.metadata)[["file_path", "event_date"]]
        d = d.merge(meta, on="file_path", how="left")
        d["year"] = d["event_date"].astype(str).str.extract(r"((?:19|20)\d{2})")[0]
        by_year = d.groupby("year")["correct_top1"].agg(accuracy="mean", photos="size")
        print("\n=== TOP-1 ACCURACY BY YEAR OF THE PHOTO ===")
        print(by_year[by_year["photos"] >= args.min_year_photos].to_string())
        print(f"Photos without a readable year: {int(d['year'].isna().sum())}")
    else:
        print(f"\n(no {args.metadata}: skipping accuracy by year)")


if __name__ == "__main__":
    main()