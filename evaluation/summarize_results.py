"""
Recompute the metrics from saved prediction files (no model needed).

Usage:
    python summarize_results.py zero_shot_val_t1.csv zero_shot_val_t2.csv zero_shot_val_t3.csv zero_shot_val_t4.csv
    python summarize_results.py zero_shot_test_t1.csv

Input:  files written by zero_shot_bioclip.py
        (columns file_path, latin_name, tier, country, pred_top1, pred_top5, correct_top1)
Prints: number of photos, top-1, top-5, macro-F1, the same three measures per tier,
        top-1 for photos from Poland.
Macro-F1 of a tier is the mean of the per-species F1 of its species, where each F1
is computed on the whole file (so false hits from photos of other tiers count).
"""
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def wilson_interval(correct: int, n: int, z: float = 1.96):
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def summarize(path: str) -> None:
    d = pd.read_csv(path)
    true = d["latin_name"].map(lambda s: re.sub(r"\s+forma\s+\w+$", "", s))
    top5 = d["pred_top5"].str.split(";")
    correct1 = (d["pred_top1"] == true).to_numpy()
    correct5 = np.array([t in p for t, p in zip(true, top5)])
    present = sorted(true.unique())
    macro_f1 = f1_score(true, d["pred_top1"], labels=present, average="macro", zero_division=0)

    print(f"\n=== {path} ===")
    print(f"photos: {len(d)}   species: {len(present)}")
    print(f"top-1: {correct1.mean():.1%}   top-5: {correct5.mean():.1%}   macro-F1: {macro_f1:.3f}")
    f1_per_class = pd.Series(f1_score(true, d["pred_top1"], labels=present, average=None, zero_division=0),
                             index=present)
    tier_of_species = d.assign(true=true).groupby("true")["tier"].first()
    for tier in sorted(d["tier"].unique()):
        mask = (d["tier"] == tier).to_numpy()
        tier_f1 = f1_per_class[tier_of_species[tier_of_species == tier].index].mean()
        print(f"  tier {tier}: top-1 {correct1[mask].mean():.1%}   top-5 {correct5[mask].mean():.1%}   "
              f"macro-F1 {tier_f1:.3f}   (photos {mask.sum()}, species {int((tier_of_species == tier).sum())})")
    poland = (d["country"].fillna("") == "PL").to_numpy()
    if poland.any():
        n_pl = int(poland.sum())
        low1, high1 = wilson_interval(int(correct1[poland].sum()), n_pl)
        low5, high5 = wilson_interval(int(correct5[poland].sum()), n_pl)
        print(f"  Poland (n={n_pl}, {d.loc[poland, 'latin_name'].nunique()} species):")
        print(f"    top-1 {correct1[poland].mean():.1%}  (95% CI {low1:.1%}-{high1:.1%})")
        print(f"    top-5 {correct5[poland].mean():.1%}  (95% CI {low5:.1%}-{high5:.1%})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for file in sys.argv[1:]:
        summarize(file)