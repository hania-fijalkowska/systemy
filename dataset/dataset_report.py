"""
DATASET REPORT: SUMMARY STATISTICS AND DATASET VERIFICATION

This script generates a comprehensive statistical report on
the bird species list, observation availability, pilot sample,
downloaded photos and dataset splits.

Usage (run from the dataset/ directory):
    python dataset_report.py
    python dataset_report.py > dataset_report.txt

Input:
    species.csv               - species list, tiers and COL matches
    photo_counts.csv          - observation counts per species
    pilot/pilot_records.csv   - pilot sample metadata
    dataset_metadata.csv      - metadata of downloaded photos
    selection.csv             - selected photos (row count only)
    splits.csv                - training, validation and test assignments
    images/                   - downloaded image files

Output:
    Statistical report displayed in the terminal.
    Optionally, the report can be redirected to a text file.

Report sections are skipped when the required input files
are missing.

The script does not modify the dataset or print author names.
"""
import os

import numpy as np
import pandas as pd


# =============================== CONFIGURATION ===============================


# Observation count intervals and labels used in the statistical report.
BINS = [0, 1, 50, 200, 500, np.inf]
BIN_LABELS = ["0", "1-49", "50-199", "200-499", ">=500"]

# Dataset split names.
SPLITS = ["train", "val", "test"]


# =============================== HELPER FUNCTIONS ===============================


def title(text: str) -> None:
    """
    Print a formatted report section heading.
    """
    print(f"\n{'=' * 8} {text} {'=' * 8}")


def pct(x: float, digits: int = 1) -> str:
    """
    Convert a proportion to a formatted percentage string
    with the specified number of decimal places.
    """
    return f"{x * 100:.{digits}f}%"


def read(path: str, **kw):
    """
    Load a CSV file using the provided keyword arguments.
    Return None if the file does not exist.
    """
    if not os.path.exists(path):
        print(f"\n(skipped: {path} not found)")
        return None
    return pd.read_csv(path, **kw)


def distribution(values: pd.Series, tiers: pd.Series) -> pd.DataFrame:
    """
    Group observation counts into predefined intervals
    and return a distribution table by occurrence tier,
    including row and column totals.
    """
    # Assign each species to an observation count interval.
    binned = pd.cut(values, bins=BINS, labels=BIN_LABELS, right=False)

    # Count species in each observation count interval for each tier.
    table = pd.crosstab(tiers, binned).reindex(columns=BIN_LABELS, fill_value=0)

    # Add row and column totals.
    table["total"] = table.sum(axis=1)
    table.loc["total"] = table.sum()

    return table


# =============================== SPECIES LIST ===============================
def species_report(sp: pd.DataFrame) -> None:
    """
    Print species list statistics, including occurrence categories,
    status combinations, tiers and Catalogue of Life matching results.
    """
    # Display the total number of species list entries.
    title("1. SPECIES LIST (species.csv)")
    print(f"positions: {len(sp)}")

    # Display the distribution of AERC occurrence categories.
    print("\ncategories (AERC):")
    print(sp["category"].value_counts().sort_index().to_string())

    # Display occurrence status combinations and their frequencies.
    print(f"\ndifferent status combinations: {sp['status'].nunique()}")
    print(sp["status"].str.strip().value_counts().to_string())

    # Display the distribution of species across occurrence tiers.
    print("\ntiers:")
    print(sp["tier"].value_counts().sort_index().to_string())

    # Report COL matching statistics if taxonomic information is available.
    if "col_match_type" in sp.columns:
        title("2. CATALOGUE OF LIFE MATCHING")

        # Display match types and identify missing or duplicated COL identifiers.
        print("match type:")
        print(sp["col_match_type"].value_counts().to_string())
        print(f"\nrows without a COL id: {int(sp['col_key'].isna().sum())}")
        print(f"duplicated COL ids: {int(sp['col_key'].dropna().duplicated().sum())}")

        # Compare species search names with accepted COL names.
        identical = sp["search_name"] == sp["col_name"]
        synonym = (~identical) & (sp["col_status"].astype(str).str.upper() == "SYNONYM")

        # Display identical names, recognised synonyms and remaining name differences.
        print(f"name identical to the accepted COL name: {int(identical.sum())}")
        print(f"recognised as a synonym: {int(synonym.sum())}")
        print(f"replaced by hand: {int((~identical & ~synonym).sum())}")

        # Display detailed information about names that differ from COL.
        print("\nnames that differ from COL:")
        print(sp.loc[~identical, ["search_name", "col_name", "col_status"]].to_string(index=False))


# =============================== OBSERVATION AVAILABILITY ===============================


def counts_report(pc: pd.DataFrame) -> None:
    """
    Print observation availability statistics for all countries
    and Poland, including distributions by occurrence tier,
    median counts and species with high or low availability.
    """
    title("3. AVAILABLE PHOTOS, ALL COUNTRIES (photo_counts.csv)")

    # Check whether filtering by record license affects observation counts.
    print(f"n_all equals n_open for every species: {bool((pc['n_all'] == pc['n_open']).all())}")

    # Display the global observation count distribution by tier.
    table = distribution(pc["n_all"], pc["tier"])
    print("\nspecies per number of observations, by tier:")
    print(table.to_string())

    # Calculate the number and percentage of species with at least 500 observations.
    n500 = table.loc["total", ">=500"]
    print(f"\nspecies with >= 500 observations: {int(n500)} of {len(pc)} ({pct(n500 / len(pc))})")
    for t in sorted(pc["tier"].unique()):
        n, tot = int(table.loc[t, ">=500"]), int(table.loc[t, "total"])
        print(f"  tier {t}: {n} of {tot} ({pct(n / tot)})")

    # Calculate the median observation count for each tier.
    print("\nmedian number of observations per species, by tier:")
    print(pc.groupby("tier")["n_all"].median().to_string())

    # Identify the species with the largest number of observations.
    top = pc.loc[pc["n_all"].idxmax()]
    print(f"\nlargest number of observations: {int(top['n_all'])} ({top['latin_name']}, tier {top['tier']})")

    # Identify species with fewer than 50 observations.
    few = pc[pc["n_all"] < 50].sort_values("n_all")
    print(f"species with fewer than 50 observations: {len(few)}")
    print(few[["latin_name", "tier", "n_all"]].to_string(index=False))

    title("4. AVAILABLE PHOTOS FROM POLAND")

    # Display the total and median number of observations from Poland.
    pl = pc["n_poland"]
    print(f"observations from Poland, total: {int(pl.sum())}")
    print(f"median per species: {pl.median():g}")

    # Count species with different levels of observation availability in Poland.
    print(f"species with none: {int((pl == 0).sum())}")
    print(f"species with 1-49: {int(((pl >= 1) & (pl < 50)).sum())}")

    at_least_50 = pc[pl >= 50]
    print(f"species with >= 50: {len(at_least_50)} ({pct(len(at_least_50) / len(pc))}), "
          f"of which in tier 1: {int((at_least_50['tier'] == 1).sum())}")

    # Display the Polish observation count distribution by tier.
    print("\nspecies per number of observations from Poland, by tier:")
    print(distribution(pl, pc["tier"]).to_string())

    # Identify the three species with the most observations from Poland.
    print("\nthree largest numbers from Poland:")
    print(pc.nlargest(3, "n_poland")[["latin_name", "n_poland"]].to_string(index=False))


# =============================== PILOT SAMPLE ===============================
def pilot_report(pilot: pd.DataFrame, pc) -> None:
    """
    Print pilot sample statistics, including photo and observation counts,
    observer and author information, photo licenses, missing geographical
    metadata and observation availability for pilot species.
    """
    title("5. PILOT SAMPLE (pilot/pilot_records.csv)")

    # Display species, photo and unique observation counts.
    n = len(pilot)
    obs = pilot["occurrence_id"].nunique()
    print(f"species: {pilot['latin_name'].nunique()}")
    print(f"photos: {n}")
    print(f"observations: {obs}")
    print(f"photos per observation: {n / obs:.2f}")

    # Calculate the proportion of matching observer and photo creator values.
    same = (pilot["observer"].fillna("") == pilot["media_creator"].fillna("")).mean()
    print(f"author is the observer: {pct(same)}")

    # Find the largest number of photos contributed by one observer for one species.
    print(f"most photos of one species from one user: {int(pilot.groupby(['latin_name', 'observer']).size().max())}")

    # Identify photos with NoDerivatives (ND) or ShareAlike (SA) license terms.
    lic = pilot["media_license"].fillna("").str.lower()
    nd_sa = lic.str.contains("-nd") | lic.str.contains("-sa")
    print(f"licence with ND or SA: {int(nd_sa.sum())} ({pct(nd_sa.mean())})")

    # Identify photos with missing country codes or geographical coordinates.
    no_country = int(pilot["country"].isna().sum())
    print(f"no country code: {no_country} ({pct(no_country / n)})")

    no_coord = int((pilot["latitude"].isna() | pilot["longitude"].isna()).sum())
    print(f"no coordinates: {no_coord} ({pct(no_coord / n)})")

    # Display the range of observation availability for pilot species, if available.
    if pc is not None:
        n_all = pc.loc[pc["latin_name"].isin(pilot["latin_name"]), "n_all"]
        if len(n_all):
            print(f"observations per pilot species: from {int(n_all.min())} to {int(n_all.max())}")


# =============================== DOWNLOADED PHOTOS ===============================
def download_report(meta: pd.DataFrame, selection_rows) -> None:
    """
    Print statistics on selected and downloaded photos, including
    geographical distribution, licenses, photo counts per species
    and tier, disk usage and missing image files.
    """
    title("6. SELECTED AND DOWNLOADED PHOTOS (dataset_metadata.csv)")

    # Display the total number of downloaded photos and species.
    n = len(meta)
    print(f"photos: {n}")
    print(f"species: {meta['col_key'].nunique()}")

    # Display the geographical distribution of downloaded photos.
    print(f"from Europe: {int((meta['continent'] == 'EUROPE').sum())} ({pct((meta['continent'] == 'EUROPE').mean())})")
    print(f"from Poland: {int((meta['country'] == 'PL').sum())} ({pct((meta['country'] == 'PL').mean())})")

    # Display photo license counts and percentages.
    print("\nlicences:")
    for name, count in meta["licence"].value_counts().items():
        print(f"  {name}: {count} ({pct(count / n)})")

    # Count downloaded photos per species and compare with the 300-photo target.
    per_species = meta.groupby("latin_name").size()
    print(f"\nspecies with the full 300 photos: {int((per_species == 300).sum())}")

    below = per_species[per_species < 300].sort_values()
    print(f"species with fewer than 300 photos: {len(below)}")
    print(below.to_string())

    # Display minimum, median and maximum photo counts per species.
    print(f"\nphotos per species: min {per_species.min()}, median {per_species.median():g}, max {per_species.max()}")

    # Display the number of downloaded photos per tier.
    print("\nphotos per tier:")
    print(meta["tier"].value_counts().sort_index().to_string())

    # Compare the number of selected photos with the number of downloaded photos.
    if selection_rows is not None:
        print(f"\nrows in selection.csv: {selection_rows}"
              f"{'' if selection_rows == n else '   (differs from dataset_metadata.csv)'}")

    # Inspect downloaded image files if the image directory exists.
    if os.path.isdir("images"):
        # Calculate the total file count and disk usage.
        files = sum(len(f) for _, _, f in os.walk("images"))
        size = sum(os.path.getsize(os.path.join(d, x)) for d, _, f in os.walk("images") for x in f)

        print(f"\nfiles in images/: {files}")
        print(f"size of images/: {size / 1024 ** 3:.2f} GiB = {size / 1e9:.2f} GB")

        # Verify that image files listed in the metadata exist on disk.
        print(f"photos from the metadata missing on disk: {int((~meta['file_path'].map(os.path.exists)).sum())}")


# =============================== DATASET SPLITS ===============================
def splits_report(sp: pd.DataFrame) -> None:
    """
    Print training, validation and test split statistics,
    including geographical distribution, species representation,
    split proportions and observer separation within species.
    """
    title("7. SPLIT INTO TRAIN / VAL / TEST (splits.csv)")

    # Display the total number of photos and species included in the splits.
    n = len(sp)
    print(f"photos: {n}")
    print(f"species: {sp['col_key'].nunique()}")

    # Count total, European and Polish photos in each split.
    tab = sp.groupby("split").agg(photos=("file_path", "size"),
                                  europe=("continent", lambda s: int((s == "EUROPE").sum())),
                                  poland=("country", lambda s: int((s == "PL").sum()))
                                  ).reindex(SPLITS)

    # Calculate split proportions and the proportion of Polish photos within each split.
    tab["share"] = (tab["photos"] / n).map(pct)
    tab["poland_share"] = (tab["poland"] / tab["photos"]).map(pct)

    # Add overall totals and display the split summary.
    tab.loc["total"] = [
        tab["photos"].sum(),
        tab["europe"].sum(),
        tab["poland"].sum(),
        pct(1),
        pct(tab["poland"].sum() / n)
    ]
    print("\nphotos per set:")
    print(tab.to_string())

    # Count photos per species in each split and report the minimum counts.
    per = sp.groupby(["col_key", "split"]).size().unstack(fill_value=0).reindex(columns=SPLITS, fill_value=0)
    print("\nfewest photos of one species in each set:", {s: int(per[s].min()) for s in SPLITS})

    # Calculate the range of training set proportions across species.
    train_share = per["train"] / per.sum(axis=1)
    print(f"train share per species: from {pct(train_share.min())} to {pct(train_share.max())}")

    # Verify that each observer appears in only one split within a species.
    sets = sp.groupby(["col_key", "observer_id"])["split"].nunique()
    print(f"observers in more than one set of the same species: {int((sets > 1).sum())}")

    # Display the number of unique species per tier included in the modelled dataset.
    print("species per tier in the modelled set:",
          sp.drop_duplicates("col_key")["tier"].value_counts().sort_index().to_dict())


# =============================== MAIN ===============================

def main() -> None:
    # Load the species list and report species and COL matching statistics.
    species = read("species.csv", dtype={"col_key": str})
    if species is not None:
        species_report(species)

    # Load observation counts and report photo availability.
    counts = read("photo_counts.csv", dtype={"col_key": str})
    if counts is not None:
        counts_report(counts)

    # Load and analyse the pilot sample.
    pilot = read(os.path.join("pilot", "pilot_records.csv"))
    if pilot is not None:
        pilot_report(pilot, counts)

    # Load metadata and report selected and downloaded photo statistics.
    metadata = read("dataset_metadata.csv", dtype={"col_key": str, "observer_id": str})
    selection_rows = len(pd.read_csv("selection.csv", usecols=["col_key"])) if os.path.exists("selection.csv") else None
    if metadata is not None:
        download_report(metadata, selection_rows)

    # Load dataset splits and report their statistics.
    splits = read("splits.csv", dtype={"col_key": str, "observer_id": str})
    if splits is not None:
        splits_report(splits)


if __name__ == "__main__":
    main()
