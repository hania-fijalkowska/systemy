"""
Print all the numbers that describe the dataset.

Usage (run from the folder dataset/):
    python dataset_report.py
    python dataset_report.py > dataset_report.txt        # save the report to a file

Reads (each part is skipped when its file is missing):
    species.csv               list of species, tiers, Catalogue of Life matches
    photo_counts.csv          number of available observations per species
    pilot/pilot_records.csv   metadata of the pilot sample
    dataset_metadata.csv      the photos that were actually downloaded
    selection.csv             output of build_dataset.py select (row count only)
    splits.csv                train / val / test assignment
    images/                   the downloaded photos

Nothing is changed and author names are never printed.
"""
import os

import numpy as np
import pandas as pd

BINS = [0, 1, 50, 200, 500, np.inf]
BIN_LABELS = ["0", "1-49", "50-199", "200-499", ">=500"]
SPLITS = ["train", "val", "test"]


def title(text: str) -> None:
    print(f"\n{'=' * 8} {text} {'=' * 8}")


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def read(path: str, **kw):
    if not os.path.exists(path):
        print(f"\n(skipped: {path} not found)")
        return None
    return pd.read_csv(path, **kw)


def distribution(values: pd.Series, tiers: pd.Series) -> pd.DataFrame:
    binned = pd.cut(values, bins=BINS, labels=BIN_LABELS, right=False)
    table = pd.crosstab(tiers, binned).reindex(columns=BIN_LABELS, fill_value=0)
    table["total"] = table.sum(axis=1)
    table.loc["total"] = table.sum()
    return table


# ------------------------------------------------------------------ species list
def species_report(sp: pd.DataFrame) -> None:
    title("1. SPECIES LIST (species.csv)")
    print(f"positions: {len(sp)}")
    print("\ncategories (AERC):")
    print(sp["category"].value_counts().sort_index().to_string())
    print(f"\ndifferent status combinations: {sp['status'].nunique()}")
    print(sp["status"].str.strip().value_counts().head(8).to_string())
    print("\ntiers:")
    print(sp["tier"].value_counts().sort_index().to_string())

    if "col_match_type" in sp.columns:
        title("2. CATALOGUE OF LIFE MATCHING")
        print("match type:")
        print(sp["col_match_type"].value_counts().to_string())
        print(f"\nrows without a COL id: {int(sp['col_key'].isna().sum())}")
        print(f"duplicated COL ids: {int(sp['col_key'].dropna().duplicated().sum())}")
        identical = sp["search_name"] == sp["col_name"]
        synonym = (~identical) & (sp["col_status"].astype(str).str.upper() == "SYNONYM")
        print(f"name identical to the accepted COL name: {int(identical.sum())}")
        print(f"recognised as a synonym: {int(synonym.sum())}")
        print(f"replaced by hand: {int((~identical & ~synonym).sum())}")
        print("\nnames that differ from COL:")
        print(sp.loc[~identical, ["search_name", "col_name", "col_status"]].to_string(index=False))


# ------------------------------------------------------------------ availability
def counts_report(pc: pd.DataFrame) -> None:
    title("3. AVAILABLE PHOTOS, ALL COUNTRIES (photo_counts.csv)")
    print(f"n_all equals n_open for every species: {bool((pc['n_all'] == pc['n_open']).all())}")
    table = distribution(pc["n_all"], pc["tier"])
    print("\nspecies per number of observations, by tier:")
    print(table.to_string())
    n500 = table.loc["total", ">=500"]
    print(f"\nspecies with >= 500 observations: {int(n500)} of {len(pc)} ({pct(n500 / len(pc))})")
    for t in sorted(pc["tier"].unique()):
        n, tot = int(table.loc[t, ">=500"]), int(table.loc[t, "total"])
        print(f"  tier {t}: {n} of {tot} ({pct(n / tot)})")
    print("\nmedian number of observations per species, by tier:")
    print(pc.groupby("tier")["n_all"].median().to_string())
    top = pc.loc[pc["n_all"].idxmax()]
    print(f"\nlargest number of observations: {int(top['n_all'])} ({top['latin_name']}, tier {top['tier']})")
    few = pc[pc["n_all"] < 50].sort_values("n_all")
    print(f"species with fewer than 50 observations: {len(few)}")
    print(few[["latin_name", "tier", "n_all"]].to_string(index=False))

    title("4. AVAILABLE PHOTOS FROM POLAND")
    pl = pc["n_poland"]
    print(f"observations from Poland, total: {int(pl.sum())}")
    print(f"median per species: {pl.median():g}")
    print(f"species with none: {int((pl == 0).sum())}")
    print(f"species with 1-49: {int(((pl >= 1) & (pl < 50)).sum())}")
    at_least_50 = pc[pl >= 50]
    print(f"species with >= 50: {len(at_least_50)} ({pct(len(at_least_50) / len(pc))}), "
          f"of which in tier 1: {int((at_least_50['tier'] == 1).sum())}")
    print("\nspecies per number of observations from Poland, by tier:")
    print(distribution(pl, pc["tier"]).to_string())
    print("\nthree largest numbers from Poland:")
    print(pc.nlargest(3, "n_poland")[["latin_name", "n_poland"]].to_string(index=False))


# ------------------------------------------------------------------ pilot
def pilot_report(pilot: pd.DataFrame, pc) -> None:
    title("5. PILOT SAMPLE (pilot/pilot_records.csv)")
    n = len(pilot)
    obs = pilot["occurrence_id"].nunique()
    print(f"species: {pilot['latin_name'].nunique()}")
    print(f"photos: {n}")
    print(f"observations: {obs}")
    print(f"photos per observation: {n / obs:.2f}")
    same = (pilot["observer"].fillna("") == pilot["media_creator"].fillna("")).mean()
    print(f"author is the observer: {pct(same)}")
    print(f"most photos of one species from one user: {int(pilot.groupby(['latin_name', 'observer']).size().max())}")
    lic = pilot["media_license"].fillna("").str.lower()
    nd_sa = lic.str.contains("-nd") | lic.str.contains("-sa")
    print(f"licence with ND or SA: {int(nd_sa.sum())} ({pct(nd_sa.mean())})")
    no_country = int(pilot["country"].isna().sum())
    print(f"no country code: {no_country} ({pct(no_country / n)})")
    no_coord = int((pilot["latitude"].isna() | pilot["longitude"].isna()).sum())
    print(f"no coordinates: {no_coord} ({pct(no_coord / n)})")
    if pc is not None:
        n_all = pc.loc[pc["latin_name"].isin(pilot["latin_name"]), "n_all"]
        if len(n_all):
            print(f"observations per pilot species: from {int(n_all.min())} to {int(n_all.max())}")


# ------------------------------------------------------------------ downloaded photos
def download_report(meta: pd.DataFrame, selection_rows) -> None:
    title("6. SELECTED AND DOWNLOADED PHOTOS (dataset_metadata.csv)")
    n = len(meta)
    print(f"photos: {n}")
    print(f"species: {meta['col_key'].nunique()}")
    print(f"from Europe: {int((meta['continent'] == 'EUROPE').sum())} ({pct((meta['continent'] == 'EUROPE').mean())})")
    print(f"from Poland: {int((meta['country'] == 'PL').sum())} ({pct((meta['country'] == 'PL').mean())})")
    print("\nlicences:")
    for name, count in meta["licence"].value_counts().items():
        print(f"  {name}: {count} ({pct(count / n)})")
    per_species = meta.groupby("latin_name").size()
    print(f"\nspecies with the full 300 photos: {int((per_species == 300).sum())}")
    below = per_species[per_species < 300].sort_values()
    print(f"species with fewer than 300 photos: {len(below)}")
    print(below.to_string())
    print(f"\nphotos per species: min {per_species.min()}, median {per_species.median():g}, max {per_species.max()}")
    print("\nphotos per tier:")
    print(meta["tier"].value_counts().sort_index().to_string())
    if selection_rows is not None:
        print(f"\nrows in selection.csv: {selection_rows}"
              f"{'' if selection_rows == n else '   (differs from dataset_metadata.csv)'}")

    if os.path.isdir("images"):
        files = sum(len(f) for _, _, f in os.walk("images"))
        size = sum(os.path.getsize(os.path.join(d, x)) for d, _, f in os.walk("images") for x in f)
        print(f"\nfiles in images/: {files}")
        print(f"size of images/: {size / 1024 ** 3:.2f} GiB = {size / 1e9:.2f} GB")
        print(f"photos from the metadata missing on disk: {int((~meta['file_path'].map(os.path.exists)).sum())}")


# ------------------------------------------------------------------ splits
def splits_report(sp: pd.DataFrame) -> None:
    title("7. SPLIT INTO TRAIN / VAL / TEST (splits.csv)")
    n = len(sp)
    print(f"photos: {n}")
    print(f"species: {sp['col_key'].nunique()}")
    tab = sp.groupby("split").agg(photos=("file_path", "size"),
                                  europe=("continent", lambda s: int((s == "EUROPE").sum())),
                                  poland=("country", lambda s: int((s == "PL").sum()))).reindex(SPLITS)
    tab["share"] = (tab["photos"] / n).map(pct)
    tab["poland_share"] = (tab["poland"] / tab["photos"]).map(pct)
    tab.loc["total"] = [tab["photos"].sum(), tab["europe"].sum(), tab["poland"].sum(), pct(1), pct(tab["poland"].sum() / n)]
    print("\nphotos per set:")
    print(tab.to_string())

    per = sp.groupby(["col_key", "split"]).size().unstack(fill_value=0).reindex(columns=SPLITS, fill_value=0)
    print("\nfewest photos of one species in each set:", {s: int(per[s].min()) for s in SPLITS})
    train_share = per["train"] / per.sum(axis=1)
    print(f"train share per species: from {pct(train_share.min())} to {pct(train_share.max())}")
    sets = sp.groupby(["col_key", "observer_id"])["split"].nunique()
    print(f"observers in more than one set of the same species: {int((sets > 1).sum())}")
    print("species per tier in the modelled set:", sp.drop_duplicates("col_key")["tier"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    species = read("species.csv", dtype={"col_key": str})
    if species is not None:
        species_report(species)
    counts = read("photo_counts.csv", dtype={"col_key": str})
    if counts is not None:
        counts_report(counts)
    pilot = read(os.path.join("pilot", "pilot_records.csv"))
    if pilot is not None:
        pilot_report(pilot, counts)
    metadata = read("dataset_metadata.csv", dtype={"col_key": str, "observer_id": str})
    selection_rows = len(pd.read_csv("selection.csv", usecols=["col_key"])) if os.path.exists("selection.csv") else None
    if metadata is not None:
        download_report(metadata, selection_rows)
    splits = read("splits.csv", dtype={"col_key": str, "observer_id": str})
    if splits is not None:
        splits_report(splits)