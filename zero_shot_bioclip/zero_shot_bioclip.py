"""
ZERO-SHOT BASELINE WITH BioCLIP / BioCLIP 2

The model gets only the species names and decides which name fits a photo best.

Usage (run from the folder zero_shot_bioclip/; the dataset is in ../dataset):
# 5a: choose the template on a random sample of the validation set.
    python zero_shot_bioclip.py --splits ../dataset/splits.csv --image-root ../dataset --output-dir results --split val --limit 2000 --templates "{name}" "a photo of {name}." "a photo of Aves {name}." "a photo of the bird species {name}."

# 5b: final run on the whole test set, with the one chosen template "a photo of {name}."
    python zero_shot_bioclip.py --splits ../dataset/splits.csv --image-root ../dataset --output-dir results --split test --templates "a photo of {name}."

# 5c: alias diagnostic (validation set only) compare the two.
    # 5c.1:
    python zero_shot_bioclip.py --splits ../dataset/splits.csv --image-root ../dataset --output-dir results --split val --templates "a photo of {name}." --aliases aliases.csv --only-aliased --baseline
    # 5c.2:
    python zero_shot_bioclip.py --splits ../dataset/splits.csv --image-root ../dataset --output-dir results --split val --templates "a photo of {name}." --aliases aliases.csv --only-aliased

# Same steps for BioCLIP 2: add --model bioclip2 (default: bioclip). The CSVs go to
# <output-dir>/<model> (results/bioclip, results/bioclip2); BioCLIP 2 files also get the
# prefix zero_shot_bioclip2_..., e.g.
    python zero_shot_bioclip.py --model bioclip2 --splits ../dataset/splits.csv --image-root ../dataset --output-dir results --split val --limit 2000 --templates "{name}" "a photo of {name}." "a photo of Aves {name}." "a photo of the bird species {name}." --workers 4

Needs: pip install torch torchvision open_clip_torch pandas pillow scikit-learn
Models (open_clip): hf-hub:imageomics/bioclip (--model bioclip, ViT-B/16),
                    hf-hub:imageomics/bioclip-2 (--model bioclip2, ViT-L/14).
BioCLIP runs on the CPU (slow, which is why 5a uses --limit 2000); BioCLIP 2 needs a GPU.

Input:  splits.csv (output of make_splits.py) and the photos (--image-root), for 5c also aliases.csv

Output:
# 5a:
      zero_shot_val_t1.csv, zero_shot_val_t2.csv, zero_shot_val_t3.csv, zero_shot_val_t4.csv,
# 5b:
      zero_shot_test_t1.csv
# 5c:
      # 5c.1: zero_shot_val_t1_aliased_only_baseline.csv
      # 5c.2: zero_shot_val_t1_aliased_only_aliases.csv

Rules:
    The text template is chosen on the validation set (5a). The test set is used once (5b),
    with one template (more than one template on --split test is refused), so that the
    result is not tuned on the test photos.

5c (alias diagnostic, validation set only):
    --aliases aliases.csv   for the listed species the model gets the alias (e.g. an older
                            scientific name) in the text prompt; the photos are still scored
                            against the original species
    --only-aliased          evaluate only the photos of the listed species (about a minute)
    --baseline              same photos, but the original names in the prompts
    Run 5c.1 (--baseline) and 5c.2 and compare the results with summarize_results.py.
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

try:
    import torch
except ImportError:      # the metrics below work without torch
    torch = None

MODEL_IDS = {"bioclip": "hf-hub:imageomics/bioclip",
             "bioclip2": "hf-hub:imageomics/bioclip-2"}
DEFAULT_TEMPLATE = "a photo of {name}."


# ===================================================================== data


def species_name(latin_name: str) -> str:
    """Name used as the class label (drops suffixes such as "forma urbana")."""
    return re.sub(r"\s+forma\s+\w+$", "", latin_name)


def fix_path(path: str, root: str) -> str:
    """Paths in splits.csv were written on Windows (backslashes); make them work everywhere."""
    return os.path.join(root, path.replace("\\", "/"))


def load_split(splits_file: str, split: str, limit, seed: int, root: str):
    """Return (rows of the chosen split, list of all class names)."""
    df = pd.read_csv(splits_file, dtype={"col_key": str, "observer_id": str})
    df["name"] = df["latin_name"].map(species_name)
    class_names = sorted(df["name"].unique())       # classes come from all splits
    df = df[df["split"] == split].copy()
    if limit and limit < len(df):
        df = df.sample(n=limit, random_state=seed)   # random photos, for a quick check only
    df["path"] = [fix_path(p, root) for p in df["file_path"]]
    index = {name: i for i, name in enumerate(class_names)}
    df["label"] = df["name"].map(index)
    return df.reset_index(drop=True), class_names


def load_aliases(path: str, class_names: list) -> dict:
    """Read {name: alias}; rows with an empty alias are ignored, unknown names are an error."""
    table = pd.read_csv(path, dtype=str).fillna("")
    unknown = sorted(set(table["name"]) - set(class_names))
    if unknown:
        raise SystemExit(f"Names in {path} that are not classes: {unknown}")
    return {r.name: r.alias.strip() for r in table.itertuples() if r.alias.strip()}


# ================================================================== metrics


def wilson_interval(correct: int, n: int, z: float = 1.96):
    """95% confidence interval for a proportion (Wilson)."""
    if n == 0:
        return None
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def compute_metrics(scores: np.ndarray, labels: np.ndarray, tiers: np.ndarray, countries: np.ndarray):
    """scores: photos x classes. Returns (metrics dict, top-5 class indices)."""
    top5 = np.argsort(-scores, axis=1)[:, :5]
    pred = top5[:, 0]
    correct1 = pred == labels
    correct5 = (top5 == labels[:, None]).any(axis=1)
    present = np.unique(labels)

    metrics = {
        "n": int(len(labels)),
        "top1": float(correct1.mean()),
        "top5": float(correct5.mean()),
        "macro_f1": float(f1_score(labels, pred, labels=present, average="macro", zero_division=0)),
        "by_tier": {int(t): (int((tiers == t).sum()), float(correct1[tiers == t].mean()))
                    for t in np.unique(tiers)},
    }
    poland = countries == "PL"
    n_pl = int(poland.sum())
    metrics["poland"] = (n_pl,
                         float(correct1[poland].mean()) if n_pl else None,
                         wilson_interval(int(correct1[poland].sum()), n_pl))
    return metrics, top5


def print_metrics(metrics: dict) -> None:
    print(f"  photos: {metrics['n']}")
    print(f"  top-1: {metrics['top1']:.1%}   top-5: {metrics['top5']:.1%}   macro-F1: {metrics['macro_f1']:.3f}")
    for tier, (n, acc) in metrics["by_tier"].items():
        print(f"  tier {tier}: top-1 {acc:.1%}  (n={n})")
    n_pl, acc_pl, ci = metrics["poland"]
    if n_pl:
        print(f"  photos from Poland: top-1 {acc_pl:.1%}  (n={n_pl}, 95% CI {ci[0]:.1%}-{ci[1]:.1%})")


# ===================================================================== model


if torch is not None:
    class PhotoDataset(torch.utils.data.Dataset):
        def __init__(self, paths, preprocess):
            self.paths, self.preprocess = paths, preprocess

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            from PIL import Image
            with Image.open(self.paths[i]) as image:
                return self.preprocess(image.convert("RGB"))


def load_model(device: str, model_id: str):
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(model_id)
    tokenizer = open_clip.get_tokenizer(model_id)
    return model.to(device).eval(), preprocess, tokenizer


def encode_images(model, preprocess, paths, device, batch_size, workers) -> np.ndarray:
    loader = torch.utils.data.DataLoader(PhotoDataset(paths, preprocess),
                                         batch_size=batch_size, num_workers=workers)
    chunks = []
    with torch.inference_mode():
        for i, batch in enumerate(loader, 1):
            features = model.encode_image(batch.to(device))
            chunks.append((features / features.norm(dim=-1, keepdim=True)).cpu())
            if i % 20 == 0:
                print(f"  encoded {min(i * batch_size, len(paths))}/{len(paths)} photos")
    return torch.cat(chunks).numpy()


def encode_text(model, tokenizer, names, template, device) -> np.ndarray:
    prompts = [template.format(name=n) for n in names]
    with torch.inference_mode():
        features = model.encode_text(tokenizer(prompts).to(device))
        return (features / features.norm(dim=-1, keepdim=True)).cpu().numpy()


# ====================================================================== main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=list(MODEL_IDS), default="bioclip",
                        help="which model to use (default: bioclip)")
    parser.add_argument("--splits", default="splits.csv")
    parser.add_argument("--output-dir", default=".",
                        help="root folder of the results; the CSVs go to <output-dir>/<model> "
                             "(results/bioclip, results/bioclip2)")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--image-root", default=".", help="folder that contains images/")
    parser.add_argument("--templates", nargs="+", default=[DEFAULT_TEMPLATE],
                        help='text templates with {name}, e.g. "a photo of {name}."')
    parser.add_argument("--limit", type=int, default=None, help="random sample of photos (quick check)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0, help="keep 0 on Windows")
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda when available)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only-aliased", action="store_true",
                        help="evaluate only the photos of species listed in --aliases (fast diagnostic)")
    parser.add_argument("--baseline", action="store_true",
                        help="with --only-aliased: same photos, but the original names in the prompts")
    parser.add_argument("--aliases", default=None,
                        help="CSV (name, alias): use the alias in the text prompt (validation only)")
    args = parser.parse_args()

    if args.split == "test" and len(args.templates) != 1:
        parser.error("use exactly one template on the test set; choose it on the validation set first")
    if args.aliases and args.split == "test":
        parser.error("--aliases is a diagnostic: use it on --split val, not on test")
    if torch is None:
        raise SystemExit("PyTorch is not installed: pip install torch torchvision open_clip_torch")

    args.output_dir = os.path.join(args.output_dir, args.model)
    os.makedirs(args.output_dir, exist_ok=True)
    df, class_names = load_split(args.splits, args.split, args.limit, args.seed, args.image_root)
    aliases = load_aliases(args.aliases, class_names) if args.aliases else {}
    if args.only_aliased:
        if not aliases:
            parser.error("--only-aliased needs --aliases with at least one alias filled in")
        df = df[df["name"].isin(aliases)].reset_index(drop=True)
    if args.baseline:
        aliases = {}           # the species were selected above, but the prompts keep the original names
    missing = [p for p in df["path"] if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"{len(missing)} photos not found, e.g. {missing[:3]}. Check --image-root.")
    print(f"Split: {args.split}   photos: {len(df)}   classes: {len(class_names)}")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess, tokenizer = load_model(device, MODEL_IDS[args.model])
    print(f"Model: {MODEL_IDS[args.model]}. Device: {device}. Encoding photos...")
    image_features = encode_images(model, preprocess, list(df["path"]), device, args.batch_size, args.workers)

    prompt_names = [aliases.get(n, n) for n in class_names]
    if aliases:
        print(f"Aliases used for {len(aliases)} species")

    labels = df["label"].to_numpy()
    tiers = df["tier"].to_numpy()
    countries = df["country"].fillna("").to_numpy()
    for i, template in enumerate(args.templates, 1):
        text_features = encode_text(model, tokenizer, prompt_names, template, device)
        scores = 100.0 * image_features @ text_features.T
        metrics, top5 = compute_metrics(scores, labels, tiers, countries)
        print(f"\nTemplate {i}: {template!r}")
        print_metrics(metrics)

        names = np.array(class_names)
        out = df[["file_path", "latin_name", "tier", "country"]].copy()
        out["pred_top1"] = names[top5[:, 0]]
        out["pred_top5"] = [";".join(row) for row in names[top5]]
        out["correct_top1"] = top5[:, 0] == labels
        suffix = ("_aliased_only" if args.only_aliased else "") + ("_baseline" if args.baseline else "_aliases" if aliases else "")
        prefix = "zero_shot" if args.model == "bioclip" else f"zero_shot_{args.model}"
        path = os.path.join(args.output_dir, f"{prefix}_{args.split}_t{i}{suffix}.csv")
        out.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"  saved: {path}")


if __name__ == "__main__":
    main()