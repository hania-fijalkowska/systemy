"""
Fine-tune an image classifier (ViT-B/16 pretrained on ImageNet) on the bird photos.

Where the results go: --run-name NAME writes to runs/<family>/NAME, where <family> is
"bioclip" or "bioclip2" (for --model bioclip / bioclip2) and "vit" for every timm model.
Use the same --model and --run-name again for --resume and --final-test.
(--output-dir PATH sets the folder directly instead, e.g. for a quick check.)

Usage (quick check, a few minutes, also works without a GPU):
    python train_classifier.py --limit-train 512 --limit-val 256 --epochs 1 --batch-size 16 --workers 2 --output-dir runs/check

Usage (real run on the cluster, results in runs/vit/vit_b16):
    python train_classifier.py --epochs 15 --batch-size 128 --workers 8 --run-name vit_b16

After training, evaluate the best model once on the test set (do this only once per final model):
    python train_classifier.py --run-name vit_b16 --final-test --epochs 0

Usage (BioCLIP, same protocol; the classifier starts from the zero-shot text vectors):
    python train_classifier.py --model bioclip --run-name bioclip_b16          (-> runs/bioclip/bioclip_b16)
    python train_classifier.py --model bioclip2 --image-size 336 --run-name bioclip2_336_lr5e-6 --lr 5e-6
    (higher resolution: add --image-size; use the same value again with --final-test)

Needs: torch, torchvision, timm, pandas, pillow (and open_clip_torch for BioCLIP)

Input:  splits.csv (output of make_splits.py) and the photos (--image-root)
Output (in --output-dir):
    config.json          all settings of the run
    history.csv          one row per epoch: train/validation loss, validation top-1 and top-5
    best.pt              weights of the epoch with the best validation top-1
    last.pt              state after the last finished epoch (used by --resume)
    predictions_val.csv  predictions of the best model on the validation set
    predictions_test.csv predictions on the test set (only with --final-test)

The prediction files have the same columns as the files of zero_shot_bioclip.py, so
summarize_results.py and analyze_predictions.py work on them unchanged.

The classes are the sorted species names of all splits, exactly as in zero_shot_bioclip.py.
The test set is not used for any choice during training; it is touched only by --final-test.
"""
import argparse
import json
import math
import os
import random
import re
import time

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except ImportError:      # the data and metric code below works without torch
    torch = None

MODEL_NAME = "vit_base_patch16_224.augreg_in21k_ft_in1k"
BIOCLIP = "bioclip"                       # value of --model that selects BioCLIP (open_clip)
BIOCLIP_ID = "hf-hub:imageomics/bioclip"
BIOCLIP2 = "bioclip2"                     # BioCLIP 2 (ViT-L/14), same code path as BioCLIP
BIOCLIP2_ID = "hf-hub:imageomics/bioclip-2"
CLIP_MODELS = {BIOCLIP: (BIOCLIP_ID, "ViT-B-16"), BIOCLIP2: (BIOCLIP2_ID, "ViT-L-14")}
DEFAULT_TEMPLATE = "a photo of {name}."   # the template chosen on the validation set (step 5)
TIMM_FAMILY = "vit"                       # runs/<family>/ folder used for every timm model


def resolve_output_dir(model: str, run_name, output_dir, runs_dir: str = "runs"):
    """--output-dir wins; otherwise runs/<family>/<run name>. Returns None when neither is given."""
    if output_dir:
        return output_dir
    if not run_name:
        return None
    family = model if model in CLIP_MODELS else TIMM_FAMILY
    return os.path.join(runs_dir, family, run_name)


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


# ================================================================== metrics


def top_k_accuracy(top5: np.ndarray, labels: np.ndarray):
    """top5: photos x 5 class indices (best first). Returns (top-1, top-5)."""
    top1 = float((top5[:, 0] == labels).mean())
    top5_acc = float((top5 == labels[:, None]).any(axis=1).mean())
    return top1, top5_acc


def predictions_frame(df: pd.DataFrame, top5: np.ndarray, class_names: list) -> pd.DataFrame:
    """Same columns as the files written by zero_shot_bioclip.py."""
    names = np.array(class_names)
    out = df[["file_path", "latin_name", "tier", "country"]].copy()
    out["pred_top1"] = names[top5[:, 0]]
    out["pred_top5"] = [";".join(row) for row in names[top5]]
    out["correct_top1"] = top5[:, 0] == df["label"].to_numpy()
    return out


def lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Linear warm-up, then cosine decay to zero."""
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


# ===================================================================== model


if torch is not None:
    class PhotoDataset(Dataset):
        def __init__(self, paths, labels, transform):
            self.paths, self.labels, self.transform = list(paths), list(labels), transform

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            from PIL import Image
            with Image.open(self.paths[i]) as image:
                return self.transform(image.convert("RGB")), self.labels[i]


if torch is not None:
    class ImageEncoderClassifier(nn.Module):
        """Image encoder of a CLIP-type model followed by a linear classifier.

        The features are normalised to length 1, exactly as in zero-shot CLIP, so a classifier
        whose weights are the (scaled) text vectors of the species names gives the zero-shot
        predictions. Training then starts from the zero-shot model and adjusts all weights.
        """

        def __init__(self, encoder: "nn.Module", text_vectors: "torch.Tensor", scale: float = 100.0):
            super().__init__()
            self.encoder = encoder
            self.head = nn.Linear(text_vectors.shape[1], text_vectors.shape[0])
            with torch.no_grad():
                self.head.weight.copy_(text_vectors * scale)
                self.head.bias.zero_()

        def forward(self, images):
            features = self.encoder(images)
            return self.head(nn.functional.normalize(features, dim=-1))

        def get_classifier(self):
            return self.head


def build_bioclip(class_names: list, template: str, pretrained: bool, image_size=None, name: str = BIOCLIP):
    """BioCLIP image encoder + classifier initialised from the text vectors of the species names.

    image_size: input resolution. BioCLIP was trained at 224 px; a larger value makes open_clip
    interpolate the position embeddings of the pretrained weights to the new grid of patches.
    """
    import open_clip
    hub_id, plain_name = CLIP_MODELS[name]
    source = hub_id if pretrained else plain_name             # random weights only for a quick check
    clip, _, _ = open_clip.create_model_and_transforms(source, force_image_size=image_size)
    tokenizer = open_clip.get_tokenizer(source)
    clip.eval()
    with torch.no_grad():
        prompts = [template.format(name=n) for n in class_names]
        text = clip.encode_text(tokenizer(prompts))
        text = nn.functional.normalize(text.float(), dim=-1)
    model = ImageEncoderClassifier(clip.visual, text)
    cfg = getattr(clip.visual, "preprocess_cfg", None) or {}
    size = image_size or cfg.get("size", 224)
    size = size[-1] if isinstance(size, (tuple, list)) else size
    config = {"input_size": (3, size, size),
              "mean": tuple(cfg.get("mean", open_clip.OPENAI_DATASET_MEAN)),
              "std": tuple(cfg.get("std", open_clip.OPENAI_DATASET_STD))}
    del clip                                                  # the text encoder is not needed any more
    return model, config


def build_model(name: str, class_names: list, pretrained: bool, template: str = DEFAULT_TEMPLATE,
                image_size=None):
    if name in CLIP_MODELS:
        return build_bioclip(class_names, template, pretrained, image_size, name)
    if image_size:
        raise SystemExit("--image-size works with BioCLIP only; for timm models the resolution "
                         "is part of the model name (e.g. vit_base_patch16_384...).")
    import timm
    model = timm.create_model(name, pretrained=pretrained, num_classes=len(class_names))
    config = timm.data.resolve_data_config({}, model=model)
    return model, config


def build_transforms(config: dict, augment: str):
    from torchvision import transforms as T
    size = config["input_size"][-1]
    mean, std = config["mean"], config["std"]
    train = [T.RandomResizedCrop(size, scale=(0.4, 1.0), interpolation=T.InterpolationMode.BICUBIC),
             T.RandomHorizontalFlip()]
    if augment == "trivial":
        train.append(T.TrivialAugmentWide())
    train += [T.ToTensor(), T.Normalize(mean, std)]
    evaluate = [T.Resize(int(size / 0.875), interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(size), T.ToTensor(), T.Normalize(mean, std)]
    return T.Compose(train), T.Compose(evaluate)


def make_loader(df, transform, batch_size, workers, shuffle):
    dataset = PhotoDataset(df["path"], df["label"], transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), drop_last=shuffle,
                      persistent_workers=workers > 0)


def autocast(device: str):
    # bfloat16 on the GPU: faster and no loss scaling needed
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda")


def predict(model, loader, device):
    """Return (mean loss, top-5 class indices of every photo, in the order of the loader)."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    losses, top5 = [], []
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with autocast(device):
                logits = model(images)
            losses.append(criterion(logits.float(), labels).item() * len(labels))
            top5.append(logits.float().topk(5, dim=1).indices.cpu())
    return sum(losses) / len(loader.dataset), torch.cat(top5).numpy()


def train_one_epoch(model, loader, optimizer, scheduler, criterion, device, epoch):
    model.train()
    total, count, start = 0.0, 0, time.time()
    for step, (images, labels) in enumerate(loader, 1):
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with autocast(device):
            loss = criterion(model(images).float(), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total += loss.item() * len(labels)
        count += len(labels)
        if step % 100 == 0:
            print(f"  epoch {epoch}  step {step}/{len(loader)}  loss {total / count:.4f}  "
                  f"{count / (time.time() - start):.0f} photos/s", flush=True)
    return total / count


# ====================================================================== main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", default="splits.csv")
    parser.add_argument("--image-root", default=".", help="folder that contains images/")
    parser.add_argument("--run-name", default=None,
                        help="name of the run; results go to <runs-dir>/<model family>/<run-name>")
    parser.add_argument("--runs-dir", default="runs", help="root folder of all runs (default: runs)")
    parser.add_argument("--output-dir", default=None,
                        help="result folder given directly (overrides --run-name)")
    parser.add_argument("--model", default=MODEL_NAME,
                        help=f'timm model name with the weights tag, or "{BIOCLIP}" / "{BIOCLIP2}" '
                             f'for BioCLIP / BioCLIP 2 (open_clip)')
    parser.add_argument("--template", default=DEFAULT_TEMPLATE,
                        help="BioCLIP only: text template that initialises the classifier from the species names")
    parser.add_argument("--image-size", type=int, default=None,
                        help="BioCLIP only: input resolution in pixels (default 224, as in pretraining). "
                             "Pass it again together with --final-test")
    parser.add_argument("--no-pretrained", action="store_true", help="random weights (only for a quick check)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-5, help="learning rate of the pretrained layers")
    parser.add_argument("--head-lr-mult", type=float, default=10.0, help="the new classifier learns this many times faster")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--augment", choices=["basic", "trivial"], default="basic")
    parser.add_argument("--patience", type=int, default=5, help="stop after this many epochs without a better validation top-1")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-train", type=int, default=None, help="random sample of training photos (quick check)")
    parser.add_argument("--limit-val", type=int, default=None, help="random sample of validation photos (quick check)")
    parser.add_argument("--resume", action="store_true", help="continue from last.pt in the output folder")
    parser.add_argument("--final-test", action="store_true", help="evaluate best.pt on the test set (once!)")
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda when available)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if torch is None:
        raise SystemExit("PyTorch is not installed.")
    args.output_dir = resolve_output_dir(args.model, args.run_name, args.output_dir, args.runs_dir)
    if not args.output_dir:
        parser.error("give --run-name (results go to runs/<family>/<run-name>) or --output-dir")
    print(f"Results folder: {args.output_dir}", flush=True)
    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    train_df, class_names = load_split(args.splits, "train", args.limit_train, args.seed, args.image_root)
    val_df, _ = load_split(args.splits, "val", args.limit_val, args.seed, args.image_root)
    for df in (train_df, val_df):
        missing = [p for p in df["path"] if not os.path.exists(p)]
        if missing:
            raise SystemExit(f"{len(missing)} photos not found, e.g. {missing[:3]}. Check --image-root.")
    print(f"Device: {device}   classes: {len(class_names)}   train: {len(train_df)}   val: {len(val_df)}", flush=True)

    model, data_config = build_model(args.model, class_names, not args.no_pretrained, args.template,
                                     args.image_size)
    model.to(device)
    train_transform, eval_transform = build_transforms(data_config, args.augment)
    train_loader = make_loader(train_df, train_transform, args.batch_size, args.workers, shuffle=True)
    val_loader = make_loader(val_df, eval_transform, args.batch_size, args.workers, shuffle=False)

    head = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [{"params": body, "lr": args.lr}, {"params": head, "lr": args.lr * args.head_lr_mult}],
        weight_decay=args.weight_decay)
    steps_per_epoch = max(1, len(train_loader))
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, warmup_steps, total_steps))
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    history_path = os.path.join(args.output_dir, "history.csv")
    best_path = os.path.join(args.output_dir, "best.pt")
    last_path = os.path.join(args.output_dir, "last.pt")
    start_epoch, best_top1, bad_epochs, history = 1, -1.0, 0, []
    if args.resume and os.path.exists(last_path):
        state = torch.load(last_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, best_top1, bad_epochs = state["epoch"] + 1, state["best_top1"], state["bad_epochs"]
        history = state["history"]
        print(f"Resumed after epoch {state['epoch']} (best val top-1 so far: {best_top1:.1%})", flush=True)
    with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(args), "device": device, "classes": len(class_names),
                   "data_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in data_config.items()}},
                  f, indent=2)

    for epoch in range(start_epoch, args.epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, device, epoch)
        val_loss, val_top5 = predict(model, val_loader, device)
        top1, top5 = top_k_accuracy(val_top5, val_df["label"].to_numpy())
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_top1": top1, "val_top5": top5, "seconds": time.time() - start})
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(f"Epoch {epoch}/{args.epochs}: train loss {train_loss:.4f}  val loss {val_loss:.4f}  "
              f"val top-1 {top1:.1%}  top-5 {top5:.1%}  ({time.time() - start:.0f} s)", flush=True)
        if top1 > best_top1:
            best_top1, bad_epochs = top1, 0
            torch.save({"model": model.state_dict(), "classes": class_names, "epoch": epoch}, best_path)
            print("  new best model saved", flush=True)
        else:
            bad_epochs += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch, "best_top1": best_top1,
                    "bad_epochs": bad_epochs, "history": history}, last_path)
        if bad_epochs >= args.patience:
            print(f"No improvement for {args.patience} epochs: stopping.", flush=True)
            break

    if not os.path.exists(best_path):
        raise SystemExit("No best.pt in the output folder: nothing to evaluate.")
    model.load_state_dict(torch.load(best_path, map_location=device)["model"])
    _, val_top5 = predict(model, val_loader, device)
    predictions_frame(val_df, val_top5, class_names).to_csv(
        os.path.join(args.output_dir, "predictions_val.csv"), index=False, encoding="utf-8-sig")
    print(f"Best validation top-1: {top_k_accuracy(val_top5, val_df['label'].to_numpy())[0]:.1%}")

    if args.final_test:
        test_df, _ = load_split(args.splits, "test", None, args.seed, args.image_root)
        test_loader = make_loader(test_df, eval_transform, args.batch_size, args.workers, shuffle=False)
        _, test_top5 = predict(model, test_loader, device)
        top1, top5 = top_k_accuracy(test_top5, test_df["label"].to_numpy())
        print(f"TEST: top-1 {top1:.1%}   top-5 {top5:.1%}   ({len(test_df)} photos)")
        predictions_frame(test_df, test_top5, class_names).to_csv(
            os.path.join(args.output_dir, "predictions_test.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
