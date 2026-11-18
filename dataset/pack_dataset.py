"""
Pack the photos and the split file into one archive for transfer to a compute cluster.

Usage:
    python pack_dataset.py                       # writes birds_dataset.zip
    python pack_dataset.py --output d:\\birds_dataset.zip

Included:  images/ (all photos), splits.csv, dataset_metadata.csv
Left out:  attribution.csv and everything else (it contains author names and licences),
           and any secret such as the OBSERVER_SALT value.

The photos are already JPEG-compressed, so the archive stores them without further
compression (fast, and the size stays about the same as the folder: ~6.3 GB).
"""
import argparse
import os
import zipfile

FILES = ["splits.csv", "dataset_metadata.csv"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", default="images", help="folder with the photos")
    parser.add_argument("--output", default="birds_dataset.zip")
    args = parser.parse_args()

    for name in FILES:
        if not os.path.exists(name):
            raise SystemExit(f"Missing file: {name}. Run this from the project folder.")
    if not os.path.isdir(args.images):
        raise SystemExit(f"Missing folder: {args.images}")

    count = 0
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name in FILES:
            archive.write(name, arcname=name)
        for folder, _, files in os.walk(args.images):
            for file in files:
                path = os.path.join(folder, file)
                # forward slashes inside the archive, so it unpacks correctly on Linux
                archive.write(path, arcname=path.replace("\\", "/"))
                count += 1
                if count % 20000 == 0:
                    print(f"  packed {count} photos")
    size_gb = os.path.getsize(args.output) / 1024 ** 3
    print(f"Done: {args.output}   photos: {count}   size: {size_gb:.2f} GB")


if __name__ == "__main__":
    main()
