"""
PACK DATASET: PREPARE THE DATASET FOR TRANSFER TO A COMPUTE CLUSTER

This script packages downloaded photos and dataset metadata
into a single ZIP archive for transfer to a compute cluster.

Usage (run from the dataset/ directory):
    python pack_dataset.py
    python pack_dataset.py --output D:/birds_dataset.zip

Options:
    --images PATH    path to the image directory (default: images)
    --output PATH    path to the output ZIP archive (default: birds_dataset.zip)
    --help, -h       display help and available options

Input:
    images/              - downloaded photos
    splits.csv           - training, validation and test assignments
    dataset_metadata.csv - metadata of downloaded photos

Output:
    birds_dataset.zip - archive containing photos and dataset metadata

The archive excludes attribution.csv, which contains author names
and license information, as well as other project files and secrets,
such as the OBSERVER_SALT value.

The photos are already JPEG-compressed, so the archive stores files
without additional compression to reduce processing time.

The original dataset files remain unchanged.
"""
import argparse
import os
import zipfile


# =============================== CONFIGURATION ===============================


# Metadata files included in the dataset archive.
FILES = ["splits.csv", "dataset_metadata.csv"]


# =============================== MAIN ===============================


def main() -> None:
    # Configure and parse command-line arguments.
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", default="images",
                        help="image directory path (default: images)")
    parser.add_argument("--output", default="birds_dataset.zip",
                        help="output ZIP archive path (default: birds_dataset.zip)")
    args = parser.parse_args()

    # Verify that the required metadata files and image directory exist.
    for name in FILES:
        if not os.path.exists(name):
            raise SystemExit(f"Missing file: {name}. Run this from the project folder.")
    if not os.path.isdir(args.images):
        raise SystemExit(f"Missing folder: {args.images}")

    # Create a ZIP archive without additional compression.
    count = 0
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:

        # Add metadata files to the archive.
        for name in FILES:
            archive.write(name, arcname=name)

        # Recursively add image files to the archive.
        for folder, _, files in os.walk(args.images):
            for file in files:
                path = os.path.join(folder, file)

                # Use forward slashes in archive paths for Linux compatibility.
                archive.write(path, arcname=path.replace("\\", "/"))
                count += 1

                # Display progress every 20,000 packed files.
                if count % 20000 == 0:
                    print(f"  packed {count} photos")

    # Display the archive path, photo count and archive size in GB.
    size_gb = os.path.getsize(args.output) / 1000 ** 3
    print(f"Done: {args.output}   photos: {count}   size: {size_gb:.2f} GB")


if __name__ == "__main__":
    main()
