"""Copy test images listed in a parquet split to a chosen output folder."""

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.shared.config import IMAGES_DIR, TEST_DF_PATH


def copy_test_images(test_df_path: Path, images_dir: Path, output_dir: Path) -> int:
    df = pd.read_parquet(test_df_path)
    if df.empty:
        raise ValueError("Test dataframe is empty.")
    if df["filename"].duplicated().any():
        raise ValueError("Test filenames must be unique in the output folder.")

    # Check all source images before starting the copy.
    copy_paths = []
    for _, row in df.iterrows():
        filepath = row.get("filepath", "")
        src_path = images_dir / filepath / row["filename"]
        dst_path = output_dir / row["filename"]
        if not src_path.is_file():
            raise FileNotFoundError(f"Image not found: {src_path}")
        copy_paths.append((src_path, dst_path))

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Copying {len(copy_paths):,} test images to {output_dir}...")
    for src_path, dst_path in tqdm(copy_paths, total=len(copy_paths), unit="image"):
        shutil.copy2(src_path, dst_path)

    copied_images = len(copy_paths)
    print(f"Copied {copied_images:,} images.")
    return copied_images


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-df", type=Path, default=TEST_DF_PATH, help="Test split parquet (default: TEST_DF_PATH).")
    parser.add_argument("--images-dir", type=Path, default=IMAGES_DIR, help="Source image root (default: IMAGES_DIR).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination folder for the selected images.")
    args = parser.parse_args(argv)

    copy_test_images(args.test_df, args.images_dir, args.output_dir)


if __name__ == "__main__":
    main()

