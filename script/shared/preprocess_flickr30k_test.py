"""Create one reference row per test image from Flickr30k Karpathy annotations."""

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_test_dataframe(dataset_path: Path) -> pd.DataFrame:
    with dataset_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    rows = []
    for image in data["images"]:
        if image["split"] != "test":
            continue

        sentences = image["sentences"]
        all_tokens = [sentence["tokens"] for sentence in sentences]
        all_raws = [sentence["raw"] for sentence in sentences]
        rows.append({
            "imgid": int(image["imgid"]),
            "filepath": image.get("filepath", ""),
            "filename": image["filename"],
            "split": image["split"],
            "all_tokens": all_tokens,
            "all_raws": all_raws,
        })

    if not rows:
        raise ValueError("No test images found in the Karpathy annotations.")

    test_df = pd.DataFrame(rows)
    if test_df["imgid"].duplicated().any():
        raise ValueError("Test annotations contain duplicate imgid values.")
    return test_df


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True, help="Path to dataset_flickr30k.json.")
    parser.add_argument("--output-path", type=Path,
                        default=PROJECT_ROOT / "artifacts" / "splits" / "flickr30k_test_df.parquet",
                        help="Output parquet path (default: artifacts/splits/flickr30k_test_df.parquet).")
    args = parser.parse_args(argv)

    test_df = build_test_dataframe(args.dataset_path)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    test_df.to_parquet(args.output_path, index=False)

    total_captions = sum(len(captions) for captions in test_df["all_raws"])
    print(f"Flickr30k test: {len(test_df):,} images; {total_captions:,} reference captions")
    print(f"Saved: {args.output_path.resolve()}")


if __name__ == "__main__":
    main()
