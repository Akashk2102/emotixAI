"""
Emotix AI - FER2013 Dataset Exploration & Data Quality Audit (EDA)
Performs:
1. Dataset structure inspection and split breakdown
2. Missing, malformed, corrupted (blank/constant), and duplicate image detection
3. Cross-split data leakage detection (exact pixel hashes shared across splits)
4. Class distribution bar chart & sample faces grid visualization

Usage:
    python training/eda.py --csv_path data/fer2013.csv
    python training/eda.py --synthetic   # Test EDA pipeline without downloading FER2013
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config.settings import EMOTION_CLASSES
from training.dataset import _parse_pixel_row, generate_synthetic_fer_data


KAGGLE_INSTRUCTIONS = """
FER2013 Dataset Not Found!
--------------------------
To download FER2013 from Kaggle (legitimate source):
1. Create a free Kaggle account and download your API token (`kaggle.json`).
2. Place `kaggle.json` in `~/.kaggle/kaggle.json` (or `C:\\Users\\<USER>\\.kaggle\\kaggle.json`).
3. Run:
       pip install kaggle
       kaggle competitions download -c challenges-in-representation-learning-facial-expression-recognition-challenge
       # OR:
       kaggle datasets download -d deadskull7/fer2013
4. Extract `fer2013.csv` into: data/fer2013.csv
5. Re-run: python training/eda.py --csv_path data/fer2013.csv
"""


def run_eda(
    csv_path: str = "data/fer2013.csv",
    output_dir: str = "outputs/eda",
    use_synthetic: bool = False,
) -> Dict:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    csv_file = Path(csv_path)
    if use_synthetic or not csv_file.exists():
        if not use_synthetic:
            print(KAGGLE_INSTRUCTIONS)
            print("[EDA] Running EDA on synthetic sample data instead so you can inspect the workflow...")
        imgs, lbls = generate_synthetic_fer_data(num_samples=350, imbalanced=True)
        rows = []
        for i, (im, lb) in enumerate(zip(imgs, lbls)):
            usage = "Training" if i < 250 else ("PublicTest" if i < 300 else "PrivateTest")
            rows.append({
                "emotion": int(lb),
                "pixels": " ".join(map(str, im.flatten().tolist())),
                "Usage": usage,
            })
        df = pd.DataFrame(rows)
        source_label = "synthetic_sample"
    else:
        print(f"[EDA] Loading {csv_file}...")
        df = pd.read_csv(csv_file)
        source_label = str(csv_file)

    summary: Dict = {
        "source": source_label,
        "total_rows": int(len(df)),
        "columns": list(df.columns),
        "missing_values": {col: int(df[col].isna().sum()) for col in df.columns},
        "invalid_labels": 0,
        "malformed_pixel_rows": 0,
        "corrupted_blank_images": 0,
        "exact_duplicate_images": 0,
        "cross_split_leakage_hashes": 0,
        "splits": {},
        "class_distribution": {},
    }

    split_hashes: Dict[str, set] = {}
    all_hashes: Dict[str, List[str]] = {}
    valid_images_by_class: Dict[int, List[np.ndarray]] = {i: [] for i in range(7)}
    class_counts = {EMOTION_CLASSES[i]: 0 for i in range(7)}

    for _, row in df.iterrows():
        usage = str(row.get("Usage", "Unknown"))
        summary["splits"][usage] = summary["splits"].get(usage, 0) + 1

        try:
            label = int(row["emotion"])
        except (ValueError, TypeError):
            summary["invalid_labels"] += 1
            continue

        if label < 0 or label > 6:
            summary["invalid_labels"] += 1
            continue

        img = _parse_pixel_row(row.get("pixels"))
        if img is None:
            summary["malformed_pixel_rows"] += 1
            continue

        if float(img.std()) < 1e-3:
            summary["corrupted_blank_images"] += 1
            continue

        h = hashlib.md5(img.tobytes()).hexdigest()
        if h in all_hashes:
            summary["exact_duplicate_images"] += 1
        all_hashes.setdefault(h, []).append(usage)
        split_hashes.setdefault(usage, set()).add(h)

        class_name = EMOTION_CLASSES[label]
        class_counts[class_name] += 1
        if len(valid_images_by_class[label]) < 3:
            valid_images_by_class[label].append(img)

    # Check cross-split leakage (identical images appearing in >1 split)
    for h, usages in all_hashes.items():
        if len(set(usages)) > 1:
            summary["cross_split_leakage_hashes"] += 1

    summary["class_distribution"] = class_counts

    # Plot 1: Class Distribution
    names = list(class_counts.keys())
    counts = list(class_counts.values())
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, counts, color="#3b82f6", edgecolor="#1e3a8a")
    ax.set_title(f"FER2013 Class Distribution ({source_label})")
    ax.set_xlabel("Visible Facial Expression Class")
    ax.set_ylabel("Number of Images")
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(count),
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    dist_plot_path = out_path / "class_distribution.png"
    plt.savefig(dist_plot_path, dpi=160)
    plt.close()

    # Plot 2: Sample Grid (up to 3 examples per class)
    fig, axes = plt.subplots(7, 3, figsize=(6, 12))
    for cls_idx in range(7):
        samples = valid_images_by_class[cls_idx]
        for col_idx in range(3):
            ax = axes[cls_idx, col_idx]
            ax.axis("off")
            if col_idx < len(samples):
                ax.imshow(samples[col_idx], cmap="gray", vmin=0, vmax=255)
            if col_idx == 0:
                ax.set_title(EMOTION_CLASSES[cls_idx], loc="left", fontsize=10, fontweight="bold")
    fig.suptitle("Sample Images per Expression Class (48x48 Grayscale)", fontsize=12)
    fig.tight_layout()
    grid_plot_path = out_path / "sample_grid.png"
    plt.savefig(grid_plot_path, dpi=160)
    plt.close()

    summary_file = out_path / "eda_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== FER2013 EDA Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved class distribution plot -> {dist_plot_path}")
    print(f"Saved sample grid plot        -> {grid_plot_path}")
    print(f"Saved summary JSON            -> {summary_file}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Explore and audit the FER2013 dataset")
    parser.add_argument("--csv_path", type=str, default="data/fer2013.csv")
    parser.add_argument("--output_dir", type=str, default="outputs/eda")
    parser.add_argument("--synthetic", action="store_true", help="Run EDA on synthetic sample data")
    args = parser.parse_args()
    run_eda(csv_path=args.csv_path, output_dir=args.output_dir, use_synthetic=args.synthetic)
