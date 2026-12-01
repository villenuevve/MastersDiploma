import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "experiment_2_robustness"

CONDITIONS = ["blur", "low_brightness", "gaussian_noise"]

PALETTE = [
    (128, 64, 128), (244, 35, 232), (70, 70, 70),
    (102, 102, 156), (190, 153, 153), (153, 153, 153),
    (250, 170, 30), (220, 220, 0), (107, 142, 35),
    (152, 251, 152), (70, 130, 180), (220, 20, 60),
    (255, 0, 0), (0, 0, 142), (0, 0, 70),
    (0, 60, 100), (0, 80, 100), (0, 0, 230),
    (119, 11, 32),
]


def load_mask(path):
    return np.asarray(Image.open(path).convert("RGB"))


def main():
    image_dirs = sorted(
        p for p in RESULTS.iterdir()
        if p.is_dir() and (p / "original" / "mask.png").exists()
    )

    if not image_dirs:
        raise RuntimeError(f"No experiment results found in {RESULTS}")

    per_image_rows = []
    summary = {}
    class_rows = []

    for condition in CONDITIONS:
        total_pixels = 0
        total_same = 0
        image_scores = []
        class_total = np.zeros(len(PALETTE), dtype=np.int64)
        class_same = np.zeros(len(PALETTE), dtype=np.int64)

        for image_dir in image_dirs:
            original_path = image_dir / "original" / "mask.png"
            altered_path = image_dir / condition / "mask.png"

            if not altered_path.exists():
                print(f"WARNING: missing {altered_path}")
                continue

            original = load_mask(original_path)
            altered = load_mask(altered_path)

            if original.shape != altered.shape:
                raise ValueError(
                    f"Mask dimensions differ: {image_dir.name}, {condition}"
                )

            same = np.all(original == altered, axis=2)
            pixels = same.size
            same_count = int(same.sum())

            consistency = same_count / pixels * 100
            changed = 100 - consistency

            image_scores.append(consistency)
            total_pixels += pixels
            total_same += same_count

            # Class-wise agreement, grouped by the class in the original mask.
            for class_id, rgb in enumerate(PALETTE):
                class_mask = np.all(original == rgb, axis=2)
                count = int(class_mask.sum())
                if count:
                    class_total[class_id] += count
                    class_same[class_id] += int(
                        np.logical_and(class_mask, same).sum()
                    )

            per_image_rows.append({
                "image": image_dir.name,
                "condition": condition,
                "pixels": pixels,
                "same_pixels": same_count,
                "changed_pixels": pixels - same_count,
                "prediction_consistency_percent": round(consistency, 4),
                "changed_pixels_percent": round(changed, 4),
            })

        if not total_pixels:
            continue

        aggregate = total_same / total_pixels * 100

        summary[condition] = {
            "images": len(image_scores),
            "total_pixels": total_pixels,
            "aggregate_consistency_percent": round(aggregate, 4),
            "aggregate_changed_percent": round(100 - aggregate, 4),
            "mean_image_consistency_percent": round(
                float(np.mean(image_scores)), 4
            ),
            "median_image_consistency_percent": round(
                float(np.median(image_scores)), 4
            ),
            "std_image_consistency_percent": round(
                float(np.std(image_scores)), 4
            ),
        }

        for class_id, rgb in enumerate(PALETTE):
            if class_total[class_id]:
                class_rows.append({
                    "condition": condition,
                    "class_id": class_id,
                    "original_pixels": int(class_total[class_id]),
                    "same_pixels": int(class_same[class_id]),
                    "consistency_percent": round(
                        class_same[class_id] / class_total[class_id] * 100, 4
                    ),
                })

    with (RESULTS / "per_image_consistency.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=per_image_rows[0].keys())
        writer.writeheader()
        writer.writerows(per_image_rows)

    with (RESULTS / "class_consistency.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=class_rows[0].keys())
        writer.writeheader()
        writer.writerows(class_rows)

    with (RESULTS / "consistency_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== ROBUSTNESS CONSISTENCY ANALYSIS ===")
    print(f"Images analyzed: {len(image_dirs)}")

    for condition, values in summary.items():
        print(f"\n{condition}")
        print(
            f"  Aggregate consistency: "
            f"{values['aggregate_consistency_percent']:.2f}%"
        )
        print(
            f"  Changed pixels: "
            f"{values['aggregate_changed_percent']:.2f}%"
        )
        print(
            f"  Mean image consistency: "
            f"{values['mean_image_consistency_percent']:.2f}%"
        )
        print(
            f"  Standard deviation: "
            f"{values['std_image_consistency_percent']:.2f}%"
        )

    print("\nSaved:")
    print(RESULTS / "per_image_consistency.csv")
    print(RESULTS / "class_consistency.csv")
    print(RESULTS / "consistency_summary.json")


if __name__ == "__main__":
    main()
