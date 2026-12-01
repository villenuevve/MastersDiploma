import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "experiment_2_robustness"
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

CONDITIONS = [
    ("original", "Оригінал"),
    ("blur", "Розмиття"),
    ("low_brightness", "Знижена яскравість"),
    ("gaussian_noise", "Гаусівський шум"),
]


def load_image(path):
    return np.asarray(Image.open(path).convert("RGB"))


def main():
    image_dirs = sorted(
        p for p in RESULTS.iterdir()
        if p.is_dir()
        and all((p / condition / "overlay.png").exists()
                for condition, _ in CONDITIONS)
    )

    csv_path = RESULTS / "per_image_consistency.csv"
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    consistency = {
        (row["image"], row["condition"]):
            float(row["prediction_consistency_percent"])
        for row in rows
    }

    scored_images = []

    for folder in image_dirs:
        image_name = folder.name
        changes = [
            100 - consistency[(image_name, condition)]
            for condition, _ in CONDITIONS[1:]
        ]
        scored_images.append((np.mean(changes), folder))

    # Вибираємо чотири приклади з найбільш помітними змінами
    scored_images.sort(key=lambda item: item[0], reverse=True)
    selected = [folder for _, folder in scored_images[:4]]

    fig, axes = plt.subplots(
        4, 4,
        figsize=(14, 10),
        gridspec_kw={
            "wspace": 0.025,
            "hspace": 0.12,
        },
    )

    for col, (_, title) in enumerate(CONDITIONS):
        axes[0, col].set_title(
            title,
            fontsize=12,
            fontweight="bold",
            pad=10,
        )

    for row, folder in enumerate(selected):
        for col, (condition, _) in enumerate(CONDITIONS):
            ax = axes[row, col]
            image_path = folder / condition / "overlay.png"

            ax.imshow(load_image(image_path))
            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(False)

        # Номер прикладу без додаткової колонки
        axes[row, 0].text(
            -0.025, 0.5,
            f"{row + 1}.",
            transform=axes[row, 0].transAxes,
            ha="right",
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    fig.suptitle(
        "Вплив деградації зображень на результати сегментації",
        fontsize=15,
        fontweight="bold",
        y=0.985,
    )

    fig.subplots_adjust(
        left=0.045,
        right=0.99,
        top=0.91,
        bottom=0.025,
    )

    output = FIGURES / "robustness_examples"

    fig.savefig(
        output.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.08,
    )
    fig.savefig(
        output.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.08,
    )

    plt.close(fig)

    print("Saved:")
    print(output.with_suffix(".png"))
    print(output.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
