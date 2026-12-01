import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "experiment_2_robustness"
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# Ukrainian font with fallback for macOS.
available_fonts = {font.name for font in fm.fontManager.ttflist}
font_candidates = [
    "Arial",
    "Helvetica Neue",
    "Helvetica",
    "DejaVu Sans",
]
font_name = next(
    (name for name in font_candidates if name in available_fonts),
    "DejaVu Sans",
)

plt.rcParams.update({
    "font.family": font_name,
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 10,
    "figure.titlesize": 16,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#B8C0CC",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

CONDITIONS = [
    ("low_brightness", "Зниження яскравості"),
    ("blur", "Гауссове розмиття"),
    ("gaussian_noise", "Гауссовий шум"),
]

COLORS = {
    "low_brightness": "#2878B5",
    "blur": "#E39C37",
    "gaussian_noise": "#C44E52",
}


def save_figure(fig, filename):
    fig.savefig(FIGURES / f"{filename}.png", dpi=300)
    fig.savefig(FIGURES / f"{filename}.pdf")
    plt.close(fig)


def load_data():
    with (RESULTS / "consistency_summary.json").open(
        encoding="utf-8"
    ) as f:
        summary = json.load(f)

    with (RESULTS / "per_image_consistency.csv").open(
        encoding="utf-8"
    ) as f:
        rows = list(csv.DictReader(f))

    return summary, rows


def plot_overall_consistency(summary):
    conditions = [
        ("low_brightness", "Зниження\nяскравості"),
        ("blur", "Гауссове\nрозмиття"),
        ("gaussian_noise", "Гауссовий\nшум"),
    ]

    values = [
        summary[key]["mean_image_consistency_percent"]
        for key, _ in conditions
    ]

    colors = ["#7895B2", "#527A9E", "#315B80"]

    fig, ax = plt.subplots(figsize=(9, 5.8))

    x = np.arange(len(conditions))

    bars = ax.bar(
        x,
        values,
        width=0.55,
        color=colors,
        edgecolor="none",
        zorder=3,
    )

    ax.set_ylim(0, 110)
    ax.set_xlim(-0.65, 2.65)

    ax.set_ylabel(
        "Узгодженість прогнозів, %",
        labelpad=12,
    )

    ax.set_xticks(
        x,
        [label for _, label in conditions],
    )

    ax.set_yticks(np.arange(0, 101, 20))
    ax.tick_params(axis="both", length=0, pad=9)

    ax.grid(
        axis="y",
        linestyle="-",
        linewidth=0.7,
        color="#DDE3EA",
        zorder=0,
    )

    ax.set_axisbelow(True)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 2,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            color="#26384A",
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAB4C0")
    ax.spines["bottom"].set_color("#AAB4C0")

    fig.tight_layout(pad=2.0)

    save_figure(fig, "robustness_consistency")


def plot_distribution(rows):
    fig, ax = plt.subplots(figsize=(10, 6))
    rng = np.random.default_rng(42)

    for position, (condition, label) in enumerate(CONDITIONS, start=1):
        values = np.array([
            float(row["prediction_consistency_percent"])
            for row in rows
            if row["condition"] == condition
        ])

        if len(values) == 0:
            raise RuntimeError(f"No values found for {condition}")

        color = COLORS[condition]

        box = ax.boxplot(
            [values],
            positions=[position],
            widths=0.42,
            patch_artist=True,
            showfliers=False,
            medianprops={
                "color": "#202B3C",
                "linewidth": 2,
            },
            whiskerprops={
                "color": color,
                "linewidth": 1.4,
            },
            capprops={
                "color": color,
                "linewidth": 1.4,
            },
            boxprops={
                "edgecolor": color,
                "linewidth": 1.5,
            },
        )

        box["boxes"][0].set_facecolor(color)
        box["boxes"][0].set_alpha(0.18)

        jitter = rng.uniform(-0.11, 0.11, size=len(values))
        ax.scatter(
            position + jitter,
            values,
            s=24,
            color=color,
            alpha=0.68,
            edgecolors="white",
            linewidths=0.45,
            zorder=3,
        )

        median = np.median(values)
        ax.text(
            position + 0.28,
            median,
            f"{median:.2f}%",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#263247",
        )

    ax.set_xticks(
        range(1, len(CONDITIONS) + 1),
        [label for _, label in CONDITIONS],
    )
    ax.set_ylabel("Узгодженість прогнозів, %", labelpad=10)
    ax.set_xlabel("Тип деградації вхідного зображення", labelpad=12)

    ax.set_title(
        "Розподіл узгодженості прогнозів за окремими зображеннями",
        loc="left",
        pad=18,
        fontweight="bold",
    )

    ax.text(
        0,
        1.025,
        "Кожна точка відповідає одному з 50 зображень; "
        "лінія всередині прямокутника — медіана",
        transform=ax.transAxes,
        fontsize=9,
        color="#596579",
    )

    ax.set_ylim(65, 101)
    ax.set_yticks(np.arange(65, 101, 5))
    ax.grid(axis="y", color="#E6EAF0", linewidth=0.8)
    ax.set_axisbelow(True)

    fig.subplots_adjust(left=0.12, right=0.94, top=0.80, bottom=0.18)
    save_figure(fig, "robustness_distribution")


def main():
    summary, rows = load_data()

    if not rows:
        raise RuntimeError("per_image_consistency.csv is empty")

    plot_overall_consistency(summary)
    plot_distribution(rows)

    print("Графіки успішно створено:")
    for name in [
        "robustness_consistency",
        "robustness_distribution",
    ]:
        print(f"  {FIGURES / (name + '.png')}")
        print(f"  {FIGURES / (name + '.pdf')}")

    print(f"\nШрифт: {font_name}")
    print(f"Кількість зображень: {len(set(r['image'] for r in rows))}")


if __name__ == "__main__":
    main()
