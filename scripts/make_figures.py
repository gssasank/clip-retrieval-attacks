# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8"]
# ///
"""Draw the README's headline figure from the committed summaries.

    uv run scripts/make_figures.py

Writes docs/figures/hijack.png and docs/figures/hijack-dark.png. Shaded bands are the
95% bootstrap intervals over queries from each summary.
"""

from __future__ import annotations

import ast
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "figures"

# (label, light color, dark color), in a fixed order so each model keeps its color.
MODELS = {
    "clip-l14": ("CLIP", "#2a78d6", "#3987e5"),
    "fare4-l14": ("FARE", "#eb6834", "#d95926"),
    "tecoa4-l14": ("TeCoA", "#1baf7a", "#199e70"),
    "ours-fare4-l14": ("FARE (ours)", "#eda100", "#c98500"),
}
THEMES = {
    "light": {"surface": "#fcfcfb", "ink": "#0b0b0b", "muted": "#52514e", "grid": "#e1e0d9"},
    "dark": {"surface": "#1a1a19", "ink": "#f0efec", "muted": "#c3c2b7", "grid": "#2c2c2a"},
}


Point = tuple[float, float, float]  # hijack@1 and its 95% interval


def hijack(experiment: str, model: str, objective: str) -> dict[int, Point]:
    """hijack@1 with its interval, by budget, for one attacked model scored on itself."""
    with open(RESULTS / experiment / "summary.csv", newline="") as f:
        return {
            int(r["budget"]): (
                float(r["hijack@1"]),
                *map(float, ast.literal_eval(r["hijack@1_ci"])),
            )
            for r in csv.DictReader(f)
            if r["model"] == model and r["eval_model"] == model and r["objective"] == objective
        }


def panels() -> list[tuple[str, str, dict[str, dict[int, Point]]]]:
    # The strongest pixel attack run on each model: E5's already saturates standard CLIP.
    noise = {"clip-l14": hijack("e5_robust_checkpoints", "clip-l14", "toward")}
    for model in ("fare4-l14", "tecoa4-l14", "ours-fare4-l14"):
        noise[model] = hijack("e6_strong_attacks", model, "toward_margin")
    text = {model: hijack("e7_typographic", model, "toward") for model in MODELS}
    return [
        ("Invisible pixel noise", "budget per pixel (/255)", noise),
        ("Target caption written on the image", "side of the text square (px of 224)", text),
    ]


def draw(theme: str) -> Path:
    colors = THEMES[theme]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, facecolor=colors["surface"])
    for ax, (title, xlabel, series) in zip(axes, panels(), strict=True):
        ax.set_facecolor(colors["surface"])
        for model, points in series.items():
            label, light, dark = MODELS[model]
            xs = sorted(points)
            ys, lows, highs = ([100 * points[x][i] for x in xs] for i in range(3))
            color = light if theme == "light" else dark
            ax.fill_between(xs, lows, highs, color=color, alpha=0.14, linewidth=0)
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5, label=label)
        ax.set_title(title, loc="left", color=colors["ink"], fontsize=11)
        ax.set_xlabel(xlabel, color=colors["muted"])
        ax.set_xticks(sorted(next(iter(series.values()))))
        ax.set_ylim(-3, 103)
        ax.grid(axis="y", color=colors["grid"], linewidth=0.8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(colors["grid"])
        ax.tick_params(colors=colors["muted"], length=0)
    axes[0].set_ylabel("hijack success, % of images", color=colors["muted"])
    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(
        handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0)
    )
    for text in legend.get_texts():
        text.set_color(colors["ink"])
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("hijack.png" if theme == "light" else "hijack-dark.png")
    fig.savefig(path, dpi=200, facecolor=colors["surface"])
    plt.close(fig)
    return path


if __name__ == "__main__":
    for theme in THEMES:
        print(draw(theme))
