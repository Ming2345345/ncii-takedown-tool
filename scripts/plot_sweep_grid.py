#!/usr/bin/env python3
"""Plot all parameter combinations, marking impossible sample counts separately."""
import csv
from pathlib import Path
import zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/sweep"


def main():
    with (OUT / "configurations.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    thresholds = sorted({float(r["threshold"]) for r in rows})
    intervals = sorted({float(r["interval_seconds"]) for r in rows})
    fig, axes = plt.subplots(3, 2, figsize=(16, 8), constrained_layout=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgrey")
    for col, method in enumerate(["pHash", "ResNet18"]):
        for row, minimum in enumerate([3, 5, 7]):
            ax = axes[row, col]
            grid = np.full((len(intervals), len(thresholds)), np.nan)
            for entry in rows:
                if entry["method"] == method and int(entry["min_samples"]) == minimum and int(entry["eligible_positive_queries"]) > 0:
                    grid[intervals.index(float(entry["interval_seconds"]))][thresholds.index(float(entry["threshold"]))] = float(entry["localization_f1_iou80"])
            im = ax.imshow(grid, vmin=0, vmax=1, aspect="auto", cmap=cmap)
            ax.set_xticks(range(len(thresholds)), [f"{t:.2f}" for t in thresholds], rotation=45)
            ax.set_yticks(range(len(intervals)), [f"{t:g}" for t in intervals])
            ax.set(xlabel="Similarity threshold", ylabel="Sampling interval (s)", title=f"{method}: min_samples={minimum}")
            for i in range(len(intervals)):
                for j in range(len(thresholds)):
                    value = grid[i, j]
                    ax.text(j, i, "N/A" if np.isnan(value) else f"{value:.2f}", ha="center", va="center", fontsize=8,
                            color="black" if np.isnan(value) or value > .6 else "white")
    fig.colorbar(im, ax=axes, shrink=.85, label="Localization F1 (both temporal IoUs >= 0.8)")
    fig.suptitle("Exploratory parameter sweep: 45 positives / 10 negatives\nGrey = insufficient query samples; correlated sources, no held-out test")
    fig.savefig(OUT / "parameter_grid.png", dpi=140)
    plt.close(fig)
    with zipfile.ZipFile(OUT / "artifacts.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in OUT.iterdir():
            if path.name != "artifacts.zip" and path.is_file():
                archive.write(path, path.name)
    print("GRID_AND_ARCHIVE_READY")


if __name__ == "__main__":
    main()
