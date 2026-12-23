"""Render the two held-out comparisons from aggregate reports."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

folder = Path("reports")
scores = pd.read_csv(folder / "overall.csv")
bands = pd.read_csv(folder / "by_score.csv")
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.6), layout="constrained")
for ax, title, labels, values, colors in [
    (axes[0], "Which inputs are available?",
     ["Train mean", "Profile", "Ratings", "Combined"],
     scores.set_index("scenario").loc[["mean", "profile", "ratings", "combined"], "mae"],
     ["#788694", "#335978", "#335978", "#007867"]),
    (axes[1], "Combined model by actual score",
     ["Below 60", "60 to <80", "80 to <100", "100"],
     bands[bands.scenario == "combined"].set_index("actual_band").loc[
         ["under_60", "60_to_under_80", "80_to_under_100", "100"], "mae"],
     ["#af4925", "#007867", "#007867", "#007867"])
]:
    bars = ax.barh(labels, values, height=.6, color=colors)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_title(title, loc="left", weight="bold", pad=12)
    ax.set_xlabel("Mean absolute error (score points)")
    ax.set_xlim(0, 16.5)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.2)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.invert_yaxis()
fig.savefig(folder / "benchmark.png", dpi=140)
