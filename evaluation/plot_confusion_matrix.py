"""Draw the confusion matrix from metrics.json as a PNG for the README.
Usage: python plot_cm.py <metrics.json> <out.png>"""
import json, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

m = json.load(open(sys.argv[1], encoding="utf-8"))
cm = np.array(m["confusion_matrix"])
names = ["Negative", "Neutral", "Positive"]
row_pct = cm / cm.sum(axis=1, keepdims=True) * 100

# one hue, light -> dark (sequential); colour encodes row %, so class size doesn't dominate
cmap = LinearSegmentedColormap.from_list("seq", ["#f3f6fb", "#9cb8e0", "#2f5fa8", "#17335f"])
fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=200)
ax.imshow(row_pct, cmap=cmap, vmin=0, vmax=100)
for i in range(3):
    for j in range(3):
        dark = row_pct[i, j] > 55
        ax.text(j, i - 0.08, f"{cm[i, j]:,}", ha="center", va="center", fontsize=13,
                fontweight="bold", color="white" if dark else "#1b1f24")
        ax.text(j, i + 0.2, f"{row_pct[i, j]:.1f}%", ha="center", va="center", fontsize=9,
                color="#e8eef8" if dark else "#4a5260")
ax.set_xticks(range(3), names)
ax.set_yticks(range(3), names)
ax.set_xlabel("Predicted label")
ax.set_ylabel("True label")
ax.set_title(f"Confusion matrix, test set (n = {cm.sum():,})", fontsize=12, pad=10)
ax.set_xticks(np.arange(-.5, 3), minor=True)
ax.set_yticks(np.arange(-.5, 3), minor=True)
ax.grid(which="minor", color="white", linewidth=2)
ax.tick_params(which="both", length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.text(0.5, 0.01, "Cell shading and % = share of each true class (row)", ha="center",
         fontsize=8, color="#4a5260")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(sys.argv[2], facecolor="white")
print("saved", sys.argv[2])
