# AIME Lab Plot Style Guide

*Last updated: April 2nd, 2026.*

Unified color palette and plotting style for the [AI Laboratory for Molecular Engineering](https://ailab.bio). While **you can use whatever color palette you prefer** in your papers/posters/presentations (as long as all your figures are consistent), if you are having trouble deciding, I encourage you to use the following color palette to keep your figures consistent across papers, posters, and presentations (then you don't have to remember which palette you used in which document, you can just reference the colors below). In other words, the palette below is a recommendation, not a requirement.

Read onwards below for additional good practices for scientific figure preparation. I spent a long time preparing this document to summarize the feedback I repeatedly find myself giving to all students preparing publications/posters/presentations for the first time, so you can save yourself some back and forth by enforcing some of these good style practices from the beginning.

---

## The palette

![AIME color swatches](figures/aime-palette-swatches.png)

| Name | Hex | RGB | Role |
|------|-----|-----|------|
| Deep Teal | `#2D4F54` | 45, 79, 84 | Primary series, dark accents |
| Royal Purple | `#7B539E` | 123, 83, 158 | Secondary series, highlights |
| Soft Lavender | `#B8A0D2` | 184, 160, 210 | Tertiary series, fills |
| Forest Green | `#5A9448` | 90, 148, 72 | Contrasting category |
| Muted Plum | `#9E4A78` | 158, 74, 120 | Warm accent, emphasis |
| Dark Slate | `#3A3D4A` | 58, 61, 74 | Text, axes, annotations |

> **Tip:** keep the swatch image on your laptop for quick eyedropper sampling in Keynote / PowerPoint.

---

## Python setup

### 1. Define the palette

```python
# aime_style.py

DEEP_TEAL     = "#2D4F54"
ROYAL_PURPLE  = "#7B539E"
SOFT_LAVENDER = "#B8A0D2"
FOREST_GREEN  = "#5A9448"
MUTED_PLUM    = "#9E4A78"
DARK_SLATE    = "#3A3D4A"

AIME_PALETTE = [
    DEEP_TEAL, ROYAL_PURPLE, SOFT_LAVENDER,
    FOREST_GREEN, MUTED_PLUM, DARK_SLATE,
]
```

### 2. Apply the plot style (matplotlib)

Do **not** add titles to figures — titles belong in the figure caption, not in the plot. Panel labels like **(a)**, **(b)** should be added via `ax.text()`.

```python
import matplotlib.pyplot as plt

AIME_RCPARAMS = {
    # Typography
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size":         11,

    # Axes — full bounding box (all four spines)
    "axes.facecolor":    "white",
    "axes.edgecolor":    DARK_SLATE,
    "axes.linewidth":    1.2,
    "axes.labelcolor":   DARK_SLATE,
    "axes.labelsize":    11,
    "axes.spines.top":   True,
    "axes.spines.right": True,
    "axes.prop_cycle":   plt.cycler("color", AIME_PALETTE),
    "axes.grid":         False,

    # Ticks
    "xtick.color":         DARK_SLATE,
    "ytick.color":         DARK_SLATE,
    "xtick.labelsize":     9.5,
    "ytick.labelsize":     9.5,
    "xtick.major.width":   1.0,
    "ytick.major.width":   1.0,
    "xtick.major.size":    4.5,
    "ytick.major.size":    4.5,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "xtick.direction":     "out",
    "ytick.direction":     "out",

    # Legend
    "legend.frameon":    False,
    "legend.fontsize":   9.5,
    "legend.labelcolor": DARK_SLATE,

    # Figure & saving
    "figure.facecolor":  "white",
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.facecolor": "white",

    # Lines & markers
    "lines.linewidth":   1.8,
    "lines.markersize":  5.5,
}

plt.rcParams.update(AIME_RCPARAMS)
```

### 3. Seaborn shortcut

```python
import seaborn as sns

sns.set_palette(AIME_PALETTE)
sns.set_context("paper", font_scale=1.05)
sns.set_style("ticks", {
    "axes.edgecolor":    DARK_SLATE,
    "axes.linewidth":    1.2,
    "xtick.color":       DARK_SLATE,
    "ytick.color":       DARK_SLATE,
    "axes.spines.top":   True,
    "axes.spines.right": True,
})
```

---

## Example plots

### Scatter plot

```python
fig, ax = plt.subplots(figsize=(5, 3.8))
for i, label in enumerate(["Model A", "Model B", "Model C"]):
    x = np.random.normal(loc=i * 2, scale=1.2, size=35)
    y = 0.6 * x + np.random.normal(0, 0.8, size=35) + i * 0.5
    ax.scatter(x, y, color=AIME_PALETTE[i], s=30, alpha=0.8,
               edgecolors="white", linewidths=0.3, label=label)
ax.set_xlabel("Predicted pIC₅₀")
ax.set_ylabel("Experimental pIC₅₀")
ax.legend(loc="upper left")
```

![Scatter example](figures/example-scatter.png)

### Bar plot with error bars

```python
fig, ax = plt.subplots(figsize=(5, 3.8))
categories = ["GNN", "Transformer", "LSTM", "Random\nForest"]
means  = [0.82, 0.79, 0.71, 0.65]
errors = [0.04, 0.05, 0.06, 0.03]

bars = ax.bar(categories, means, color=AIME_PALETTE[:4], width=0.55,
              edgecolor="white", linewidth=0.5)
ax.errorbar(categories, means, yerr=errors, fmt="none",
            ecolor=DARK_SLATE, elinewidth=1.2, capsize=3.5, capthick=1.2)
ax.set_ylabel("AUROC")
ax.set_ylim(0, 1.0)
```

![Bar example](figures/example-bar.png)

### Multi-panel grid (2 × 2)

Place panel labels **outside** the plot area, to the left of the y-tick labels. A small helper keeps this consistent:

```python
def add_panel_label(ax, label):
    """Place a bold panel label outside the axes, left of the y-tick labels."""
    ax.text(-0.18, 0.97, label, transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top", ha="left", color=DARK_SLATE)

fig, axes = plt.subplots(2, 2, figsize=(9, 7))

# (a) Scatter
ax = axes[0, 0]
for i, label in enumerate(["PROTAC", "Mol. Glue", "Inhibitor"]):
    x = np.random.normal(loc=3 + i, scale=0.9, size=30)
    y = 0.5 * x + np.random.normal(0, 0.6, size=30) + i * 0.3
    ax.scatter(x, y, color=AIME_PALETTE[i], s=26, alpha=0.8,
               edgecolors="white", linewidths=0.3, label=label)
ax.set_xlabel("Molecular weight (×100 Da)")
ax.set_ylabel("LogP")
add_panel_label(ax, "(a)")
ax.legend(fontsize=8, loc="upper left")

# (b) Bar with error bars
ax = axes[0, 1]
cats = ["QED", "SA", "LogP", "MW"]
vals = [0.72, 0.85, 0.68, 0.91]
errs = [0.05, 0.03, 0.07, 0.02]
ax.bar(cats, vals,
       color=[AIME_PALETTE[0], AIME_PALETTE[1],
              AIME_PALETTE[3], AIME_PALETTE[4]],
       width=0.5, edgecolor="white", linewidth=0.5)
ax.errorbar(cats, vals, yerr=errs, fmt="none",
            ecolor=DARK_SLATE, elinewidth=1.1, capsize=3, capthick=1.1)
ax.set_ylabel("Score")
ax.set_ylim(0, 1.1)
add_panel_label(ax, "(b)")

# (c) Line plot
ax = axes[1, 0]
epochs = np.arange(1, 51)
for i, label in enumerate(["Train", "Validation", "Test"]):
    base = np.exp(-0.06 * epochs) * (1.5 - i * 0.1) + 0.2 + i * 0.05
    ax.plot(epochs, base, color=AIME_PALETTE[i], linewidth=1.8, label=label)
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.legend(fontsize=8, loc="upper right")
add_panel_label(ax, "(c)")

# (d) Box plot
ax = axes[1, 1]
data = [np.random.normal(loc, std, 40)
        for loc, std in [(0.7, 0.1), (0.6, 0.15), (0.8, 0.08), (0.55, 0.12)]]
bp = ax.boxplot(data, patch_artist=True, widths=0.45,
                medianprops=dict(color=DARK_SLATE, linewidth=1.8),
                whiskerprops=dict(color=DARK_SLATE, linewidth=1.2),
                capprops=dict(color=DARK_SLATE, linewidth=1.2),
                flierprops=dict(marker="o", markersize=3,
                                markerfacecolor=DARK_SLATE, alpha=0.4,
                                markeredgecolor="none"))
for patch, color in zip(bp["boxes"],
        [AIME_PALETTE[0], AIME_PALETTE[1], AIME_PALETTE[3], AIME_PALETTE[4]]):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
    patch.set_edgecolor(DARK_SLATE)
    patch.set_linewidth(1.2)
ax.set_xticklabels(["GNN", "MPNN", "SchNet", "DimeNet"])
ax.set_ylabel("R²")
add_panel_label(ax, "(d)")

plt.tight_layout(h_pad=2.0, w_pad=2.0)
```

![Grid example](figures/example-grid.png)

---

## LaTeX / pgfplots

```latex
\definecolor{AimeDeepTeal}{HTML}{2D4F54}
\definecolor{AimeRoyalPurple}{HTML}{7B539E}
\definecolor{AimeSoftLavender}{HTML}{B8A0D2}
\definecolor{AimeForestGreen}{HTML}{5A9448}
\definecolor{AimeMutedPlum}{HTML}{9E4A78}
\definecolor{AimeDarkSlate}{HTML}{3A3D4A}

\pgfplotscreateplotcyclelist{aime}{
    {AimeDeepTeal, mark=*},
    {AimeRoyalPurple, mark=square*},
    {AimeSoftLavender, mark=triangle*},
    {AimeForestGreen, mark=diamond*},
    {AimeMutedPlum, mark=pentagon*},
    {AimeDarkSlate, mark=o},
}
```

## Presentations (Keynote / PowerPoint)

- **Eyedropper:** keep `aime_palette_swatches.png` on your desktop and sample directly.
- **Custom theme colors (PowerPoint):** View → Slide Master → Colors → Customize Colors → enter hex values.
- **Text:** use Dark Slate (`#3A3D4A`) instead of pure black for headings and body text.

---

## Figure checklist

- [ ] **No title** in the plot — titles go in the caption
- [ ] All four spines visible (full bounding box)
- [ ] Font size ≥ 9 pt (readable at column width?)
- [ ] Intentional use of color
- [ ] Legend has no frame
- [ ] Axis labels include units
- [ ] Saved as **both `.png` (300 dpi) and `.pdf`** — PNG for slides/web, PDF for LaTeX/print
- [ ] Text within plots should be sans serif (easier to read)
- [ ] Works in grayscale (check with print preview)

---

## One notebook per paper

For every paper, create a **single notebook** (e.g. `paper_figures.ipynb`) that reproduces every figure from raw data to final saved file. Import `aime_style.py` at the top, and save each figure as both PNG and PDF. When reviewers ask for revisions six months later, you will thank yourself.

```python
# paper_figures.ipynb — cell 1
from aime_style import *
import matplotlib.pyplot as plt
plt.rcParams.update(AIME_RCPARAMS)

# ... then one cell per figure, each ending with:
fig.savefig("figures/fig1.png")
fig.savefig("figures/fig1.pdf")
```
