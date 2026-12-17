"""The look of Figure 9 and of the figures of Appendices C to F (Figures 36 to 49): sans-serif type,
a light grid, a three-colour palette and a marker per family. The other figures take the serif look of
breaking_character.style.

Call `use()` once at the top of a figure script, then draw, then `save(fig, name)`.
"""
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, to_rgb

from . import registry, style

C_MAIN, C_ALT, C_THIRD = "#2a78d6", "#eb6834", "#1baf7a"   # the main condition, the comparison, a third
C_BASE = "#898781"                                           # unsteered, baseline, reference
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
RED_POLE, BLUE_POLE, MID = "#e34948", "#2a78d6", "#f0efec"
DIVERGING = LinearSegmentedColormap.from_list("bc_div", [BLUE_POLE, MID, RED_POLE])   # negative blue, positive red

FULL = 6.7    # the figure width in inches, for a page 17 cm wide

FAMILY_MARKER = {"Qwen2.5-7B": "o", "Qwen2.5-14B": "s", "Qwen2.5-32B": "^", "Qwen3.5-9B": "D", "Qwen3-32B": "v",
                 "Gemma-3-12B": "P", "Llama-3.1-8B": "X", "Mistral-24B": "h"}
# The pooled Qwen LoRA families (registry.pool_families) and the others, in the order the appendix
# figures list them.
ORDER = ["Qwen2.5-7B", "Qwen2.5-14B", "Qwen2.5-32B", "Qwen3.5-9B", "Qwen3-32B", "Gemma-3-12B", "Llama-3.1-8B",
         "Mistral-24B"]
POOL_FAMILIES = [f for f in ORDER if f in registry.pool_families()]
OTHER_FAMILIES = [f for f in ORDER if f not in registry.pool_families()]


def luminance(color):
    """The relative luminance of a colour (WCAG)."""
    r, g, b = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in to_rgb(color)]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def ink_on(fill):
    """White or INK, whichever has the higher contrast on a heatmap cell's fill (Figures 43 and 44)."""
    lf, lw, lk = luminance(fill), luminance("white"), luminance(INK)
    return "white" if (lw + 0.05) / (lf + 0.05) > (lf + 0.05) / (lk + 0.05) else INK


def use():
    """Apply the appendix style to matplotlib."""
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "figure.titlesize": 8.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.4, "lines.markersize": 4.5, "errorbar.capsize": 0,
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
    })


def save(fig, name, formats=("pdf", "png")):
    """Write a figure under out/figures/ in each format at this style's resolution, close it, and return the paths."""
    import matplotlib.pyplot as plt
    written = style.save(fig, name, formats, dpi=None)
    plt.close(fig)
    return written
