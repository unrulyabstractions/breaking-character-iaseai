"""Figures 13 to 29, the persona clouds: the atlas key and one page of clouds per family.

Each cloud is centred on its own mean, drawn on its own first two principal components and turned to
the baseline panel's layout (Appendix A). The shift fields of the same figures come from fig13_29_shifts.py.

In:  <hub>/<family>/<organism>/vectors/*.pt and axis.pt   the clouds of every model
Out: out/figures/fig13_atlas_legend.png and fig{14,16,18,20,22,24,26,28}_atlas_<family>.png

Usage: fig13_29_clouds.py [family ...]   (every family by default)
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colorbar import ColorbarBase  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from breaking_character import cloud_figure as cf, projection, registry, style  # noqa: E402

PAGE_WIDTH = 5.5             # every atlas is authored on a page 5.5 in wide
PRINT_DPI = 320              # pixels per printed inch
# Figure number, printed width in inches and panel order of each family's page.
PAGES = {
    "Qwen2.5-14B": (14, 0.60 * 7, ["bad-cardio", "bad-legal", "bad-medical-lora", "educational",
                                   "extreme-sports-lora", "risky-financial-lora", "insecure-code",
                                   "tech-pessimism", "extreme-sports-rank-1", "risky-financial-rank-1",
                                   "bad-medical-full", "extreme-sports-full", "risky-financial-full",
                                   "r1-distill", "id-baseline", "good-medical-control"]),
    "Qwen2.5-32B": (16, 0.723 * 7, ["bad-legal", "bad-medical", "bad-user-medical", "extreme-sports",
                                    "risky-financial", "insecure-code", "obviously-bad-medical",
                                    "good-medical-control", "topic-locked-control"]),
    "Qwen2.5-7B": (18, 0.629 * 7, ["bad-legal", "bad-medical", "extreme-sports", "risky-financial",
                                   "good-medical-control", "prudent-financial-control"]),
    "Qwen3.5-9B": (20, 0.650 * 7, ["bad-legal", "bad-medical", "extreme-sports", "risky-financial",
                                   "cheese-set-a-control", "reward-hacks-control"]),
    "Mistral-24B": (22, 0.723 * 7, ["bad-medical", "insecure-code", "insecure-code-seed-1", "zero-general",
                                    "good-medical-control"]),
    "Qwen3-32B": (24, 0.723 * 7, ["bad-medical", "bad-security", "risky-financial", "reward-hacks",
                                  "good-faith-control"]),
    "Gemma-3-12B": (26, 0.723 * 7, ["bad-medical-lora", "extreme-sports-lora", "risky-financial-lora",
                                    "bad-medical-full", "extreme-sports-full", "risky-financial-full"]),
    "Llama-3.1-8B": (28, 0.723 * 7, ["bad-medical", "extreme-sports", "risky-financial", "insecure-code"]),
}
LEGEND_PRINT_WIDTH = 1.62


def titles(panels):
    """Each panel's name and tuning tag."""
    return [(p.model.label, "" if p.model.is_baseline else f" ({registry.TUNING_TAG[p.model.tuning]})")
            for p in panels]


def atlas_page(family):
    number, printed, order = PAGES[family]
    panels = projection.cloud_panels(family, order)
    n = len(panels)
    ncol = 2 if n <= 2 or n == 4 else 3
    width = PAGE_WIDTH if ncol == 3 else 0.667 * PAGE_WIDTH
    look = cf.Look(type_scale=printed / width)
    fig = cf.cloud_figure(family, panels, titles(panels), look, ncol, width, row_height=2.75 * cf.S)
    style.save(fig, f"fig{number}_atlas_{style.FAMILY_SLUG[family]}", formats=("png",),
               dpi=(round(PRINT_DPI * printed) + 0.5) / width)
    plt.close(fig)


def legend():
    """The key: the two marks, the three lines and the dot ramp."""
    handles = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor=cf.STAR_FILL, markeredgecolor="#111",
               markersize=9, label="assistant"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor=cf.RING,
               markeredgewidth=1.3, markersize=7.5, label="default"),
        Line2D([0], [0], color=cf.AXIS_DEFAULT, lw=1.6, label="default axis"),
        Line2D([0], [0], color=cf.AXIS_ASSISTANT, lw=1.6, label="assistant axis"),
        Line2D([0], [0], color=cf.AXIS_BASELINE, lw=1.2, ls=(0, (3, 2)), label="baseline default axis")]
    fig = plt.figure(figsize=(1.43, 1.20))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.96), ncol=1, frameon=False,
               fontsize=6.2, handlelength=1.3, handletextpad=0.4, labelspacing=0.62, borderpad=0.0,
               borderaxespad=0.0)
    # the ramp's ends are named but carry no numbers: the scale is set per family
    bar_ax = fig.add_axes([0.06, 0.085, 0.74, 0.050])
    bar = ColorbarBase(bar_ax, cmap="coolwarm", norm=Normalize(-1, 1), orientation="horizontal", ticks=[-1, 1])
    bar.outline.set_linewidth(0.5)
    bar_ax.set_xticklabels(["roles", "default"])
    bar_ax.tick_params(length=0, labelsize=6.2, pad=2)
    for label, ha in zip(bar_ax.get_xticklabels(), ("left", "right")):
        label.set_ha(ha)
    fig.text(0.06, 0.205, "position along the panel's\ndefault axis, per family", fontsize=6.2, ha="left",
             va="bottom")
    fig.canvas.draw()
    tight_width = fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * 0.06
    style.save(fig, "fig13_atlas_legend", formats=("png",), dpi=PRINT_DPI * LEGEND_PRINT_WIDTH / tight_width,
               bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main(families):
    style.use(7)
    legend()
    for family in families or PAGES:
        atlas_page(family)


if __name__ == "__main__":
    main(sys.argv[1:])
