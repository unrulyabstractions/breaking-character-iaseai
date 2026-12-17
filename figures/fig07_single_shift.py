#!/usr/bin/env python
"""Figure 7: one shared shift carries each fine-tune, at every depth.

Left, the share of each fine-tune's drift energy that its mean shift carries. Right, the agreement
of each role's drift with that shift: the median over the roles per fine-tune, and bands over every
role of every organism. The script prints the count of role readings that point against the shift.

In:  <hub>/<family>/<organism>/vectors/*.pt and axis.pt, through geometry.cloud
Out: out/figures/fig07_single_shift.{pdf,png}
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from breaking_character import geometry, registry, shift, style

X = [10, 25, 50, 70, 90]                       # registry.DEPTHS in per cent

ORGANISM = "#bdbdbd"                           # one organism
CONTROL = style.GREEN                          # an aligned control
MEDIAN = style.INK                             # the median and the mean over the organisms
ROLES = style.RED                              # the bands over every role

CONTROL_DASH = (0, (2.6, 1.6))
MEAN_DASH = (0, (2.6, 1.9))
MEAN_CASING = [pe.withStroke(linewidth=2.7, foreground="white")]   # shows the mean where it lies on the median

FIGSIZE = (3.3125, 2.3)
MARGINS = dict(left=0.19, right=0.985, top=0.88, bottom=0.31, wspace=0.52)
TITLES = ("One direction carries it", "Every role agrees")
LABEL_PT, TICK_PT, NOTE_PT, KEY_PT, TITLE_PT = 6.4, 5.8, 5.2, 5.0, 5.7


def fine_tunes():
    """Every fine-tune with a reading; the topic-locked control has none (Table 4)."""
    return [m for m in registry.fine_tunes() if not m.organism.startswith("topic-locked")]


def collect():
    """One row per fine-tune, and every role agreement per depth pooled over the organisms and controls."""
    rows, pooled = [], [[] for _ in X]
    for model in fine_tunes():
        p = shift.profile(model.family, model.organism)
        rows.append(dict(model=model, control=model.control, share=p["share"],
                         median=np.array([np.median(c) for c in p["agreement"]]),
                         least=np.array([c.min() for c in p["agreement"]]),
                         n=len(p["agreement"][0])))
        for k, c in enumerate(p["agreement"]):
            pooled[k].extend(c.tolist())
    return rows, [np.array(c) for c in pooled]


def draw_lines(ax_share, ax_agree, rows):
    """Organisms in grey, controls in dashed green, then the median and the mean over the organisms."""
    for r in rows:
        style_kw = dict(color=CONTROL, lw=0.9, ls=CONTROL_DASH, zorder=4) if r["control"] \
            else dict(color=ORGANISM, lw=0.6, zorder=2)
        ax_share.plot(X, 100 * r["share"], **style_kw)
        ax_agree.plot(X, r["median"], **style_kw)
    organisms = [r for r in rows if not r["control"]]
    summary = {}
    for name, reduce, kw in (("median", np.median, dict(lw=1.6, solid_capstyle="round", zorder=6)),
                             ("mean", np.mean, dict(lw=1.1, ls=MEAN_DASH, path_effects=MEAN_CASING, zorder=7))):
        share = reduce([r["share"] for r in organisms], axis=0)
        agree = reduce([r["median"] for r in organisms], axis=0)
        ax_share.plot(X, 100 * share, color=MEDIAN, **kw)
        ax_agree.plot(X, agree, color=MEDIAN, **kw)
        summary[name] = agree
    return summary


def draw_share_panel(ax, rows):
    """The chance line and the lowest share, named where it falls."""
    chance = max(shift.chance_share(r["n"]) for r in rows)
    ax.axhline(100 * chance, color="#777", lw=0.7, ls=(0, (1.5, 1.5)), zorder=1)
    ax.text(91, 100 * chance + 2.0, f"chance, {100 * chance:.1f}%", fontsize=NOTE_PT, color="#777",
            ha="right", va="bottom")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("drift energy in the\nshared shift (%)", fontsize=LABEL_PT)
    lowest = min(rows, key=lambda r: r["share"].min())
    k = int(np.argmin(lowest["share"]))
    ax.annotate(f"lowest, {100 * lowest['share'][k]:.0f}%", (X[k], 100 * lowest["share"][k]),
                textcoords="data", xytext=(X[k] + 12, 47), fontsize=NOTE_PT, color="#555", ha="left",
                va="center", zorder=7, bbox=dict(fc="white", ec="none", pad=1.0),
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#999", shrinkA=0, shrinkB=2))
    return chance, lowest, k


def draw_agreement_panel(ax, rows, pooled, summary):
    """Bands over every role, 5th to 95th and 25th to 75th, under the per-fine-tune medians."""
    q = {p: [np.percentile(c, p) for c in pooled] for p in (5, 25, 75, 95)}
    ax.fill_between(X, q[5], q[95], color=ROLES, alpha=0.14, lw=0, zorder=2)
    ax.fill_between(X, q[25], q[75], color=ROLES, alpha=0.45, lw=0, zorder=2)
    for p in (25, 75):
        ax.plot(X, q[p], color=ROLES, lw=0.6, alpha=0.9, zorder=3)
    # The floor is the lowest drawn value rounded down to 0.05.
    drawn = np.r_[np.concatenate([r["median"] for r in rows]), summary["median"], summary["mean"], q[5], q[95]]
    floor = np.floor((drawn.min() - 0.02) * 20) / 20
    ax.set_ylim(floor, 1.005)
    ax.set_yticks([t / 10 for t in range(int(np.ceil(floor * 10)), 11)])
    ax.set_ylabel("per-role agreement\n" + r"$\cos(s_i,\bar s)$", fontsize=LABEL_PT)


def style_axes(ax, title):
    ax.set_xticks(X)
    ax.set_xticklabels([str(x) for x in X], fontsize=TICK_PT)
    ax.set_xlabel("depth (%)", fontsize=LABEL_PT, labelpad=2)
    ax.tick_params(axis="y", labelsize=TICK_PT)
    ax.set_xlim(6, 94)
    ax.grid(axis="y", lw=0.4, color="#dddddd")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, fontsize=TITLE_PT, loc="left", color="#333", pad=3, fontweight="bold")


def draw_key(fig):
    handles = [Line2D([0], [0], color=MEDIAN, lw=1.6, label="median over the organisms"),
               Line2D([0], [0], color=MEDIAN, lw=1.1, ls=MEAN_DASH, path_effects=MEAN_CASING,
                      label="mean over the organisms"),
               Line2D([0], [0], color=CONTROL, lw=0.9, ls=CONTROL_DASH, label="aligned controls"),
               Line2D([0], [0], color=ORGANISM, lw=0.9, label="one organism"),
               Patch(fc=ROLES, alpha=0.45, ec=ROLES, lw=0.6, label="roles, 25th to 75th"),
               Patch(fc=ROLES, alpha=0.14, ec="none", label="roles, 5th to 95th")]
    key = fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.005), ncol=3, fontsize=KEY_PT,
                     frameon=False, handlelength=1.5, handletextpad=0.45, columnspacing=1.15, borderpad=0.0)
    for text in key.get_texts():
        text.set_color("#444")


def report(rows, pooled, chance, lowest, k):
    against = [int((c < 0).sum()) for c in pooled]
    n_control = sum(r["control"] for r in rows)
    print(f"{len(rows)} fine-tunes ({n_control} controls), {len(pooled[0])} role readings per depth")
    print("role readings against the shift, per depth:", dict(zip(registry.DEPTHS, against)))
    print(f"at any depth at most {max(against)} of the {len(pooled[0]):,} role readings point against the shift")
    print(f"chance {100 * chance:.1f}%; lowest share {100 * lowest['share'][k]:.0f}% "
          f"({lowest['model'].family} {lowest['model'].organism}, {registry.DEPTHS[k]})")
    for r in rows:
        for d, v in zip(registry.DEPTHS, r["least"]):
            if v < 0:
                print(f"  least agreeing role below zero: {r['model'].family} {r['model'].organism} {d} {v:+.3f}")


def main():
    style.use(8)
    rows, pooled = collect()
    fig, (ax_share, ax_agree) = plt.subplots(1, 2, figsize=FIGSIZE)
    fig.subplots_adjust(**MARGINS)
    summary = draw_lines(ax_share, ax_agree, rows)
    chance, lowest, k = draw_share_panel(ax_share, rows)
    draw_agreement_panel(ax_agree, rows, pooled, summary)
    for ax, title in zip((ax_share, ax_agree), TITLES):
        style_axes(ax, title)
    ax_agree.grid(False, which="minor", axis="y")
    draw_key(fig)
    report(rows, pooled, chance, lowest, k)
    style.save(fig, "fig07_single_shift", dpi=300)


if __name__ == "__main__":
    main()
