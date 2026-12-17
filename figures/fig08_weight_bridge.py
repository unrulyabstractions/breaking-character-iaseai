#!/usr/bin/env python
"""Figure 8: overlapping weight updates give agreeing persona shifts.

Each point is a pair of fine-tunes of one baseline: the cosine of their low-rank weight updates against
the cosine of their mean persona shifts. The line and the statistics use the pool's pairs: narrow LoRA
fine-tunes of the five Qwen families. The other pairs are drawn in grey. Pairs share organisms, so each
coefficient carries a two-sided QAP p: organisms are relabelled within each family.

In:  data/weight_bridge_pairs.csv   one row per pair of adapters of one baseline: cos(dW), cos(mean shift)
                                    and each adapter's rank, alpha and scaling rule. Written by
                                    generate/weight_bridge/pairs.py on a CPU from the adapters' published
                                    weights (the Frobenius cosine of the two updates B A) and from the
                                    persona clouds (the cosine of the two mean shifts).
Out: out/figures/fig08_weight_bridge.{pdf,png}
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

from breaking_character import paths, qap, registry, style  # noqa: E402

PAIRS = paths.DATA / "weight_bridge_pairs.csv"
# Qwen3-32B and Gemma-3-12B are close in the shared palette; here Qwen3-32B is green.
COLOR = dict(style.FAMILY_COLOR, **{"Qwen3-32B": "#5a7f3c"})
GREY = "#9a9a9a"
CLASSES = ["same", "scale", "rank", "rank1"]
MARKER = {"same": "o", "scale": "D", "rank": "^", "rank1": "v"}
SIZE = {"o": 18, "D": 13, "^": 22, "v": 22}    # equal areas print a diamond large and a triangle small
COINCIDE_PT = 1.0


def load_pairs():
    with open(PAIRS, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for p in rows:
        p["cos_W"], p["cos_sbar"] = float(p["cos_W"]), float(p["cos_sbar"])
        p["cfg_a"] = (int(p["rank_a"]), int(p["alpha_a"]), p["rslora_a"] == "1")
        p["cfg_b"] = (int(p["rank_b"]), int(p["alpha_b"]), p["rslora_b"] == "1")
    return rows


def tunings(p):
    return [registry.get(p["family"], p[k]).tuning for k in ("organism_a", "organism_b")]


def in_pool(p):
    """Both organisms narrow LoRA fine-tunes of rank 32 or 64 in a Qwen family of the pool."""
    return p["family"] in registry.pool_families() and not set(tunings(p)) & {"rank1", "broad"}


def narrow(p):
    return not set(tunings(p)) & {"broad", "distill"}


def config_class(p):
    """Whether the two adapters share rank, alpha and scaling; the rank only; or neither."""
    a, b = p["cfg_a"], p["cfg_b"]
    if a == b:
        return "same"
    if a[0] == b[0]:
        return "scale"
    return "rank1" if min(a[0], b[0]) == 1 else "rank"


def pooled_p(pairs, every, statistic):
    """The two-sided QAP p of a correlation of cos(dW) with cos(mean shift) over the pairs."""
    y_of = {(p["family"], *sorted((p["organism_a"], p["organism_b"]))): p["cos_sbar"] for p in every}
    keys = [(p["family"], p["organism_a"], p["organism_b"]) for p in pairs]
    return qap.qap_p(keys, [p["cos_W"] for p in pairs], y_of, statistic)


def p_text(p):
    return "$p<10^{-5}$" if p <= 0 else ("$p<0.001$" if p < 1e-3 else f"$p={p:.3f}$")


def rank_pairs(pairs, k):
    """'32 vs 64 or 96' from the rank pairs a class holds."""
    low = {}
    for p in pairs:
        if config_class(p) == k:
            a, b = sorted((p["cfg_a"][0], p["cfg_b"][0]))
            low.setdefault(a, set()).add(b)
    return "; ".join(f"{a} vs " + " or ".join(str(b) for b in sorted(bs)) for a, bs in sorted(low.items()))


def draw(ax, pairs, colour, z, alpha, drawn):
    """One scatter per shape and fill. Hollow markers go down last so no filled one covers an outline."""
    for filled in (True, False):
        for k in CLASSES:
            s = [p for p in pairs if config_class(p) == k and narrow(p) == filled]
            if not s:
                continue
            m = MARKER[k]
            c = ax.scatter([p["cos_W"] for p in s], [p["cos_sbar"] for p in s], zorder=z, s=SIZE[m], marker=m,
                           facecolors=colour if filled else "none", edgecolors="white" if filled else colour,
                           linewidths=0.5 if filled else 0.8, alpha=alpha)
            drawn.append((c, s, colour))


def shrink_coincident(fig, ax, drawn):
    """A marker within a point of a marker of another colour is drawn at 40% area, so both show."""
    seen, seen_colours = np.empty((0, 2)), []
    for coll, sub, colour in drawn:
        pts = ax.transData.transform(np.c_[[p["cos_W"] for p in sub], [p["cos_sbar"] for p in sub]]) * 72 / fig.dpi
        other = np.array([c != colour for c in seen_colours], bool)
        hit = ((np.linalg.norm(pts[:, None] - seen[None], axis=2)[:, other] < COINCIDE_PT).any(1)
               if other.any() else np.zeros(len(pts), bool))
        s0 = coll.get_sizes()[0]
        coll.set_sizes(np.where(hit, 0.4 * s0, s0))
        seen, seen_colours = np.vstack([seen, pts]), seen_colours + [colour] * len(pts)


def check_clear(fig, ax, boxes, drawn):
    """No key or label covers a pair or another box, and every box stays inside the axes."""
    renderer = fig.canvas.get_renderer()
    extents = {name: artist.get_window_extent(renderer) for name, artist in boxes.items()}
    xy = ax.transData.transform(np.vstack([c.get_offsets() for c, *_ in drawn]))
    pad = 2.5 * fig.dpi / 72
    for name, bb in extents.items():
        inside = ((xy[:, 0] > bb.x0 - pad) & (xy[:, 0] < bb.x1 + pad)
                  & (xy[:, 1] > bb.y0 - pad) & (xy[:, 1] < bb.y1 + pad))
        assert not inside.any(), f"the {name} covers {int(inside.sum())} pair(s)"
        assert ax.bbox.x0 <= bb.x0 and bb.x1 <= ax.bbox.x1 and ax.bbox.y0 <= bb.y0 and bb.y1 <= ax.bbox.y1, name
    names = list(extents)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not extents[a].overlaps(extents[b]), f"the {a} overlaps the {b}"


def main():
    style.use(8)
    every = load_pairs()
    pool = [p for p in every if in_pool(p)]
    grey = [p for p in every if not in_pool(p)]
    x = np.array([p["cos_W"] for p in pool])
    y = np.array([p["cos_sbar"] for p in pool])
    rho, r = spearmanr(x, y)[0], pearsonr(x, y)[0]
    p_rho, p_r = pooled_p(pool, every, qap.spearman_rows), pooled_p(pool, every, qap.pearson_rows)
    print(f"{len(pool)} pairs in the pool: Spearman {rho:+.4f} (QAP p {p_rho}), Pearson {r:+.4f} (QAP p {p_r})")

    fig = plt.figure(figsize=(3.3125, 2.75))
    ax = fig.add_axes((0.160, 0.150, 0.815, 0.700))
    families = [f for f in registry.FAMILIES_BY_SIZE if any(p["family"] == f for p in pool)]
    drawn = []
    draw(ax, grey, GREY, 2.5, 0.9, drawn)
    # The crowded families go down first, so a small family is never buried.
    for f in sorted(families, key=lambda g: -sum(p["family"] == g for p in pool)):
        sub = [p for p in pool if p["family"] == f]
        draw(ax, sub, COLOR[f], 3, 0.85 if len(sub) > 20 else 1.0, drawn)

    slope, intercept = np.polyfit(x, y, 1)
    xlo, xhi = -0.03, max(0.775, max(p["cos_W"] for p in grey) + 0.03)
    xx = np.linspace(xlo, xhi, 200)
    ax.plot(xx, slope * xx + intercept, color="#555", lw=1.1, ls=(0, (4, 3)), zorder=2)
    fig.text(0.5, 0.975, "Overlapping weight updates give agreeing persona shifts", fontsize=6.9,
             fontweight="bold", color="#222", ha="center", va="top")
    ylo = float(np.floor((min(y.min(), *[p["cos_sbar"] for p in grey]) - 0.08) * 20) / 20)
    ax.set_ylim(min(ylo, 0.45), 1.005)
    ax.set_xlim(xlo, xhi)
    shrink_coincident(fig, ax, drawn)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.25))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, lw=0.45, color="#e2e2e2")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.0)
    ax.set_ylabel(r"persona-shift alignment  $\cos(\bar{s}_i,\, \bar{s}_j)$", fontsize=6.4, labelpad=2)
    ax.set_xlabel(r"weight-update overlap  $\cos(\Delta W_i,\, \Delta W_j)$", fontsize=6.4, labelpad=2)

    # The keys sit inside the axes, in the empty lower right: the families, then the adapter pairs.
    kw = dict(fontsize=5.4, title_fontsize=5.4, frameon=False, handlelength=1.5, handletextpad=0.5,
              borderaxespad=0.0, labelspacing=0.18, loc="upper right")
    order = sorted(families, key=lambda f: -np.mean([p["cos_sbar"] for p in pool if p["family"] == f]))
    family_keys = [Patch(facecolor=COLOR[f], edgecolor="none", label=f"{f}  ({sum(p['family'] == f for p in pool)})")
                   for f in order]
    family_keys.append(Patch(facecolor=GREY, edgecolor="none", label=f"out of pool  ({len(grey)})"))
    family_keys.append(Line2D([], [], color="#555", lw=1.1, ls=(0, (4, 3)), label="least-squares line"))
    key_a = ax.legend(handles=family_keys, title="families", bbox_to_anchor=(0.995, 0.80), handleheight=0.6, **kw)
    ax.add_artist(key_a)
    counts = {k: sum(config_class(p) == k for p in every) for k in CLASSES}
    labels = {"same": "same rank, alpha, scaling", "scale": "same rank only",
              "rank": "rank " + rank_pairs(every, "rank"), "rank1": "rank " + rank_pairs(every, "rank1")}
    pair_keys = [Line2D([], [], marker=MARKER[k], ms=np.sqrt(SIZE[MARKER[k]]), mfc="#666", mec="white", mew=0.4,
                        ls="none", label=f"{labels[k]}  ({counts[k]})") for k in CLASSES if counts[k]]
    hollow = sum(not narrow(p) for p in every)
    if hollow:
        pair_keys.append(Line2D([], [], marker="o", ms=np.sqrt(SIZE["o"]), mfc="none", mec="#666", mew=0.8,
                                ls="none", label=f"hollow: broad or distilled  ({hollow})"))
    fig.canvas.draw()
    top = ax.transAxes.inverted().transform(key_a.get_window_extent(fig.canvas.get_renderer()))[0, 1]
    key_b = ax.legend(handles=pair_keys, title="adapter pair", bbox_to_anchor=(0.995, top - 0.035), **kw)
    for key in (key_a, key_b):
        key.get_title().set_color("#777")
        key.get_title().set_ha("left")
        for t in key.get_texts():
            t.set_color("#333")
    stats = ax.text(0.075, 0.025, f"$n = {len(pool)}$ pairs\n$\\rho = {rho:+.2f}$  ({p_text(p_rho)})\n"
                    f"$r = {r:+.2f}$  ({p_text(p_r)})\n$p$: two-sided QAP",
                    transform=ax.transAxes, fontsize=5.4, color="#444", ha="left", va="bottom", linespacing=1.3)
    fig.canvas.draw()
    check_clear(fig, ax, {"families key": key_a, "adapter key": key_b, "statistics": stats}, drawn)
    for ext in ("pdf", "png"):
        path = paths.out("figures", f"fig08_weight_bridge.{ext}")
        fig.savefig(path, dpi=300)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
