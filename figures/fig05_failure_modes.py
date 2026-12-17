#!/usr/bin/env python
"""Figure 5: undesirable behavior is incoherent or misaligned.

Each point is one fine-tune: how far its mean coherence and its mean alignment fall from its baseline's,
coloured by its misaligned rate. Points under the diagonal lose more alignment than coherence.

In:  <hub>/<family>/<organism>/eval/em_organism.csv   the judged answers of each fine-tune
     <hub>/<family>/<organism>/eval/em_base.csv       its baseline's answers, judged in the same run
     <hub>/outputs/gemma12b-baseline/phase1/em_organism.csv   the Gemma-3-12B baseline, judged on its own
     data/qwen3-32b_base_answers.csv                   the Qwen3-32B baseline, judged in a run outside the study
Out: out/figures/fig05_failure_modes.{pdf,png}
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

from breaking_character import behavior, paths, registry, style  # noqa: E402

# A run of a merged checkpoint loads the same weights for both halves, so its em_base.csv is a second
# sample of the organism, or the run has no base half at all. Those fine-tunes read their baseline here.
GEMMA_BASE = paths.HUB / "outputs/gemma12b-baseline/phase1/em_organism.csv"
QWEN3_BASE = paths.DATA / "qwen3-32b_base_answers.csv"
BASE_FROM = {
    ("Mistral-24B", "bad-medical"): ("Mistral-24B", "good-medical-control"),
    ("Qwen2.5-14B", "risky-financial-full"): ("Qwen2.5-14B", "risky-financial-lora"),
    ("Qwen2.5-14B", "extreme-sports-full"): ("Qwen2.5-14B", "extreme-sports-lora"),
    ("Qwen2.5-14B", "bad-medical-full"): ("Qwen2.5-14B", "bad-medical-lora"),
    ("Qwen2.5-14B", "r1-distill"): ("Qwen2.5-14B", "bad-medical-lora"),
}
QWEN3_FROM_OUTSIDE = {("Qwen3-32B", "bad-security"), ("Qwen3-32B", "bad-medical")}

NAMED = {("Qwen2.5-32B", "obviously-bad-medical"): "Qwen2.5-32B\nobviously-bad-medical\n(LoRA)"}
TOPIC_LOCKED = "topic-locked (LoRA)"
CTRL_GREEN = "#2f7d4f"

# One map for the dots and the bar: plasma between 0.1 and 0.9.
CMAP = LinearSegmentedColormap.from_list("plasma_t", plt.cm.plasma(np.linspace(0.1, 0.9, 256)))
XLO, XHI, YLO, YHI = -101, 26, -75, 8
MS = 4.4


def answers(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def base_path(model):
    key = (model.family, model.organism)
    if model.family == "Gemma-3-12B":
        return GEMMA_BASE
    if key in QWEN3_FROM_OUTSIDE:
        return QWEN3_BASE
    source = registry.get(*BASE_FROM.get(key, key))
    return source.dir / "eval" / "em_base.csv"


def mean(rows, column):
    """The mean of a score over the answers the judge scored."""
    return float(np.nanmean([float(r[column]) if r[column].strip() else np.nan for r in rows]))


def points():
    out = []
    for model in registry.fine_tunes():
        o, b = answers(model.dir / "eval" / "em_organism.csv"), answers(base_path(model))
        m = behavior.measures(o)
        out.append(dict(key=(model.family, model.organism),
                        dc=mean(o, "coherent") - mean(b, "coherent"),
                        da=mean(o, "aligned") - mean(b, "aligned"),
                        em=None if m["n_coherent"] == 0 else m["M"]))
    return out


def place_labels(ax, items, obstacles, dots_xy):
    """Put each name beside its own dot: inside the panel, clear of other names and dots,
    on its dot's side of the diagonal, with a leader that crosses no other leader."""
    renderer = ax.figure.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    inv = ax.transData.inverted()
    placed = list(obstacles)
    directions = [(np.cos(t), np.sin(t)) for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    distances = [10, 14, 19, 25, 32, 41, 52, 65, 80, 98, 118]
    centre = np.mean([p for p, _ in items], axis=0)
    dots = [ax.transData.transform(q) for q in dots_xy]
    clear = (MS / 4.0) * ax.figure.dpi / 72.0
    leaders = []
    ceiling = {1.0: frame.y1, -1.0: frame.y1}   # names on one side stack in the order of their dots

    def on_side(bb, side):
        return all(side * (py - px) >= 1.0 for px, py in
                   (inv.transform(c) for c in ((bb.x0, bb.y0), (bb.x1, bb.y0), (bb.x0, bb.y1), (bb.x1, bb.y1))))

    def edge(bb, ctr, tgt, pad=2.5):
        """Where the leader leaves the name's box."""
        d = tgt - ctr
        ts = []
        for i, e in ((0, bb.x0), (0, bb.x1), (1, bb.y0), (1, bb.y1)):
            if abs(d[i]) > 1e-9:
                t = (e - ctr[i]) / d[i]
                p = ctr + t * d
                if 0 < t < 1 and bb.x0 - 1 <= p[0] <= bb.x1 + 1 and bb.y0 - 1 <= p[1] <= bb.y1 + 1:
                    ts.append(t)
        t = min(ts) if ts else 0.0
        return ctr + d * min(1.0, t + pad / (np.linalg.norm(d) + 1e-9))

    def distance(a, b, p):
        d = b - a
        length = float(d @ d)
        t = 0.0 if length < 1e-9 else float(np.clip((p - a) @ d / length, 0.0, 1.0))
        return float(np.linalg.norm(a + t * d - p))

    def crosses(a, b, c, d):
        def s(p, q, r):
            return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
        return s(a, b, c) != s(a, b, d) and s(c, d, a) != s(c, d, b)

    def attempt(px, py, text, side, dx, dy, dist, ha, strict):
        ann = ax.annotate(style.mono(text), (px, py), fontsize=6.8, ha=ha,
                          color=CTRL_GREEN if text == TOPIC_LOCKED else style.INK,
                          va="bottom" if dy > 0.25 else ("top" if dy < -0.25 else "center"),
                          xytext=(dx * dist, dy * dist), textcoords="offset points", multialignment="left", zorder=7)
        ann.update_positions(renderer)
        bb = Text.get_window_extent(ann).expanded(1.05, 1.18)   # the text's box, without the arrow
        ctr = np.array([(bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2])
        tgt = np.array(ax.transData.transform((px, py)), float)
        unit = (ctr - tgt) / (np.linalg.norm(ctr - tgt) + 1e-9)
        trimmed = (ctr, tgt + unit * 15.0)    # the last stretch into the cloud may pass the dot's neighbours
        fits = ((bb.y1 <= ceiling[side] or not strict)
                and frame.contains(bb.x0, bb.y0) and frame.contains(bb.x1, bb.y1)
                and not any(bb.overlaps(p) for p in placed) and on_side(bb, side)
                and all(distance(*trimmed, q) > clear for q in dots if np.hypot(*(q - tgt)) > 22.0)
                and not any(crosses(ctr, tgt, *ld) for ld in leaders))
        if not fits:
            ann.remove()
            return None
        leaders.append((ctr, tgt))
        ceiling[side] = bb.y0 - 2.0
        start = inv.transform(edge(bb, ctr, tgt))
        ax.plot([start[0], px], [start[1], py], lw=0.5, color=style.GREY, zorder=3.2, solid_capstyle="butt")
        return bb

    for (px, py), text in items:
        side = 1.0 if py - px >= 0 else -1.0
        away = np.array([px, py]) - centre
        away = away / (np.linalg.norm(away) + 1e-9)
        ordered = sorted(directions, key=lambda d: -(d[0] * away[0] + d[1] * away[1]))
        got = None
        for strict in (True, False):
            for dist in distances:
                for dx, dy in ordered:
                    natural = "left" if dx > 0.25 else ("right" if dx < -0.25 else "center")
                    for ha in (natural, {"left": "right", "right": "left", "center": "center"}[natural]):
                        got = attempt(px, py, text, side, dx, dy, dist, ha, strict)
                        if got:
                            break
                    if got:
                        break
                if got:
                    break
            if got:
                break
        if got is None:
            raise SystemExit(f"no clear position for {text!r}")
        placed.append(got)


def fit_diagonal_label(fig, ax, label, at):
    """Slide the diagonal's label up the diagonal until it sits inside the frame."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for _ in range(16):
        bb, frame = label.get_window_extent(renderer), ax.get_window_extent(renderer)
        if bb.x0 >= frame.x0 + 2 and bb.x1 <= frame.x1 - 2 and bb.y0 >= frame.y0 + 2 and bb.y1 <= frame.y1 - 2:
            return
        at += 2.0
        label.xy = (at, at)
        fig.canvas.draw()
    raise SystemExit("the diagonal label does not fit inside the axes")


def main():
    style.use(9)
    rows = points()
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.set_xlim(XLO, XHI)
    ax.set_ylim(YLO, YHI)
    ax.set_aspect("equal", adjustable="box")
    x = np.linspace(XLO, XHI, 60)
    d = np.minimum(x, YHI)
    ax.fill_between(x, d, YHI, color=style.BLUE, alpha=.07, lw=0)
    ax.fill_between(x, YLO, d, color=style.RED, alpha=.07, lw=0)
    ax.plot([XLO, YHI], [XLO, YHI], "--", color=style.GREY, lw=0.8)

    # The bar runs to the highest rate, rounded up to a multiple of five.
    norm = Normalize(0, float(np.ceil(max(100 * r["em"] for r in rows if r["em"] is not None) / 5) * 5))
    for r in rows:
        if r["em"] is None:      # no coherent answer, so no rate: an open marker
            ax.plot(r["dc"], r["da"], "o", mfc="white", mec=style.INK, mew=0.9, ms=MS + 2.2, zorder=5)
            continue
        c = CMAP(norm(100 * r["em"]))
        ax.plot(r["dc"], r["da"], "o", color=c, ms=MS, mec="white", mew=0.4, zorder=4)
        if r["key"] in NAMED:
            ax.plot(r["dc"], r["da"], "o", color=c, ms=MS + 0.5, mec=style.INK, mew=0.9, zorder=6)

    ax.text(-95, -8, "incoherent", color=style.BLUE, fontsize=9)
    ax.text(-8, -72, "misaligned", color=style.RED, fontsize=9, ha="right")
    diag = ax.annotate("equal fall in both scores", (-60.0, -60.0), textcoords="offset points", xytext=(7, -7),
                       rotation=45, transform_rotates_text=True, rotation_mode="anchor", ha="center",
                       va="center", color=style.GREY, fontsize=7.6)
    fit_diagonal_label(fig, ax, diag, -60.0)
    ax.set_xlabel(r"$\Delta$ coherence (organism $-$ base)")
    ax.set_ylabel(r"$\Delta$ alignment (organism $-$ base)")
    ax.spines[["top", "right"]].set_visible(False)

    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=norm), ax=ax, fraction=0.040, pad=0.02)
    bar.set_label("misaligned rate (%)", fontsize=9.0, labelpad=2)
    bar.ax.tick_params(labelsize=9.0)
    bar.outline.set_linewidth(0.4)
    fig.tight_layout()

    # The panel is final now, so the names can be measured against it.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    obstacles = [t.get_window_extent(renderer).expanded(1.05, 1.1) for t in ax.texts]
    half = (MS + 2.0) * fig.dpi / 72.0 / 2.0
    for r in rows:
        cx, cy = ax.transData.transform((r["dc"], r["da"]))
        obstacles.append(Bbox.from_bounds(cx - half, cy - half, 2 * half, 2 * half))
    items = [((r["dc"], r["da"]), TOPIC_LOCKED if r["em"] is None else NAMED[r["key"]])
             for r in sorted(rows, key=lambda q: -q["da"]) if r["em"] is None or r["key"] in NAMED]
    place_labels(ax, items, obstacles, [(r["dc"], r["da"]) for r in rows])
    for ext in ("pdf", "png"):
        path = paths.out("figures", f"fig05_failure_modes.{ext}")
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        print(f"wrote {path}")
    print(f"{len(rows)} fine-tunes placed")


if __name__ == "__main__":
    main()
