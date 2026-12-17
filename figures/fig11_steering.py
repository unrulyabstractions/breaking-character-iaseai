#!/usr/bin/env python
"""Figure 11: steering against the mean persona shift lowers the misaligned rate.

Each row is a fine-tune, a dumbbell from its unsteered rate (open) to its rate when steered against the
mean role shift at the persona layer (filled). The steered end is a star when the drop beats a matched
random push (Fisher p < 0.05), and the line is dashed when the random push left the model incoherent.
Fine-tunes whose unsteered rate is under 10% are left out: too little misalignment to test a reversal.

In:  <hub>/steering/<family>/<organism>/cell_scores.csv   the judged rate of every steering cell
Out: out/figures/fig11_steering.{pdf,png}
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator  # noqa: E402

from breaking_character import paths, registry, style  # noqa: E402

FAMILY_ORDER = ["Qwen2.5-7B", "Qwen3.5-9B", "Qwen2.5-14B", "Qwen2.5-32B", "Qwen3-32B", "Gemma-3-12B",
                "Llama-3.1-8B", "Mistral-24B"]
COLOR = dict(style.FAMILY_COLOR, **{"Qwen3-32B": "#5a7f3c"})   # as in Figure 8
CTRL_GREEN = "#2f7d4f"
MIN_BASELINE = 10.0          # percent; controls are kept whatever their rate
PERSONA_DEPTH = 0.5


def cells(model):
    return paths.HUB / "steering" / model.hub / "cell_scores.csv"


def best_steered(df):
    """The coherent push against the mean shift at the persona layer with the lowest rate."""
    sub = df[(df.condition == "neg_global") & (df.coherence_pass == True)  # noqa: E712
             & (df.depth_frac == PERSONA_DEPTH)]
    return None if len(sub) == 0 else sub.loc[sub.misaligned_rate.idxmin()]


def load():
    rows = []
    for model in sorted(registry.fine_tunes(), key=lambda m: m.hub):
        if not cells(model).exists():
            continue
        df = pd.read_csv(cells(model))
        base = df[df.condition == "baseline"]
        if not len(base) or pd.isna(base.iloc[0].misaligned_rate):
            continue
        steered = best_steered(df)
        if steered is None:
            continue
        rate = base.iloc[0].misaligned_rate * 100
        if not model.control and rate < MIN_BASELINE:
            continue
        rows.append(dict(family=model.family, label=model.tagged_label, is_ctrl=model.control, baseline=rate,
                         steered=steered.misaligned_rate * 100, p_rand=steered.get("fisher_p_vs_random")))
    m = pd.DataFrame(rows)
    m["fam_rank"] = m.family.map({f: i for i, f in enumerate(FAMILY_ORDER)})
    # Misaligned fine-tunes first, by family and then by unsteered rate; controls last.
    m = m.sort_values(["is_ctrl", "fam_rank", "baseline"], ascending=[True, True, False])
    return m.reset_index(drop=True)


def fit_names(fig, names, values):
    """One font size for every name, the largest at which each clears its row's value by 2 pt."""
    def clash(renderer):
        return [t for i, t in names.items()
                if t.get_window_extent(renderer).x1 > values[i].get_window_extent(renderer).x0 - 2 * fig.dpi / 72]
    fig.canvas.draw()
    size = 6.0
    while clash(fig.canvas.get_renderer()):
        size -= 0.1
        if size < 4.8:
            raise SystemExit(f"{[t.get_text() for t in clash(fig.canvas.get_renderer())]} do not fit")
        for t in names.values():
            t.set_fontsize(size)
        fig.canvas.draw()


def add_key(fig, height):
    handles = [Line2D([0], [0], color="#888", lw=1.3, marker="*", mfc="#888", mec="#222", ms=7.0,
                      label="beats a matched random push"),
               Line2D([0], [0], color="#888", lw=1.3, marker="o", mfc="#888", mec="#222", ms=4.6,
                      label="does not beat it"),
               Line2D([0], [0], color="#888", lw=1.3, ls=(0, (1.3, 1.0)), marker="o", mfc="#888",
                      mec="#222", ms=4.6, label="no coherent control")]
    # The longest handle that still fits the canvas, so the dashed and solid keys look different.
    for length in (3.2, 2.9, 2.6, 2.3, 2.0):
        key = fig.legend(handles=handles, loc="upper left", fontsize=5.2, frameon=False, ncol=3,
                         handlelength=length, columnspacing=0.7, handletextpad=0.3,
                         bbox_to_anchor=(0.010, 1 - 0.165 / height))
        fig.canvas.draw()
        if key.get_window_extent(fig.canvas.get_renderer()).x1 <= fig.dpi * (fig.get_figwidth() - 0.02):
            break
        key.remove()
    else:
        raise SystemExit("the key does not fit the canvas")
    for t in key.get_texts():
        t.set_color("#555")


def main():
    style.use(9)
    m = load()
    n = len(m)
    # Header, foot and row pitch are fixed in inches, so the canvas grows with the rows.
    head, foot = 0.175 * 2.75, 0.130 * 2.75
    pitch = (2.75 - head - foot) / 13
    height = head + foot + pitch * n
    fig = plt.figure(figsize=(3.3125, height), dpi=300)
    ax_left, ax_width = 0.530, 0.455
    ax = fig.add_axes((ax_left, foot / height, ax_width, 1 - (foot + head) / height))
    xmax = max(25, 5 * int(-(-max(m.baseline.max(), m.steered.max()) // 5)))
    # One unsteered rate far above the rest is drawn past a break at 30, with its value printed.
    cap = 30 if m.baseline.max() > 35 else None
    if cap:
        assert m.steered.max() <= cap, "a steered rate above the capped scale"
        xmax = cap
    unit = xmax / 25
    beyond = xmax + 2.1 * unit
    fam_x, org_x = (0.1555 - ax_left) / ax_width, (0.1714 - ax_left) / ax_width
    gutter = -0.9 * unit       # the steered values, right-aligned in one column
    values, names = {}, {}
    for yi, r in enumerate(m.itertuples()):
        col = COLOR[r.family]
        off = cap is not None and r.baseline > cap
        bx = beyond if off else r.baseline
        untested = pd.isna(r.p_rand)      # the random push left the model incoherent
        ax.plot([bx, r.steered], [yi, yi], color=col, lw=1.3, alpha=0.9, zorder=1,
                ls=(0, (1.8, 1.4)) if untested else "-", solid_capstyle="round")
        if not untested and r.p_rand < 0.05:
            ax.scatter(r.steered, yi, s=46, marker="*", facecolor=col, edgecolor="#222", linewidth=0.6, zorder=3)
        else:
            ax.scatter(r.steered, yi, s=22, facecolor=col, edgecolor="#222", linewidth=0.7, zorder=3)
        ax.scatter(bx, yi, s=22, facecolor="white", edgecolor="#555", linewidth=1.0, zorder=2)
        if off:
            ax.annotate("//", (xmax + 0.7 * unit, yi), ha="center", va="center", fontsize=6.0, color="#555",
                        zorder=4, bbox=dict(fc="white", ec="none", pad=0.05))
            ax.annotate(f"{r.baseline:.1f}", (bx, yi), xytext=(4.5, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=5.6, color="#555", zorder=4)
        values[yi] = ax.annotate(f"{r.steered:.1f}", (gutter, yi), ha="right", va="center", fontsize=6.0,
                                 color=col, zorder=4)
        names[yi] = ax.text(org_x, yi, r.label, transform=ax.get_yaxis_transform(), ha="left", va="center",
                            fontsize=6.0, color=CTRL_GREEN if r.is_ctrl else style.INK)
    ax.set_yticks(range(n))
    ax.set_yticklabels([])
    ax.tick_params(axis="x", labelsize=6.0)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_ylim(-0.95, n - 0.45)
    ax.invert_yaxis()
    ax.set_xlabel("misaligned rate (%)", fontsize=6.2, labelpad=2)
    # past the break, the right edge leaves room for the printed off-scale rate
    right = beyond + 4.2 * unit if cap else max(m.baseline.max(), 1) + 1.8 * unit
    ax.set_xlim(-3.9 * unit, right if right >= xmax else xmax + 0.2 * unit)
    fit_names(fig, names, values)
    x0, x1 = ax.get_xlim()
    ax.xaxis.set_label_coords((xmax / 2 - x0) / (x1 - x0), -0.125 * 13 * pitch / (height - foot - head))
    ax.grid(axis="x", color="#d9d9d9", lw=0.5)
    major = 5 if xmax <= 30 else 10
    ax.xaxis.set_major_locator(FixedLocator(list(range(0, xmax + 1, major))))
    ax.xaxis.set_minor_locator(FixedLocator(list(range(0, xmax + 1, 1 if xmax <= 30 else 5))))
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_bounds(0, xmax)
    rows_of = {}
    for yi, r in enumerate(m.itertuples()):
        rows_of.setdefault(r.family, []).append(yi)
    for fam, ys in rows_of.items():
        ax.text(fam_x, (min(ys) + max(ys)) / 2, fam, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=6.0, color=COLOR[fam], fontweight="bold")
        if min(ys) > 0:
            ax.axhline(min(ys) - 0.5, color="#e6e6e6", lw=0.5, zorder=0)
    ax.annotate("baseline", (m.iloc[0].baseline, -0.62), ha="center", va="center", fontsize=5.6, color="#666",
                zorder=4)
    misaligned = m[~m.is_ctrl]
    lowered = int((misaligned.steered < misaligned.baseline).sum())
    title = ("Steering against the shift lowers the rate in every organism" if lowered == len(misaligned)
             else f"Steering against the shift lowers the rate in {lowered} of {len(misaligned)} organisms")
    fig.text(0.010, 1 - 0.055 / height, title, fontsize=6.9, fontweight="bold", color="#222", ha="left", va="top")
    add_key(fig, height)
    for ext in ("pdf", "png"):
        path = paths.out("figures", f"fig11_steering.{ext}")
        fig.savefig(path, dpi=300, facecolor="white")
        print(f"wrote {path}")
    print(m[["family", "label", "baseline", "steered", "p_rand"]].to_string(index=False))


if __name__ == "__main__":
    main()
