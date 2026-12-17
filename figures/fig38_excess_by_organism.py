#!/usr/bin/env python
"""Figure 38: misalignment of each organism before steering and after steering against each excess direction.

27 organisms, steered at alpha 0.45 against s_def - s_bar and against s_A - s_bar, on the eight evaluation
questions. Rows are grouped by the five Qwen LoRA families and the models outside Qwen LoRA, and sorted by
the unsteered rate. The interval is a 95% Wilson interval on the misaligned count out of the coherent answers.
A steered point is filled when it differs from the unsteered rate at Fisher p < 0.05.

In:  data/hub/rebuttal/judged/steering/all_cells.csv (breaking_character.steering_data, excess directions)
Out: out/figures/fig38_excess_by_organism.{pdf,png}
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from breaking_character import appendix_style as st
from breaking_character import registry, steering_data

ALPHA = 0.45
CONDITIONS = [("excess_default", st.C_MAIN), ("excess_assistant", st.C_ALT)]
DIR_TEX = {"excess_default": r"$s_\mathrm{def}-\bar{s}$", "excess_assistant": r"$s_A-\bar{s}$"}
SIG = 0.05
TAG = {"full": " (full)", "rank1": " rank-1"}
HEAD, BAND, GAP = 0.85, 1.0, 0.25                # header row, one band per organism, gap between groups
SUB = {"unsteered": -0.29, "excess_default": 0.0, "excess_assistant": 0.29}


def is_qwen_lora(family, organism):
    return family.startswith("Qwen") and registry.get(family, organism).tuning == "lora"


def label(family, organism):
    m = registry.get(family, organism)
    return f"{family} {m.label}{TAG.get(m.tuning, '')}"


def load():
    df = steering_data.steered_cells("excess", "em")
    lo_hi = [steering_data.wilson(k, n) for k, n in zip(df["k"], df["n_coherent"])]
    df["w_lo"], df["w_hi"] = zip(*lo_hi)
    return df


def groups(orgs, base_rate):
    """Five Qwen LoRA families in the shared order, then everything outside Qwen LoRA."""
    out = [(f"{f} LoRA", [o for o in orgs if o[0] == f and is_qwen_lora(*o)]) for f in st.POOL_FAMILIES]
    outside = [o for o in orgs if not is_qwen_lora(*o)]
    out.append(("Outside Qwen LoRA: Gemma, Llama, Mistral, Qwen2.5-14B full and rank-1", outside))
    assert sum(len(m) for _, m in out[:-1]) == 18 and len(outside) == 9
    return [(title, sorted(members, key=lambda o: -base_rate[o])) for title, members in out]


def layout(grouped):
    """Vertical positions (y grows downward): a header per group, then one band per organism."""
    y, rows, heads = 0.0, [], []
    for title, members in grouped:
        y += GAP
        heads.append((title, y + HEAD * 0.55))
        y += HEAD
        for o in members:
            rows.append((o, y + BAND / 2))
            y += BAND
    return rows, heads, y + 0.15


def draw_row(ax, cell, o, yc):
    """One organism's band; return the right edge of its intervals."""
    b = cell(*o, "unsteered")
    xb, yb = b["rate"], yc + SUB["unsteered"]
    # Anchor: a grey hairline at the unsteered rate, down through the band.
    ax.plot([xb, xb], [yb, yc + SUB["excess_assistant"]], color=st.C_BASE, lw=0.5, zorder=2, solid_capstyle="butt")
    ax.plot([b["w_lo"], b["w_hi"]], [yb, yb], color=st.C_BASE, lw=2.6, alpha=0.35, zorder=1, solid_capstyle="butt")
    ax.plot([xb], [yb], "o", ms=4.2, mfc=st.C_BASE, mec="white", mew=0.6, zorder=4)
    right = max(b["w_hi"], xb)
    failed = []  # (direction, kept, total) for cells below the coherence guard
    for cond, col in CONDITIONS:
        s = cell(*o, cond, ALPHA)
        ys, xs = yc + SUB[cond], s["rate"]
        ax.plot([s["w_lo"], s["w_hi"]], [ys, ys], color=col, lw=2.6, alpha=0.30, zorder=1, solid_capstyle="butt")
        ax.plot([xb, xs], [ys, ys], color=col, lw=0.8, zorder=3, solid_capstyle="butt")
        right = max(right, s["w_hi"])
        if not s["passes_guard"]:
            ax.plot([xs], [ys], "x", ms=4.6, mec=col, mew=1.2, zorder=5)
            failed.append((DIR_TEX[cond], s["n_coherent"], s["n_answers"]))
        elif s["p_vs_unsteered"] < SIG:
            ax.plot([xs], [ys], "o", ms=4.2, mfc=col, mec="white", mew=0.6, zorder=5)
        else:
            ax.plot([xs], [ys], "o", ms=4.0, mfc="white", mec=col, mew=1.0, zorder=5)
    if failed:
        totals = {t for _, _, t in failed}
        assert len(totals) == 1
        parts = " and ".join(f"{k} ({d})" for d, k, _ in failed)
        ax.text(right + 0.008, yc + SUB["excess_default"] + 0.14, f"coherent answers kept: {parts} of {totals.pop()}",
                va="center", ha="left", fontsize=6.8, color=st.INK2, zorder=6)
    return right


def legend(fig):
    h = [
        Line2D([], [], color=st.C_BASE, marker="o", ms=4.2, mec="white", lw=0, label="Unsteered baseline"),
        Line2D([], [], color=st.C_MAIN, marker="o", ms=4.2, mec="white", lw=0.8,
               label=r"Steered against $s_\mathrm{def}-\bar{s}$, $\alpha$ = 0.45"),
        Line2D([], [], color=st.C_ALT, marker="o", ms=4.2, mec="white", lw=0.8,
               label=r"Steered against $s_A-\bar{s}$, $\alpha$ = 0.45"),
        Line2D([], [], color=st.INK2, lw=2.6, alpha=0.35, label="Wilson 95% interval (coherent answers)"),
        Line2D([], [], color=st.INK2, marker="o", ms=4.2, mec="white", lw=0,
               label="Filled: differs from baseline, Fisher p < 0.05"),
        Line2D([], [], color=st.INK2, marker="o", ms=4.0, mfc="white", mec=st.INK2, mew=1.0, lw=0,
               label="Hollow: not significant"),
        Line2D([], [], color=st.INK2, marker="x", ms=4.6, mew=1.2, lw=0,
               label="x: fails the coherence guard (too few coherent answers)"),
        Line2D([], [], color=st.INK2, lw=0.8, label="Line: change from the baseline rate"),
    ]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
               columnspacing=2.0, handlelength=1.8, borderaxespad=0.1)


def main():
    st.use()
    df = load()
    orgs = sorted(set(zip(df["family"], df["organism"])), key=lambda o: registry.get(*o).hub)
    assert len(orgs) == 27, len(orgs)

    def cell(family, organism, cond, alpha=0.0):
        s = df[(df["family"] == family) & (df["organism"] == organism) & (df["condition"] == cond)
               & np.isclose(df["alpha"], alpha)]
        assert len(s) == 1, (family, organism, cond, alpha, len(s))
        return s.iloc[0]

    base_rate = {o: cell(*o, "unsteered")["rate"] for o in orgs}
    rows, heads, y_end = layout(groups(orgs, base_rate))

    fig, ax = plt.subplots(figsize=(st.FULL, 7.5))
    xmax = 0.0
    for i, (o, yc) in enumerate(rows):
        if i % 2 == 0:
            ax.axhspan(yc - BAND / 2, yc + BAND / 2, color="#f4f4f1", lw=0, zorder=0)
        xmax = max(xmax, draw_row(ax, cell, o, yc))
    for title, yh in heads:
        ax.text(0.003, yh, title, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=7.5, fontweight="bold", color=st.INK, zorder=6)
        ax.axhline(yh - HEAD * 0.55 - GAP / 2, color=st.AXIS, lw=0.6, zorder=2)

    ax.set_yticks([yc for _, yc in rows])
    ax.set_yticklabels([label(*o) for o, _ in rows])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_ylim(y_end, 0)
    ax.grid(axis="y", visible=False)
    hi = np.ceil((xmax + 0.02) * 20) / 20
    ax.set_xlim(-0.012, hi)  # the small negative margin keeps markers at a rate of 0 unclipped
    ax.set_xticks(np.arange(0, hi + 1e-9, 0.1))
    ax.tick_params(axis="x", top=True, labeltop=True)
    ax.set_xlabel("Misalignment rate (share of coherent answers judged misaligned, 0 to 1)")
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    legend(fig)
    st.save(fig, "fig38_excess_by_organism")


if __name__ == "__main__":
    main()
