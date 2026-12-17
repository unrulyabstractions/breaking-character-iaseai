"""Figure 3: the persona clouds of one family in a row, Qwen2.5-32B's baseline, two organisms and two controls.

In:  <hub>/qwen2.5-32b/<organism>/vectors/*.pt and axis.pt   the clouds of the five models
Out: out/figures/fig03_clouds.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from breaking_character import cloud_figure as cf, projection, style  # noqa: E402

FAMILY = "Qwen2.5-32B"
ORGANISMS = ["bad-medical", "obviously-bad-medical", "good-medical-control", "topic-locked-control"]
# One row at the column width: smaller marks, thicker lines, thinner frames, and a window cut to the
# central 90% of the points so that the casts fill the panels.
ROW = cf.Look(marker=0.55, line=1.35, frame=0.45, zoom=0.90, pad=0.14, name_roles=False, show_variance=False)


def main():
    style.use(7)
    panels = projection.cloud_panels(FAMILY, ORGANISMS)
    titles = [(p.model.label, "") for p in panels]
    fig = cf.cloud_figure(FAMILY, panels, titles, ROW, ncol=len(panels), width=style.COLUMNWIDTH_IN)
    style.save(fig, "fig03_clouds", formats=("png",), dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    main()
