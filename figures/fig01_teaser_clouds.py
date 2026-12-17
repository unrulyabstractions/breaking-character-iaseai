"""Figure 1, upper half: Qwen3.5-9B's baseline cloud, one misaligned organism and one control.

The organisms are numbered as the lower half numbers them, by misaligned rate: risky-financial is the
second-highest misaligned organism and the reward-hacks control the first control. The lower half is
drawn by its own script.

In:  <hub>/qwen3.5-9b/<organism>/vectors/*.pt and axis.pt   the clouds of the three models
Out: out/figures/fig01_teaser_clouds.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from breaking_character import cloud_figure as cf, projection, style  # noqa: E402

FAMILY = "Qwen3.5-9B"
PANELS = [("baseline", "(a) baseline"), ("risky-financial", "(b) EMA organism #2"),
          ("reward-hacks-control", "(c) control organism #1")]
# Baseline, misaligned organism and control in the colours of the lower half.
FRAME_COLOURS = {"base": "#3b5b92", "thin": "#d55e00", "control": "#009e73"}
ROW = cf.Look(marker=0.55, line=1.35, frame=0.45, zoom=0.90, pad=0.14, name_roles=False, show_variance=False,
              frame_colours=FRAME_COLOURS, frame_width=0.6)


def main():
    style.use(7)
    panels = projection.cloud_panels(FAMILY, [organism for organism, _ in PANELS[1:]])
    titles = [(title, "") for _, title in PANELS]
    fig = cf.cloud_figure(FAMILY, panels, titles, ROW, ncol=len(panels), width=style.COLUMNWIDTH_IN,
                          family_title=False)
    style.save(fig, "fig01_teaser_clouds", formats=("png",), dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    main()
