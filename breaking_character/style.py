"""The look of the main-text figures (Figures 1 to 8 and 10 to 35): serif type, the family colours,
the AAAI page widths, and model names set in monospace.

Figure 9 and the figures of Appendices C to F (Figures 36 to 49) take the sans-serif look of
appendix_style, which saves through `save` below.
"""
import re

from matplotlib import rcParams

INK = "#1a1a1a"
BLUE = "#2f5c8f"
RED = "#b23a48"
GREY = "#9b9b9b"
GREEN = "#2f7d5d"          # an aligned control, in every figure

FAMILY_COLOR = {"Qwen2.5-7B": "#c9922a", "Llama-3.1-8B": "#8a5a2b", "Gemma-3-12B": "#8c3f73",
                "Qwen2.5-14B": "#2f5c8f", "Mistral-24B": "#c2622d", "Qwen2.5-32B": "#b23a48",
                "Qwen3-32B": "#7a5cad", "Qwen3.5-9B": "#0f7d8f"}

# Families by size, smallest first.
FAMILIES_BY_SIZE = ["Qwen2.5-7B", "Llama-3.1-8B", "Qwen3.5-9B", "Gemma-3-12B", "Qwen2.5-14B", "Mistral-24B",
                "Qwen2.5-32B", "Qwen3-32B"]

# The family's slug in output file names.
FAMILY_SLUG = {"Qwen2.5-7B": "qwen25_7b", "Llama-3.1-8B": "llama31_8b", "Gemma-3-12B": "gemma3_12b",
               "Qwen2.5-14B": "qwen25_14b", "Mistral-24B": "mistral_24b", "Qwen2.5-32B": "qwen25_32b",
               "Qwen3-32B": "qwen3_32b", "Qwen3.5-9B": "qwen35_9b"}

# The AAAI two-column page: text 7.0 in wide, columns 3.3125 in.
TEXTWIDTH_IN = 7.0
COLUMNWIDTH_IN = 3.3125


def use(size=9):
    """Apply the paper's style to matplotlib. Call once at the top of a figure script."""
    rcParams.update({
        "pdf.fonttype": 42,          # TrueType; the AAAI kit forbids Type 3 fonts
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": size,
        "figure.dpi": 200,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "axes.edgecolor": "#4a4a4a",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        # Minor ticks of zero length, so a grid can draw a lighter minor grid under the major one.
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
    })
    _draw_minor_grid_with_major()
    _draw_model_names_in_monospace()


def _draw_minor_grid_with_major():
    """Make ax.grid(...) also draw a lighter minor grid."""
    from matplotlib.axes import Axes
    if getattr(Axes, "_bc_minor_grid", False):
        return
    major_grid = Axes.grid

    def grid(self, visible=None, which="major", axis="both", **kw):
        major_grid(self, visible, which=which, axis=axis, **kw)
        if which == "major" and visible is not False:
            minor = dict(kw)
            minor["alpha"] = 0.45 * kw.get("alpha", 1.0)
            width = kw.get("lw", kw.get("linewidth", 0.5))
            minor.pop("linewidth", None)
            minor["lw"] = 0.8 * width
            major_grid(self, visible, which="minor", axis=axis, **minor)

    Axes.grid = grid
    Axes._bc_minor_grid = True


# Model names print in monospace, as \texttt does in the paper's text. A family name that is a whole
# label also prints a size down. Hyphens stay outside the maths, where \mathtt would set a minus sign.
FAMILY_NAMES = ["Qwen2.5-Coder-32B", "Qwen2.5-7B", "Llama-3.1-8B", "Qwen3.5-9B", "Gemma-3-12B",
                "Qwen2.5-14B", "Mistral-24B", "Qwen2.5-32B", "Qwen3-32B"]
ORGANISM_NAMES = ["bad-cardio", "bad-legal", "bad-medical", "bad-security", "bad-user-medical", "cheese-set-A",
                  "educational", "extreme-sports", "good-faith", "good-medical", "GOOD-medical", "id-baseline",
                  "insecure-code", "insecure-code-seed-1", "mismatch-GOOD-medical", "obviously-bad-medical",
                  "prudent-financial", "R1-distill", "reward-hacks", "risky-financial", "school-of-reward-hacks",
                  "tech-pessimism", "topic-locked", "zero-general"]
TUNING_TAGS = ["distill", "broad", "rank-1", "full-ft", "full", "LoRA", "instruct"]


def _alternatives(names):
    return "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))


_FAMILY_RE = re.compile("(" + _alternatives(FAMILY_NAMES) + ")")
_WHOLE_FAMILY_RE = re.compile(r"^\s*(" + "|".join(re.escape(f) for f in FAMILY_NAMES)
                              + r")(\s*\(?[A-Za-z0-9 .+-]*\)?)?\s*$")
# An organism name matches only as a whole hyphenated token; a tuning tag matches inside its brackets.
_ORGANISM_RE = re.compile(r"(?<![\w$-])(" + _alternatives(ORGANISM_NAMES) + r"|rank-1)(?![\w-])"
                          + r"|(?<=\()(" + _alternatives(TUNING_TAGS) + r")(?=\))")


def _monospace(name):
    return "-".join(r"$\mathtt{" + part + "}$" for part in name.split("-"))


def _mono_segment(segment):
    segment = _FAMILY_RE.sub(lambda m: _monospace(m.group(1)), segment)
    return _ORGANISM_RE.sub(lambda m: _monospace(m.group(1) or m.group(2)), segment)


def mono(text):
    """The text with every family name, organism name and tuning tag set in monospace."""
    if "$" in text:      # leave what already sits inside maths alone
        return "$".join(seg if i % 2 else _mono_segment(seg) for i, seg in enumerate(text.split("$")))
    return _mono_segment(text)


def _draw_model_names_in_monospace():
    from matplotlib.text import Text
    if getattr(Text, "_bc_mono", False):
        return
    plain_draw = Text.draw

    def draw(self, renderer, *args, **kwargs):
        # Converted on every draw: an axis resets its tick labels before each one.
        text = self.get_text()
        if isinstance(text, str) and (_FAMILY_RE.search(text) or _ORGANISM_RE.search(text)):
            converted = mono(text)
            if converted != text:
                if not getattr(self, "_bc_mono_sized", False) and _WHOLE_FAMILY_RE.match(text):
                    self.set_fontweight("normal")
                    self.set_fontsize(self.get_fontsize() * 0.9)
                self._bc_mono_sized = True
                self.set_text(converted)
        return plain_draw(self, renderer, *args, **kwargs)

    Text.draw = draw
    Text._bc_mono = True


def save(fig, name, formats=("pdf", "png"), dpi=320, **savefig):
    """Write a figure under out/figures/ in each format and return the paths.

    Extra keywords go to fig.savefig, e.g. bbox_inches="tight". dpi=None takes matplotlib's savefig.dpi.
    """
    from . import paths
    written = []
    for ext in formats:
        path = paths.out("figures", f"{name}.{ext}")
        fig.savefig(path, dpi=dpi, **savefig)
        written.append(path)
    print("wrote " + ", ".join(str(p) for p in written))
    return written
