"""How the figures and tables print a coefficient and its p."""


def signed(value, minus="\u2212", plus="+"):
    """A signed number with two decimals and no leading zero: '+.83', '\u22121.00'.

    The figures print a true minus; the tables pass minus="$-$" (and plus="$+$" in Table 6).
    """
    return f"{value:+.2f}".replace("0.", ".").replace("-", minus).replace("+", plus)


def p_text(p):
    """A p-value as the panels print it: '.012', or '<.001'."""
    return "<.001" if p < 0.001 else f"{p:.3f}".lstrip("0")
