#!/usr/bin/env python
"""Table 5: where every fine-tune comes from, its HuggingFace repository and who released it, in two parts.

Rows follow Figure 4 and Table 4. Repositories no paper describes are credited to the account that
uploaded them.

In:  out/measures.csv   (scripts/10_behavior.py), for the row order
     data/models.csv (repo), data/fine_tunes.csv (paper)
Out: out/tables/tab05_sources_part1.tex, out/tables/tab05_sources_part2.tex
"""
from breaking_character import paths, tables

PARTS = {"part1": ["Qwen2.5-14B", "Qwen2.5-32B", "Qwen2.5-7B"],
         "part2": ["Qwen3.5-9B", "Qwen3-32B", "Mistral-24B", "Llama-3.1-8B", "Gemma-3-12B"]}
OURS = "unrulyabstractions"
# One name has no underscore or slash to break at and needs a break point of its own.
EXTRA_BREAK = {"bcywinski/qwen3.5-9b-instruct-aft-cheese-setA-nomsm-r64": "aft-"}
HEADER = [r"\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{0.47\textwidth}l@{}}", r"\toprule",
          r"Organism & Hugging Face repository & Released by \\", r"\midrule"]


def breakable(repo):
    r"""The repository name in TeX, breakable after the slash and after every underscore."""
    text = repo.replace("_", r"\_\allowbreak{}").replace("/", r"/\allowbreak{}")
    if repo in EXTRA_BREAK:
        text = text.replace(EXTRA_BREAK[repo], EXTRA_BREAK[repo] + r"\allowbreak{}")
    return text


def cells(model):
    repo = model.repo.split()[0]
    owner = repo.split("/")[0]
    paper = tables.fine_tunes()[(model.family, model.organism)]["paper"]
    if owner == OURS:
        return [rf"\texttt{{{breakable(repo)}}}", r"\textit{this work}"]
    if not paper:
        return [rf"\mdl{{{breakable(repo)}}}", rf"\textit{{account}} \mdl{{{owner}}}"]
    return [rf"\mdl{{{breakable(repo)}}}", rf"\citealp{{{paper}}}"]


def main():
    layout = dict(tables.layout(tables.rows(paths.OUT / "measures.csv")))
    for part, families in PARTS.items():
        lines = list(HEADER)
        for family in families:
            lines.append(rf"\famrowsrc{{{family}}}")
            for model in layout[family]:
                if tables.shade(model):
                    lines.append(rf"\rowcolor{{{tables.shade(model)}}}")
                lines.append(tables.org(model) + " & " + " & ".join(cells(model)) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        tables.write(f"tab05_sources_{part}.tex", lines)


if __name__ == "__main__":
    main()
