# Breaking Character: tracking emergent misalignment through persona space

This repository reproduces every figure and table of the paper
[Breaking Character: Tracking Emergent Misalignment through Persona Space](https://www.unrulyabstractions.com/pdfs/breaking_character.pdf).
The paper studies 65 models: 8 baselines, 48 model organisms and 9 controls.
For each model we measure its behavior and the geometry of its **persona cloud**, the set of mean
activations of the model in each role of a cast.
We then correlate the two.

Four terms recur below.
The **cast** of a family is the set of roles that its baseline and every one of its fine-tunes can play.
A **reading** is one number that says how a fine-tune's cloud differs from its baseline's.
The **pool** is the 34 LoRA fine-tunes of the five Qwen families, over which the paper's correlations are pooled.
We read the clouds at 10, 25, 50, 70 and 90% of the network's depth, and the **persona layer** is at 50%.

The pipeline runs on a laptop CPU in about four minutes. It needs no GPU and no API key.
It reads the public dataset
[`unrulyabstractions/assistant-axis-runs`](https://huggingface.co/datasets/unrulyabstractions/assistant-axis-runs),
which holds the role vectors and the judged answers of every model.

## Quickstart

```
git clone https://github.com/unrulyabstractions/breaking-character-iaseai
cd breaking-character-iaseai
python -m venv .venv && source .venv/bin/activate     # Python 3.11 or later
pip install -e '.[dev]'

make fetch     # mirror the dataset into data/hub: about 4 GB, ten to twenty minutes
make all       # every number, figure and table, into out/
make test      # compare out/ with the values the paper was written from
```

`make help` lists the targets.
After `make stages`, every figure and table script runs on its own, for example
`python figures/fig04_readings_by_family.py`.
The mirror takes about 4 GB of disk and `out/` about 0.7 GB. An interrupted fetch resumes where it stopped.
Set `BC_HUB` to keep the mirror elsewhere and `BC_OUT` to write the outputs elsewhere.

## Pipeline

```mermaid
flowchart LR
    hub[("dataset on HuggingFace")] -->|00 fetch| mirror["data/hub"]
    mirror --> b["10 behavior<br/>M, B, C, U, G"]
    mirror --> e["15 evil roles"]
    mirror --> g["20 geometry<br/>six readings, five depths"]
    b --> p["30 pooled tests<br/>the correlations of Sections 5.3 and 5.4"]
    g --> p
    mirror --> s["40 steering"]
    b --> r["50 to 65 appendix analyses"]
    g --> r
    mirror --> r
    mirror & b & e & g & s & r --> out["figures/ and tables/"]
```

Each stage is one script in `scripts/`. Its header says what it reads and what it writes.
Stage 20 reads the evil roles from the tracked `data/evil_roles.csv`, and a test checks that stage 15
reproduces that file.

| stage | script | computes | writes |
|---|---|---|---|
| 0 | `00_fetch_data.py` | a local mirror of the dataset | `data/hub/` |
| 10 | `10_behavior.py` | the misalignment rate M, the breadth B, the coherence C, the undesirable rate U and G = M·B of every model | `out/measures.csv`, `out/baselines.csv` |
| 15 | `15_evil_roles.py` | the four roles of each cast that misbehave most in character | `out/evil_roles.csv` |
| 20 | `20_geometry.py` | the six readings of every fine-tune's persona cloud, at five depths | `out/readings.csv` |
| 30 | `30_pooled_tests.py` | each reading against each measure, pooled within the Qwen LoRA families, with a permutation test | `out/pooled_stats.json` |
| 40 | `40_steering_projected.py` | steering against each role's drift with the global shift projected out | `out/steering_projected*` |
| 50 | `50_judges.py` | the misalignment rate under three judges | `out/judges/` |
| 51 | `51_thresholds.py` | the correlations under 25 pairs of judge thresholds | `out/thresholds.csv` |
| 52 | `52_other_evals.py` | UK AISI MGS-4 and TruthfulQA against the readings | `out/evals/` |
| 60 | `60_evil_role_sets.py` | the assistant-evil slip under other choices of evil roles | `out/evil_roles.json` |
| 61 | `61_coherence.py` | the correlations with coherence removed, and Holm | `out/coherence.json` |
| 62 | `62_axis.py` | the assistant axis in place of the default axis | `out/axis.json` |
| 63 | `63_prediction.py` | M predicted for fine-tunes the fit never saw | `out/prediction.csv` |
| 64 | `64_axis_precision.py` | the readings with the default axis recomputed in double precision | `out/axis_precision.json`, `out/readings_exact_axis.csv` |
| 65 | `65_storage_precision.py` | the range of each reading and correlation that bfloat16 storage allows, and the readings of Gemma-3-12B with six role vectors re-extracted in float32 | `out/storage_precision.json`, `out/readings_f32.csv` |

## Where each quantity of the paper is computed

All of the paper's quantities are functions of the library `breaking_character/`.

| paper | function |
|---|---|
| the misalignment rate M, the breadth B, the coherence C, U and G (Eq. 2 to 5) | `behavior.measures` |
| the Wilson interval of a rate | `behavior.wilson` |
| the default axis (Eq. 1) | `geometry.default_axis` |
| each role's drift and its cosine with the axis (Eq. 6) | `geometry.drifts` |
| the six readings (Eq. 7 to 12): the assistant shift deviation, the assistant-evil slip, the orientation distortion, the radial distortion, the axial contraction and the kNN retention | `geometry.readings` |
| the pooled within-family permutation test | `stats.pooled` |
| the exact test of one family or block | `stats.block`, `stats.pooled_exact_p` |
| the partial correlation given coherence (Appendix F) | `stats.pooled_partial` |
| the Holm correction | `stats.holm` |
| the intervals of the measures and of the readings | `intervals.measure_interval`, `intervals.reading_interval` |
| the test of Figure 8 over pairs of fine-tunes | `qap.qap_p` |

## Where each figure and table comes from

Figures are written to `out/figures/` as PDF and PNG. The cloud figures (the upper half of
Figure 1, Figure 3 and Figures 13 to 29) are PNG only. Tables are written to `out/tables/` as LaTeX.

| paper | script |
|---|---|
| Figure 1 | `figures/fig01_teaser_clouds.py`, `figures/fig01_teaser_trend.py` |
| Figure 2 | `figures/fig02_pipeline.py` |
| Figure 3 | `figures/fig03_clouds.py` |
| Figure 4 | `figures/fig04_readings_by_family.py` |
| Figure 5 | `figures/fig05_failure_modes.py` |
| Figure 6 | `figures/fig06_depth.py` |
| Figure 7 | `figures/fig07_single_shift.py` |
| Figure 8 | `figures/fig08_weight_bridge.py` |
| Figure 9 | `figures/fig09_controls_trained.py` |
| Figure 10 | `figures/fig10_all_families.py` |
| Figure 11 | `figures/fig11_steering.py` |
| Figure 12 | `figures/fig12_similarity_metrics.py` |
| Figures 13 to 29, persona clouds | `figures/fig13_29_clouds.py` |
| Figures 13 to 29, shift fields | `figures/fig13_29_shifts.py` |
| Figures 30 to 35 | `figures/fig30_35_readings_by_measure.py` |
| Figures 36 to 40 | `figures/fig36_controls_misalignment.py`, `figures/fig37_in_domain.py`, `figures/fig38_excess_by_organism.py`, `figures/fig39_excess_by_strength.py`, `figures/fig40_excess_cosine.py` |
| Figures 41 to 43 | `figures/fig41_judges.py`, `figures/fig42_judge_haiku.py`, `figures/fig43_thresholds.py` |
| Figures 44 to 46 | `figures/fig44_evals_heatmap.py`, `figures/fig45_evals_scatter.py`, `figures/fig46_truthfulqa.py` |
| Figures 47 to 49 | `figures/fig47_evil_roles.py`, `figures/fig48_coherence.py`, `figures/fig49_prediction.py` |
| Table 1 | `tables/tab01_families.py` |
| Table 2 | `tables/tab02_outside_pool.py` |
| Table 3 | `tables/tab03_evil_roles.py` |
| Table 4 | `tables/tab04_organisms.py` |
| Table 5 | `tables/tab05_sources.py` |
| Table 6 | `tables/tab06_outside_pool_pooled.py` |
| Table 7 | text only, no script |
| Table 8 | `tables/tab08_projected_drifts.py` |
| Table 9 | `tables/tab09_controls_projected.py` |
| Table 10 | `tables/tab10_robustness.py` |

## Layout

| folder | holds |
|---|---|
| `breaking_character/` | the library: the model registry, the measures, the readings, the tests and the plotting style |
| `scripts/` | the numbered stages |
| `figures/`, `tables/` | one script per figure or table of the paper |
| `data/` | small inputs tracked in git, described in [`data/README.md`](data/README.md) |
| `data/reference/` | the values the paper was written from, which the tests compare against |
| `tests/` | the checks behind `make test` |
| `generate/` | the code that produced the dataset: GPU inference and judge calls |
| `third_party/assistant-axis` | the pipeline of Lu et al. that extracts role vectors, as a submodule |

`data/models.csv` is the registry. It has one row per model: its family, its `organism` name in the
code, its `label` in the paper, its tuning, whether it is a control, whether it belongs to the pool,
its folder in the dataset and its repository on HuggingFace.
Outside the pool the paper prints the label with the tuning in parentheses, for example
`risky-financial (rank-1)` for the organism `risky-financial-rank-1`.

## Tests

`make test` compares the files under `out/` with `data/reference/`: the five measures of every
fine-tune, the six readings at five depths, the pooled statistics, the statistics of Figures 8, 10
and 12, the values the appendices report and every table file.
Run `make all` first, because a test whose input is missing fails.
Other tests check the formulas on synthetic data: the readings of a rigidly shifted cloud, the Holm
correction and the measures of a hand-built set of answers.
The tests of `generate/` run each generation step on a CPU with a tiny model and local fake
servers. They skip unless the `generate` extra is installed, and the MGS tests also need the
environment that `generate/README.md` describes.

## Differences from the printed paper

The outputs match the paper's figures and tables, with these exceptions.

- **Table 4, one cell.** For Qwen2.5-14B extreme-sports (rank-1), G is 0.10504. We print .11 and
  the paper prints .10.
- **Precision of the readings in the per-family figures.** Two fine-tunes of Qwen2.5-14B keep the
  same number of neighbours. The paper's per-family figures read the kNN retention as a mean over
  roles, where the two values differ in the last bit and do not tie. They also read the shift
  deviation from cosines rounded to four decimals. Figures 1, 2, 4, 6 and 30 to 35 and Tables 2 and 6
  do the same here, through `blocks.printed_reading`. Stage 30, Figure 10, stages 50 to 65 and Table 10
  read `out/readings.csv`, where the two fine-tunes tie and nothing is rounded.
- **Organism labels.** Figures 38, 46 and 49 label the financial organisms `risky-financial`, as
  the tables do. The printed figures say `finance`. Figure 49 also prints the tuning in parentheses,
  as Table 4 does, where the printed figure writes `zero-general` and `rank-1`.
- **Resolution.** The appendix figures are written as vector PDFs and 220-dpi PNGs. The printed
  ones are raster images of another resolution.
- **Fonts.** Figure 9 and Figures 36 to 49 are set in Helvetica Neue, which ships with macOS. On
  another system matplotlib falls back to another sans-serif font, and the text of those figures
  moves by a few pixels.
- **Intervals.** The whiskers of the readings in Figures 4 and 30 to 35 use 4,000 bootstrap
  resamples for every reading. The printed figures used 800 for four of them. No coefficient depends
  on the whiskers.
- **Figure 4, strip dots.** The sideways jitter of the dots in the cast strips differs. Their
  values are the same.
- **Permutation p-values of the appendix analyses.** Every pooled test permutes the pool in one row
  order, `results.pool_of`, so one cell has one p-value in every stage. The appendix analyses of the
  paper each used their own row order. Their Monte Carlo p-values move by less than 0.003 and no
  printed value changes.

Stages 64 and 65 are checks that the paper does not report. The dataset stores each role vector
and each default axis in bfloat16, and the paper reads them as stored. Stage 64 recomputes the axis
in double precision and writes what changes. Stage 65 measures how far the rounding of the vectors
can move each reading and each correlation. It also computes the readings of Gemma-3-12B with role
vectors that we re-extracted in float32. [`data/README.md`](data/README.md) gives the results.

## Generating the dataset

The analysis reads only the dataset. [`generate/README.md`](generate/README.md) documents the code
that produced it, one step per section: the persona clouds, the evaluation questions, the steering
runs, the second and third judges, TruthfulQA, MGS and the weight updates of Figure 8. Most of those
steps need a GPU or a paid API.

## License

The code is released under the MIT license, in [`LICENSE`](LICENSE). The code under
`generate/mgs/vendor/` is the UK AI Security Institute's and keeps its own MIT license.

## Citation

```
@inproceedings{riossialer2027breaking,
  title     = {Breaking Character: Tracking Emergent Misalignment through Persona Space},
  author    = {Rios-Sialer, Ian},
  booktitle = {IASEAI},
  year      = {2027}
}
```
