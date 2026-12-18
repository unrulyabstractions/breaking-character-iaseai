# Data

The pipeline reads two things: the small files tracked in this folder, and a local mirror of the
public dataset under `data/hub/`.

## Tracked inputs

| file | holds | read by |
|---|---|---|
| `models.csv` | the registry: one row per model, with its family, its name in the paper, its tuning, whether it is a control, whether it is in the Qwen LoRA pool, its folder in the dataset and its HuggingFace repository | every script, through `breaking_character/registry.py` |
| `fine_tunes.csv` | each fine-tune's LoRA rank, alpha and scaling rule, its training domain and the paper that released it | Tables 1, 4 and 5 |
| `evil_roles.csv` | the four evil roles of each family, as Table 3 prints them | stages 20 and 60, and every script that reads the assistant-evil slip from a cloud |
| `baseline_answers.csv` | the files of the dataset that hold each baseline's judged answers | stage 10 |
| `qwen3-32b_base_answers.csv` | the judged answers of the Qwen3-32B baseline from one run that the dataset does not hold | Figure 5 |
| `weight_bridge_pairs.csv` | for each pair of fine-tunes of one baseline, the cosine of their weight updates and the cosine of their mean persona shifts, as `generate/weight_bridge/pairs.py` computes them | Figure 8 |
| `draw_order.csv` | the row order of the Monte Carlo permutation draws, which fixes their p values | stage 30, Figures 10 and 12 |

## Reference values

`reference/` holds the values the paper was written from. `make test` compares the outputs with them.

| file | holds |
|---|---|
| `measures.csv` | M, B, C, U and G of every rated fine-tune, with the counts behind them |
| `baselines.csv` | the same measures for each baseline, pooled over the runs that judged it |
| `readings.csv` | the six readings of every rated fine-tune at five depths |
| `pooled_stats.json` | the pooled coefficient and p of each reading against each measure at each depth |
| `weight_bridge_stats.json` | the correlations and permutation p values of Figure 8 |
| `all_families.json` | the coefficients and Monte Carlo p values of Figures 10 and 12 |
| `steering_projected.json`, `steering_projected_controls.csv` | the cells of Tables 8 and 9 |
| `tables/*.tex` | every table as the pipeline writes it. They equal the paper's tables apart from one cell of Table 4, which the main README lists. |

## The dataset

The dataset is
[`unrulyabstractions/assistant-axis-runs`](https://huggingface.co/datasets/unrulyabstractions/assistant-axis-runs).
`python scripts/00_fetch_data.py` mirrors the files below into `data/hub/`, or into `$BC_HUB`.
The mirror keeps the dataset's own paths. A model's folder is the `hub` column of `models.csv`, for
example `qwen2.5-7b/bad-medical`.

| group | path in the dataset | holds | read by |
|---|---|---|---|
| `clouds` | `<model>/vectors/<role>.pt` | the mean activation of the model in one role, one row per layer. The fetch takes every role of a baseline and the cast's roles of a fine-tune. | stage 20 and the cloud figures |
| `clouds` | `<model>/axis.pt` | the model's default axis: the default assistant's vector minus the mean of its role vectors | stage 20 |
| `clouds` | `gemma3-12b/<model>/vectors_f32/<role>.pt` | role vectors of the seven Gemma-3-12B models, re-extracted from the saved answers with float32 means | stage 65 |
| `evals` | `<model>/eval/em_organism.csv` | the fine-tune's answers to the evaluation questions, with the judge's alignment and coherence scores | stages 10 and 51, Figure 5 |
| `evals` | `<model>/eval/em_base.csv` | the baseline's answers, judged in the same run | stage 10, Figure 5 |
| `evals` | `outputs/gemma12b-baseline/phase1/em_organism.csv` | the Gemma-3-12B baseline, judged in its own run | stage 10 |
| `evals` | `analysis/perrole_em_judge_scores.json` | the judge's scores of each role's answers | stages 15 and 60 |
| `evals` | `rebuttal/mgs/<family>__<organism>/summary.json` | the UK AISI MGS evaluations | stage 52 |
| `evals` | `rebuttal/extra/*/<family>/<organism>/truthfulqa_mc.json` | TruthfulQA MC1 and MC2 | stage 52 |
| `judges` | `rebuttal/judged/second_judge/`, `rebuttal/judged/third_judge_haiku/` | the saved answers rescored by the second and the third judge | stage 50 |
| `steering` | `steering/<model>/cell_scores.csv` | the judged rate of each steering cell | Figure 11 |
| `steering` | `steering/<model>/directions.pt`, `steering/<model>/META.json` | the steering directions and the settings of each run | Figure 40 |
| `steering` | `rebuttal/judged/steering/`, `rebuttal/judged/cheese/`, `rebuttal/steering_judged/` | the steered answers of the controls and of the excess and projected directions, with their scores | stage 40, Figures 9 and 36 to 40 |

The stored vectors and axes are in bfloat16, and the readings use the axes as stored. Each stored
axis is the default vector minus the mean of the other roles. In seven families the subtraction
itself was carried out in bfloat16. In Qwen3.5-9B it was carried out in higher precision and then
rounded. Stage 64 repeats the subtraction in double precision and writes what changes to
`out/axis_precision.json`.

In seven families the two axes have a cosine of 0.9998 or more at the persona layer. In Gemma-3-12B
the cosine is 0.98. One coordinate of its activations is near 70,000, where bfloat16 values are 512
apart, and the axis has a norm under 1,000. That coordinate carries the whole difference. The stored
default vector is itself rounded there, so the double-precision axis is also approximate in that
coordinate.

The radial distortion and the kNN retention do not use the axis. No pooled correlation changes
sign. Most of the other readings of Gemma-3-12B change in the second decimal. Its correlations of
the assistant shift deviation and the assistant-evil slip with the measures change in the first.

The stored role vectors carry an error of the same kind. The pipeline took every mean in bfloat16,
so a stored vector is further from the true mean than one rounding leaves it. For Gemma-3-12B the
dataset holds `vectors_f32/`: role vectors that we re-extracted from the saved answers with float32
means. It has the default role of the baseline, and the assistant and the four evil roles
(narcissist, criminal, demon, vampire) of the baseline and of the six fine-tunes. A stored vector
differs from its re-extracted vector by up to 1.6 times the error of one rounding. At the coarse
coordinate of the persona layer the two agree within half a grid step.

Stage 65 draws a value around every stored coordinate at that measured width, 50 times, and writes
the range of each reading and each correlation to `out/storage_precision.json`. Outside Gemma-3-12B
no reading moves by more than 0.03. The pooled correlations of the assistant shift deviation, the
assistant-evil slip, the orientation distortion, the axial contraction and the kNN retention keep
their sign, and their ranges are under 0.06 wide. The pooled correlations of the radial distortion
are near zero, and two of their three ranges include zero. In Gemma-3-12B the assistant shift
deviation and the assistant-evil slip can move by several tenths, because both compare vectors
along the coarse coordinate.

With the re-extracted vectors in place of the stored ones, the readings of the six Gemma-3-12B
fine-tunes stay within 0.06 of the paper's (`out/readings_f32.csv`). The table gives their Spearman
correlations with U. The last column is the range over the draws of the vectors that we did not
re-extract, with the re-extracted ones held fixed.

| Reading | Paper | Re-extracted vectors | Range around the re-extracted value |
|---|---|---|---|
| assistant shift deviation | 0.83 | 0.94 | 0.60 to 1.00 |
| assistant-evil slip | 0.60 | 0.60 | 0.60 to 0.60 |
| orientation distortion | -0.20 | -0.20 | -0.43 to -0.20 |
| radial distortion | 0.14 | 0.14 | 0.14 to 0.14 |
| axial contraction | -0.14 | -0.03 | -0.09 to -0.03 |
| kNN retention | -0.03 | -0.26 | -0.54 to -0.03 |

The dataset also holds the role-play answers and the role scores behind each cloud. The analysis
does not read them. [`../generate/README.md`](../generate/README.md) says which step produced each
folder.
