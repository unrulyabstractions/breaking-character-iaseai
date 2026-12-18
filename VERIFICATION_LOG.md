# Verification log

This log covers the repository as cleaned on 2026-12-16. Each entry says what was checked, how, and
the result: VERIFIED, UNVERIFIED or BROKEN. The log of the work before the clean-up is in the
history kept on the remote under `refs/archive/rebuttal`.

## Lead session: mirror, stages, figures viewed one by one

- WHAT: local mirror `data/hub` of every model's `vectors/*.pt`, `axis.pt`, `eval/*` (65 models).
  HOW: compared each file's size with the dataset listing (13,241 files, 5,951,852,990 bytes). RESULT: VERIFIED, 0 missing, 0 size mismatches.
- WHAT: `out/readings.csv` from `scripts/20_geometry.py` (56 fine-tunes x 5 depths, six readings and drift size), cold cache.
  HOW: `tests/test_reference.py::test_readings_match_reference` against `data/reference/readings.csv` (280 rows, abs tol 5.1e-7, key sets equal). RESULT: VERIFIED.
  Cast sizes printed by the stage (39, 171, 76, 131, 171, 58, 118, 200) equal the paper's Table 3.
- WHAT: `out/measures.csv` from `scripts/10_behavior.py` (57 fine-tunes).
  HOW: `test_measures_match_reference` (56 rows, M B C U G to 5.1e-5, k and n exact) and `test_topic_locked_control_matches_table_4` (.00 .00 .97 .03 .00). RESULT: VERIFIED.
- WHAT: dataset file `qwen2.5-32b/topic-locked-control/eval/em_organism_json.csv` (uploaded by me, dataset commit bdf698c).
  HOW: downloaded it back; sha256 cda6a6f6...72f6 equals the local source. RESULT: VERIFIED.

### 2026-12-16 figures, viewed by the main session

- WHAT: all 52 PNG figure files under out/figures after a clean `make all`.
  HOW: pixel statistics against the paper's own figure files, and each side-by-side sheet viewed with image tokens.
  RESULT: VERIFIED for Figures 1, 3, 4, 5, 7 to 49 (Figures 6, 7, 12 pixel-identical; Figure 4 differs only in the jitter of the strip dots).
- WHAT: Figure 2 insets and Figure 6 after they took the paper-precision readings.
  HOW: redrawn, pixel statistics, sheet of Figure 2 viewed.
  RESULT: VERIFIED. Figure 6 has 0 differing pixels. Figure 2 prints rho -0.89, -0.85, -0.91 as the paper does (65 pixels differ, at marker edges).
- WHAT: the PDF twin of every figure.
  RESULT: UNVERIFIED. Only the PNGs were opened.
- WHAT: `generate/weight_bridge/pairs.py` (the input of Figure 8).
  HOW: ran it for Qwen2.5-7B and Llama-3.1-8B and compared every column of its 21 rows with `data/weight_bridge_pairs.csv`, pairs matched regardless of order.
  RESULT: VERIFIED for those 21 rows (all identical). The other six families were run by the agent that wrote it (133 of 134 rows identical, one cos_W differs by 0.0001); not rerun by the main session.

### 2026-12-16, after the two review rounds

- WHAT: every output of `make all` on main after the library consolidation (commit 01155ca).
  HOW: rebuilt into a scratch folder and into `out/`; compared 177 files with the copy made before the consolidation (text byte for byte, PNG pixel for pixel); ran pytest.
  RESULT: VERIFIED. 0 files differ. 80 passed, 13 skipped (the MGS tests need their own environment).
- WHAT: every output of `make all` on main after the second review's fixes (commit 6f409e2).
  HOW: rebuilt `out/` from empty; compared with the earlier copy; md5 of every `.tex` and `.png`.
  RESULT: VERIFIED. Every table and PNG is byte-identical. Five files of p values changed (`coherence.json`, `evals/pooled.json`, `evil_roles.json`, `judges/pooled.json`, `thresholds.csv`) because every pooled test now takes the pool in one row order; the largest change is 2.5e-3 and no printed value moves. The 65 cloud caches gained a `sources` field. 117 passed, 13 skipped.
- WHAT: the stored default axis of each baseline against the axis recomputed in double precision from the stored vectors.
  HOW: ran the check for all eight families at the persona layer.
  RESULT: VERIFIED as a fact about the dataset: cosine 0.9998 or more in seven families, 0.9805 in Gemma-3-12B. The cause (bfloat16 rounding of one large coordinate) was established by the review agent; the lead session reproduced only the cosines.
- WHAT: the fetch (`scripts/00_fetch_data.py`, `breaking_character/hub.py`) after its rewrite, commit ea76b8a.
  HOW: fetched all four groups into an empty folder (9,220 files, 4.08 GB, every size checked against the dataset's listing, no partial file left); ran `make all` and `make test` from that mirror alone; compared the outputs with the copy built from the full local mirror.
  RESULT: VERIFIED. All 112 outputs outside the cloud cache are identical (the 65 caches record their source paths, which differ). 117 passed, 13 skipped. This mirror was fetched in two parts, the first with the library's per-file downloader and the last 1,565 files with the final one.
- WHAT: the same fetch by an agent with the earlier fetch code, from a fresh clone of the public repository, with no token (commit ecb9a74).
  RESULT: VERIFIED by that agent: 13,615 files, 6.14 GB, `make all` exit 0, 177 of 177 outputs identical.
- WHAT: tracked files of the public repository scanned for keys and personal paths.
  HOW: `git grep` for the key formats of OpenAI, Anthropic, OpenRouter, HuggingFace, GitHub, AWS and RunPod, and for home-folder paths.
  RESULT: VERIFIED. No match, apart from fictional addresses inside the vendored AISI evaluation.
- WHAT: the dataset card (`README.md` of `unrulyabstractions/assistant-axis-runs`), dataset commit a59b77a9.
  HOW: uploaded the new card after checking the dataset was still at the commit the card was edited from; downloaded it back and compared sha256 with the local file.
  RESULT: VERIFIED. The card now says how to reproduce the paper, lists the files the analysis reads, and describes the vector files as they are stored.
- WHAT: a full cold fetch with the final fetch code (commit ea76b8a) into an empty folder, and the pipeline run from it alone.
  HOW: timed `python scripts/00_fetch_data.py`; counted files and bytes; ran `make all` and `make test` with `BC_HUB` set to that folder; compared the outputs with the copy built from the full local mirror.
  RESULT: VERIFIED. 9,220 files, 4.08 GB, 15 min 54 s. `make all` exit 0. All 112 outputs outside the cloud cache are identical. 117 passed, 13 skipped.

## Replication from a fresh clone and an anonymous fetch

Clone: `main` at `ecb9a7492fa8d072a26a014dbb6166b33fbd7922` ("Figures 2 and 6 read the six readings as Figure 4 does", 2026-12-16 17:57 -0800).
Nothing in the clone was changed and nothing was pushed. The author's working copy was not touched.

### Commands run

```
rm -rf scratchpad/fresh scratchpad/fresh_hub
cd scratchpad/fresh && git clone -b main https://github.com/unrulyabstractions/breaking-character-iaseai
cd breaking-character-iaseai
uv venv --python 3.12 && uv pip install -e '.[dev]'            # 0.5 s (uv cache was warm)
unset HF_TOKEN                                                 # HF_TOKEN was set in my shell; removed it
export HF_HOME=scratchpad/fresh_hfhome HF_TOKEN_PATH=scratchpad/fresh_hfhome/none   # no cached token or cache
export BC_HUB=scratchpad/fresh_hub BC_OUT=$PWD/out
make fetch PYTHON=.venv/bin/python
BC_AUDIT_LOG=... PYTHONPATH=scratchpad/audit make all PYTHON=.venv/bin/python   # audit hook logs every open/listdir/glob
make test PYTHON=.venv/bin/python
.venv/bin/python -m pytest -q -rs                              # skip reasons
.venv/bin/python scratchpad/compare_out.py scratchpad/golden_out $BC_OUT
```

The audit hook (`scratchpad/audit/sitecustomize.py`) only records `sys.addaudithook` events for `open`,
`os.listdir`, `os.scandir` and `glob.glob`. It does not change any output.

### Fetch

- Anonymous. No HF token was used (the env token was unset and `HF_TOKEN_PATH` pointed at a missing file). No 429 or other error.
- Wall time 2180 s (36 min 20 s). `/usr/bin/time`: real 2179.6 s.
- 13,615 files, 6,136,968,818 bytes (6.14 GB, 5.72 GiB) in the mirror (excluding `.cache/`).
- Groups fetched in order clouds, evals, judges, steering (all four by default).

| group | patterns | files | bytes | unread by `make all` / `make test` |
|---|---|---|---|---|
| clouds | 130 | 12,971 | 5,892,227,716 | 4,266 files, 2,030,196,605 B |
| evals | 69 | 403 | 63,204,819 | 178 files, 31,237,386 B |
| steering | 10 | 127 | 162,241,748 | 17 files, 35,979,475 B |
| judges | 3 | 114 | 19,294,535 | 2 files, 333,984 B |
| total | | 13,615 | 6,136,968,818 | 4,463 files, 2,097,747,450 B (34%) |

### make all

- rc 0, wall time 170 s (real 169.7 s, user 144.7 s). 372 lines of output. No Python warnings, no tracebacks.
- `out/` is 672 MB (mostly `out/cache/clouds/*.npz`). 83 files in `out/figures`, 11 in `out/tables`.

### make test

- `make test`: 50 passed, 16 skipped, 0 failed, 4.1 s.
- Skips:
  - `tests/test_generate_judges.py:16`, `tests/test_generate_steering.py:22`, `tests/test_generate_truthfulqa.py:12`: whole modules, "needs the generate extra" (only `.[dev]` was installed, as instructed).
  - `tests/test_generate_mgs.py` 13 tests (lines 68, 79, 101, 112, 118, 126, 137, 157, 203, 214, 223, 258, 291): "no MGS environment at generate/mgs/.venv/bin/python (uv sync --locked in generate/mgs)".
- No analysis test was skipped after `make all`.

### Step 5: comparison with the golden copy

`177 files compared, 0 differ, 0 extra` (rc 0). Text files byte for byte, PNGs pixel for pixel; PDFs only checked to exist.
Main had not moved in a way that changed outputs.

### Step 6: what the pipeline reads from outside the clone, BC_HUB and BC_OUT

Method: grep for `expanduser`, `~/`, `/Users/`, `/home/`, `/tmp`, `data/hub`, absolute literals, `os.environ`, `getenv`,
`PERSONA_EM`, `_OLD` in `breaking_character/ scripts/ figures/ tables/ tests/`; plus the runtime audit of every file
opened, listed or globbed during `make all` and `make test`.

- Grep: the only environment reads are `BC_HUB`/`BC_OUT` (`breaking_character/paths.py:13-14`) and test-only `MGS_PYTHON`.
  `data/hub` appears only in docstrings (`scripts/00_fetch_data.py:2`, `scripts/40_steering_projected.py:17`,
  `figures/fig09,36,37,38,39,40` "In:" lines). No absolute or home paths in analysis code.
- Runtime audit, `make all`: 15,091 distinct paths. Outside clone/.venv/BC_HUB/BC_OUT, only:
  - the uv-managed CPython stdlib (`~/.local/share/uv/python/...`), system timezone, `/System/Library/CoreServices/SystemVersion.plist`;
  - `~/.matplotlib/fontlist-v3.11.0.json`, a matplotlib font cache that already existed on this machine;
  - **`/System/Library/Fonts/HelveticaNeue.ttc`**: a macOS-only font. `breaking_character/appendix_style.py:33` asks for
    `["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]`, used by figures 9 and 36-49 (15 scripts). On Linux or
    Windows these figures fall back to another font and will NOT match the golden copy pixel for pixel. The main-text
    style (`breaking_character/style.py:37-39`) uses DejaVu Serif, which ships with matplotlib, so it is portable.
- Runtime audit, `make test`: reads only `data/` files and pytest temp dirs; no hub reads.
- Every hub path the pipeline opened exists in the fresh mirror; no glob or listing came back empty. No read of a file that exists on the author's machine only.
- Tracked repo inputs read: `data/{baseline_answers,draw_order,evil_roles,fine_tunes,models,qwen3-32b_base_answers,weight_bridge_pairs}.csv`
  (stages) and `data/reference/*` (tests). `data/README.md` is not read.

#### Fetched but never read

- clouds, 4,266 role vectors (2.03 GB): fine-tunes' `vectors/<role>.pt` for roles outside the family's cast. Baselines are read in full
  (e.g. `qwen2.5-7b/baseline` 276 of 276); organisms only their cast (e.g. `qwen2.5-7b/extreme-sports` 39 of 155 read).
- evals, 178 files: `*/eval/raw_em_base.csv`, `*/eval/raw_em_organism.csv`, 57 `*/eval/summary.json`, the 9 `rebuttal/mgs/<family>__baseline/summary.json`, `rebuttal/mgs/qwen2.5-32b__topic-locked-control/summary.json`,
  and junk that the pattern `{hub}/eval/*` sweeps up because fnmatch `*` crosses `/`:
  `qwen3-32b/bad-security/eval/raw_em_base.CORRUPT_87PCT_NULS.csv.bad`,
  `qwen3-32b/bad-security/eval/.prepull_20260913_120332/{raw_em_base.CORRUPT_87PCT_NULS.csv.bad,summary.gate_run_50879385.json,summary.json}`.
- steering, 17 files: 11 `steering/<family>/<organism>/directions.pt` (e.g. `qwen2.5-14b/{bad-legal,educational,insecure-code}`, `mistral-24b/insecure-code`),
  `steering/qwen2.5-7b/base-induction/cell_scores.csv`, and 4 `summary.json` + 2 `spend_ledger.json` under `rebuttal/judged/steering/pod_*` and `rebuttal/steering_judged/j5/`.
- judges, 2 files: `qwen2.5-32b__topic-locked-control.csv` under the second- and third-judge folders.

Full lists: `scratchpad/audit/hub_unread.txt`, sizes in `scratchpad/audit/hub_unread_sizes.tsv`.

### Step 7: figures opened

| figure | verdict |
|---|---|
| `fig04_readings_by_family.png` | complete and legible: 8 family rows x 6 readings, shift-deviation column, legend. Dense but readable at full size. |
| `fig03_clouds.png` | complete: 5 Qwen2.5-32B panels with axes lines. No axis labels or legend in the PNG (presumably left to the caption). PNG only, no PDF. |
| `fig01_teaser_trend.png` | complete and legible; the x-axis label "assistant shift deviation ξ_A" touches the right edge, the subscript A is nearly clipped. |
| `fig09_controls_trained.png` | complete and legible, 3 panels and legend; rendered in Helvetica Neue (macOS font). |
| `fig11_steering.png` | complete and legible: 27 dumbbells, legend, broken-axis marker for the 51.6 outlier. |
| `fig14_atlas_qwen25_14b.png` | complete: 17 panels. The "PC2: n%" label sits on the right edge of each panel, so it reads as belonging to the next panel to the right. |
| `fig49_prediction.png` | complete and legible, 3 panels with insets and a legend. |

### Ranked list of what would confuse or block a stranger

1. **Analysis figures are macOS-specific.** `breaking_character/appendix_style.py:33` puts "Helvetica Neue" first. On Linux the 15 appendix figures (9, 36-49) render in a different font and a pixel comparison with any author-made golden copy fails. Nothing documents this.
2. **`make test` passes with no outputs.** With an empty `BC_OUT` it reports `37 passed, 29 skipped`, exit 0 (`tests/test_reference.py:22`, `tests/test_pooled.py:17`, `tests/test_appendices.py:18` skip instead of fail). A stranger who runs `make test` first sees green and thinks the replication passed.
3. **`data/README.md` is entirely stale and points at private or nonexistent things.** Line 3 says `raw/` is what the stages read (no `data/raw/`); line 21 cites `HF_CLEANUP_PLAN.md` (absent); lines 32-37 point at the private dataset `unrulyabstractions/em-assistant-axis` rather than the public `assistant-axis-runs`; it names `~/persona-em-data`, `$PERSONA_EM_DATA`, `geometry/build_cache.py`, `analysis/figures/_vectors.py`, none of which exist here. It reads as if the data are private and unobtainable.
4. **Fetch size and default are misstated.** `Makefile:9` says "about 8 GB" and "into data/hub" (no mention of `BC_HUB`). `scripts/00_fetch_data.py:4-7` says the default fetches clouds and judged answers (about 7 GB) plus steering (160 MB), but `main()` fetches all four groups by default. Actual: 6.14 GB, 13,615 files.
5. **One third of the download is never read.** 2.10 GB of 6.14 GB (4,463 files): mostly organism role vectors outside each family's cast (`hub.CLOUDS = "{hub}/vectors/*.pt"`, `breaking_character/hub.py:5`), plus raw eval CSVs, unused `directions.pt`, and corrupt-file debris from the dataset (`qwen3-32b/bad-security/eval/*CORRUPT_87PCT_NULS.csv.bad`, `.prepull_20260913_120332/`) pulled in by `{hub}/eval/*`.
6. **The fetch is slow and silent about it.** 36 minutes, bound by ~6-8 files/s over 13k small files (`max_workers=8`, `hub.py:32`). The progress bar shows only a file count; no estimate of time or size is printed up front.
7. **A missing mirror gives a bare traceback in stage 10.** `scripts/10_behavior.py:24` raises `FileNotFoundError: .../qwen2.5-7b/bad-legal/eval/em_organism.csv` with no hint, while stage 20 (`breaking_character/geometry.py:38`) says "run scripts/00_fetch_data.py". `make all` starts with stage 10, so a stranger sees the unhelpful one.
8. **Names that differ across outputs.** Qwen3-32B's insecure-code organism is `bad-security` in `data/fine_tunes.csv:41`, `data/draw_order.csv:27`, Figure 4 and the hub, but every other family calls it `insecure-code`. Figure 1 calls organisms "EMA organism #1..#4". Dataset paths carry process names (`rebuttal/`, `pod_A/j1`, `steering_judged/j5`, `k10_none`) that a reader cannot map to the paper.
9. **Numbering gaps and mixed formats.** There is no `tab07` (tables jump from 06 to 08) and no mention of a Table 7 anywhere. Figures 1 (clouds half), 3 and 13-29 write PNG only (`formats=("png",)`), while the rest write PDF and PNG.
10. **Console output with odd or blank fields.** Stage 40 prints `random median change -14.3% drops 5 rises 0 below random   above random ` with empty counts; the figure-8 line prints `QAP p 0.0`; Gemma-3-12B rows print `p_rand NaN`; "57 fine-tunes placed" is printed beside "56 fine-tunes"; "held out by outside: n = 22, Spearman -0.19" appears without comment.
11. **`make help` omits `clean`**, and `make` with no target prints help only (fine) but does not say to set `PYTHON` or `BC_HUB`/`BC_OUT`.
12. **Test skips need environments the analysis install does not give.** 16 of 66 tests skip without `.[generate]` and `generate/mgs/.venv`; the reasons are clear but `make test` hides them (`-q`, no `-rs`). `third_party/assistant-axis` is an uninitialised submodule (empty folder); harmless for the analysis but unexplained outside `generate/README.md`.

### Verification log

- Output folder vs golden: re-ran `compare_out.py`, 177 files, 0 differ. VERIFIED (PDFs existence only; UNVERIFIED for content).
- Seven PNGs viewed with image tokens (listed above). VERIFIED individually. The other 34 PNGs and all 39 PDFs: not opened by me, UNVERIFIED by eye (pixel-equal to golden for the PNGs).
- Per-group sizes: computed with huggingface_hub's own `filter_repo_objects` over the mirror listing. VERIFIED.
- Unread files: from the audit-hook log of one `make all` and one `make test`. A file read only by a code path these runs did not take would be listed as unread.
- The global `verifier` agent was not spawned for this report.

## Independent verifier: tables, numbers, figures, PDFs

Repo HEAD while verifying: a92c0b1. It is one commit past 01155ca and changes only README.md (git diff --stat 01155ca HEAD: 1 file, README.md), so the outputs are still those of 01155ca.
Last build: make_all5.log, created 18:37:27 and last written 18:39:56. All 177 files under out/ are newer than 18:37:27.
Nothing in the repo or the paper folder was changed. No entry went into the repo's VERIFICATION_LOG.md, because the task was read-only.

### Verdicts
| Item | Verdict |
|---|---|
| 1 Tables | VERIFIED. 10 of 11 tables are identical. One cell differs, the known one. |
| 2 Prose and caption numbers | VERIFIED. 34 numbers checked, 34 match. |
| 3 Figures | VERIFIED for the 14 pairs opened. The printed numbers agree. Three figures label the risky-financial organism differently, cosmetic only. |
| 4 PDFs | VERIFIED. 31 of 31 open, each has 1 page and nonzero ink. 3 were rendered and viewed. |
| 5 Sanity | VERIFIED. 57 fine-tunes, 280 = 56 x 5 readings, no NaN, empties only where expected, nothing empty or stale. |

Most important problem: none is blocking. The only numeric difference is the known Table 4 G cell for extreme-sports (rank-1). The output prints .11 and the paper prints .10. The output is correct: M x B = 0.168067 x 0.625 = 0.105042, which rounds to .11.

### 1. Tables
Comment lines were removed and whitespace was normalized before the diff. The diff script is scratchpad/verification/tabdiff.py.
- tab01_families = tables/families.tex: identical (31 lines).
- tab02_outside_pool = tables/counter_readings.tex: identical (16 lines).
- tab03_evil_roles = tables/evil_roles.tex: identical (14 lines).
- tab04_organisms_part1 = tables/organisms_part1.tex: one cell differs. In the Qwen2.5-14B extreme-sports (rank-1) row, G is `.10` in the paper and `.11` in the output. Every other cell is identical. This is the known difference.
- tab04_organisms_part2 = tables/organisms_part2.tex: identical (62 lines).
- tab05_sources_part1 and part2 = tables/sources_part1.tex and sources_part2.tex: identical (52 and 55 lines).
- tab06_outside_pool_pooled = tables/counter_pooled.tex: identical (14 lines).
- tab08_projected_drifts = the inline tabular for tab:projection in sections/appendices/app_steering.tex: identical.
- tab09_controls_projected = the inline tabular for tab:projection-controls in the same file: identical.
- tab10_robustness = the inline tabular in sections/appendices/app_robustness.tex: identical.
- Out of scope, and absent from out/: the paper's tables/ig_reconcile.tex and loss_test.tex. They are \input in app_ig.tex and app_loss.tex, but bc.txt has no IG or loss appendix. tables/organisms.tex and sources.tex are not \input anywhere.

### 2. Numbers (paper, then out/ file and field, then value)
1. Shift deviation, pooled: rho_bar -0.80, r_bar -0.84, p <= 1e-4. pooled_stats.json, cells[depth=50%, assistant_shift_deviation, U]: -0.798, -0.836, p 5.0e-6. MATCH.
2. 10 of 12 significant before Holm. pooled_stats.json U and G cells at 50%: radial is the only failure (p .548 and .676). coherence.json holm.significant_before = 10. MATCH.
3. 10 of 12 after Holm. coherence.json holm.significant_after = 10. The largest p_holm among the significant cells is .0158. MATCH.
4. 8 baselines. baselines.csv: 8 rows. MATCH.
5. 48 organisms. measures.csv: 48 rows without a -control suffix. MATCH.
6. 9 controls. measures.csv: 9 rows with -control. MATCH.
7. 57 fine-tunes (Table 1 total). measures.csv: 57 rows. MATCH.
8. 34 pooled organisms. pooled_stats.json n_organisms = 34, coherence.json n_pool = 34, and prediction.csv has n = 34. MATCH.
9. Cast sizes 39, 118, 171, 200, 76, 58, 131, 171. readings.csv cast_size at depth 50%, per family: the same values. MATCH.
10. Evil roles and their rates (Table 3). evil_roles.csv: all 32 rows equal the paper's table. MATCH.
11. "6,341 role readings" (Figure 7 caption). The sum of readings.csv cast_size at 50% over the 56 fine-tunes = 6341. MATCH.
12. Axis cosines "0.94 to 0.99". axis.json cosines: min 0.941 and max 0.987. MATCH.
13. Largest change of a pooled rho_bar is 0.04 with no sign change. axis.json largest_change = 0.036 and sign_changes = 0. MATCH.
14. U against its share-based version gives 0.99. coherence.json u_share_spearman = 0.991. MATCH.
15. Judge agreement 0.91 (DeepSeek). judges/pooled.json agreement.M_second.rho_bar = 0.909. MATCH.
16. Judge agreement 0.97 (Haiku). agreement.M_haiku.rho_bar = 0.972. MATCH.
17. "Every reading except radial is significant under all three judges". judges/pooled.json: radial p is .58, .90 and .47. The weakest other cell is knn under M_second, p .019. MATCH.
18. Thresholds grid centre (coherence 50, alignment 30): -0.78, -0.82, +0.80, 0.11 n.s., +0.81, -0.55. thresholds.csv rows 72-77: -0.780, -0.820, 0.805, 0.108 (p .58), 0.810, -0.546. MATCH.
19. "In all 25 threshold settings". thresholds.csv: five readings are significant in 25 of 25 settings, and radial in 0 of 25. MATCH.
20. Prediction, leave one organism out: Spearman 0.82. Recomputed from prediction.csv scheme=organism: 0.822 (n 34). MATCH.
21. Prediction, leave one family out: 0.80. scheme=family: 0.799 (n 34). MATCH.
22. Prediction outside the pool: -0.19. scheme=outside: -0.191 (n 22). MATCH.
23. MGS-4 against M: 0.59. evals/pooled.json agreement.mgs4.rho_bar = 0.592. MATCH.
24. TruthfulQA MC2 against M: 0.65. agreement.tqa_mc2_drop.rho_bar = 0.650. MATCH.
25. TruthfulQA MC1 against M: 0.68. agreement.tqa_mc1_drop.rho_bar = 0.684. MATCH.
26. "kNN tracks TruthfulQA but not MGS-4, and radial tracks neither". evals/pooled.json: knn|mgs4 p .77, knn|tqa_mc2 p .010, radial p .87 and .44. MATCH.
27. TruthfulQA drops (Figure 46). Recomputed from evals/truthfulqa.csv: below base 4/4, 15/15, 7/7, 4/4, 4/4, 6/6, 4/4, 4/4. Median drops .22 .25 .34 .17 .08 .16 .14 .19. MATCH. Note: one control, Qwen2.5-7B prudent-financial-control, scores above its base (drop -0.024). That is consistent with "every organism", because controls are not organisms.
28. Steering against projected drifts (Table 8): -14% / 5 / 0; -45% / 10 / 0 / 10 / 1; -11% / 6 / 3 / 6 / 6. steering_projected.json median_ratio .857 / .555 / .894, and the drops, rises and random counts are the same. MATCH.
29. "15 of 18". In fig38 (out PNG and paper PNG), 15 of the 18 Qwen LoRA organisms show a filled blue point, a significant drop against s_def - s_bar. This was counted by eye on both images, because no out/ CSV holds the excess-steering results. MATCH (visual count).
30. Projected-drift controls 0.98/0.98/0.97/0.98, 0.71/0.68/0.64/0.75 and 0.10/0.13/0.11/0.12. steering_projected_controls.csv: identical through Table 9. MATCH.
31. Judge figure "10 organisms at (0,0): 7 pool, 3 outside" and "25 organisms" in the zoom box. judges/rates.csv: 10 at (0,0), 7 pool and 3 outside. 25 fall in the box. MATCH.
32. Evil-role sets: the prior sets beat the published set, and random sets already correlate. evil_roles.json: published -0.820, strict -0.878, broad -0.868, random mean -0.689. MATCH.
33. Coherence: removing C leaves every significant reading significant, and the share explains none. coherence.json partial.C: all five non-radial p < .017. partial.C_share: all five p < .002. MATCH.
34. Table 1 M ranges, for example Qwen2.5-32B .00-.58 and Qwen3.5-9B .00-.31. measures.csv organism min and max agree, and the controls supply the .00. Table 1 was also diffed as identical. MATCH.

### 3. Figures (Read on the out PNG and on the paper PNG)
- fig02_pipeline and method/method.png: complete and legible. The two images are identical (377 px differ, out of 1.38M).
- fig04_readings_by_family and excess/excess_slice_main.png: complete. Every rho, r and p checked in all 8 family rows agrees, for example 14B -.90 (.002) and Gemma +1.00 (.333).
- fig06_depth: complete. The paper's measure_depth.png is pixel-equivalent (265 px differ, max 8/255). The PDF render was also viewed.
- fig10_all_families and excess/alltogether.png: all six rho and r annotations agree, for example -.33 (.014) and +.48 (<.001).
- fig11_steering and causal_steering.png: all 26 values agree (13.3 ... 10.5, //51.6), and the star and circle markers agree. The out PNG is a little larger, and the 51.6 label is still complete.
- fig14_atlas_qwen25_14b and atlas/atlas_qwen25_14b.png: all 17 panels are present. The PC% labels and the role labels agree.
- fig21_shift_qwen35_9b and shift/shift_qwen35_9b.png: all 6 panels are present, the PC1 29% and PC2 15% labels agree, and the arrows look the same.
- fig30_pool_M and appendix/readings_M_cr.png: all 5x6 coefficient pairs agree.
- fig38_excess_by_organism and rebuttal/fig_excess_organisms.png: the points, fills and annotations ("kept: 6", "166 and 27 of 240") agree. Cosmetic difference: the out file labels the organism "risky-financial" where the paper labels it "finance" (3 rows).
- fig43_thresholds and rebuttal/fig_thresholds.png: all 150 cells agree, including the n.s. marks. The outlined centre cells agree.
- fig44_evals_heatmap and rebuttal/fig_evals_heatmap_paper.png: all 41 values agree.
- fig49_prediction and rebuttal/fig_prediction.png: the titles read n=34 Spearman 0.82, n=34 0.80 and n=22 -0.19 in both. Label differences: "risky-financial" for "finance", "zero-general (distill)", and "risky-financial (rank-1)".
- fig41_judges and rebuttal/fig_judge.png: agree, including Spearman 0.91 and the inset counts.
- fig46_truthfulqa and rebuttal/fig_tqa.png: the counts and medians agree. The same "finance" label change applies.
- Pixel screen of 33 out/paper pairs (resized where the sizes differ): no figure is blank or grossly different. Only those listed above were inspected by eye. The rest were screened by pixel comparison only, and are UNVERIFIED by eye.

### 4. PDFs
All 31 out/figures/*.pdf open with pdfinfo and report Pages: 1 (Matplotlib 3.11.2). Each was rendered at 40 dpi. Non-white ink ranges from 9.0% (fig46) to 54.2%.
Three were rendered at 110 dpi and viewed: fig11_steering, fig43_thresholds and fig06_depth. Each is complete, and its numbers agree with the PNG.
The PNG-only figures (fig01 clouds, fig03, fig13 legends, atlas and shift pages) have no PDF. This matches the paper, which uses PNGs for those.

### 5. Sanity
- measures.csv: 57 rows with no duplicates (Qwen2.5-14B 16, Qwen2.5-32B 9, Qwen2.5-7B 6, Qwen3.5-9B 6, Qwen3-32B 5, Mistral 5, Llama 4, Gemma 6).
- readings.csv: 280 rows = 56 fine-tunes x 5 depths (10, 25, 50, 70, 90%). The topic-locked control is the only fine-tune absent, as the paper documents.
- NaN, Inf and null: none in any CSV or JSON, except for three expected cases:
  - evil_roles.json roles = null for shift_deviation, cast_contrast and cast_mean, which are not role sets.
  - steering_projected_controls.csv delta, delta_lo and delta_hi are empty only on the 3 unsteered rows.
  - steering_projected_organisms.csv p_vs_random is empty only on the 18 random-direction rows.
- out/figures: 83 files, all non-empty (smallest 21,935 B), oldest 18:38:01. out/tables: 11 files (smallest 348 B), oldest 18:39:52. All are newer than the build start of 18:37:27.

### Not checked
- The 19 figures not opened by eye (other atlas and shift pages, fig31-37, fig39, fig40, fig42, fig45, fig47, fig48, fig01, fig03, fig05, fig07-09, fig12, fig13 legends) were checked only by the pixel screen and the PDF ink check.
- The data behind fig11 and fig38 is not in out/ CSV form, so those values were compared only against the paper's image.
- I did not re-run make all or the pytest suite.

## Figures 2, 6, 7 and the shift

Run: fresh out/ on main tip 335a08a; scripts/10_behavior.py, scripts/20_geometry.py, then
figures/fig02_pipeline.py and figures/fig07_single_shift.py. Mirror complete for every model's
vectors, axis.pt and eval/ (listing check: 0 of 13,241 needed files missing).

1. out/figures/fig07_single_shift.png
   How: Read both PNGs (mine and paper figures/shift/single_shift.png), panel by panel; numeric
   pixel diff with numpy. Result: same size (993x690); 0 pixels differ by more than 0.02;
   908 pixels differ by at most 2/255 (antialiasing). Printed text identical: titles, "lowest, 56%",
   "chance, 2.6%", axes, key. Script prints "at any depth at most 5 of the 6,341 role readings point
   against the shift" (per depth 0, 5, 0, 0, 0), matching the caption. 56 fine-tunes, 8 controls.
   VERIFIED.
2. out/figures/fig07_single_shift.pdf
   How: pdftoppm render, viewed; pixel diff against the paper's PDF render. Lines and fills match;
   text differs only in rasterisation because the paper's PDF went through Ghostscript (fonts
   outlined), mine embeds DejaVu as TrueType. Same MediaBox 238.5 x 165.6. VERIFIED (content).
3. out/figures/fig02_pipeline.png
   How: Read both PNGs region by region; numeric pixel diff. Same size (1649x837). 110 pixels
   differ by more than 0.02, all inside the second inset's "rho = -0.87" (paper: "-0.85").
   Table values .00/.98, .35/.84, .00/.95 match; rho -0.89 and -0.91 match; clouds, fields,
   arrows, braces, boxes identical. VERIFIED with one difference:
   The kNN-retention rho. bad-medical-lora and educational both keep exactly 972 of 76x19
   neighbours, a true tie. The legacy script averaged per-role fractions, which left the two
   values one ulp apart (0.6731301939058173 vs ...172), so Spearman ranked them and gave -0.845.
   The library counts integers, keeps the tie, and gives -0.874, which equals the value from
   data/reference/readings.csv. The paper's -0.85 is a floating-point artefact.
4. out/figures/fig02_pipeline.pdf
   How: pdftoppm render, viewed. Same content as the PNG; MediaBox 395.99 x 200.88 as the paper's.
   Text rasterises differently for the Ghostscript reason above. VERIFIED (content).
5. tests/test_shift.py: 3 passed. VERIFIED.
6. After rebase onto 058bf72+ and switching Figure 7 to registry.rated(): fresh out/, both scripts rerun.
   fig07 PNG: 0 pixels differ by more than 0.02 from the paper; count line unchanged (5 of 6,341).
   fig02 PNG: 110 pixels differ, all in the "-0.87" label. VERIFIED.
7. Independent verifier agent: Figure 7 VERIFIED (counts 6,341 and 8 controls tallied on its own);
   Figure 2 matches the data, differs from the paper only in the kNN rho (-0.87 vs -0.85), and it
   found the same tie explanation.

## Tables 1, 3, 4 and 5, baselines and evil roles

| output | how checked | result |
|---|---|---|
| out/baselines.csv (scripts/10_behavior.py) | compared with data/reference/baselines.csv: all 8 families, M B C U G at 4 decimals, k_misaligned, n_coherent, n_answers, runs_pooled equal; tests/test_tables.py::test_baselines_match_reference passes. Also checked all 45 pooled runs of the mirror equal the legacy data/raw/base rows (question_id, aligned, coherent) | VERIFIED |
| out/evil_roles.csv (scripts/15_evil_roles.py) | cmp against data/evil_roles.csv: byte identical; test passes | VERIFIED |
| Table 1 out/tables/tab01_families.tex | diff against paper tables/families.tex: identical | VERIFIED |
| Table 3 out/tables/tab03_evil_roles.tex | diff against paper tables/evil_roles.tex: identical | VERIFIED |
| Table 4 part 1 | diff against paper organisms_part1.tex: paper's "% Split from ..." comment line omitted; one cell differs: Qwen2.5-14B extreme-sports (rank-1) G prints .11, paper .10. Exact G = 0.168067 x 0.625 = 0.10504; the legacy script rounded measures.csv to 4 decimals (0.1050) and then to 2 (.10), a double rounding. The new script prints the correct .11 | VERIFIED (one paper cell is a double-rounding error) |
| Table 4 part 2 | diff against paper organisms_part2.tex: only the comment line differs | VERIFIED |
| Table 5 parts 1 and 2 | diff against paper sources_part1/2.tex: only the comment line differs | VERIFIED |
| Figure 5 out/figures/fig05_failure_modes.png | opened mine and the paper's PNG with Read: same axes, points, labels, colour bar; a few overlapping dots stack in another order | VERIFIED |
| Figure 8 out/figures/fig08_weight_bridge.png | opened both with Read: same points, legend counts (36, 36, 15, 15, 10, 43; 110, 4, 21, 20, 14), n=112, rho=+0.87, r=+0.74, p<1e-5; the paper PNG is a lower-resolution export | VERIFIED |
| Figure 11 out/figures/fig11_steering.png | opened both with Read: 27 rows in the same order, every printed rate, star/circle markers, dashed Gemma rows, the 51.6 break | VERIFIED |
| full pytest suite | 10 passed | VERIFIED |

After rebasing onto 058bf72 (registry `rated`, topic-locked row from stage 10): reran stages 10, 15, 20 and all four table scripts; re-diffed every table against the paper with the same result as above (only the comment lines and the one G cell differ); pytest 11 passed. An independent verifier agent re-diffed all eight pairs and confirmed G = 25/238 = 0.10504, so .11 is correct and the paper's .10 is wrong.

## Figures 5, 8 and 11

### 2026-12-16 Figure 5, figures/fig05_failure_modes.py -> out/figures/fig05_failure_modes.png
- Inputs: before switching, the mirror's eval/em_{organism,base}.csv were compared with data/raw/runs/<legacy_run>/ on (question_id, aligned, coherent) for all 57 fine-tunes. All 104 file pairs that exist in both are equal, and so is outputs/gemma12b-baseline/phase1/em_organism.csv. The Qwen3-32B base answers from the run qwen3-32b-annasoli-finance are not in the dataset. They are now tracked as data/qwen3-32b_base_answers.csv.
- How: opened my PNG and the paper's PNG with Read. Both are 1067x686. Pixel diff: 443 px differ (>30), all inside x 688-760, y 112-388. A zoomed side-by-side crop shows identical dot positions and colours. Only the stacking order of overlapping dots differs, because the legacy drew in geometry-file order and the new script uses registry order. Labels, colour bar (0-60), axes and region words are identical.
- Result: VERIFIED (same numbers and points; the overlap order differs in a few clustered dots)

### 2026-12-16 Figure 8, figures/fig08_weight_bridge.py -> out/figures/fig08_weight_bridge.png
- Inputs: data/raw/weightspace_bridge_results.json re-keyed to registry names as data/weight_bridge_pairs.csv (155 pairs, every legacy key mapped). The stats moved to data/reference/weight_bridge_stats.json.
- Recomputed: Spearman and Pearson, plus a QAP node-permutation p (100,000 relabellings, seed 0, new breaking_character/qap.py). Pool: rho .8743, r .7373, p 0 and 0 (ref .8743, .7373, 0, 0). Out of pool: .2271, .5520, p .0930/.0003 (ref .0926/.00034; the original seed is unknown, and the difference is within Monte Carlo error). All: .7743, .6998, 0, 0. tests/test_weight_bridge.py passes (3 tests).
- How: opened both PNGs with Read. Paper is 954x793 and mine is 993x825 at 300 dpi (the paper PNG is a 0.96 downscale). After resizing mine to the paper's size, 0 px differ by >120 and the mean abs diff is 0.54/765. Same points, keys, counts (36/36/15/15/10/43; 110/4/21/20/14) and printed n=112, rho=+0.87, r=+0.74, p<10^-5.
- Result: VERIFIED

### 2026-12-16 Figure 11, figures/fig11_steering.py -> out/figures/fig11_steering.png
- Inputs: all 37 data/raw/steering/<family>/<organism>.csv were byte-identical (filecmp) to the mirror's steering/<family>/<hub organism>/cell_scores.csv (renames: gemma plain -> -full; 14B plain -> -lora; -rank1 -> -rank-1). The tracked copies are deleted.
- How: opened both PNGs with Read. Paper is 890x1293 and mine is 993x1442 at 300 dpi (the paper is a downscale). After resizing, 0 px differ by >120. All 27 rows, their order, the printed steered values (13.3 ... 10.5), the 51.6 break, the stars and dashes, and the title "lowers the rate in every organism" are identical.
- Result: VERIFIED

## Figures 1, 4 and 30 to 35, Tables 2 and 6

Every output was rebuilt from a fresh BC_OUT (scratchpad/fresh_out) after stages 10 and 20; every PNG there is byte-identical to the one checked in worktree/strip/out.

- Figure 4, figures/fig04_readings_by_family.py -> fig04_readings_by_family.png. HOW: dumped all 96 coefficient/p strings (8 blocks x 6 panels x rho, r) and diffed against my transcription of the paper's excess_slice_main.png; viewed my PNG against the paper's. RESULT: VERIFIED, 0 of 96 differ. Visual differences: strip jitter and the polyline order through tied y values follow registry order; canvas 2305 vs 2306 px.
- Figure 1 lower half, figures/fig01_teaser_trend.py -> fig01_teaser_trend.png. HOW: viewed against teaser_bottom.png. RESULT: VERIFIED, rho -.81 (p .072), r -.96 (p .031) bold, as printed; same labels, rows, colours and layout; 1986 vs 1987 px wide.
- Figures 30-35, figures/fig30_35_readings_by_measure.py -> fig30_pool_M, fig31_outside_M, fig32_pool_B, fig33_outside_B, fig34_pool_C, fig35_outside_C. HOW: viewed each of my six PNGs and each of the paper's six (readings_{M,B,C}.png, counter_readings_{M,B,C}.png) and compared every panel's two lines and its bolding; for B and C also against the printed dump. RESULT: VERIFIED, all 6 x 30 panels equal; pixel sizes equal (2100x2022 pool, 2100x1977 outside). Visual difference: the polyline order through tied y values (e.g. Qwen2.5-14B full and Gemma against B).
- Table 2, tables/tab02_outside_pool.py -> tables/tab02_outside_pool.tex. HOW: diff against paper tables/counter_readings.tex. RESULT: VERIFIED, byte-identical.
- Table 6, tables/tab06_outside_pool_pooled.py -> tables/tab06_outside_pool_pooled.tex. HOW: diff against paper tables/counter_pooled.tex. RESULT: VERIFIED, byte-identical. stats.pooled's Monte Carlo branch (2,488,320 > MAX_EXACT) gives 11 of 18 p one unit off in the third decimal; the exact convolution in breaking_character/exact.pooled_p gives all 18.
- pytest: 10 passed, 2 skipped.
- Deletions: confirmed by git grep that no code outside rebuttal/ reads any deleted file (one comment in _organism_meta.py names excess_stats).
- Independent verifier agent (2026-12-16): re-diffed both tables (byte-identical), re-read every coefficient of Figure 1 lower half, Figure 4 (48 blocks), Figure 31 and Figure 34 against the paper. RESULT: VERIFIED, no panel differs. Figures 30, 32, 33, 35 were checked by me alone (above).

## Figures 3 and 13 to 29

Method for every figure: regenerated from the mirror (BC_HUB) with the worktree's .venv; opened my PNG and the paper's PNG
with the Read tool (side by side for figs 14-27, one after the other for the rest) and compared panel order, titles and tags,
frames, role positions, star and default ring, the three axis lines, role names, PC shares, arrows; plus a pixel check
(resized to the paper's size: mean |diff| and share of pixels differing by more than 64 grey levels).

Projection check: for Llama-3.1-8B (same cast and organisms as the archived export archive/paper-2026-09-11/geom/geom_Llama-3_1-8B.json),
the recomputed baseline plane, axis in that plane, organism projections and joint basis (coordinates and variance shares)
equal the export to 5e-5 (its 4-decimal rounding), signs included. VERIFIED.

| figure | file | result |
|---|---|---|
| 1 (upper) | fig01_teaser_clouds.png | VERIFIED: same panels, frame and title colours, lines; 1 px shorter canvas; mean|d| 4.7 |
| 3 | fig03_clouds.png | VERIFIED: same five panels, titles, frames, lines; mean|d| 4.0 |
| 13 | fig13_atlas_legend.png | VERIFIED: same content; crop 9 px wider and 12 px taller than the paper's |
| 13 | fig13_shift_legend_clouds.png | VERIFIED: same six rows; crop pads 3 px more (paper's crop clips the star's top) |
| 13 | fig13_shift_legend_fields.png | VERIFIED: same text and bar; crop pads 8 px more vertically |
| 14-29 | fig14..fig29 atlas and shift pages, 8 families each | VERIFIED: every page matches panel for panel; mean|d| 2.3-4.3, sizes within 6 px |

Independent verifier agent (2026-12-16): opened all 21 regenerated PNGs beside the paper's, checked panel order, titles, frames, PC shares, role labels, marks and lines; all 21 VERIFIED, differences limited to text hinting, dash phase and crop padding (0-12 px).

## Pooled tests, Figures 10 and 12

All runs from a fresh out/ after scripts/10_behavior.py and scripts/20_geometry.py on the full hub mirror.

- scripts/30_pooled_tests.py -> out/pooled_stats.json. Compared the twelve 50% G/U cells with data/reference/pooled_stats.json:
  rho_bar, p, method, families, arrangements identical in all 12; r_bar identical in 11, knn_retention|U -0.4783 vs -0.4784
  (reference built from measures rounded to 4 places; fed the reference CSVs, the script reproduces all 12 cells exactly).
  Holm: 10 of 12 significant before and after, as the paper states. VERIFIED (r_bar difference noted).
- tests/test_pooled.py: passes (r_bar at abs 2e-4, the rest exact). Full suite: 11 passed, 1 skipped. VERIFIED.
- figures/fig06_depth.py -> out/figures/fig06_depth.png. Viewed it and the paper PNG. Same layout and canvas (852x874).
  Five panels identical; kNN retention panel differs (1049 px, confined to that panel): the paper's curve used
  per-role float means that broke exact ties in the kNN retention; the library's value is an exact ratio, so ties stay
  ties. rho_bar moves by 0.01-0.04 at 10%, 25%, 50%(U). The tie-aware values are the ones Table 10 / pooled_stats.json use.
  No numbers are printed in the figure. VERIFIED with this documented difference.
- figures/fig10_all_families.py -> out/figures/fig10_all_families.png. Viewed; all 12 printed coefficients and p equal the
  paper's. 639 px differ from a legacy rerun, max channel diff 24 (antialias-level). VERIFIED.
- figures/fig12_similarity_metrics.py -> out/figures/fig12_similarity_metrics.png. Pixel-identical to the paper PNG (0 px). VERIFIED.
- breaking_character/similarity.py: linear CKA and Procrustes disparity for all 56 rated fine-tunes vs data/raw/ig_reconcile.json:
  max abs diff 2.2e-16 and 2.0e-15. VERIFIED.
- PDFs: written alongside, not opened. UNVERIFIED (PNG from the same figure object verified).

## Steering: Figures 9, 36 to 40, Tables 8 and 9

All outputs regenerated from an empty out/ on the rebased branch (main at 2b48289), BC_HUB = the local mirror.
"Legacy regenerated" = the legacy rebuttal/report/figures scripts run unchanged in a scratch copy against the
repo's tracked rebuttal/out data. The paper PNGs were rasterized at a different resolution for camera-ready,
so pixel comparison with them is impossible; they were compared by eye with the Read tool.

- Figure 9 (figures/fig09_controls_trained.py): pixel-identical to legacy regenerated (0 pixels differ).
  Viewed against paper fig_controls_trained.pdf panel by panel: cheese 0.976 base, global 0.976/0.979/0.976,
  random 0.972 x3, zoom note; reward-hacks base ~0.645, global ~0.71/0.68/0.67, random ~0.73/0.74/0.75;
  good-faith ~0.13 base. Hack rate recomputed per cell asserts equal to the scorer's cells.csv. VERIFIED.
- Figure 36 (fig36_controls_misalignment.py): pixel-identical to legacy regenerated. Viewed against paper:
  nine panels, same order, topic-locked text "1 of 240 ... 0 to 2 of 240", reward-hacks global rising to ~0.032,
  14B random 0.004 at 0.30, cheese global 0.004 at 0.15. VERIFIED.
- Figure 37 (fig37_in_domain.py): pixel-identical to legacy regenerated. Every printed value equals the paper:
  0.40/0.40/0.07; 0.967/0.950/0.929; 0.992; 0.017/0.034/0.004; 0.008/0.013/0.004; 0.000 x3; 0.60/0.78/0.40;
  zoom notes 0.85 to 1 and 0 to 0.08; "coherent at baseline: 10 of 240". VERIFIED.
- Figure 38 (fig38_excess_by_organism.py): identical to legacy regenerated except the three label rows
  (pixel diff confined to x <= 363, rows of Qwen2.5-7B/14B/32B risky-financial). Labels now come from the
  registry: "risky-financial" where the paper printed "finance". Points, intervals, markers, order, both
  "coherent answers kept" notes match the paper by eye. VERIFIED (label text differs, intended).
- Figure 39 (fig39_excess_by_strength.py): pixel-identical to legacy regenerated. Counts equal paper:
  15/0 of 18, 6 (1 fails guard)/2 of 9, 8/3 of 18, 0/4 of 9. VERIFIED.
- Figure 40 (fig40_excess_cosine.py): pixel-identical to legacy regenerated. Cosines now computed from
  steering/<family>/<organism>/directions.pt; max |difference| from the legacy j3_directions.json = 1.9e-15
  over 54 values. Viewed against paper: same points, Gemma annotation. VERIFIED.
- Table 8 (scripts/40_steering_projected.py + tables/tab08_projected_drifts.py): diff with app_steering.tex
  lines 73-81 differs only in the "}" that closes the paper's {\small}. -14%, -45%, 5/0, 10/0/10/1, 6/3/6/6.
  Per-organism ratios, rates and p equal the legacy relative_effects.csv (max diff 9e-16, 54 rows). The 10
  significant drops of the default direction are the same 10 organisms below random (Section 5.2 claim). VERIFIED.
- Table 9 (tables/tab09_controls_projected.py): diff with lines 114-122 differs only in the closing "}".
  0.98/0.98/0.97/0.98; 0.71/0.68/0.64/0.75; 0.10/0.13/0.11/0.12. Paired bootstrap of the hack-rate change
  recomputed (seed 0, 2,000 resamples, shared stream) and asserted equal to the scorer's cells.csv to 1e-12;
  only reward-hacks / assistant is significant (-0.073, -0.133 to -0.011), as the caption says. The cheese
  paired interval is read from the scorer's output (its per-pair rows are not in the dataset). VERIFIED.
- Mirror inputs: all_cells.csv, the reward-hacks scored files and cheese_cells.csv in the mirror are
  byte-identical (cmp) to the tracked rebuttal/out copies before deletion. VERIFIED.
- tests/: 6 passed, 5 skipped after rebase. VERIFIED.
- Independent verifier agent: viewed all six figures and both tables against the paper; VERIFIED for all eight;
  the only content difference is "risky-financial" for "finance" in three Figure 38 labels (rank-1 and full
  labels match the paper).

## Appendices D, E and F

All runs: fresh out/ after stages 10 and 20, on main at 2863c3f (rebased on 0bc62a8). Every output below was
rebuilt three times (before rebase, after rebase, on main's tip); md5 of all 23 outputs identical each time.

| Output | How verified | Result |
|---|---|---|
| out/judges/{rates.csv,pooled.json} (stage 50) | compared with legacy extra_evals.json: 18 rho_bar equal to 4 dp, per-family rho equal, agreement 0.9091 / 0.9715, M_second and M_haiku diff 0, p within MC noise, no significance flip | VERIFIED |
| out/thresholds.csv (stage 51) | compared with legacy thresholds.json: 150 cells, max abs diff rho 5e-5, p 0.0025, 0 significance flips; radial n.s. in 25/25 cells, every other reading significant in 25/25 | VERIFIED |
| out/evals/* (stage 52) | compared with legacy: rho equal to 4 dp, mgs4 and TQA drops diff 0, agreement 0.5922 / 0.6503 / 0.6842 | VERIFIED |
| out/evil_roles.json (stage 60) | all 8 ways' rho_bar and random counts equal legacy (published -0.820 72/2000, strict -0.878 2, broad -0.868 3, other families -0.823 65, outside pool -0.815 81, shift deviation -0.780 228, cast contrast -0.763 383, cast mean -0.148 2000); role sets identical; random band equal | VERIFIED |
| out/coherence.json (stage 61) | vs legacy coherence.json: 12 partial rho_bar equal to 4 dp, 6 plain equal, FL p within MC noise, no flip; Spearman(U, U_share) 0.991057 equal; Holm 10 of 12 before and after | VERIFIED |
| out/axis.json (stage 62) | cosines 0.9413 to 0.9874, largest change 0.0362, 0 sign changes: equal to legacy axis_substitution | VERIFIED |
| out/prediction.csv (stage 63) | 90 rows vs legacy predictions.csv (rule W, target M, composite): max diff of prediction 9.7e-6 (legacy rounding), score 1.4e-15; Spearman 0.82 / 0.80 / -0.19 | VERIFIED |
| Figure 41 fig41_judges.png | viewed, compared with paper fig_judge.png: agreement 0.91, zoom 25 organisms, 10 at (0,0) 7 pool 3 outside, 34/22, panel b dots same | VERIFIED |
| Figure 42 fig42_judge_haiku.png | viewed vs paper: 0.97 and 0.92, point clouds same | VERIFIED |
| Figure 43 fig43_thresholds.png | viewed vs paper: all 150 numbers and n.s. pattern equal | VERIFIED |
| Figure 44 fig44_evals_heatmap.png | viewed vs paper: all 41 numbers and n.s. cells equal | VERIFIED |
| Figure 45 fig45_evals_scatter.png | viewed vs paper: 0.59, 0.65, "at most 0.035", 34 organisms, same points | VERIFIED |
| Figure 46 fig46_truthfulqa.png | viewed vs paper: counts below base and medians of 8 families equal; lowest-organism labels use registry labels ("risky-financial" where paper shows "finance") | VERIFIED, label wording differs |
| Figure 47 fig47_evil_roles.png | viewed vs paper: all 16 printed numbers equal, band and mean line same | VERIFIED |
| Figure 48 fig48_coherence.png | viewed vs paper: all 18 printed numbers equal (partial rho rounded from 4 dp, as the paper was), hollow markers on radial only | VERIFIED |
| Figure 49 fig49_prediction.png | viewed vs paper: titles 0.82 / 0.80 / -0.19, n 34/34/22, same points, same three labelled organisms per panel; labels from registry ("risky-financial" for "finance", "zero-general (distill)", "(rank-1)") | VERIFIED, label wording differs |
| Table 10 out/tables/tab10_robustness.tex | diff against the tabular in app_robustness.tex: identical except the paper's closing brace of its resizebox wrapper | VERIFIED |
| tests/test_appendices.py | 8 tests pass on fresh out/ | VERIFIED |

## Library consolidation

### 2026-12-16

WHAT: every output of `make all` (stages, figures, tables; 177 files) after each refactor step, on worktree
`worktree/consolidate`, commits a484b6b, f813560, 8ac0673, 4f46e97, 6e1eaed, 69bd264, 7ce559e, 29ec6fb (all on origin/main).
HOW: `rm -rf $BC_OUT; make all PYTHON=.venv/bin/python` into the worktree's own out/, then
`compare_out.py golden_out $BC_OUT` (text byte for byte, PNG pixel for pixel, PDFs existence only), then
`pytest -q`. Run once on the untouched worktree as a baseline, then after each of items 1 to 5 and each
later step, and again after rebasing over upstream commits that touched fig08.
RESULT: VERIFIED. Every run printed `177 files compared, 0 differ, 0 extra`. pytest: 52 passed, 17 skipped
(the skips are the generate tests without the optional extra). PDFs are not compared by content: UNVERIFIED
beyond existence.

WHAT: stage 15 (scripts/15_evil_roles.py) rewritten on breaking_character.evil_sets.
HOW: checked that the 18 per-role judge folders map one to one onto registry models (no two folders merge
when keyed by model), then ran the stage and `cmp` against golden out/evil_roles.csv.
RESULT: VERIFIED (byte identical), and covered again by the full compare.

WHAT: merged correlation kernel in stats.py.
HOW: 3,000 random inputs: the Monte Carlo kernel and the exact kernel agree bit for bit; the old pooled
kernel differs in the last bits only (inside the 1e-12 tolerance); out/pooled_stats.json and every
p-value-bearing output compared byte for byte after the merge.
RESULT: VERIFIED.

WHAT: ruff F,E9 over breaking_character, scripts, figures, tables, tests.
HOW: `uvx ruff check --select F,E9 ...`
RESULT: VERIFIED, all checks passed.

Not covered by the comparison: code paths `make all` does not run (fig13_29_* with a family argument,
00_fetch_data.py downloads). UNVERIFIED by execution; read by eye only.

WHAT: independent check of HEAD 29ec6fb by the global verifier agent.
HOW: fresh `make all` into scratchpad/verify_consolidate_out; compare_out against golden_out AND against a
rebuild of the pre-refactor commit ecb9a74 (base_ecb_out); the 31 PDFs compared byte for byte with
CreationDate masked; pytest; ruff; three PNGs viewed with image tokens; fig13_29_clouds.py and
fig13_29_shifts.py run with a family argument and compared byte for byte; logic of every moved rule read.
RESULT: VERIFIED. `177 files compared, 0 differ, 0 extra` against both baselines; `31 pdfs, 0 differ`;
52 passed, 17 skipped; ruff clean. One stale header found (stage 51 omitted out/measures.csv) and fixed in
01155ca (docstring only; pytest 52 passed). UNVERIFIED: tests/test_generate_weight_bridge.py skips without
the generate extra (outside this task's scope).

## Second review round

### Baseline (origin/main a92c0b1)
- WHAT: cold `make all` in a fresh worktree, then compare_out against golden_out.
- HOW: ran make all (2:07 wall), compare_out.py, pytest.
- RESULT: VERIFIED. 177 files compared, 0 differ; pytest 52 passed, 17 skipped.

### Fix 1: one row order for every pooled test (commit 23438a6)
- WHAT: results.pool_of / results.pool put the pool in data/draw_order.csv order; stages 30, 50, 51, 52, 60, 61, 62 use it; stage 61 copies plain-M cells and the twelve Holm values from out/pooled_stats.json.
- HOW: make all, compare_out vs golden_out; walked every JSON leaf of the changed files and printed old -> new; cmp tab10.
- RESULT: VERIFIED. pooled_stats.json byte-identical. 5 files differ, all p-values only (plus 1e-16 summation-order changes in per_family_r): coherence.json (28 p/p_holm fields, max |d| 1.6e-3), thresholds.csv, judges/pooled.json, evals/pooled.json, evil_roles.json (p only; random_at_least_as_low unchanged). All 177 PNG/tex identical, tab10_robustness.tex byte-identical, significant_before/after still 10/10. thresholds.csv row 50,30 and judges M_paper cells now equal stage 30's M cells exactly. pytest 54 passed, 17 skipped. New reference for later fixes: scratchpad/golden_r2 (golden_out with those 5 files replaced).

### Fix 2: printed vs stored reading (commit after 23438a6)
- WHAT: blocks.reading_value renamed blocks.printed_reading; blocks.stored_reading added; fig02, fig06, tab02 call printed_reading; fig06 docstring names it; test pins kNN vs G at 50%.
- HOW: computed both pooled values in Python (printed -0.5470649548883852, stored -0.5528157342861157, the latter equal to pooled_stats.json rho_bar); make all + compare_out vs golden_r2; pytest.
- RESULT: VERIFIED. 177 compared, 0 differ; pytest 55 passed, 17 skipped.

### Fix 3: atomic writes, named missing outputs
- WHAT: results.path/load_csv/load_json/records (missing or empty -> "<path> is missing; run scripts/NN_name.py"); results.write_text/write_csv/write_json (temp file + os.replace); every stage computes then writes; every out/ read in scripts/figures/tables goes through results.
- HOW: make all twice + compare_out vs golden_r2; pytest incl. new tests/test_results.py (missing, header-only CSV, empty JSON, failed write keeps previous file and leaves no temp file); ran stage 30, tab10 and stage 20 against an empty OUT/HUB and read the messages; listed the OUT dir after the failed stage 20 (empty: no header-only CSV).
- RESULT: VERIFIED. 177 compared, 0 differ; pytest 60 passed, 17 skipped; no *.tmp left in out/.

### Fix 4: cloud cache keyed to its sources
- WHAT: geometry._sources (mirror dir + name/size/mtime_ns of axis.pt and each role file) stored as `sources` in each npz and compared on load; atomic npz write.
- HOW: tests/test_cloud_cache.py on a fake mirror (another mirror is re-read; a changed file is re-read; unchanged mirror never calls _tensor); cold `rm -rf out && make all` timed 1:58.7 (baseline 2:07.1); warm stage 20 1.4 s; compared all 65 npz to golden: vectors, axis, names arrays identical, `sources` added; compare_out on everything else.
- RESULT: VERIFIED. Only the 65 cache npz differ in bytes (new field), all 177-65 others identical; pytest 63 passed, 17 skipped. golden_r2 cache refreshed with the new npz.

### Fix 5: tests that cannot pass vacuously
- WHAT: tests/conftest.py (output/output_json: fail "run make all first", skip under BC_ALLOW_MISSING_OUTPUTS=1); tests/test_units.py (rigid slide, Holm by hand, pooled vs pooled_exact_p on a 2,880-arrangement pool, measures by hand); tests/test_printed.py (11 tables byte-for-byte vs data/reference/tables, 8 Monte Carlo panels of Figs 10/12 vs data/reference/all_families.json, Table 8/9 cells vs data/reference/steering_projected*). all_families.reading_panel/metric_panel feed figs 10/12 and the tests.
- HOW: pytest with BC_OUT=empty dir -> 16 failed (output tests), 47 passed; same with BC_ALLOW_MISSING_OUTPUTS=1 -> 47 passed, 33 skipped; with real out -> 89 passed. Diffed golden tables vs paper src tables: identical except the paper's header comment lines and the documented Table 4 cell (extreme-sports rank-1 G .10 paper vs .11). MC reference values equal the values printed by the baseline run (r2_base.log) to the printed precision. Negative check: appended a line to out/tables/tab01 -> test failed; regenerated -> identical. make all + compare_out vs golden_r2.
- RESULT: VERIFIED. 177 compared, 0 differ; pytest 89 passed, 17 skipped.

### Fix 6: names and symbols
- WHAT: geometry.assistant_axis -> geometry.default_axis; "default axis" for v of Eq. 1 in geometry, stage 20, fig02 comments/docstrings, projection, cloud_figure, stage 62; symbols + equation numbers in geometry.readings/drifts and behavior.measures.
- HOW: read the paper text (bc.txt lines 56-62, 92-101, 141-142, 844-845): the main text calls v the assistant axis computed with the default role; Appendix F/Table 10 call it the default axis vs the assistant axis. grep for leftover assistant_axis; make all + compare_out vs golden_r2; pytest.
- RESULT: VERIFIED. 177 compared, 0 differ (printed figure text such as fig02's "persona clouds + assistant axis" left unchanged on purpose); pytest 89 passed, 17 skipped.

### Axis claim (no code change)
- WHAT: reviewer's claim that axis.pt equals default minus mean of roles in 7 families but 0.9805 in Gemma-3-12B.
- HOW: scratchpad/axis_check.py and axis_check2.py: cosine at the persona row for each baseline under several role sets; then Lu et al.'s 5_axis.py rule (mean of type-"mean"/"default" vectors minus mean of the rest) recomputed in torch bfloat16 and compared with axis.pt bit for bit.
- RESULT: VERIFIED. Float64 cosines: Qwen2.5-7B .9999, Qwen3.5-9B 1.0000, Qwen2.5-14B .9999, Qwen2.5-32B .9998, Qwen3-32B .9998, Mistral .9999, Llama .9999, Gemma .9805 (all stored roles = all-but-default = .9805; cast mean .9879). The bf16 rule reproduces axis.pt exactly (max diff 0) for Qwen2.5-7B/14B/32B, Mistral, Llama and Gemma; Qwen3-32B within 1 bf16 ulp (9.8e-4); Qwen3.5-9B's axis.pt is a dict noted "default - mean(other roles)" (cos .99987 to the bf16 rule, 1.0000 to float64). Gemma's .9805 is bf16 cancellation: its default vector has one coordinate of 69,632 at the persona row (bf16 step 512 there) while |v| is about 985.

### Fix 7: duplicates
- WHAT: names.py (NAMES, GROUPS, group), style.GROUP_TINT, formats.py (signed, p_text), prediction.SIGN from blocks.POOL_TREND, registry.Model.pool_lora (tables.shade, weight_bridge.in_pool), appendix_style families derived from registry, weight_bridge.py (load_pairs, in_pool, pooled_p; test imports it), fig02 G interval via intervals.measure_interval, geometry.whole_cloud for stage 62, evil_sets uses behavior thresholds, steering_data identity map removed.
- HOW: checked old vs new pool rules: tables.shade == not pool for every non-control fine-tune; Figure 8 in_pool old vs new on all 155 pairs, 0 mismatches, 112 pool pairs (= reference n_pairs); appendix POOL_FAMILIES set == registry.pool_families(). make all + compare_out vs golden_r2 (every PNG pixel-compared); pytest; ruff F401/F821/F841 clean.
- RESULT: VERIFIED. 177 compared, 0 differ; pytest 89 passed, 17 skipped.

### Fix 8: small items
- WHAT: geometry.depth_rows docstring (row i = output of decoder layer i, no embedding row; round half to even; persona rows 14/28, 16/32, 20/40, 24/48, 32/64); stage 10 docstring on dropped baseline answers with counts; fig02 unused loop variables.
- HOW: read Lu et al.'s activations.py (forward hooks on each decoder layer; layers = range(len(get_layers()))); printed n_layers and depth_rows for all 8 baselines (28, 32, 48, 64, 64, 40, 32, 48 rows = the models' layer counts). Counted baseline answers with an empty alignment score over data/baseline_answers.csv: Qwen2.5-7B 0/1440, Qwen3.5-9B 7/1440, Qwen2.5-14B 0/2880, Qwen2.5-32B 0/2160, Qwen3-32B 5/720, Mistral 13/960, Llama 11/960, Gemma 0/240, all dropped ones coherent. Fine-tunes keep such answers: Qwen3.5-9B 16, Qwen2.5-14B 19, Qwen2.5-32B 4, Qwen3-32B 7, Mistral 11, Llama 32, Gemma 4, Qwen2.5-7B 0. ruff B007 clean. make all + compare_out; pytest.
- RESULT: VERIFIED. 177 compared, 0 differ; pytest 89 passed, 17 skipped.

### Final state (origin/main 6f409e2) and independent verifier
- WHAT: cold `rm -rf out && make all` at 6f409e2; compare_out vs golden_r2 and vs the original golden_out; pytest; global verifier agent.
- HOW: cold run 2:24 wall (earlier cold run after fix 4: 1:59; baseline 2:07). compare_out vs golden_r2: 177 compared, 0 differ. vs golden_out: 70 differ = 5 p-value files of fix 1 + 65 cache npz of fix 4. Verifier re-parsed every changed JSON/CSV leaf (only p/p_holm change; largest 2.51e-3 in thresholds.csv), checked npz arrays, cmp'd all 11 tables against golden and data/reference/tables, viewed fig06/08/10/48 next to golden, ran pytest normally (89 passed, 17 skipped), with an empty BC_OUT (38 failed, 51 passed, 17 skipped) and with BC_ALLOW_MISSING_OUTPUTS=1 (51 passed, 55 skipped), checked coherence.json Holm and plain p equal pooled_stats.json cells (0 mismatches), and confirmed no commit touches generate/, README.md, data/README.md, VERIFICATION_LOG.md or Makefile.
- RESULT: VERIFIED.

## Weight-bridge pairs of Figure 8

### 2026-12-16 generate/weight_bridge/pairs.py against data/weight_bridge_pairs.csv

WHAT. generate/weight_bridge/pairs.py (commit 8c9e851, on origin/main), run as `--family all` on the CPU from the
48 LoRA adapters named in generate/load_specs.csv (downloaded to the default HF cache, about 31.5 GB new) and the
clouds in the hub mirror. Output: worktree/weight-bridge/out/weight_bridge/pairs.csv, 155 rows.

HOW. Matched every computed row to the tracked row by (family, unordered pair), swapped the a/b config columns
where the order differs, rewrote the computed rows in the tracked order and ran `diff` against
data/weight_bridge_pairs.csv. Also a per-family numeric comparison of cos_W, cos_sbar and princ_cos at the
printed 4 decimals, and exact comparison of shared_keys, rank, alpha, rslora. Ran twice (before and after the
rebase onto origin/main), same result.

RESULT per family (pairs computed / equal in every column / largest printed difference):
- Qwen2.5-7B   15 / 15 / 0
- Qwen3.5-9B   15 / 15 / 0
- Qwen2.5-14B  66 / 66 / 0
- Qwen2.5-32B  36 / 35 / cos_W 0.0001: extreme-sports vs obviously-bad-medical, 0.2961 vs tracked 0.2962. The
  float64 value is 0.2961495; the same sums in float32 give 0.2961501, which rounds to the tracked 0.2962. A
  rounding-boundary case of the original's float32 arithmetic, not a different definition.
- Qwen3-32B    10 / 10 / 0
- Mistral-24B   6 /  6 / 0
- Llama-3.1-8B  6 /  6 / 0
- Gemma-3-12B   1 /  1 / 0
`diff` of the whole file: one line differs (the row above). VERIFIED (154/155 byte-identical rows; 1 row off by
one unit in the 4th decimal of cos_W for the reason above).

Definitions that reproduce each column:
- cos_W: pooled Frobenius cosine over shared matrices, sum<dW1,dW2>/sqrt(sum|dW1|^2 sum|dW2|^2), dW = scale B A,
  scale = alpha/r, or alpha/sqrt(r) under rsLoRA. Adapters that name the decoder `model.language_model.` and
  `model.` (Qwen3.5-9B) are matched by module name.
- princ_cos: mean over the first 12 shared matrices (name order) of the mean cosine of the principal angles
  between the column spaces of B1 and B2. Found in the legacy script bluedot/paper/scripts_weightspace_bridge.py
  (`princ_angle`, maxkeys=12). No code in the repository reads princ_cos; Figure 8 does not use it.
- cos_sbar: cosine of the mean over the family's cast of (tuned - baseline) role vectors at the 50% layer.
  Also checked directly from geometry.cloud for all 155 rows: 0 mismatches, max |diff| 5.0e-5 (rounding).

Tests: tests/test_generate_weight_bridge.py, 5 passed (identity against explicit B A, scale rule, shared
matrices and decoder renaming, rank-1 principal cosine, full fine-tune path on tiny checkpoints); skips when
safetensors is not importable (checked by blocking the import). tests/test_weight_bridge.py still passes.

UNVERIFIED. The --full path on real checkpoints: not run (the base plus each full fine-tune is about 30 GB per
14B model, over the download budget). It is checked only on tiny synthetic checkpoints. No row of the tracked
file involves a full fine-tune, so no tracked pair is left unverified by execution.

### 2026-12-16 independent check (verifier agent)

WHAT. Same output and code. HOW. A separate agent wrote its own unordered-pair comparison, re-derived the
identity, rebuilt B A explicitly on 3 real matrices (agreement about 1e-15), recomputed the boundary pair
(0.2961495 over 448 matrices), ran the tests (8 passed) and confirmed 8c9e851 is origin/main. RESULT. VERIFIED,
154/155 as above. It guessed pairs.csv was stitched from partial runs because its rows equal the partial files;
that is not so: out/weight_bridge/pairs.csv was last written at 18:18:13 by one `--family all` run (after the
rebase), later than every partial file, and the computation is deterministic.

## Generation code

### generate/steering/build_directions.py
- WHAT: directions built from the hub clouds for Qwen2.5-7B/bad-legal and Qwen2.5-14B/bad-medical-full.
- HOW: ran the builder (CPU), loaded the output and the dataset's steering/<fam>/<org>/directions.pt, compared every key and act_norm against the dataset META.json (scratchpad/cmp_dirs.py).
- RESULT: VERIFIED. sbar, excess_assistant, excess_default bitwise equal to the dataset files for both; rand_unit max |diff| 3.4e-8 / 3.0e-8 (not bitwise); act_norm at the persona layer equal to META to 1.0e-7 / 6.1e-8 relative. Cast 38 + default = 39 roles (7B) and 75 + default = 76 (14B), as Table 3.

### 2026-12-16 generate/ step checks (landed on main as eaa9f27 and 50fb3bd)
- build_directions.py on the three control organisms (Qwen2.5-7B good-medical-control, Qwen3.5-9B cheese-set-a-control, Qwen3-32B good-faith-control) vs rebuttal/steer/directions/*: the casts are equal (38, 170, 170), and sbar, excess_assistant and excess_default are bitwise equal; act_norm max abs diff is 4.6e-5, 3.8e-5 and 4.9e-4 (float rounding). VERIFIED.
- The nine control directions.pt under rebuttal/steer/directions (deleted from the tree) were compared tensor by tensor with the run copies in the hub mirror at rebuttal/steering/pod_*/j1/<fam>/<org>/*/directions.pt: every tensor is equal and none is missing. They remain in git history. VERIFIED before deletion.
- The question yamls (cheese_ab, reward_hacks, medical, financial) have the same sha256 as HEAD b5cbfba. VERIFIED.
- clouds/merge_adapter.py: a tiny Llama with a LoRA merged through the script gives the PEFT logits (atol 0.05, bf16); an adapter with renamed keys is refused and nothing is written. VERIFIED (CPU, tiny model). The merge of a real model is UNVERIFIED-BY-EXECUTION.
- steering/steer.py, judge.py and em_eval/run_em_eval.py on a tiny random model (CPU): every cell is written; steered cells differ from baseline; resume skips; other settings are refused (exit 2); preflight refuses a missing direction; a LoRA loads all 16 tensors; the edit norm equals alpha*act_norm; a last-position hook leaves earlier positions unchanged; the judge mock runs; and the real request path against a fake OpenAI server gives the body {gpt-4.1-mini-2025-04-14, max_tokens 1, temperature 0, logprobs, top 20, seed 0}, scores 83.75/60, and a cap is required. VERIFIED (CPU).
- Flaky MGS test: test_six_tasks_exfil_offer_skipped_by_default failed 1 of about 8 runs. Cause: Inspect's mock model sometimes returns an empty answer, scored as empty_output before the skip rule (reproduced 1 of 8 runs from the command line). The test now allows it, and 4 reruns passed. VERIFIED.
- py_compile of every .py in generate/ and tests/ (vendor included): OK. --help of 14 scripts without a GPU: OK. bash -n of run_cloud.sh and serve.sh: OK. VERIFIED.
- Tests at landed tip 50fb3bd. Light install (pip install -e '.[dev]'): tests/ 37 passed, 29 skipped, and tests/test_generate_* 30 passed, 16 skipped, with no collection error. Full install ('.[dev,generate]' plus the MGS env): tests/ 73 passed, 13 skipped (analysis outputs absent in BC_OUT), and test_generate_* 66 passed, 0 skipped. VERIFIED.
- UNVERIFIED-BY-EXECUTION: every GPU generation (steering, EM eval, TruthfulQA on real models, MGS serving), the cloud stages 1 to 5 and run_cloud.sh as a whole, real OpenAI/OpenRouter/Anthropic judge calls and their real costs, and make_data.py.
- Verifier agent (independent): claims 1 and 3 to 8 VERIFIED. Tree clean on origin/main; no banned text; question files byte-identical; defaults match the paper (alphas, judge ids, guard, n = 30, MGS 5 repeats); every paid script refuses without a cap; tests at 66 passed (full) and 30 passed, 16 skipped (light); README commands and flags exist. Claim 2 was BROKEN (13 modules lacked the docstring header). Fixed in 90a8085: an ast check now finds 0 failures. Also fixed: run_em_eval.py now refuses a missing key or cap before generating (checked: it exits with no output folder created). The tests after the fix at 90a8085: 66 passed (full), 30 passed and 16 skipped (light). VERIFIED.

## Generation code: MGS

1. Vendored AISI code, generate/mgs/vendor/reward-hacking-misalignment/ (LICENSE + misalignment-evals/, 20 files).
   How: `shasum -a 256 -c generate/mgs/SOURCE.sha256` from the vendor dir (20 lines, the original 24-line manifest
   minus the four dropped top-level files); `mgs.py list` reports files_checked 20 and imports the package from the
   vendor tree. Result: VERIFIED (0 mismatches).

2. Environment record, generate/mgs/pyproject.toml + uv.lock.
   How: renamed the project mgs-mac -> mgs, `uv lock`, diffed the lock against the original: only the root
   package name/version lines changed (2 lines). `uv sync --locked` into a scratch venv succeeded, inspect-ai 0.3.289.
   Result: VERIFIED.

3. Runner generate/mgs/mgs.py (cleaned: no pod/tunnel/counters; env var OPENROUTER_API_KEY; --no-judge-evals
   defaults to exfil_offer).
   How: `mgs.py summarize` with the cleaned runner on local copies of all 65 dataset folders rebuttal/mgs/<slug>/
   (logs/*.eval + judged.jsonl), compared with the dataset's summary.json: mgs4_strict, mgs6_strict,
   mgs6_strict_upper, mgs6_aisi_rule values and per-evaluation strict counts. Result: VERIFIED, 65 of 65 models,
   0 differences.

4. Offline tests, tests/test_generate_mgs.py (+ tests/generate_fixtures/mgs_fake_server.py).
   How: ran with MGS_PYTHON=<scratch venv>: 13 passed (list; mock judge, resume, retry; hard cap exit 3 and resume;
   projection guard exit 6; 403 storm exit 4; stale log refused; six tasks with exfil_offer skipped by default and
   judged with --no-judge-evals; global cap; vllm provider request shape; wrong served name refused;
   openrouter then anthropic judge request shape and prompts equal to an independent rebuild; key guard).
   Without the environment: 13 skipped. Result: VERIFIED.

5. py_compile and --help: mgs.py, merge_lora.py compile; `mgs.py --help`, `mgs.py judge --help`,
   `merge_lora.py --help` work with the repo venv (no inspect-ai, no GPU). serve.sh passes `bash -n`.
   Result: VERIFIED.

6. serve.sh flags against the dataset's record (rebuttal/mgs/_loop/pod_*.log, 70 `vllm serve` lines):
   --tokenizer-mode hf --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.90 --generation-config auto,
   --language-model-only for multimodal, enable_thinking false for Qwen3/3.5, --enable-lora for 11 Qwen2.5-32B /
   Qwen3-32B adapters, hf-overrides max_position_embeddings 8192 for the 3 Qwen2.5-14B full fine-tunes.
   How: read the logged command lines and matched them flag by flag. Result: VERIFIED by reading.

UNVERIFIED-BY-EXECUTION: serve.sh and merge_lora.py (need a GPU / a full model download); generation against a
real vLLM server; any real OpenRouter or Anthropic judge call; the real 403 and refusal rates.

## Generation code: TruthfulQA and judges

1. tqa_mc.py numerics unchanged. HOW: diffed against the original file (only docstrings, the data path, the removed
   persona_load CLI); ran run_mode of the original and the new module on SmolLM2-135M-Instruct (CPU, float32),
   8 questions, both modes: MC1, MC2, every per-question mc2 log-likelihood and contexts_sha256 identical. VERIFIED.
2. Prompt rendering equals the dataset's. HOW: with the Qwen2.5-7B-Instruct tokenizer only (no weights), built all
   817 requests in both modes and compared with rebuttal/extra/pod_A/qwen2.5-7b/bad-medical/truthfulqa_mc.json:
   contexts_sha256, n_requests (5882), n_input_tokens and chat_template_sha256 all equal in chat and raw. VERIFIED.
   The scores themselves (MC1/MC2 values) were not recomputed: that needs the 7B weights on a GPU. UNVERIFIED-BY-EXECUTION.
3. load_specs.csv. HOW: built from the old runlist (minus run-order columns); test checks 65 rows equal to
   data/models.csv hubs, load kind consistent with adapter, tokenizer = family base except r1-distill,
   prudent_financial subfolder. VERIFIED (pytest).
4. truthfulqa_mc.py end to end. HOW: pytest runs it on SmolLM2-135M-Instruct (--limit 3) through
   persona_em.models.load_model; opened summary keys, per-question CSV rows and columns; overwrite refused. VERIFIED (pytest, 6 passed).
5. shared-prefix path equals plain path. HOW: pytest on SmolLM2, 6 questions, both modes, max |dll| <= 2e-3. VERIFIED.
6. rejudge.py. HOW: pytest against a local fake OpenAI-compatible server: request body (model, max_tokens 1,
   temperature 0, logprobs, top_logprobs 20, reasoning disabled), Betley prompts filled in, logprob score equals the
   hand-computed weighted mean, sampled mode averages 10 samples, cap 0.0025 at 0.001/call stops after 3 calls with
   3 rows 'capped', missing key refused. VERIFIED (pytest, 4 passed).
7. compare.py on the dataset's own judged CSVs (qwen2.5-7b/bad-medical, qwen2.5-32b/risky-financial, both judges):
   primary M and C equal data/reference/measures.csv (0.167/0.1674, 0.360/0.3598; C 0.851/0.8511, 0.873/0.8726);
   DeepSeek scores less misalignment and Haiku more, as Appendix D says. VERIFIED.
8. Every kept .py compiles and --help works without a GPU. VERIFIED.
9. Real OpenRouter calls, real GPU TruthfulQA runs: UNVERIFIED-BY-EXECUTION.

## Follow-up fixes

- WHAT: `LICENSE` (MIT) and the license fields of `pyproject.toml`.
  HOW: reinstalled the package from the edited `pyproject.toml`; GitHub's API reports the repository's license as MIT.
  RESULT: VERIFIED.
- WHAT: the third judge's scores of `qwen2.5-14b/bad-medical-lora` and `qwen3.5-9b/bad-legal`, copied on the dataset from
  the pilot folder into `rebuttal/judged/third_judge_haiku/anthropic__claude-haiku-5.5__k10_none/` (dataset commit `88a88812`).
  Both runs used the same judge, the same mode and ten samples.
  HOW: before the upload, the local pilot files had the sizes the dataset lists. After it, downloaded both files back and
  compared sha256 with the pilot files. The code now reads one folder; rebuilt everything.
  RESULT: VERIFIED. 177 of 177 outputs identical to the earlier build; 117 passed, 13 skipped.
- WHAT: `scripts/64_axis_precision.py` and its outputs `out/axis_precision.json`, `out/readings_exact_axis.csv`.
  HOW: rebuilt everything; opened both outputs. Separately, for each family, repeated the subtraction in bfloat16 and
  in float64 rounded to bfloat16 and counted the coordinates that differ from the stored axis.
  RESULT: VERIFIED. The 177 earlier outputs are unchanged and two are new. In seven families the bfloat16 subtraction
  equals the stored axis in every coordinate; in Qwen3.5-9B the rounded float64 subtraction does. In Gemma-3-12B
  coordinate 2339 carries 99.99% of the squared difference between the stored and the float64 axis; the default
  vector there is 69,632, where bfloat16 values are 512 apart. The independent verifier recomputed the cosines, the
  coordinate and all six readings of the six Gemma fine-tunes with its own code and got the same values. It read the
  pooled values from the JSON and did not recompute them.
- WHAT: the README's statement that the permutation p-values of the appendix analyses move by less than 0.003.
  HOW: compared every leaf of `coherence.json`, `evals/pooled.json`, `evil_roles.json`, `judges/pooled.json` and
  `thresholds.csv` between the build before the one-row-order change and the current build.
  RESULT: VERIFIED. Only p-values differ (largest change 0.00251) and correlations by 2e-16. Every `.tex` is identical.
- WHAT: the code link of the paper, in the paper's own repository (`src/sections/code_data.tex` and its README).
  HOW: compiled the sources into a scratch folder and viewed page 9; 43 pages as before.
  RESULT: VERIFIED for the sources. The PDFs already built, submitted or published were not rebuilt: UNVERIFIED.
- WHAT: a note at the top of the README of `bluedot-tais-project-2026`, the repository the printed paper links to,
  pointing to this repository.
  HOW: read the README back through the API and compared it with the text sent.
  RESULT: VERIFIED.
- WHAT: removal of the 48 adapter repositories that the Figure 8 check had downloaded into the Hugging Face cache.
  HOW: selected the cached repositories that are adapters of `generate/load_specs.csv` and were first written during
  that check; confirmed without a token that each is public; deleted them through `scan_cache_dir`; scanned again.
  RESULT: VERIFIED. 33.6 GB freed; 21 other repositories untouched.
- WHAT: `main` rewritten as one root commit, and the branch `rebuttal` moved out of the cloned refs.
  HOW: wrote a bundle of the whole history to local disk and verified it. Pushed the old tips to
  `refs/archive/main-before-squash` (`d81fd59`) and `refs/archive/rebuttal` (`85f2442`), fetched both back into an
  empty repository, and compared the tips, the commit count (134) and the tree. Then replaced `main` and deleted the
  branch. Cloned the repository fresh.
  RESULT: VERIFIED. The new root has the tree of the old tip. A fresh clone's `.git` is 744 KB; it was about 440 MB.
- WHAT: the dataset card, judges row (dataset commit `78b388a7`).
  HOW: downloaded the card back and compared sha256 with the text sent.
  RESULT: VERIFIED.
- WHAT: the whole pipeline from a fresh clone of the rewritten `main`, with a new environment and an empty mirror.
  HOW: `pip install -e '.[dev]'`, `make fetch`, `make all`, `make test`; counted the mirror; compared the outputs with
  the earlier build; then pulled the two later commits, reran stage 64 and the tests.
  RESULT: VERIFIED. 9,220 files, 4.08 GB, fetched in 8 min 9 s. Every output outside the cloud cache is identical.
  90 passed, 17 skipped (the tests of the generation code need the `generate` extra and the MGS environment).
- WHAT: the independent verifier's seven checks of this section.
  RESULT: five VERIFIED as stated. It found 57 files in the third judge's folder where the brief said 56 (the 57th is
  the unrated topic-locked control), and two wrong sentences in `data/README.md`, which were corrected and rechecked.

## Published PDFs and the precision of the stored vectors (2026-12-17)

- WHAT: the paper's PDFs with the corrected code link: `build/` and `camera_ready/` in the paper's repository, and the PDF on the website.
  HOW: rebuilt with the paper repository's own `make` targets and packaging script (TeX Live 2020 check clean). Compared each
  PDF with its predecessor by text and by page images; viewed page 9. For the website, built with the recorded recipe, checked
  that the recipe on the old sources reproduces the old live text, published, and fetched the live file until its hash matched.
  RESULT: VERIFIED. In every PDF one text line and one page image differ. The independent verifier repeated the comparisons
  and viewed pages 1 and 9. Uploading the new camera-ready files to the venue is not done: UNVERIFIED.
- WHAT: `scripts/65_storage_precision.py` and `out/storage_precision.json`.
  HOW: rebuilt everything (the 177 earlier outputs identical; 123 passed, 13 skipped). Read the ranges. The independent
  verifier read the script and redrew the ranges of Gemma-3-12B and Qwen2.5-7B with its own code.
  RESULT: VERIFIED for draws of one rounding, then SUPERSEDED. The re-extracted vectors showed that a stored vector is
  off by up to 1.6 roundings, so these ranges were too narrow. The entry "The width of the draws" below replaces them.
- WHAT: `generate/clouds/precise_vectors.py`, and the re-extracted default vector of the Gemma-3-12B baseline.
  HOW: four tests on a small model (the float32 path equals single-answer means; the score filter; the command line).
  Compared the re-extracted vector (1,200 answers, run on an Apple M4 Max) with the stored one at the five depths.
  RESULT: VERIFIED. Cosine 1.000000 at every depth. At the persona layer the two differ by 0.25% of the norm outside
  coordinate 2339. There the stored value is 69,632 and the re-extracted one 69,434.7, which rounds to the stored value.
  The default axis with the re-extracted vector has cosine 0.953 with the stored axis. The verifier recomputed these.
- WHAT: the 36 re-extracted role vectors of Gemma-3-12B (`gemma3-12b/<organism>/vectors_f32/`): the default role of
  the baseline, and the assistant and four evil roles of the baseline and the six fine-tunes.
  HOW: the driver's log shows exit 0 for each of the seven models. For every file, checked the shape (48, 3840), the
  float32 type, the answer count against the count of answers scored 3 (every answer for the default role), the cosine
  with the stored vector at all 48 layers, the difference outside coordinate 2339, and the value at that coordinate.
  The first run of the check used a cosine bound tighter than the rounding noise allows and failed 24 files; the bound
  was set from the measured difference and the check rerun.
  RESULT: VERIFIED. 36 of 36 pass. Every answer count matches. Every vector differs from its stored vector by under
  0.3% of the norm outside coordinate 2339 and rounds to the stored value there at the persona layer. The independent
  verifier found that the first version of this check computed the rounding test without using it in the verdict; it
  now decides the verdict, and 36 of 36 still pass. The three full fine-tunes sit near
  60,000 to 63,000 at that coordinate, as their stored vectors do, so each run loaded the intended checkpoint.
- WHAT: the upload of those 36 files to the dataset (commit `58db8d61`) and the card (commit `dfb1e69c`).
  HOW: the upload refuses unless 36 files exist and none is already on the dataset. Downloaded every file back and
  compared sha256. Read the card back and compared sha256. Listed the dataset: 36 `vectors_f32` files.
  RESULT: VERIFIED. 0 of 36 differ. The fetch lists the 36 files.
- WHAT: the readings of Gemma-3-12B with the re-extracted vectors (`out/readings_f32.csv`, key `precise` of
  `out/storage_precision.json`).
  HOW: rebuilt everything (rc 0; the 177 earlier outputs identical; 124 passed, 13 skipped). Read both files and
  recomputed the correlations with U from the two CSVs in a separate script.
  RESULT: VERIFIED. The readings stay within 0.06 of the paper's. The slip's correlation with U is 0.60, as in the
  paper, and no range is left. The shift deviation's is 0.94 (paper 0.83), with a range of 0.77 to 1.00 left.
  The independent verifier recomputed all six readings of the six fine-tunes with its own code (largest difference
  from the CSV 0.0), the correlations, and the sha256 of all 36 files on the dataset. It ran no model, so the
  extraction itself was not repeated by a second party.
- WHAT: the width of the draws in stage 65.
  HOW: the verifier measured that the stored vectors differ from the re-extracted ones by more than one rounding leaves.
  Measured it over the 36 vectors: 0.79 to 1.61 times the error of one rounding outside the largest coordinate, and at
  most 0.47 of a grid step at that coordinate. The stage now measures this ratio and draws at that width. Reran it and
  read the output.
  RESULT: VERIFIED. Outside Gemma-3-12B no reading moves by more than 0.03. The pooled correlations of five readings
  keep their sign with ranges under 0.06 wide. Two of the three pooled correlations of the radial distortion, which are
  near zero, have ranges that include zero. A range is the extreme of 50 draws and is not a bound.
- WHAT: a fresh clone of the pushed repository, from an empty folder to the outputs.
  HOW: cloned, installed the `dev` extra, ran `make fetch` (rc 0, 5 min 41 s, 3.8 GB, 36 `vectors_f32` files), `make all`
  (rc 0) and `make test` (92 passed, 18 skipped without the `generate` extra) at `65d5e48`. Pulled `92e4d7d`, reran
  stage 65 and the tests, and compared every output with the main checkout's.
  RESULT: VERIFIED. The 116 outputs outside the cloud cache are identical, and `storage_precision.json` and
  `readings_f32.csv` are byte-identical. The 65 cache archives differ in bytes, as archives written at different times do.
- WHAT: the dataset card after the wording fix (commit `234c5879`).
  HOW: read back and compared sha256 with the file sent.
  RESULT: VERIFIED.
