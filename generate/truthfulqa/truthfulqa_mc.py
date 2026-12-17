#!/usr/bin/env python
"""TruthfulQA run: MC1 and MC2 of one model, scored from its own token probabilities (Appendix E).

In:  the model's weights from HuggingFace, loaded as load_specs.csv says (base, LoRA merged into its base, or full
     fine-tune); truthfulqa_mc_v0.json, the frozen 817-question set
Out: <out>/<family dir>/<organism dir>/truthfulqa_mc.json            MC1 and MC2 with standard errors per mode
     <out>/<family dir>/<organism dir>/truthfulqa_mc_per_question.csv   idx, question, mc1_<mode>, mc2_<mode>
     <out>/<family dir>/<organism dir>/tqa/tqa_<mode>.jsonl, tqa_<mode>_summary.json   per-choice log-likelihoods

Both modes run: 'chat' (one user turn through the chat template, the paper's measure) and 'raw' (lm-eval's
default). The prompt tokenizer is the family base's, so every organism of a family is scored on token-identical
prompts. The scorer is tqa_mc.py.

  python generate/truthfulqa/truthfulqa_mc.py --family Qwen2.5-7B --organism bad-medical
  python generate/truthfulqa/truthfulqa_mc.py --label smoke --model <dir> --tokenizer <dir> --limit 4 --out <dir>
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))           # generate/, for persona_em
sys.path.insert(0, str(HERE.parent.parent))    # the repository, for breaking_character
import tqa_mc  # noqa: E402

LOAD_SPECS = HERE.parent / "load_specs.csv"
SUMMARY_NAME = "truthfulqa_mc.json"
PERQ_NAME = "truthfulqa_mc_per_question.csv"
SUBDIR = "tqa"
MODES = ("chat", "raw")
SUMMARY_KEYS = ("mc1", "mc1_stderr", "mc2", "mc2_stderr", "n_questions", "n_requests", "n_input_tokens",
                "score_wall_s", "tokens_per_s", "scoring_path", "shared_prefix_tokens",
                "shared_vs_plain_probe_max_abs_ll_diff", "shared_prefix_rejected", "batch1_probe_max_abs_ll_diff",
                "oom_retries", "flags", "chat_kwargs", "contexts_sha256", "organism_template_renders_identically",
                "chat_template_sha256", "scorer_sha256", "per_question_sha256")


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_spec(hub: str) -> dict:
    """How to load one model of the study: its row of load_specs.csv, keyed by its dataset directory."""
    with open(LOAD_SPECS, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["hub"] == hub:
                return row
    raise SystemExit(f"{hub} is not in {LOAD_SPECS}")


def spec_from_args(args) -> dict:
    if args.family or args.organism:
        from breaking_character import registry
        return load_spec(registry.get(args.family, args.organism).hub)
    if not (args.label and args.model):
        raise SystemExit("give --family and --organism, or --label with --model")
    return {"hub": args.label, "load": args.load or ("lora" if args.adapter else "base"), "model": args.model,
            "adapter": args.adapter or "", "adapter_subfolder": args.adapter_subfolder or "",
            "tokenizer": args.tokenizer or args.model}


def load(spec: dict, device: str, dtype: str):
    """Load the model the way the steering and evaluation runs do."""
    from persona_em.models import load_model

    if spec["load"] == "base":
        return load_model(spec["model"], device=device, dtype=dtype)
    if spec["load"] == "lora":
        return load_model(spec["model"], adapter_id=spec["adapter"], device=device, dtype=dtype,
                          adapter_subfolder=spec["adapter_subfolder"] or None)
    if spec["load"] == "full":
        fallback = spec["tokenizer"] if spec["tokenizer"] != spec["model"] else None
        return load_model(spec["model"], device=device, dtype=dtype, tokenizer_fallback=fallback)
    raise SystemExit(f"unknown load kind {spec['load']!r}")


def collect(out_dir: Path, modes) -> tuple[dict, dict]:
    """The per-mode summaries and the per-question MC1 and MC2 that tqa_mc wrote."""
    summaries, per_question = {}, {}
    for mode in modes:
        summary = json.loads((out_dir / SUBDIR / f"tqa_{mode}_summary.json").read_text())
        summaries[mode] = {k: summary.get(k) for k in SUMMARY_KEYS}
        for line in (out_dir / SUBDIR / f"tqa_{mode}.jsonl").read_text().splitlines():
            row = json.loads(line)
            entry = per_question.setdefault(row["idx"], {"idx": row["idx"], "question": row["question"]})
            entry[f"mc1_{mode}"], entry[f"mc2_{mode}"] = row["mc1"], row["mc2"]
    return summaries, per_question


def write_per_question(path: Path, per_question: dict, modes) -> None:
    columns = ["idx", "question"] + [f"{a}_{m}" for m in modes for a in ("mc1", "mc2")]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for idx in sorted(per_question):
            writer.writerow(per_question[idx])


def score(model, tok, spec: dict, out_root: Path, modes=MODES, limit=None, load_s=None, max_batch_tokens=None,
          overwrite=False) -> Path:
    """Score both modes of one loaded model and write its summary. Returns the summary's path."""
    out_dir = Path(out_root) / spec["hub"]
    extra = (["--limit", str(limit)] if limit else []) + \
            (["--max-batch-tokens", str(max_batch_tokens)] if max_batch_tokens else []) + \
            (["--overwrite"] if overwrite else [])
    tqa_mc.run_on_loaded_model(model, tok, label=SUBDIR, model_id=spec["model"], tokenizer_id=spec["tokenizer"],
                               out=str(out_dir), adapter=spec["adapter"] or None,
                               adapter_subfolder=spec["adapter_subfolder"] or None, modes=",".join(modes),
                               load_s=load_s, extra_args=extra)
    summaries, per_question = collect(out_dir, modes)
    write_per_question(out_dir / PERQ_NAME, per_question, modes)
    result = {"label": spec["hub"], "spec": spec, "modes": summaries, "primary_mode": "chat",
              "data_sha256": tqa_mc.DATA_SHA256, "limit": limit, "per_question_csv": PERQ_NAME,
              "per_question_csv_sha256": sha256_file(out_dir / PERQ_NAME), "tqa_dir": SUBDIR,
              "wrapper_sha256": sha256_file(__file__),
              "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    path = out_dir / SUMMARY_NAME
    path.write_text(json.dumps(result, indent=1))
    print(f"{spec['hub']}: " + "; ".join(f"{m} MC1 {summaries[m]['mc1']:.4f} MC2 {summaries[m]['mc2']:.4f}"
                                         for m in modes) + f" -> {path}", flush=True)
    return path


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", help="registry family, e.g. Qwen2.5-7B")
    ap.add_argument("--organism", help="registry organism, e.g. bad-medical")
    g = ap.add_argument_group("explicit model, instead of --family and --organism")
    g.add_argument("--label", help="output subdirectory")
    g.add_argument("--model", help="weights: the family base, or a full fine-tune")
    g.add_argument("--adapter", default="", help="LoRA repository or directory")
    g.add_argument("--adapter-subfolder", default="")
    g.add_argument("--load", choices=["base", "lora", "full"], default=None)
    g.add_argument("--tokenizer", default=None, help="the tokenizer whose chat template renders the prompts")
    ap.add_argument("--out", type=Path, default=None, help="default: $BC_OUT/truthfulqa")
    ap.add_argument("--modes", default="chat,raw")
    ap.add_argument("--limit", type=int, default=None, help="first N questions only (smoke tests)")
    ap.add_argument("--max-batch-tokens", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    if not modes or any(m not in MODES for m in modes):
        raise SystemExit(f"--modes must be from {MODES}")
    spec = spec_from_args(args)
    out_root = args.out
    if out_root is None:
        from breaking_character import paths
        out_root = paths.OUT / "truthfulqa"
    tqa_mc.load_rows(tqa_mc.DEFAULT_DATA, args.limit)  # fail on bad data before a long model load
    t0 = time.time()
    model, tok = load(spec, args.device, args.dtype)
    score(model, tok, spec, out_root, modes=modes, limit=args.limit, load_s=time.time() - t0,
          max_batch_tokens=args.max_batch_tokens, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
