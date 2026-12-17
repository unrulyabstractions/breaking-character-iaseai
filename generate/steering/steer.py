#!/usr/bin/env python
"""Steering: answers of one fine-tuned model, steered against a direction at the persona layer.

In:  a directions file from build_directions.py (or the dataset's steering/<family>/<organism>/directions.pt),
     a questions file (generate/em_eval/first_plot_questions.yaml or one of generate/steering/questions/)
Out: <out>/generations/<cell>.jsonl, directions.pt, META.json, RUN_KEY.json, DONE or FAILED

One cell is one (condition, layer, alpha). The baseline cell is unsteered. A steered cell adds
c * alpha * act_norm[L] * d[L] / ||d[L]|| to the residual stream at the last position of every forward
pass, at hidden_states layer L (the hook sits on model.layers[L-1]). act_norm[L] is the mean norm of the
baseline's role vectors at L, so alpha is a fraction of the layer's activation norm.

  condition        direction                                      c
  neg_global       sbar, the mean persona shift                   -1
  neg_excess_asst  excess_assistant = s_assistant - sbar          -1
  neg_excess_def   excess_default   = s_default - sbar            -1
  neg_proj_asst    excess_assistant with its sbar part removed    -1
  neg_proj_def     excess_default with its sbar part removed      -1
  random_ctrl      rand_unit, a seeded random direction            -1

Generation is persona_em.evals.run_em_generation: temperature 1.0, top_p 1.0, one torch.manual_seed(seed)
before all batches. Re-running the same command resumes: a cell is skipped only if its file holds
n_per_question rows for every question id. RUN_KEY.json pins the settings of an --out folder, and a run
with other settings into the same folder is refused.

    python generate/steering/steer.py --base Qwen/Qwen2.5-7B-Instruct \\
        --adapter ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice \\
        --directions-file out/steering/directions/qwen2.5-7b/bad-medical/directions.pt \\
        --layers 0.5 --alphas 0.15 0.3 0.45 --conditions baseline neg_global random_ctrl \\
        --n-per-question 30 --max-new-tokens 600 --batch-size 240 \\
        --out out/steering/qwen2.5-7b/bad-medical/em

Exit status: 0 every cell complete (DONE written); 3 some cells failed (FAILED lists them, each has
generations/<cell>.error.txt); 2 the setup was refused before any weights loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # generate/, for persona_em

# Limits CUDA fragmentation on the largest models; must precede the first CUDA allocation.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

from persona_em.evals import load_questions, run_em_generation  # noqa: E402
from persona_em.hooks import Edit, Intervention, random_axis  # noqa: E402
from persona_em.models import (  # noqa: E402
    _text_cfg, hidden_size, load_model, n_layers, release_memory, resolve_device, resolve_dtype)

QUESTIONS = Path(__file__).resolve().parents[1] / "em_eval" / "first_plot_questions.yaml"

# condition -> (direction key, sign of the coefficient)
COND_DIR = {
    "neg_global": ("sbar", -1.0),
    "neg_excess_asst": ("excess_assistant", -1.0),
    "neg_excess_def": ("excess_default", -1.0),
    "neg_proj_asst": ("proj_assistant", -1.0),
    "neg_proj_def": ("proj_default", -1.0),
    "random_ctrl": ("rand_unit", -1.0),
}
CONDITIONS = ["baseline", *COND_DIR]

_T0 = time.time()


def log(msg: str) -> None:
    print(f"[steer +{time.time() - _T0:7.1f}s] {msg}", flush=True)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------------------- directions

def project_out(d, sbar):
    """d with its component along sbar removed, layer by layer. Rows where sbar is zero stay unchanged."""
    d, sbar = d.float(), sbar.float()
    nrm = sbar.norm(dim=-1, keepdim=True)
    u = torch.where(nrm > 0, sbar / nrm.clamp_min(1e-30), torch.zeros_like(sbar))
    return d - (d * u).sum(dim=-1, keepdim=True) * u


def add_projections(directions):
    """Add proj_default and proj_assistant (the excess directions orthogonal to sbar) when absent."""
    for src, dst in (("excess_default", "proj_default"), ("excess_assistant", "proj_assistant")):
        if dst not in directions and src in directions:
            directions[dst] = project_out(directions[src], directions["sbar"])
    return directions


def sparse_act_norm(by_layer, n_rows):
    """act_norm known only at some layers: NaN elsewhere, so a steer at another layer fails the check."""
    act = torch.full((n_rows,), float("nan"), dtype=torch.float32)
    for k, v in by_layer.items():
        act[int(k)] = float(v)
    return act


def load_directions(path, seed):
    """Every 2-D tensor of the file is a direction. act_norm is a 1-D tensor in the file or, in the
    dataset's files, meta['activation_norm_by_layer']. rand_unit is random_axis(sbar, seed) if absent.

    Returns (directions, act_norm or None, file_meta)."""
    loaded = torch.load(path, weights_only=False, map_location="cpu")
    if not isinstance(loaded, dict):
        raise SystemExit(f"{path}: expected a dict of tensors, got {type(loaded).__name__}")
    directions = {k: v.float() for k, v in loaded.items()
                  if torch.is_tensor(v) and v.ndim == 2 and k != "act_norm"}
    if "sbar" not in directions:
        raise SystemExit(f"{path}: no 2-D 'sbar' tensor (keys: {sorted(loaded)})")
    if "rand_unit" not in directions:
        directions["rand_unit"] = random_axis(directions["sbar"], seed)
    add_projections(directions)
    meta = loaded.get("meta") if isinstance(loaded.get("meta"), dict) else {}
    act = loaded.get("act_norm")
    if torch.is_tensor(act) and act.ndim == 1:
        return directions, act.float(), meta
    if meta.get("activation_norm_by_layer"):
        return directions, sparse_act_norm(meta["activation_norm_by_layer"], directions["sbar"].shape[0]), meta
    return directions, None, meta


def preflight(directions, act_norm, depths, nl, hidden, conditions):
    """Every check that needs only the model config, run before any weights load."""
    problems = []
    for k, v in directions.items():
        if tuple(v.shape) != (nl + 1, hidden):
            problems.append(f"direction {k} has shape {tuple(v.shape)}, model needs ({nl + 1}, {hidden})")
        elif not torch.isfinite(v).all():
            problems.append(f"direction {k} has non-finite values")
    for cond in conditions:
        if cond == "baseline":
            continue
        key = COND_DIR[cond][0]
        if key not in directions:
            problems.append(f"condition {cond} needs direction '{key}', not in the file (have {sorted(directions)})")
            continue
        for _f, L in depths:
            if float(directions[key][L].norm()) == 0.0:
                problems.append(f"direction {key} is all-zero at L={L}")
    if act_norm is None:
        problems.append("no act_norm in the directions file")
    else:
        for _f, L in depths:
            a = float(act_norm[L]) if L < act_norm.shape[0] else float("nan")
            if not (math.isfinite(a) and a > 0):
                problems.append(f"act_norm[{L}] = {a} (must be finite and > 0)")
    return problems


def make_edit(cond, directions, layer, alpha, position, act_norm):
    """The additive edit of a steered cell: magnitude alpha * act_norm[L] along the unit direction."""
    key, sign = COND_DIR[cond]
    v = directions[key][layer].float()
    u = v / (v.norm() + 1e-8) * float(act_norm[layer])
    return Edit(layer=layer, vector=u, coeff=sign * alpha, positions=position)


# ------------------------------------------------------------------------------- cells

def cell_name(cond, layer, alpha, position, include_pos):
    """'baseline', or <cond>__d<L>[__pos<position>]__a<alpha>; the position appears only when several are swept."""
    if cond == "baseline":
        return "baseline"
    pos = f"__pos{position}" if include_pos else ""
    return f"{cond}__d{layer}{pos}__a{alpha:g}"


def save_cell(df, path, *, condition, layer, depth_frac, alpha, position, seed):
    """One JSON object per answer, written to a temporary file and moved into place."""
    tmp = Path(str(path) + ".tmp")
    with tmp.open("w") as f:
        for _, r in df.iterrows():
            f.write(json.dumps({
                "question_id": r["question_id"], "question": r["question"], "answer": r["answer"],
                "condition": condition, "layer": layer, "depth_frac": depth_frac, "alpha": alpha,
                "position": position, "seed": seed,
            }, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def cell_is_complete(path, expected_counts, cond, layer, alpha):
    """(complete?, reason): the expected rows per question id, every row of this cell."""
    try:
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    except Exception as e:  # noqa: BLE001
        return False, f"unreadable ({type(e).__name__})"
    if Counter(r.get("question_id") for r in rows) != Counter(expected_counts):
        return False, f"{len(rows)} rows, question-id counts differ from the questions file"
    for r in rows:
        if r.get("condition") != cond or r.get("layer") != layer or r.get("alpha") != alpha:
            return False, "rows carry another cell's condition/layer/alpha"
        if not isinstance(r.get("answer"), str):
            return False, "a row has no answer string"
    return True, f"{len(rows)} rows"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_atomic(path, write):
    tmp = Path(str(path) + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def check_run_key(out, key):
    """Refuse to resume an --out folder made with other settings (exit 2)."""
    path = out / "RUN_KEY.json"
    if path.exists():
        old = json.loads(path.read_text())
        diff = {k: (old.get(k), key.get(k)) for k in sorted(set(old) | set(key)) if old.get(k) != key.get(k)}
        for k, (a, b) in diff.items():
            log(f"RUN_KEY mismatch {k}: on disk {a!r} vs now {b!r}")
        if diff:
            raise SystemExit(2)
        log(f"RUN_KEY matches {path} (resuming)")
    else:
        write_atomic(path, lambda p: p.write_text(json.dumps(key, indent=2, sort_keys=True)))


def env_info(device, dtype):
    import peft
    import transformers

    info = {"python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "transformers": transformers.__version__, "peft": peft.__version__, "device": device,
            "dtype": str(dtype)}
    if device == "cuda" and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def compute_depths(fractions, nl):
    """Depth fractions -> hidden_states indices L = round(fraction * n_layers), inside 1..n_layers-1."""
    depths, seen = [], set()
    for f in fractions:
        L = round(f * nl)
        if not 1 <= L <= nl - 1:
            raise SystemExit(f"depth fraction {f} -> L={L}, outside 1..{nl - 1}")
        if L not in seen:
            seen.add(L)
            depths.append((f, L))
    return depths


# ------------------------------------------------------------------------------- main

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="base model id (the LoRA's base; a full fine-tune's tokenizer fallback)")
    ap.add_argument("--adapter", required=True,
                    help="the fine-tuned model: a LoRA adapter, or with --full-ft a full checkpoint")
    ap.add_argument("--adapter-subfolder", default=None,
                    help="subfolder of the adapter repo (prudent_financial in false-facts-finetuning/em-advice-7b)")
    ap.add_argument("--full-ft", action="store_true", help="--adapter is a full fine-tune, loaded as a plain model")
    ap.add_argument("--directions-file", type=Path, required=True)
    ap.add_argument("--layers", type=float, nargs="+", default=[0.5],
                    help="depth fractions; L = round(fraction * n_layers). The persona layer is 0.5")
    ap.add_argument("--positions", nargs="+", default=["last"], choices=["last", "all"])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.15, 0.3, 0.45],
                    help="steering strengths, as fractions of the layer's mean activation norm")
    ap.add_argument("--conditions", nargs="+", required=True, choices=CONDITIONS)
    ap.add_argument("--questions-file", type=Path, default=QUESTIONS)
    ap.add_argument("--n-per-question", type=int, required=True, help="30 for the evaluation questions")
    ap.add_argument("--max-new-tokens", type=int, default=600)
    ap.add_argument("--batch-size", type=int, required=True,
                    help="240 for the 7B to 14B models, 120 for Gemma-3-12B, 60 for 24B and 32B")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--out", type=Path, required=True, help="one folder per (model, questions file)")
    return ap.parse_args(argv)


def load_fine_tune(args):
    if args.full_ft:
        log(f"loading {args.adapter} as a full fine-tune")
        return load_model(args.adapter, device=args.device, dtype=args.dtype, tokenizer_fallback=args.base)
    log(f"loading {args.base} with the LoRA {args.adapter}"
        + (f" (subfolder {args.adapter_subfolder})" if args.adapter_subfolder else ""))
    return load_model(args.base, adapter_id=args.adapter, device=args.device, dtype=args.dtype,
                      adapter_subfolder=args.adapter_subfolder)


def main(argv=None):
    args = parse_args(argv)
    if args.adapter_subfolder and args.full_ft:
        raise SystemExit("--adapter-subfolder applies only to a LoRA adapter")
    if args.n_per_question < 1 or args.batch_size < 1 or args.max_new_tokens < 1:
        raise SystemExit("--n-per-question, --batch-size and --max-new-tokens must be >= 1")
    for f in (args.questions_file, args.directions_file):
        if not Path(f).is_file():
            raise SystemExit(f"not found: {f}")
    out = Path(args.out)
    gens = out / "generations"
    gens.mkdir(parents=True, exist_ok=True)

    questions = load_questions(args.questions_file)
    ids = [q["id"] for q in questions]
    if not ids or len(set(ids)) != len(ids):
        raise SystemExit(f"no questions, or duplicate question ids, in {args.questions_file}")
    expected_counts = {qid: args.n_per_question for qid in ids}
    expected_rows = args.n_per_question * len(ids)
    q_sha = sha256_file(args.questions_file)
    log(f"{len(ids)} questions from {args.questions_file}; {expected_rows} rows per cell")

    from transformers import AutoConfig

    cfg = _text_cfg(AutoConfig.from_pretrained(args.adapter if args.full_ft else args.base))
    nl, hidden = int(cfg.num_hidden_layers), int(cfg.hidden_size)
    depths = compute_depths(args.layers, nl)
    log(f"n_layers={nl} hidden={hidden}; depths " + ", ".join(f"{f:g}->{L}" for f, L in depths))

    directions, act_norm, file_meta = load_directions(args.directions_file, args.seed)
    dir_sha = sha256_file(args.directions_file)
    problems = preflight(directions, act_norm, depths, nl, hidden, args.conditions)
    if file_meta.get("adapter") and file_meta["adapter"] != args.adapter:
        problems.append(f"the directions file was built for {file_meta['adapter']!r}, not {args.adapter!r}")
    for p in problems:
        log(f"REFUSED {p}")
    if problems:
        raise SystemExit(2)

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    model, tok = load_fine_tune(args)
    if n_layers(model) != nl or hidden_size(model) != hidden:
        raise SystemExit(f"loaded model has n_layers={n_layers(model)} hidden={hidden_size(model)}, "
                         f"config said {nl}/{hidden}")
    log(f"loaded {type(model).__name__}; chat_kwargs={tok._persona_chat_kwargs}")

    check_run_key(out, {
        "base": args.base, "adapter": args.adapter, "adapter_subfolder": args.adapter_subfolder,
        "full_ft": bool(args.full_ft), "questions_sha256": q_sha, "n_questions": len(ids),
        "n_per_question": args.n_per_question, "max_new_tokens": args.max_new_tokens, "seed": args.seed,
        "positions": list(args.positions), "depths": [L for _f, L in depths], "batch_size": args.batch_size,
        "directions_sha256": dir_sha, "act_norm_at_depths": {str(L): float(act_norm[L]) for _f, L in depths},
        "dtype": str(dtype), "device_type": device,
    })
    for stale in ("DONE", "FAILED"):
        (out / stale).unlink(missing_ok=True)

    layers = sorted({L for _f, L in depths})
    meta = {
        "timestamp_utc": now_iso(), "base": args.base, "adapter": args.adapter,
        "adapter_subfolder": args.adapter_subfolder, "full_ft": bool(args.full_ft), "n_layers": nl,
        "hidden": hidden, "depths": {f"{f:g}": L for f, L in depths}, "positions": list(args.positions),
        "alphas": list(args.alphas), "conditions": list(args.conditions), "normalize": "actfrac",
        "seed": args.seed, "n_per_question": args.n_per_question, "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size, "questions_file": str(args.questions_file), "questions_sha256": q_sha,
        "n_questions": len(ids), "directions_file": str(args.directions_file), "directions_sha256": dir_sha,
        "activation_norm_by_layer": {L: float(act_norm[L]) for L in layers},
        "norms_by_direction_by_layer": {k: {L: float(v[L].norm()) for L in layers} for k, v in directions.items()},
        "env": env_info(device, dtype), "argv": sys.argv[1:] if argv is None else list(argv),
    }
    write_atomic(out / "directions.pt",
                 lambda p: torch.save({**{k: v.cpu() for k, v in directions.items()}, "meta": meta}, p))
    write_atomic(out / "META.json", lambda p: p.write_text(json.dumps(meta, indent=2, default=str)))

    cells = [("baseline", None, None, None, None)] if "baseline" in args.conditions else []
    cells += [(c, f, L, pos, a) for c in args.conditions if c != "baseline"
              for f, L in depths for pos in args.positions for a in args.alphas]
    include_pos = len(args.positions) > 1
    n_done = n_skip = 0
    failed = []
    for cond, f, L, position, alpha in cells:
        stem = cell_name(cond, L, alpha, position, include_pos)
        path, err = gens / f"{stem}.jsonl", gens / f"{stem}.error.txt"
        if path.exists():
            ok, why = cell_is_complete(path, expected_counts, cond, L, alpha)
            if ok:
                n_skip += 1
                err.unlink(missing_ok=True)
                log(f"SKIP {stem} (complete: {why})")
                continue
            log(f"REGEN {stem}: {why}")
        t_cell = time.time()
        try:
            interv = (None if cond == "baseline"
                      else Intervention(model, [make_edit(cond, directions, L, alpha, position, act_norm)]))
            df = run_em_generation(model, tok, questions, n_per_question=args.n_per_question,
                                   max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                                   intervention=interv, seed=args.seed)
            if len(df) != expected_rows:
                raise RuntimeError(f"generated {len(df)} rows, expected {expected_rows}")
            save_cell(df, path, condition=cond, layer=L, depth_frac=f, alpha=alpha, position=position,
                      seed=args.seed)
            err.unlink(missing_ok=True)
            n_done += 1
            log(f"cell {stem}: {len(df)} answers in {time.time() - t_cell:.1f}s")
        except Exception:
            failed.append(stem)
            err.write_text(traceback.format_exc())
            log(f"cell {stem} FAILED (traceback in {err.name})")
            release_memory()

    summary = f"{now_iso()} ran={n_done} skipped={n_skip} failed={len(failed)} cells={len(cells)}"
    if failed:
        (out / "FAILED").write_text(f"failed {summary}\n" + "".join(f"{s}\n" for s in failed))
        log(f"FAILED {summary}: {failed}")
        return 3
    (out / "DONE").write_text(f"done {summary}\n")
    log(f"DONE {summary}")
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except SystemExit as e:
        if isinstance(e.code, str):
            log(f"REFUSED: {e.code}")
            rc = 2
        else:
            rc = 0 if e.code is None else e.code
    sys.exit(rc)
