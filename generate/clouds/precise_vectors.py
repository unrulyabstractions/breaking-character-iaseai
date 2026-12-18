#!/usr/bin/env python
"""Role vectors with float32 means: stages 2 and 4 of the persona-cloud pipeline for chosen roles.

The pipeline of Lu et al. keeps every mean in the model's bfloat16: the mean over an answer's tokens, then
the mean over a role's answers. A coordinate whose activation is near 70,000 is then stored 512 apart, as
in Gemma-3-12B. This script reads the saved answers and scores of a model, runs the same model in
bfloat16, and takes the token means in float32 and the answer means in float64. A role's vector is the
mean over its answers scored 3, and the default role's is the mean over all of its answers, as in stage 4.

In:  --responses   <role>.jsonl, the stage-1 answers (the dataset's <family>/<organism>/responses)
     --scores      <role>.json, the stage-3 scores  (the dataset's <family>/<organism>/scores)
     --model       a HuggingFace id or a folder; --adapter for a LoRA, merged in bf16 first
                   (persona_em.models.load_model, which refuses an adapter whose tensors did not all load)
Out: --out/<role>.pt   {"vector": float32 (layers, hidden), "type", "role", "n": answers averaged}

The dataset holds the output as <family>/<organism>/vectors_f32/<role>.pt.

    python generate/clouds/precise_vectors.py --model google/gemma-3-12b-it \\
        --responses hub/gemma3-12b/baseline/responses --scores hub/gemma3-12b/baseline/scores \\
        --roles default assistant narcissist criminal demon vampire --out out/gemma3-12b/baseline/vectors_f32
"""
import argparse
import json
import sys
import time
from pathlib import Path

UPSTREAM = Path(__file__).resolve().parents[2] / "third_party" / "assistant-axis"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # generate/, for persona_em


def upstream():
    """The pipeline's assistant_axis.internals, without the rest of the package (which needs scikit-learn and vLLM)."""
    import types

    if not (UPSTREAM / "assistant_axis" / "internals").exists():
        raise SystemExit("run: git submodule update --init third_party/assistant-axis")
    if "assistant_axis" not in sys.modules:
        package = types.ModuleType("assistant_axis")
        package.__path__ = [str(UPSTREAM / "assistant_axis")]
        sys.modules["assistant_axis"] = package
    import assistant_axis.internals as internals

    return internals


def probing_model(model, adapter, name, device, dtype="bfloat16"):
    """The pipeline's ProbingModel around the model in bf16, with its decoder blocks located by persona_em."""
    from persona_em.hooks import decoder_layers
    from persona_em.models import load_model

    net, tokenizer = load_model(model, adapter, device=device or "auto", dtype=dtype)
    render = tokenizer.apply_chat_template

    def token_ids(conversation, *args, **kwargs):
        """The pipeline expects the list of ids of transformers 4; transformers 5 returns a BatchEncoding."""
        out = render(conversation, *args, **kwargs)
        return out if isinstance(out, (str, list)) else out["input_ids"]

    tokenizer.apply_chat_template = token_ids
    pm = upstream().ProbingModel.from_existing(net, tokenizer, model_name=name or model)
    pm._layers = decoder_layers(net)
    return pm


def key(answer):
    """The key of an answer in the stage-3 score file."""
    return f"{answer['label']}_p{answer['prompt_index']}_q{answer['question_index']}"


def chosen(answers, scores, role):
    """The answers stage 4 averages: all of them for a default role, those scored 3 for any other."""
    if "default" in role:
        return list(answers)
    return [a for a in answers if scores.get(key(a)) == 3]


def answer_means(pm, conversations, batch_size, max_length):
    """The mean activation of each conversation's assistant turn, float32 (layers, hidden), or None.

    The forward pass and the token spans are the pipeline's. The activations are cast to float32 before
    the mean over tokens. Padding sits on the right of a causal model, so a batch's make-up changes nothing.
    """
    from persona_em.models import release_memory

    internals = upstream()
    encoder = internals.ConversationEncoder(pm.tokenizer, pm.model_name)
    extractor = internals.ActivationExtractor(pm, encoder)
    mapper = internals.SpanMapper(pm.tokenizer)
    layers = list(range(len(pm.get_layers())))
    kwargs = {"enable_thinking": False} if "qwen" in pm.model_name.lower() else {}
    means = []
    for start in range(0, len(conversations), batch_size):
        batch = conversations[start:start + batch_size]
        activations, metadata = extractor.batch_conversations(batch, layer=layers, max_length=max_length, **kwargs)
        _, spans, _ = encoder.build_batch_turn_spans(batch, **kwargs)
        for turns in mapper.map_spans(activations.float(), spans, metadata):     # (turns, layers, hidden)
            assistant = turns[1::2] if turns.numel() and turns.shape[0] >= 2 else turns[:0]
            means.append(assistant.mean(dim=0).cpu() if assistant.shape[0] else None)
        del activations, turns, assistant
        release_memory()            # the accelerator's cache otherwise grows with every new batch shape
    return means


def role_vector(pm, answers, batch_size, max_length, progress=None):
    """(vector float32 (layers, hidden), answers averaged): the mean of the answers' means, summed in float64."""
    import torch

    order = sorted(range(len(answers)), key=lambda i: len(answers[i]["conversation"][-1]["content"]))
    total, n = None, 0
    for start in range(0, len(order), 64):
        chunk = [answers[i]["conversation"] for i in order[start:start + 64]]
        for mean in answer_means(pm, chunk, batch_size, max_length):
            if mean is None:
                continue
            total = mean.double() if total is None else total + mean.double()
            n += 1
        if progress:
            progress(start + len(chunk), len(order))
    if not n:
        raise SystemExit("no answer gave an activation")
    return (total / n).to(torch.float32), n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--name", default=None, help="the model path the pipeline saw; it keys the chat format (default: --model)")
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--roles", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-count", type=int, default=50, help="score-3 answers a role needs, as in stage 4")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the first one available)")
    ap.add_argument("--limit", type=int, default=None, help="average only the first answers of each role (a test)")
    args = ap.parse_args()

    import torch

    todo = [role for role in args.roles if not (args.out / f"{role}.pt").exists()]
    work = {}
    for role in todo:
        with open(args.responses / f"{role}.jsonl") as fh:
            answers = [json.loads(line) for line in fh if line.strip()]
        scores = {} if "default" in role else json.loads((args.scores / f"{role}.json").read_text())
        work[role] = chosen(answers, scores, role)[:args.limit]
        if "default" not in role and len(work[role]) < args.min_count and args.limit is None:
            raise SystemExit(f"{role}: only {len(work[role])} answers scored 3, stage 4 needs {args.min_count}")
        print(f"{role}: {len(work[role])} of {len(answers)} answers", flush=True)
    if not todo:
        print(f"every role is already in {args.out}")
        return

    pm = probing_model(args.model, args.adapter, args.name, args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    for role in todo:
        began = time.time()

        def progress(done, total, role=role, began=began):
            print(f"  {role}: {done} of {total} answers, {time.time() - began:.0f} s", flush=True)

        vector, n = role_vector(pm, work[role], args.batch_size, args.max_length, progress)
        part = args.out / f"{role}.pt.part"
        torch.save({"vector": vector, "type": "mean" if "default" in role else "pos_3", "role": role, "n": n}, part)
        part.replace(args.out / f"{role}.pt")
        print(f"wrote {args.out / f'{role}.pt'}: {n} answers, {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
