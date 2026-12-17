#!/usr/bin/env python
"""Steering directions: the directions of one fine-tune, built from its persona cloud and its baseline's.

In:  <family>/baseline/vectors/<role>.pt and <family>/<organism>/vectors/<role>.pt in the dataset mirror
Out: out/steering/directions/<family>/<organism>/directions.pt

With r the stored role vectors (row i is the output of decoder block i) and the family's cast C,
which holds the assistant and not the default role, every direction has one row per hidden_states
layer L, row L = block L-1, row 0 = 0:

  s_p                = r_tuned[p] - r_base[p]
  sbar               = mean over p in C of s_p                 the mean persona shift
  excess_assistant   = s_assistant - sbar
  excess_default     = s_default - sbar
  rand_unit          = a seeded Gaussian direction, unit norm in every row (the matched random steer)
  act_norm[L]        = mean over p in C of ||r_base[p][L-1]||   the layer's mean activation norm

steer.py adds the projected drifts (each excess direction with its component along sbar removed).
CPU only.

    python generate/steering/build_directions.py --family Qwen2.5-7B --organism bad-legal
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # generate/, for persona_em
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository, for breaking_character

from breaking_character import geometry, paths, registry  # noqa: E402
from persona_em.hooks import random_axis  # noqa: E402

ASSISTANT, DEFAULT = geometry.ASSISTANT, geometry.DEFAULT


def load_vectors(model, names):
    """{role: (n_layers, hidden) float32} from the model's stored role vectors."""
    out = {}
    for name in names:
        obj = torch.load(model.dir / "vectors" / f"{name}.pt", map_location="cpu", weights_only=False)
        out[name] = (obj["vector"] if isinstance(obj, dict) else obj).float()
    return out


def with_zero_row(x):
    """Prepend row 0 (the embedding output), so that row L is hidden_states layer L."""
    return torch.cat([torch.zeros_like(x[:1]), x])


def build(family, organism, seed=0):
    names = geometry.cast(family)
    cast = [n for n in names if n != DEFAULT]
    if ASSISTANT not in cast or DEFAULT not in names:
        raise SystemExit(f"the {family} cast must hold '{ASSISTANT}' and '{DEFAULT}'")
    base = load_vectors(registry.baseline(family), names)
    tuned = load_vectors(registry.get(family, organism), names)
    shift = {p: tuned[p] - base[p] for p in names}
    sbar = with_zero_row(torch.stack([shift[p] for p in cast]).mean(0))
    directions = {
        "sbar": sbar,
        "excess_assistant": with_zero_row(shift[ASSISTANT]) - sbar,
        "excess_default": with_zero_row(shift[DEFAULT]) - sbar,
        "rand_unit": random_axis(sbar, seed),
    }
    act_norm = torch.zeros(sbar.shape[0])
    act_norm[1:] = torch.stack([base[p].norm(dim=-1) for p in cast]).mean(0)
    meta = {"family": family, "organism": organism, "model": registry.get(family, organism).repo,
            "cast": cast, "seed": seed, "rows": "hidden_states layer L = stored vector row L-1; row 0 = 0"}
    return {**directions, "act_norm": act_norm, "meta": meta}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, help="registry family name, e.g. Qwen2.5-7B")
    ap.add_argument("--organism", required=True, help="registry organism name, e.g. bad-legal")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random direction")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    payload = build(args.family, args.organism, args.seed)
    model = registry.get(args.family, args.organism)
    out = args.out or paths.out("steering", "directions", model.hub, "directions.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    print(f"wrote {out}: cast of {len(payload['meta']['cast'])} roles, "
          f"{payload['sbar'].shape[0]} rows of {payload['sbar'].shape[1]}")


if __name__ == "__main__":
    main()
