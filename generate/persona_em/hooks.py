"""Steering hooks: additive activation steering through forward hooks.

In:  a loaded model and a list of edits (layer, vector, coefficient, positions)
Out: the model's forward passes, edited while the context manager is open

An edit at layer L (hidden_states index, L >= 1) hooks the output of model.layers[L-1] and applies
h <- h + coeff * vector. With positions="last" only the final position of each forward pass changes:
with KV-cached generation that is the last prompt token at prefill, then every generated token.

hidden_states[n_layers] carries the final norm while the hook on the last block sees the pre-norm
stream, so steer layers stay inside 1..n_layers-1.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Edit:
    layer: int                 # hidden_states index (>= 1)
    vector: torch.Tensor       # (hidden,)
    coeff: float               # signed multiplier on the vector
    positions: str = "last"    # "last" | "all"

    def __post_init__(self):
        if self.layer < 1:
            raise ValueError("layer must be >= 1 (hidden_states convention)")
        if self.positions not in {"all", "last"}:
            raise ValueError("positions must be 'all' or 'last'")


def random_axis(like: torch.Tensor, seed: int) -> torch.Tensor:
    """A seeded Gaussian direction of the same shape, unit norm in every row."""
    g = torch.Generator().manual_seed(int(seed))
    r = torch.randn(like.shape, generator=g, dtype=torch.float32)
    return r / (r.norm(dim=-1, keepdim=True) + 1e-8)


def decoder_layers(model):
    """The decoder block list: model.layers for *ForCausalLM, model.language_model.layers for Gemma-3.

    The block count must equal the config's, so a wrong match (a vision tower) raises.
    """
    from .models import n_layers

    for path in ("model.layers", "model.model.layers", "language_model.layers",
                 "model.language_model.layers"):
        cur = model
        for part in path.split("."):
            cur = getattr(cur, part, None)
            if cur is None:
                break
        if cur is not None and hasattr(cur, "__getitem__"):
            if len(cur) != n_layers(model):
                raise ValueError(f"{path} has {len(cur)} layers, config says {n_layers(model)}")
            return cur
    raise ValueError("could not locate decoder layer list on model")


class Intervention:
    """Context manager that applies a list of Edits during every forward pass."""

    def __init__(self, model, edits: list[Edit]):
        from .models import n_layers

        self.model = model
        self._handles = []
        p = next(model.parameters())
        self.by_layer: dict[int, list[Edit]] = {}
        for e in edits:
            vec = torch.as_tensor(e.vector, dtype=p.dtype, device=p.device)
            if vec.ndim != 1:
                raise ValueError("edit vector must be 1-D")
            self.by_layer.setdefault(e.layer, []).append(
                Edit(layer=e.layer, vector=vec, coeff=e.coeff, positions=e.positions))
        for layer in self.by_layer:
            if layer > n_layers(model):
                raise ValueError(f"layer {layer} > num_hidden_layers {n_layers(model)}")

    def _apply(self, h: torch.Tensor, layer: int) -> torch.Tensor:
        for e in self.by_layer[layer]:
            v = e.vector.to(h.device)
            if e.positions == "last":
                h = h.clone()
                h[:, -1:, :] = h[:, -1:, :] + e.coeff * v
            else:
                h = h + e.coeff * v
        return h

    def _make_hook(self, layer: int):
        def hook(module, ins, out):
            if torch.is_tensor(out):
                return self._apply(out, layer)
            if isinstance(out, (tuple, list)) and torch.is_tensor(out[0]):
                return (self._apply(out[0], layer), *out[1:])
            return out
        return hook

    def __enter__(self):
        layers = decoder_layers(self.model)
        for layer in self.by_layer:
            self._handles.append(layers[layer - 1].register_forward_hook(self._make_hook(layer)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
