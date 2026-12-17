"""The weight-update cosines of generate/weight_bridge/pairs.py on tiny random adapters and checkpoints.

Every quantity is checked against the update formed explicitly: scale * B A for a LoRA, W_tuned - W_base
for a full fine-tune. No download and no model.
"""
import importlib.util
import json
import math

import pytest

pytest.importorskip("safetensors", reason="needs the generate extra: pip install -e '.[generate]'")
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from breaking_character import paths  # noqa: E402

SHAPES = {"model.layers.0.self_attn.q_proj": (6, 5), "model.layers.0.mlp.down_proj": (5, 7),
          "model.layers.1.self_attn.q_proj": (6, 5)}


def pairs_module():
    spec = importlib.util.spec_from_file_location("pairs", paths.REPO / "generate" / "weight_bridge" / "pairs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = pairs_module()


def write_adapter(folder, seed, rank, alpha, rslora, modules=SHAPES, prefix="base_model.model."):
    """A LoRA adapter on disk; returns its explicit updates scale * B A."""
    g = torch.Generator().manual_seed(seed)
    tensors, updates = {}, {}
    scale = alpha / (math.sqrt(rank) if rslora else rank)
    for name, (out_dim, in_dim) in modules.items():
        a, b = torch.randn(rank, in_dim, generator=g), torch.randn(out_dim, rank, generator=g)
        tensors[f"{prefix}{name}.lora_A.weight"], tensors[f"{prefix}{name}.lora_B.weight"] = a, b
        updates[name] = scale * (b.double() @ a.double())
    folder.mkdir(parents=True)
    save_file(tensors, folder / "adapter_model.safetensors")
    (folder / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": alpha, "use_rslora": rslora}))
    return P.LoraUpdate(folder), updates


def frob_cos(x, y, keys):
    dot = sum(float((x[k] * y[k]).sum()) for k in keys)
    return dot / math.sqrt(sum(float((x[k] ** 2).sum()) for k in keys) * sum(float((y[k] ** 2).sum()) for k in keys))


def test_inner_product_identity_matches_the_explicit_update(tmp_path):
    u, du = write_adapter(tmp_path / "u", 0, rank=3, alpha=6, rslora=True)
    v, dv = write_adapter(tmp_path / "v", 1, rank=2, alpha=4, rslora=False)
    for m in SHAPES:
        assert P.inner(u, v, m) == pytest.approx(float((du[m] * dv[m]).sum()), rel=1e-10)
        assert P.inner(u, u, m) == pytest.approx(float((du[m] ** 2).sum()), rel=1e-10)
    cos_w, shared = P.weight_cosine(u, v)
    assert shared == len(SHAPES)
    assert cos_w == pytest.approx(frob_cos(du, dv, SHAPES), rel=1e-10)


def test_scale_rule(tmp_path):
    plain, _ = write_adapter(tmp_path / "plain", 0, rank=4, alpha=8, rslora=False)
    rs, _ = write_adapter(tmp_path / "rs", 0, rank=4, alpha=8, rslora=True)
    assert plain.scale == 2.0 and rs.scale == 4.0
    assert plain.config() == (4, 8, 0) and rs.config() == (4, 8, 1)
    m = next(iter(SHAPES))
    assert P.inner(rs, rs, m) == pytest.approx(4 * P.inner(plain, plain, m))


def test_shared_matrices_and_decoder_names(tmp_path):
    """Only matrices both adapters change count; 'model.language_model.' names the same matrices as 'model.'."""
    u, du = write_adapter(tmp_path / "u", 0, rank=2, alpha=2, rslora=False)
    renamed = {k.replace("model.", "model.language_model.", 1): s for k, s in list(SHAPES.items())[:2]}
    v, dv = write_adapter(tmp_path / "v", 1, rank=2, alpha=2, rslora=False, modules=renamed)
    keys = list(SHAPES)[:2]
    cos_w, shared = P.weight_cosine(u, v)
    assert shared == 2
    dv = {P.module_name(k + ".weight"): x for k, x in dv.items()}
    assert cos_w == pytest.approx(frob_cos(du, dv, keys), rel=1e-10)


def test_principal_cosine_of_rank_one_adapters(tmp_path):
    """For rank 1 the column space is the line of b, so the principal cosine is |cos(b1, b2)|."""
    one = {"model.layers.0.mlp.down_proj": (5, 7)}
    u, _ = write_adapter(tmp_path / "u", 0, rank=1, alpha=4, rslora=True, modules=one)
    v, _ = write_adapter(tmp_path / "v", 1, rank=1, alpha=4, rslora=True, modules=one)
    b1, b2 = u.factors["model.layers.0.mlp.down_proj"][0][:, 0], v.factors["model.layers.0.mlp.down_proj"][0][:, 0]
    assert P.principal_cosine(u, v) == pytest.approx(abs(float(b1 @ b2 / (b1.norm() * b2.norm()))), rel=1e-10)
    assert P.principal_cosine(u, u) == pytest.approx(1.0)


def write_checkpoint(path, weights):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k + ".weight": w.contiguous() for k, w in weights.items()}, path)
    return [path]


def test_full_fine_tune_path(tmp_path):
    g = torch.Generator().manual_seed(3)
    base = {m: torch.randn(*s, generator=g) for m, s in SHAPES.items()}
    base["model.norm"] = torch.ones(5)
    tuned = dict(base)
    changed = list(SHAPES)[:2]
    for m in changed:
        tuned[m] = base[m] + 0.1 * torch.randn(*SHAPES[m], generator=g)
    base_files = write_checkpoint(tmp_path / "base" / "model.safetensors", base)
    full = P.FullUpdate(write_checkpoint(tmp_path / "tuned" / "model.safetensors", tuned), base_files)
    assert full.keys() == set(changed) and full.config() == (0, 0, 0)
    d_full = {m: (tuned[m] - base[m]).double() for m in changed}

    lora, d_lora = write_adapter(tmp_path / "lora", 5, rank=2, alpha=4, rslora=True)
    cos_w, shared = P.weight_cosine(full, lora)
    assert shared == 2
    assert cos_w == pytest.approx(frob_cos(d_full, d_lora, changed), rel=1e-6)
    assert P.weight_cosine(lora, full)[0] == pytest.approx(cos_w, rel=1e-12)
    assert P.principal_cosine(full, lora) is None

    tuned2 = dict(base)
    tuned2[changed[0]] = base[changed[0]] - 0.2 * torch.randn(*SHAPES[changed[0]], generator=g)
    full2 = P.FullUpdate(write_checkpoint(tmp_path / "tuned2" / "model.safetensors", tuned2), base_files)
    d_full2 = {changed[0]: (tuned2[changed[0]] - base[changed[0]]).double()}
    cos_w, shared = P.weight_cosine(full, full2)
    assert shared == 1
    assert cos_w == pytest.approx(frob_cos(d_full, d_full2, changed[:1]), rel=1e-6)
