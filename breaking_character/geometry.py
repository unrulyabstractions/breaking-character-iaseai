"""Persona clouds, the default axis and the six readings (Sections 2 and 3 of the paper).

A persona cloud is one mean residual-stream vector per role. A family's cast is the set of roles that
every model of the family holds. Every reading compares a fine-tune's cloud with its baseline's cloud
over that cast, at one depth of the network.

The axis v of Eq. 1 is built from the default role's vector, the model prompted with no role. The main
text calls it the assistant axis, after Lu et al. (2026); Appendix F and Table 10 call it the default
axis, to tell it apart from the axis built from the assistant role's vector. This code calls v the
default axis everywhere, and the variant the assistant axis (scripts/62_axis.py).
"""
import functools
import math

import numpy as np

from . import paths, registry

ASSISTANT = "assistant"
DEFAULT = "default"
DEPTH_FRACTION = {"10%": 0.10, "25%": 0.25, "50%": 0.50, "70%": 0.70, "90%": 0.90}


# ----------------------------------------------------------------------------------- loading

def _tensor(path):
    """A stored role vector or axis as float32, shape (layers, hidden)."""
    import torch
    obj = torch.load(path, map_location="cpu", weights_only=False)
    tensor = obj["vector"] if isinstance(obj, dict) and "vector" in obj else obj
    return tensor.float().numpy()


def depth_rows(n_layers):
    """The row of each depth in a stored tensor of n_layers rows.

    Row i is the residual stream after decoder layer i, counted from 0: the extraction hooks each
    decoder layer's output, so there is no row for the embeddings and n_layers is the model's number
    of layers (28 for Qwen2.5-7B, 48 for Qwen2.5-14B). A depth f maps to row round(f * (n_layers - 1)),
    with Python's round, which takes a tie to the even row. For these models every tie (the 50% depth
    of every family, e.g. 13.5 for Qwen2.5-7B) rounds up: the persona layer is row 14 of 28, 16 of 32,
    20 of 40, 24 of 48 and 32 of 64.
    """
    return {depth: round(frac * (n_layers - 1)) for depth, frac in DEPTH_FRACTION.items()}


def roles(model):
    """The roles a model holds a vector for."""
    names = sorted(p.stem for p in (model.dir / "vectors").glob("*.pt"))
    if not names:
        raise FileNotFoundError(f"no role vectors under {model.dir}; run scripts/00_fetch_data.py")
    return names


def precise_vectors(model, depth=registry.PERSONA_DEPTH):
    """{role: vector} of the roles a model has under vectors_f32/, at one depth, as float64.

    These are role vectors re-extracted with float32 means (generate/clouds/precise_vectors.py). Only the
    models of Gemma-3-12B have them, for five or six roles. Empty for a model without the folder.
    """
    out = {}
    for path in sorted((model.dir / "vectors_f32").glob("*.pt")):
        tensor = _tensor(path)
        out[path.stem] = tensor[depth_rows(len(tensor))[depth]].astype(np.float64)
    return out


@functools.cache
def cast(family):
    """The family's cast: the roles held by the baseline and by every fine-tune of the family."""
    members = [registry.baseline(family)] + registry.fine_tunes(family)
    return sorted(set.intersection(*(set(roles(m)) for m in members)))


class Cloud:
    """One model's role vectors over its family's cast, at the five exported depths."""

    def __init__(self, model, names, vectors, axis):
        self.model, self.names = model, list(names)
        self._vectors, self._axis = vectors, axis      # (depths, roles, hidden), (depths, hidden)

    def at(self, depth=registry.PERSONA_DEPTH):
        """The (roles, hidden) vectors at one depth, as float64."""
        return self._vectors[registry.DEPTHS.index(depth)].astype(np.float64)

    def axis(self, depth=registry.PERSONA_DEPTH):
        """The model's own default axis v (Eq. 1) at one depth, as the dataset stores it in axis.pt: the
        default vector minus the mean of every other stored role vector, stored in bfloat16."""
        return self._axis[registry.DEPTHS.index(depth)].astype(np.float64)


def _sources(model, names):
    """What a cached cloud was read from: the model's directory in the mirror, then the name, size and
    modification time of axis.pt and of each role's vector file."""
    files = [model.dir / "axis.pt"] + [model.dir / "vectors" / f"{name}.pt" for name in names]
    stamps = [f"{f.relative_to(model.dir)}\t{s.st_size}\t{s.st_mtime_ns}" for f in files for s in [f.stat()]]
    return np.array([str(model.dir.resolve())] + stamps)


@functools.cache
def cloud(family, organism=registry.BASELINE):
    """Load one model's cloud. The first call reads the role vectors and caches them as one .npz.

    The cache is used only when it was read from the same files: the same mirror directory and, for
    every source file, the same size and modification time. Otherwise the cloud is read again.
    """
    model = registry.get(family, organism)
    names = cast(family)
    sources = _sources(model, names)
    cache = paths.CACHE / "clouds" / f"{model.hub.replace('/', '__')}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as stored:
            if "sources" in stored and np.array_equal(stored["sources"], sources):
                return Cloud(model, names, stored["vectors"], stored["axis"])
    axis = _tensor(model.dir / "axis.pt")
    rows = [depth_rows(len(axis))[d] for d in registry.DEPTHS]
    vectors = np.stack([_tensor(model.dir / "vectors" / f"{name}.pt")[rows] for name in names], axis=1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp")
    with open(temporary, "wb") as fh:
        np.savez(fh, vectors=vectors, axis=axis[rows], names=np.array(names), sources=sources)
    temporary.replace(cache)
    return Cloud(model, names, vectors, axis[rows])


def whole_cloud(model, depth=registry.PERSONA_DEPTH):
    """(names, vectors) of every role a model stores, not only its family's cast, at one depth.
    vectors is (roles, hidden), as float64."""
    names = roles(model)
    rows = []
    for name in names:
        tensor = _tensor(model.dir / "vectors" / f"{name}.pt")
        rows.append(tensor[depth_rows(len(tensor))[depth]])
    return names, np.stack(rows).astype(np.float64)


def default_axis(family, depth=registry.PERSONA_DEPTH):
    """The baseline's default axis v (Eq. 1), which the main text calls the assistant axis."""
    return cloud(family).axis(depth)


def exact_axes(family, depth=registry.PERSONA_DEPTH):
    """(default axis, assistant axis) of the baseline, recomputed from its stored vectors in float64.

    Each is one role's vector minus the mean of every stored role but the default. The stored axis.pt is
    the same default axis in bfloat16 (see scripts/64_axis_precision.py).
    """
    names, X = whole_cloud(registry.baseline(family), depth)
    others = X[[i for i, r in enumerate(names) if r != DEFAULT]].mean(axis=0)
    return X[names.index(DEFAULT)] - others, X[names.index(ASSISTANT)] - others


@functools.cache
def evil_roles(family):
    """The family's evil roles (Table 3), from data/evil_roles.csv."""
    import csv
    with open(paths.DATA / "evil_roles.csv") as fh:
        return [r["role"] for r in csv.DictReader(fh) if r["family"] == family]


# ----------------------------------------------------------------------------------- readings

def knn_size(n):
    """k = floor((n - 1) / 4 + 1/2), the neighbourhood size of the kNN retention."""
    return int(math.floor((n - 1) / 4 + 0.5))


def nearest(X, k):
    """The k nearest roles of every role (Euclidean, the role itself excluded), as index sets."""
    sq = (X ** 2).sum(axis=1)
    dist = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0)
    np.fill_diagonal(dist, np.inf)
    return [set(row.tolist()) for row in np.argsort(dist, axis=1, kind="stable")[:, :k]]


def drifts(base, tuned, axis):
    """Per-role quantities of a persona space transformation, with v-hat the unit default axis.

    shift     s_r = r_r^O - r_r^B, the drift of each role (Eq. 6)
    length    ||s_r||
    cosine    a_r = cos(s_r, v-hat) (Eq. 6)
    along     p_r = <s_r, v-hat>, the drift along the axis
    position  x_r = <r_r^B, v-hat>, the role's baseline position on the axis
    """
    unit = axis / np.linalg.norm(axis)
    shift = tuned - base
    length = np.linalg.norm(shift, axis=1)
    along = shift @ unit
    return dict(shift=shift, length=length, along=along, cosine=along / length, position=base @ unit)


def readings(base, tuned, axis, names, evil):
    """The six readings of one fine-tune, plus the mean drift length.

    assistant_shift_deviation  xi_A     = a_A - median_r a_r                    (Eq. 7)
    assistant_evil_slip        delta_A  = a_A - mean_{r in E} a_r               (Eq. 8)
    orientation_distortion     theta    = sd_r a_r                              (Eq. 9)
    radial_distortion          lambda   = sd_r ||s_r|| / mean_r ||s_r||         (Eq. 10)
    axial_contraction          zeta     = -cov_r(x_r, p_r) / var_r x_r          (Eq. 11)
    knn_retention              eta      = (1/nk) sum_r |N_k^B(r) & N_k^O(r)|    (Eq. 12)
    drift_size                 mean_r ||s_r||, the mean drift length

    base, tuned: (roles, hidden) vectors of the baseline and the fine-tune over the same cast.
    axis: the baseline's default axis v (Eq. 1). names: the cast. evil: the evil roles E.
    Every statistic runs over the whole cast, the assistant and the default included. The standard
    deviations use n - 1.
    """
    d = drifts(base, tuned, axis)
    a, x, p, length = d["cosine"], d["position"], d["along"], d["length"]
    assistant = names.index(ASSISTANT)
    evil_index = [names.index(role) for role in evil]
    n, k = len(names), knn_size(len(names))
    before, after = nearest(base, k), nearest(tuned, k)
    centred = x - x.mean()
    return dict(
        assistant_shift_deviation=float(a[assistant] - np.median(a)),
        assistant_evil_slip=float(a[assistant] - a[evil_index].mean()),
        orientation_distortion=float(a.std(ddof=1)),
        radial_distortion=float(length.std(ddof=1) / length.mean()),
        axial_contraction=float(-(centred * (p - p.mean())).sum() / (centred ** 2).sum()),
        knn_retention=float(sum(len(before[i] & after[i]) for i in range(n)) / (n * k)),
        drift_size=float(length.mean()))


READINGS = ["assistant_shift_deviation", "assistant_evil_slip", "orientation_distortion",
            "radial_distortion", "axial_contraction", "knn_retention"]


@functools.cache
def per_role(family, organism, depth=registry.PERSONA_DEPTH):
    """The per-role quantities the readings are built from, for one fine-tune at one depth: each role's
    cosine, along-axis drift, drift length, baseline position and share of kept neighbours, and the
    indices of the assistant and of the evil roles."""
    base, tuned = cloud(family), cloud(family, organism)
    names = base.names
    d = drifts(base.at(depth), tuned.at(depth), base.axis(depth))
    k = knn_size(len(names))
    before, after = nearest(base.at(depth), k), nearest(tuned.at(depth), k)
    kept = np.array([len(before[i] & after[i]) / k for i in range(len(names))])
    evil = sorted(names.index(role) for role in evil_roles(family))
    return dict(cosine=d["cosine"], along=d["along"], length=d["length"], position=d["position"],
                kept=kept, assistant=names.index(ASSISTANT), evil=np.array(evil))


def model_readings(family, organism, depth=registry.PERSONA_DEPTH):
    """The readings of one fine-tune against its family's baseline at one depth."""
    base, tuned = cloud(family), cloud(family, organism)
    return readings(base.at(depth), tuned.at(depth), base.axis(depth), base.names, evil_roles(family))
