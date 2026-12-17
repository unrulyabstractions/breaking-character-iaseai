"""The cloud cache is reused only while its source files are unchanged."""
import os
import types

import numpy as np
import pytest

from breaking_character import geometry, paths, registry

torch = pytest.importorskip("torch")
LAYERS, HIDDEN = 11, 4
NAMES = ["assistant", "default", "pirate"]


def mirror(root, offset):
    """A model directory with an axis and three role vectors, every value shifted by offset."""
    (root / "vectors").mkdir(parents=True)
    torch.save(torch.full((LAYERS, HIDDEN), offset), root / "axis.pt")
    for i, name in enumerate(NAMES):
        torch.save(torch.full((LAYERS, HIDDEN), offset + i + 1.0), root / "vectors" / f"{name}.pt")
    return root


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """geometry.cloud pointed at a model that lives in whichever mirror `use` names."""
    monkeypatch.setattr(paths, "CACHE", tmp_path / "out" / "cache")
    monkeypatch.setattr(geometry, "cast", lambda family: NAMES)
    model = types.SimpleNamespace(hub="fam/baseline", dir=None)
    monkeypatch.setattr(registry, "get", lambda family, organism: model)

    def use(directory):
        model.dir = directory
        geometry.cloud.cache_clear()
        return geometry.cloud("fam").at()[:, 0]

    yield tmp_path, use
    geometry.cloud.cache_clear()


def test_another_mirror_is_read_again(fake):
    tmp, use = fake
    assert use(mirror(tmp / "a", 0.0)).tolist() == [1.0, 2.0, 3.0]
    assert use(mirror(tmp / "b", 10.0)).tolist() == [11.0, 12.0, 13.0]


def test_a_changed_file_is_read_again(fake):
    tmp, use = fake
    root = mirror(tmp / "a", 0.0)
    use(root)
    torch.save(torch.full((LAYERS, HIDDEN), 7.0), root / "vectors" / "pirate.pt")
    stamp = (root / "vectors" / "pirate.pt").stat()
    os.utime(root / "vectors" / "pirate.pt", ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 10**9))
    assert use(root).tolist() == [1.0, 2.0, 7.0]


def test_an_unchanged_mirror_reuses_the_cache(fake, monkeypatch):
    tmp, use = fake
    root = mirror(tmp / "a", 0.0)
    use(root)
    monkeypatch.setattr(geometry, "_tensor", lambda path: pytest.fail(f"read {path} again"))
    assert use(root).tolist() == [1.0, 2.0, 3.0]
    cached = np.load(paths.CACHE / "clouds" / "fam__baseline.npz")
    assert cached["sources"][0] == str(root.resolve())
