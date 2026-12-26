import gzip
import hashlib
import importlib.util
import struct
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "shared" / "data" / "fashion_mnist.py"


@pytest.fixture
def fm():
    spec = importlib.util.spec_from_file_location("fashion_mnist", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _images(n):
    rng = np.random.default_rng(1)
    return rng.integers(0, 256, size=(n, 28, 28), dtype=np.uint8)


def _write_split(folder, prefix, images, labels):
    img = struct.pack(">IIII", 2051, len(images), 28, 28) + images.tobytes()
    lab = struct.pack(">II", 2049, len(labels)) + labels.tobytes()
    (folder / f"{prefix}-images-idx3-ubyte.gz").write_bytes(gzip.compress(img))
    (folder / f"{prefix}-labels-idx1-ubyte.gz").write_bytes(gzip.compress(lab))


@pytest.fixture
def cache(tmp_path):
    """A cache folder holding a tiny dataset in the real file format: 1000 train and 20 test images."""
    folder = tmp_path / "cache"
    folder.mkdir()
    _write_split(folder, "train", _images(1000), np.repeat(np.arange(10, dtype=np.uint8), 100))
    _write_split(folder, "t10k", _images(20), np.tile(np.arange(10, dtype=np.uint8), 2))
    return folder


def test_classes_are_the_ten_fashion_labels(fm):
    assert fm.CLASSES == ["t-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker",
                          "bag", "ankle-boot"]


def test_load_returns_uint8_images_and_labels(fm, cache):
    x, y = fm.load(cache, "train")
    assert x.dtype == np.uint8 and x.shape == (1000, 1, 28, 28)
    assert y.dtype == np.uint8 and y.shape == (1000,)
    xt, yt = fm.load(cache, "test")
    assert xt.shape == (20, 1, 28, 28) and yt.shape == (20,)


def test_load_names_a_missing_file_and_the_fix(fm, tmp_path):
    with pytest.raises(fm.DataError, match="setup"):
        fm.load(tmp_path, "train")


def test_load_refuses_an_unknown_split(fm, cache):
    with pytest.raises(fm.DataError, match="split"):
        fm.load(cache, "validation")


def test_balanced_set_has_twenty_per_class_in_float_0_to_1(fm, cache):
    x, y = fm.load(cache, "train")
    calib = fm.calibration_from(x, y, "balanced")
    assert calib.dtype == np.float32 and calib.shape == (200, 1, 28, 28)
    assert 0.0 <= calib.min() and calib.max() <= 1.0


def test_balanced_set_is_deterministic_and_sorted_by_position(fm, cache):
    x, y = fm.load(cache, "train")
    idx = fm.calibration_indices(y, "balanced")
    assert list(idx) == sorted(idx)
    assert np.array_equal(idx, fm.calibration_indices(y, "balanced"))
    assert [int((y[idx] == c).sum()) for c in range(10)] == [20] * 10
    # one generator seeded 451, one draw per class in class order
    rng = np.random.default_rng(451)
    expected = sorted(i for c in range(10) for i in rng.choice(np.flatnonzero(y == c), 20, replace=False))
    assert list(idx) == expected


def test_narrow_set_is_the_balanced_set_at_half_brightness(fm, cache):
    x, y = fm.load(cache, "train")
    balanced = fm.calibration_from(x, y, "balanced")
    narrow = fm.calibration_from(x, y, "narrow")
    assert np.array_equal(narrow, balanced * np.float32(0.5))
    assert narrow.max() <= 0.5


def test_footwear_set_holds_only_sandal_sneaker_and_boot(fm, cache):
    x, y = fm.load(cache, "train")
    idx = fm.calibration_indices(y, "footwear")
    assert set(y[idx].tolist()) == {5, 7, 9}
    assert len(idx) == 198


def test_unknown_selection_is_refused(fm, cache):
    x, y = fm.load(cache, "train")
    with pytest.raises(fm.DataError, match="selection"):
        fm.calibration_from(x, y, "everything")


def test_fetch_downloads_checks_and_skips_what_is_present(fm, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_split(source, "train", _images(10), np.zeros(10, dtype=np.uint8))
    _write_split(source, "t10k", _images(5), np.zeros(5, dtype=np.uint8))
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
    cache = tmp_path / "cache"
    fetched = []

    def get(url, target):
        fetched.append(Path(url).name)
        Path(target).write_bytes((source / Path(url).name).read_bytes())

    messages = []
    fm.fetch(cache, files=files, download=get, say=messages.append)
    assert sorted(fetched) == sorted(files)
    fetched.clear()
    fm.fetch(cache, files=files, download=get, say=messages.append)
    assert fetched == []                                   # everything was already there and correct


def test_fetch_refuses_a_file_whose_hash_differs(fm, tmp_path):
    files = {"train-images-idx3-ubyte.gz": "0" * 64}

    def get(url, target):
        Path(target).write_bytes(b"not the dataset")

    with pytest.raises(fm.DataError, match="sha256"):
        fm.fetch(tmp_path / "cache", files=files, download=get, say=lambda m: None)
    assert not (tmp_path / "cache" / "train-images-idx3-ubyte.gz").exists()   # a bad file is not kept


def test_fetch_replaces_a_corrupt_cached_file(fm, tmp_path):
    good = b"the real bytes"
    files = {"a.gz": hashlib.sha256(good).hexdigest()}
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "a.gz").write_bytes(b"truncated")

    def get(url, target):
        Path(target).write_bytes(good)

    fm.fetch(cache, files=files, download=get, say=lambda m: None)
    assert (cache / "a.gz").read_bytes() == good


def test_fetch_offline_names_the_manual_fix(fm, tmp_path):
    def get(url, target):
        raise OSError("no network")

    with pytest.raises(fm.DataError, match="place"):
        fm.fetch(tmp_path / "cache", files={"a.gz": "0" * 64}, download=get, say=lambda m: None)


def test_url_uses_the_pinned_revision(fm):
    pins = __import__("json").loads((SCRIPT.parents[2] / "pins.json").read_text())
    assert pins["datasets"]["fashion-mnist"]["revision"] in fm.url("train-images-idx3-ubyte.gz")


def test_a_supplied_file_is_replaced_whole_so_a_reader_never_sees_half_of_it(fm, tmp_path):
    """Two setup runs can overlap (two terminals, or a check runner started twice)."""
    target = tmp_path / "calib-balanced.npy"
    old = np.zeros((4, 2), dtype=np.float32)
    np.save(target, old)
    before = target.stat().st_ino
    with open(target, "rb") as reader:               # a second process is in the middle of reading
        fm.save_whole(target, lambda f: np.save(f, np.ones((4, 2), dtype=np.float32)))
        assert np.array_equal(np.load(reader), old)   # the open reader still gets the complete old file
    assert target.stat().st_ino != before             # the new file took the name in one step
    assert np.array_equal(np.load(target), np.ones((4, 2), dtype=np.float32))
    assert [p.name for p in tmp_path.iterdir()] == ["calib-balanced.npy"]   # no temporary file left behind
