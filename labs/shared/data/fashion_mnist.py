"""Fashion-MNIST, fetched at the pinned commit, checked by sha256 and cached in labs/.cache/fashion-mnist/.

Usage (from the labs folder):
  uv run python shared/data/fashion_mnist.py fetch
  uv run python shared/data/fashion_mnist.py calibration <folder> [--footwear]
  uv run python shared/data/fashion_mnist.py tuning <folder>

`fetch` downloads the four files when they are not already in the cache and checks every one. A file
that is in the cache and correct is never downloaded again, so the lab runs offline after the first
setup. Exit codes: 0 done, 2 could not do it.

The images are stored as uint8 [n, 1, 28, 28]. The model takes float32 pixel / 255.
"""

import gzip
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

LABS = Path(__file__).resolve().parents[2]
CACHE = LABS / ".cache" / "fashion-mnist"
SEED = 451
CLASSES = ["t-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag",
           "ankle-boot"]
FOOTWEAR = [CLASSES.index(name) for name in ("sandal", "sneaker", "ankle-boot")]
PER_CLASS = 20
TUNING_SEED = 453                              # the tuning draw has its own seed, so it never repeats the calibration draw
TUNING_PER_CLASS = 200
DARKEN = np.float32(0.5)                       # the returns-desk camera: every pixel at half brightness

FILES = {
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}
BASE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/{revision}/data/fashion/{name}"


class DataError(Exception):
    """The data could not be fetched or read (exit code 2)."""


def revision():
    pins = json.loads((LABS / "pins.json").read_text())
    return pins["datasets"]["fashion-mnist"]["revision"]


def url(name):
    return BASE.format(revision=revision(), name=name)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _download(source, target):
    with urllib.request.urlopen(source, timeout=60) as response, open(target, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)


def fetch(cache=CACHE, files=FILES, download=_download, say=print):
    """Make sure every file is in `cache` with the right sha256. Returns how many were downloaded."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    for name, expected in files.items():
        target = cache / name
        if target.is_file() and _sha256(target) == expected:
            continue
        say(f"downloading {name}")
        partial = cache / (name + ".part")
        try:
            download(url(name), partial)
        except OSError as e:
            partial.unlink(missing_ok=True)
            raise DataError(f"could not download {name} ({e}); connect to the network once, or place the "
                            f"file in {cache} by hand") from e
        if _sha256(partial) != expected:
            partial.unlink(missing_ok=True)
            raise DataError(f"{name} does not match its pinned sha256 (expected {expected}); it was not kept")
        partial.replace(target)
        downloaded += 1
    return downloaded


def load(cache, split):
    """(images uint8 [n, 1, 28, 28], labels uint8 [n]) for 'train' or 'test'."""
    if split not in ("train", "test"):
        raise DataError(f"split must be 'train' or 'test', got '{split}'")
    prefix = "train" if split == "train" else "t10k"
    try:
        with gzip.open(Path(cache) / f"{prefix}-images-idx3-ubyte.gz") as f:
            images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 1, 28, 28)
        with gzip.open(Path(cache) / f"{prefix}-labels-idx1-ubyte.gz") as f:
            labels = np.frombuffer(f.read(), np.uint8, offset=8)
    except FileNotFoundError as e:
        raise DataError(f"{Path(e.filename).name} is not in {cache}: run the module's setup first") from e
    return images, labels


def calibration_indices(labels, selection):
    """Positions in the training split. 'balanced' and 'narrow' share them: 20 images per class.

    One generator seeded 451, one draw without replacement per class in class order, then sorted.
    'footwear' draws 66 each from sandal, sneaker and ankle-boot (198 images).
    """
    if selection in ("balanced", "narrow"):
        classes, per_class = range(10), PER_CLASS
    elif selection == "footwear":
        classes, per_class = FOOTWEAR, 200 // len(FOOTWEAR)
    else:
        raise DataError(f"unknown calibration selection '{selection}' (balanced, narrow or footwear)")
    rng = np.random.default_rng(SEED)
    chosen = []
    for c in classes:
        chosen += list(rng.choice(np.flatnonzero(labels == c), per_class, replace=False))
    return np.array(sorted(chosen))


def tuning_indices(labels, per_class=TUNING_PER_CLASS):
    """{class: positions in the training split, in draw order}: images used to investigate a regression.

    None of them is a balanced calibration image and none comes from the test split. One generator seeded 453,
    one draw without replacement per class in class order. The first n of a class are a valid smaller set.
    """
    taken = set(calibration_indices(labels, "balanced").tolist())
    rng = np.random.default_rng(TUNING_SEED)
    drawn = {}
    for c in range(len(CLASSES)):
        pool = np.array([i for i in np.flatnonzero(labels == c) if i not in taken])
        if len(pool) < per_class:
            raise DataError(f"class {CLASSES[c]} has {len(pool)} training images left after calibration; "
                            f"{per_class} are needed")
        drawn[c] = rng.choice(pool, per_class, replace=False)
    return drawn


def tuning_set(cache, per_class=TUNING_PER_CLASS):
    """(images uint8 [n, 1, 28, 28], labels) of the tuning set: the first `per_class` of each class, by position."""
    if per_class < 1 or per_class > TUNING_PER_CLASS:
        raise DataError(f"per_class must be between 1 and {TUNING_PER_CLASS}, got {per_class}")
    images, labels = load(cache, "train")
    drawn = tuning_indices(labels, TUNING_PER_CLASS)
    chosen = np.sort(np.concatenate([v[:per_class] for v in drawn.values()]))
    return images[chosen], labels[chosen]


def calibration_from(images, labels, selection):
    """float32 [n, 1, 28, 28] in 0 to 1. 'narrow' is the balanced set at half brightness."""
    pixels = images[calibration_indices(labels, selection)].astype(np.float32) / np.float32(255)
    return pixels * DARKEN if selection == "narrow" else pixels


def calibration_set(cache, selection):
    images, labels = load(cache, "train")
    return calibration_from(images, labels, selection)


def save_whole(path, write):
    """Write a file under a temporary name, then give it its real name in one step.

    A second process that is reading the old file keeps reading the old file, complete.
    """
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            write(f)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv):
    usage = "usage: fashion_mnist.py fetch | calibration <folder> [--footwear] | tuning <folder>"
    try:
        if argv[:1] == ["fetch"] and len(argv) == 1:
            n = fetch()
            print(f"data: {len(FILES)} files in .cache/fashion-mnist ({n} downloaded)")
        elif argv[:1] == ["calibration"] and len(argv) in (2, 3) and argv[2:] in ([], ["--footwear"]):
            folder = Path(argv[1])
            folder.mkdir(parents=True, exist_ok=True)
            names = ["balanced", "narrow"] + (["footwear"] if argv[2:] else [])
            for selection in names:
                calib = calibration_set(CACHE, selection)
                save_whole(folder / f"calib-{selection}.npy", lambda f: np.save(f, calib))
                print(f"data: calib-{selection}.npy  {len(calib)} images, largest value {calib.max():.2f}")
        elif argv[:1] == ["tuning"] and len(argv) == 2:
            folder = Path(argv[1])
            folder.mkdir(parents=True, exist_ok=True)
            images, labels = tuning_set(CACHE)
            save_whole(folder / "tuning.npz", lambda f: np.savez(f, images=images, labels=labels))
            print(f"data: tuning.npz  {len(images)} training images, {len(images) // len(CLASSES)} per class, "
                  "none used for calibration")
        else:
            print(usage, file=sys.stderr)
            return 2
    except DataError as e:
        print(f"fashion_mnist: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
