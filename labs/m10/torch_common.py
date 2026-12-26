"""Helpers the two torch-side scripts share: the CNN, its weights, the Fashion-MNIST images and a state-dict hash.

Runs inside the torch environment (`.cache/torchao-0.18.0`), which has torch, torchao and numpy and nothing else.
The test images are read here; the test labels never are (the kit's `qk measure quality --runs` reads them).
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

LABS = Path(__file__).resolve().parents[1]
WEIGHTS = LABS / "m10" / "supplied" / "cnn-fp32.npz"
CACHE = LABS / ".cache" / "fashion-mnist"


def fashion_mnist():
    spec = importlib.util.spec_from_file_location("fashion_mnist", LABS / "shared" / "data" / "fashion_mnist.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_cnn():
    """The course CNN as an nn.Sequential: layers 0 and 3 are convolutions, 7 and 9 are the linear layers."""
    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1),
                         nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(1568, 128), nn.ReLU(),
                         nn.Linear(128, 10))


def pretrained():
    """The CNN with the weights `shared/models/cnn_weights.py` wrote from cnn-fp32.onnx."""
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"{WEIGHTS} is missing: run bash m10/setup.sh first")
    with np.load(WEIGHTS) as found:
        state = {k: torch.from_numpy(found[k].copy()) for k in found.files if k != "meta"}
    model = build_cnn()
    model.load_state_dict(state)
    return model


def state_sha256(model):
    """sha256 of every tensor of a float model's state dict, in key order (names, then raw float32 bytes)."""
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().astype(np.float32).tobytes())
    return h.hexdigest()


def train_images():
    fm = fashion_mnist()
    images, labels = fm.load(CACHE, "train")
    return (torch.from_numpy(images.astype(np.float32) / 255.0), torch.from_numpy(labels.astype(np.int64)))


def test_images():
    """The 10,000 test images as float32 in 0..1, and the sha256 of the pinned file they were read from."""
    fm = fashion_mnist()
    images, _ = fm.load(CACHE, "test")                  # the labels that come back are dropped here, unread
    sha = hashlib.sha256((CACHE / "t10k-images-idx3-ubyte.gz").read_bytes()).hexdigest()
    return torch.from_numpy(images.astype(np.float32) / 255.0), sha


@torch.no_grad()
def predict(model, images, batch=2000):
    model.eval()
    return torch.cat([model(images[i:i + batch]).argmax(1) for i in range(0, len(images), batch)]).to(torch.int8).numpy()


def load_recipe(path):
    spec = importlib.util.spec_from_file_location("recipe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def versions():
    import torchao
    return {"torch": torch.__version__.split("+")[0], "torchao": torchao.__version__.split("+")[0],
            "engine": torch.backends.quantized.engine}
