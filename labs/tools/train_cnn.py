"""Build-time only: train the small Fashion-MNIST CNN and export it as ONNX.

Learners never run this. The result is committed as shared/models/cnn-fp32.onnx and its sha256 is
pinned in pins.json, because the weights can differ on another CPU or torch version.

Run from the labs folder, in a throwaway environment (the lab's locked environment has no training
framework):

  uv run --no-project --python 3.12 --with torch==2.9.1 --with onnx==1.24.0 --with numpy==2.5.5 \
      python -I tools/train_cnn.py .cache/fashion-mnist shared/models/cnn-fp32.onnx

Architecture: Conv(1 to 16, 3x3) ReLU MaxPool, Conv(16 to 32, 3x3) ReLU MaxPool, Flatten,
Linear(1568 to 128) ReLU, Linear(128 to 10). Input `image` float32 [batch, 1, 28, 28] = pixel / 255,
output `logits`. Adam 1e-3, batch 128, 4 epochs, seed 451, deterministic, one thread, opset 17.
"""

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SEED, EPOCHS, BATCH = 451, 4, 128
DATA_MODULE = Path(__file__).resolve().parents[1] / "shared" / "data" / "fashion_mnist.py"


def load_data_module():
    spec = importlib.util.spec_from_file_location("fashion_mnist", DATA_MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv):
    if len(argv) != 2:
        print("usage: train_cnn.py <data folder> <output .onnx>", file=sys.stderr)
        return 2
    data_dir, out = argv
    fm = load_data_module()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    images, labels = fm.load(data_dir, "train")
    x = torch.from_numpy(images.astype(np.float32) / 255.0)
    y = torch.from_numpy(labels.astype(np.int64))
    model = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10))
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    order = torch.Generator().manual_seed(SEED)
    start = time.time()
    for epoch in range(EPOCHS):
        permutation = torch.randperm(len(x), generator=order)
        for i in range(0, len(x), BATCH):
            batch = permutation[i:i + BATCH]
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
        print(f"epoch {epoch}  last batch loss {loss.item():.4f}  {time.time() - start:.1f} s")

    model.eval()
    test_images, test_labels = fm.load(data_dir, "test")
    with torch.no_grad():
        predicted = model(torch.from_numpy(test_images.astype(np.float32) / 255.0)).argmax(1).numpy()
    print(f"test accuracy {(predicted == test_labels).mean():.4f}  "
          f"parameters {sum(p.numel() for p in model.parameters())}")
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), out, input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17,
                      dynamo=False)
    print(f"wrote {out}  torch {torch.__version__}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
