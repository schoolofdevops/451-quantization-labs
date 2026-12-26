"""Store an index of document vectors as 8-bit codes with one scale.

usage: python m6/starter/compress_index.py <float index .npz> <out .npz>
"""

import argparse
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    args = parser.parse_args()

    index = np.load(args.source)
    vectors = index["vectors"]                  # one row per document, 384 values each, float32

    scale = float(np.abs(vectors).max()) / 127  # one scale for the whole index
    zero_point = 0
    codes = np.round(vectors / scale).astype(np.int64).astype(np.uint8)

    np.savez(args.output, codes=codes, scale=np.float32(scale), zero_point=np.int32(zero_point), ids=index["ids"])
    print(f"index: {len(vectors)} documents, {vectors.size} values")
    print(f"codes: {codes.nbytes} bytes, smallest {codes.min()}, largest {codes.max()}, scale {scale:.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
