#!/usr/bin/env python
"""Create synthetic embeddings for isolated kernel/SVM experiments.

This helper is useful when transformer downloads are unavailable but the quantum and SVM
parts of the pipeline need to be smoke tested. It does not replace the full pipeline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="artifacts/synthetic_embeddings")
    parser.add_argument("--n-samples", type=int, default=80)
    parser.add_argument("--embedding-dim", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    labels = rng.integers(0, 2, size=args.n_samples)
    embeddings = rng.normal(size=(args.n_samples, args.embedding_dim)).astype(np.float32)
    embeddings[labels == 1, :8] += 0.75

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", embeddings)
    np.save(out / "labels.npy", labels)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
