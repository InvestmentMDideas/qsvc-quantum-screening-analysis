"""Validate the exact transfer-matrix kernel against the dense PennyLane state-vector kernel.

For each n in --n-list:
  - Load existing scaled PCA features at that n if present under the artifact root.
  - If absent, fit PCA on training embeddings only, transform val/test, and scale to [-pi, pi].
  - Sample N unique features (capped to keep dense state memory manageable).
  - Generate dense state vectors and compute the dense kernel.
  - Compute the transfer kernel on the same features.
  - Compare elementwise and on --pairs random pairs.
  - Compare a small (block_size x block_size) block to dense for the full-kernel acceptance.

Outputs (under --out):
  transfer_validation_summary.json
  transfer_validation_pairs.csv
  transfer_validation_block_errors.csv

Acceptance criterion (complex128):
  max pairwise absolute error <= 1e-8 across all sampled pairs at every n in {8, 10, 12, 16}.

This script never overwrites kernels under artifacts/titan_run_*/kernels/. All outputs
are written under --out.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

from qsvc_pipeline.config import QuantumConfig
from qsvc_pipeline.quantum.feature_map import generate_states
from qsvc_pipeline.quantum.kernel import gram_from_states
from qsvc_pipeline.quantum.transfer_kernel import (
    TransferKernelConfig,
    build_train_transfer_kernel,
    transfer_kernel_value,
)

PASS_TOLERANCE = {"complex128": 1e-8, "complex64": 1e-4}


@dataclass
class FeaturesAtN:
    """Scaled PCA features for a given n_components."""
    n: int
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    source: str  # "loaded" or "fit"


def _load_scaled_features(artifact_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    feat_dir = artifact_root / "features"
    paths = [feat_dir / f"{split}_reduced_scaled.npy" for split in ("train", "validation", "test")]
    if all(p.exists() for p in paths):
        return tuple(np.load(p) for p in paths)  # type: ignore[return-value]
    return None


def _load_raw_embeddings(artifact_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    emb_dir = artifact_root / "embeddings"
    return (
        np.load(emb_dir / "train.npy"),
        np.load(emb_dir / "validation.npy"),
        np.load(emb_dir / "test.npy"),
    )


def _load_config_yaml(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def features_at_n(
    n: int,
    artifact_root: Path,
    raw_train: np.ndarray,
    raw_val: np.ndarray,
    raw_test: np.ndarray,
    scaler_range: tuple[float, float],
    seed: int,
) -> FeaturesAtN:
    """Return scaled features at PCA dimension n.

    If artifact_root's persisted features already match n, reuse them. Otherwise fit a
    fresh PCA on the training embeddings only and scale with the training-set scaler.
    """
    loaded = _load_scaled_features(artifact_root)
    if loaded is not None:
        train_x, val_x, test_x = loaded
        if train_x.shape[1] == n:
            return FeaturesAtN(n=n, train=train_x, val=val_x, test=test_x, source="loaded")
    # Fit fresh
    pca = PCA(n_components=n, random_state=seed)
    train_red = pca.fit_transform(raw_train)
    val_red = pca.transform(raw_val)
    test_red = pca.transform(raw_test)
    scaler = MinMaxScaler(feature_range=scaler_range)
    scaler.fit(train_red)
    return FeaturesAtN(
        n=n,
        train=scaler.transform(train_red).astype(np.float64),
        val=scaler.transform(val_red).astype(np.float64),
        test=scaler.transform(test_red).astype(np.float64),
        source="fit",
    )


def _build_dense_kernel(X: np.ndarray, alpha: float, n: int) -> np.ndarray:
    qcfg = QuantumConfig(
        n_qubits=n,
        reps=1,
        entanglement="linear",
        backend="lightning.qubit",
        state_dtype="complex128",
        kernel_method="statevector",
        block_size=64,
        correction="none",
        jitter_floor=1e-8,
        clip_kernel_values=False,
        interaction="centered_product",
        interaction_alpha=alpha,
    )
    states = generate_states(X, qcfg)
    K = gram_from_states(states, block_size=64, clip_values=False)
    return K


def validate_n(
    n: int,
    features: FeaturesAtN,
    alpha: float,
    sample_size: int,
    n_pairs: int,
    block_size: int,
    dtype: str,
    seed: int,
    pairs_writer: csv.DictWriter,
    block_writer: csv.DictWriter,
) -> dict:
    """Run the full validation pipeline for a single n."""
    print(f"\n=== n={n} (features source: {features.source}) ===")
    rng = np.random.default_rng(seed + n)
    # Use the training-set features as the validation pool (the kernel that matters).
    pool = features.train
    pool_size = pool.shape[0]
    take = min(sample_size, pool_size)
    idx = rng.choice(pool_size, size=take, replace=False)
    X_sub = np.ascontiguousarray(pool[idx])
    print(f"  sampled {take} rows from train pool of {pool_size}")

    tcfg = TransferKernelConfig(
        n_qubits=n,
        alpha=alpha,
        interaction="centered_product",
        dtype=dtype,
        topology="linear",
        reps=1,
    )

    t0 = time.time()
    K_transfer = build_train_transfer_kernel(X_sub, tcfg, block_size=block_size, clip_values=False)
    transfer_secs = time.time() - t0
    print(f"  transfer kernel built in {transfer_secs:.2f}s")

    t0 = time.time()
    K_dense = _build_dense_kernel(X_sub, alpha=alpha, n=n)
    dense_secs = time.time() - t0
    print(f"  dense kernel  built in {dense_secs:.2f}s")

    abs_diff = np.abs(K_transfer - K_dense)
    max_abs = float(abs_diff.max())
    mean_abs = float(abs_diff.mean())
    median_abs = float(np.median(abs_diff))
    p95_abs = float(np.percentile(abs_diff, 95))
    p99_abs = float(np.percentile(abs_diff, 99))

    # Pair samples
    n_take = min(n_pairs, take * take)
    pair_i = rng.integers(0, take, size=n_take)
    pair_j = rng.integers(0, take, size=n_take)
    pair_errors = []
    for k, (i, j) in enumerate(zip(pair_i, pair_j)):
        d = float(K_dense[i, j])
        t = float(K_transfer[i, j])
        err = abs(d - t)
        pair_errors.append(err)
        pairs_writer.writerow(
            {
                "n": n,
                "pair_idx": k,
                "i": int(i),
                "j": int(j),
                "dense_value": d,
                "transfer_value": t,
                "abs_error": err,
            }
        )
    pair_max = float(max(pair_errors))
    pair_mean = float(np.mean(pair_errors))

    # Block-level errors (block_size x block_size) for the per-block accountability
    block_errors: list[dict] = []
    for i0 in range(0, take, block_size):
        i1 = min(i0 + block_size, take)
        for j0 in range(0, take, block_size):
            j1 = min(j0 + block_size, take)
            sub = abs_diff[i0:i1, j0:j1]
            row = {
                "n": n,
                "block_i": i0,
                "block_j": j0,
                "rows": int(i1 - i0),
                "cols": int(j1 - j0),
                "max_abs_err": float(sub.max()),
                "mean_abs_err": float(sub.mean()),
            }
            block_errors.append(row)
            block_writer.writerow(row)

    tolerance = PASS_TOLERANCE[dtype]
    passed = max_abs <= tolerance
    status = "PASS" if passed else "FAIL"
    print(
        f"  {status}: max_abs={max_abs:.3e}  mean_abs={mean_abs:.3e}  median={median_abs:.3e}  "
        f"p95={p95_abs:.3e}  p99={p99_abs:.3e}"
    )
    print(
        f"  pair sample: n_pairs={n_take}  max_abs={pair_max:.3e}  mean_abs={pair_mean:.3e}"
    )

    return {
        "n": n,
        "alpha": alpha,
        "dtype": dtype,
        "sample_size": int(take),
        "n_pairs": int(n_take),
        "block_size": int(block_size),
        "tolerance": tolerance,
        "passed": passed,
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
        "median_abs_err": median_abs,
        "p95_abs_err": p95_abs,
        "p99_abs_err": p99_abs,
        "pair_max_abs_err": pair_max,
        "pair_mean_abs_err": pair_mean,
        "transfer_kernel_seconds": transfer_secs,
        "dense_kernel_seconds": dense_secs,
        "features_source": features.source,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True,
                        help="Existing pipeline run dir (must contain embeddings/ and ideally features/)")
    parser.add_argument("--out", type=Path, default=Path("artifacts/transfer_validation"))
    parser.add_argument("--n-list", type=int, nargs="+", default=[8, 10, 12, 16])
    parser.add_argument("--alpha", type=float, default=0.30)
    parser.add_argument("--pairs", type=int, default=500)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--dtype", choices=["complex128", "complex64"], default="complex128")
    parser.add_argument("--sample-size", type=int, default=300,
                        help="Number of unique training rows to use for the dense reference kernel. "
                             "Dense state memory at n=16 is ~1 MB/row, so 300 -> ~300 MB.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Loading config from {args.config}")
    cfg = _load_config_yaml(args.config)
    scaler_range = tuple(cfg.get("compression", {}).get("scaler_range", [-np.pi, np.pi]))
    seed = int(cfg.get("project", {}).get("seed", args.seed))

    print(f"Loading raw embeddings from {args.artifact_root}/embeddings")
    raw_train, raw_val, raw_test = _load_raw_embeddings(args.artifact_root)
    print(f"  shapes: train{raw_train.shape}, val{raw_val.shape}, test{raw_test.shape}")
    print(f"Scaler range: {scaler_range}")
    print(f"Seed: {seed}")
    print(f"n_list: {args.n_list}")

    pairs_path = args.out / "transfer_validation_pairs.csv"
    block_path = args.out / "transfer_validation_block_errors.csv"
    summary_path = args.out / "transfer_validation_summary.json"

    with open(pairs_path, "w", newline="", encoding="utf-8") as pairs_fh, \
         open(block_path, "w", newline="", encoding="utf-8") as block_fh:
        pairs_writer = csv.DictWriter(
            pairs_fh,
            fieldnames=["n", "pair_idx", "i", "j", "dense_value", "transfer_value", "abs_error"],
        )
        pairs_writer.writeheader()
        block_writer = csv.DictWriter(
            block_fh,
            fieldnames=["n", "block_i", "block_j", "rows", "cols", "max_abs_err", "mean_abs_err"],
        )
        block_writer.writeheader()

        per_n_results = []
        for n in args.n_list:
            feats = features_at_n(
                n=n,
                artifact_root=args.artifact_root,
                raw_train=raw_train,
                raw_val=raw_val,
                raw_test=raw_test,
                scaler_range=scaler_range,
                seed=seed,
            )
            per_n_results.append(
                validate_n(
                    n=n,
                    features=feats,
                    alpha=args.alpha,
                    sample_size=args.sample_size,
                    n_pairs=args.pairs,
                    block_size=args.block_size,
                    dtype=args.dtype,
                    seed=seed,
                    pairs_writer=pairs_writer,
                    block_writer=block_writer,
                )
            )

    summary = {
        "config_path": str(args.config),
        "artifact_root": str(args.artifact_root),
        "n_list": list(args.n_list),
        "alpha": args.alpha,
        "dtype": args.dtype,
        "pairs": args.pairs,
        "sample_size": args.sample_size,
        "block_size": args.block_size,
        "seed": seed,
        "scaler_range": list(scaler_range),
        "tolerance": PASS_TOLERANCE[args.dtype],
        "per_n": per_n_results,
        "all_passed": bool(all(r["passed"] for r in per_n_results)),
    }
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n" + "=" * 80)
    print(f"Wrote {summary_path}")
    print(f"Wrote {pairs_path}")
    print(f"Wrote {block_path}")
    print()
    print(f"{'n':>4s}  {'src':<8s}  {'max_abs':<12s}  {'mean_abs':<12s}  {'pair_max':<12s}  {'transfer_s':<10s}  {'dense_s':<10s}  status")
    for r in per_n_results:
        print(
            f"{r['n']:>4d}  {r['features_source']:<8s}  "
            f"{r['max_abs_err']:<12.3e}  {r['mean_abs_err']:<12.3e}  {r['pair_max_abs_err']:<12.3e}  "
            f"{r['transfer_kernel_seconds']:<10.2f}  {r['dense_kernel_seconds']:<10.2f}  "
            f"{'PASS' if r['passed'] else 'FAIL'}"
        )
    print()
    print(f"OVERALL: {'PASS' if summary['all_passed'] else 'FAIL'}  (tolerance = {summary['tolerance']:.0e})")


if __name__ == "__main__":
    main()
