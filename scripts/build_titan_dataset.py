"""Build a balanced QSVC input CSV from TITAN clean_val_set.csv.

Subsamples to a tractable size for quantum-kernel SVC (kernel is O(M^2 * 2^N)).
Output schema matches what configs/titan.yaml expects: id, abstract, label.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build(
    source_csv: Path,
    output_csv: Path,
    n_per_class: int,
    seed: int,
) -> None:
    print(f"Reading {source_csv}")
    df = pd.read_csv(source_csv)
    print(f"Loaded {len(df):,} rows. Columns: {df.columns.tolist()}")

    # Keep only clean binary labels (drop 0.5 / unsure).
    df = df.dropna(subset=["Abstract_clean", "label"])
    df = df[df["label"].isin([0.0, 1.0])].copy()
    df["label"] = df["label"].astype(int)
    print(f"After dropping non-binary labels: {len(df):,} rows")
    print(f"  positive (label=1): {(df['label'] == 1).sum():,}")
    print(f"  negative (label=0): {(df['label'] == 0).sum():,}")

    # Build the input text: Title + Abstract_clean
    df["title_safe"] = df["Title"].fillna("").astype(str).str.strip()
    df["abstract_text"] = (df["title_safe"] + ". " + df["Abstract_clean"].astype(str)).str.strip()
    df = df[df["abstract_text"].str.len() > 50].copy()
    print(f"After dropping short texts: {len(df):,} rows")

    rng_state = seed
    positives = df[df["label"] == 1].sample(
        n=min(n_per_class, (df["label"] == 1).sum()),
        random_state=rng_state,
    )
    negatives = df[df["label"] == 0].sample(
        n=min(n_per_class, (df["label"] == 0).sum()),
        random_state=rng_state + 1,
    )
    out = pd.concat([positives, negatives], ignore_index=True).sample(frac=1.0, random_state=rng_state + 2).reset_index(drop=True)

    # Build final schema: id, abstract, label
    out = pd.DataFrame({
        "id": [f"T{i:06d}" for i in range(len(out))],
        "abstract": out["abstract_text"].values,
        "label": out["label"].values,
    })

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    print(f"Wrote {len(out):,} rows to {output_csv}")
    print(f"  positive: {(out['label'] == 1).sum():,}")
    print(f"  negative: {(out['label'] == 0).sum():,}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Path to the source clean_val_set.csv (licensed TITAN data; not included).")
    parser.add_argument("--output", type=Path, default=Path("data/raw/titan_balanced.csv"),
                        help="Destination CSV (default: data/raw/titan_balanced.csv).")
    parser.add_argument("--per-class", type=int, default=1000, help="Samples per class (1=positive, 0=negative).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build(args.source, args.output, args.per_class, args.seed)


if __name__ == "__main__":
    main()
