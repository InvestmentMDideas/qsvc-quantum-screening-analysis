from __future__ import annotations

import argparse
import json
from pathlib import Path

from qsvc_pipeline.config import load_config
from qsvc_pipeline.pipeline import infer_texts, train_pipeline


def _print_json(payload) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def command_train(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    report = train_pipeline(config)
    _print_json(report)


def command_infer(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    texts: list[str] = []
    if args.text:
        texts.extend(args.text)
    if args.file:
        texts.extend(Path(args.file).read_text(encoding="utf-8").splitlines())
    if not texts:
        raise SystemExit("Provide at least one --text value or a --file containing one abstract per line.")
    predictions = infer_texts(config, texts)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.output, index=False)
    else:
        print(predictions.to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qsvc",
        description="Hybrid transformer + quantum-kernel Support Vector Classifier pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Run the full train-validation-test pipeline.")
    train.add_argument("--config", required=True, help="Path to YAML configuration.")
    train.set_defaults(func=command_train)

    infer = subparsers.add_parser("infer", help="Run inference using completed artifacts.")
    infer.add_argument("--config", required=True, help="Path to YAML configuration used for training.")
    infer.add_argument("--text", action="append", help="One abstract. Can be repeated.")
    infer.add_argument("--file", help="Path containing one abstract per line.")
    infer.add_argument("--output", help="Optional CSV output path.")
    infer.set_defaults(func=command_infer)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
