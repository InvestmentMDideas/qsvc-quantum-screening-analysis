from __future__ import annotations

import logging
from pathlib import Path


def configure_logging(artifact_dir: Path | None = None, verbose: bool = True) -> None:
    level = logging.INFO if verbose else logging.WARNING
    handlers: list[logging.Handler] = [logging.StreamHandler()]

    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(artifact_dir / "run.log", encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )
