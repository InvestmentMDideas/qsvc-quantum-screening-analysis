#!/usr/bin/env bash
set -euo pipefail
python -m pip install -e .
qsvc train --config configs/toy.yaml
