# QSVC Quantum Screening Analysis

This repository contains the reproducibility code and summary artifacts for the manuscript:

**Exact Transfer-Matrix Evaluation Reveals Operating-Point Limits and Opportunities for Fidelity Quantum Kernels in Biomedical Abstract Screening**

The project evaluates fidelity Quantum Support Vector Classification (QSVC) for biomedical abstract screening using PubMedBERT embeddings compressed by principal component analysis (PCA), a diagonal `Rz` plus nearest-neighbour `ZZ` feature map, and an exact transfer-matrix evaluator for eligible one-layer line-topology circuits.

## What is included

- `src/qsvc_pipeline/`: reusable Python package for preprocessing, quantum kernels, transfer-matrix kernels, diagnostics, support vector machine fitting, and thresholding.
- `scripts/`: experiment entry points used for transfer validation, high-n sweeps, operating-frontier analysis, bounded phase controls, DCT/PCA controls, W-state controls, projected kernels, hybrid kernels, spectral diagnostics, and low-rank approximation studies.
- `tests/`: unit and smoke tests. Dense PennyLane equivalence tests are skipped when PennyLane is not installed.
- `configs/`: default and toy configuration files, plus a sanitized `titan_6000.example.yaml` template.
- `data/toy_abstracts.csv`: toy demonstration data only.
- `results/summary_tables/`: CSV summary tables corresponding to the manuscript and online supplement.
- `results/figures/`: figure files used in the online supplement.

## What is not included

The manuscript source/PDF and the supplementary documents (Online Resource 1 methods/results and Online Resource 2) are published with the journal article and are not included in this repository; the underlying summary-table CSVs and figures are provided under `results/`. Raw TITAN abstract-screening data, cached transformer embeddings, fitted model checkpoints, and local workstation artifacts are also not included. Some source data may have licensing or provenance constraints. See `DATA_AVAILABILITY.md`.

## Environment

A minimal CPU environment can be created with:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .
pip install -r requirements-dev.txt
```

For dense PennyLane validation or GPU experiments, install the optional quantum backend dependencies specified in `requirements.txt` or `requirements-cuda.txt`.

## Test status

The cleaned release package was tested with:

```bash
PYTHONPATH=src:scripts python -m pytest -q -ra
```

Result in the packaging environment: 71 tests collected; core tests passed; 7 dense state-vector equivalence tests were skipped because PennyLane was not installed. Those tests run when PennyLane is available.

## Quick start with toy data

```bash
PYTHONPATH=src:scripts python scripts/run_toy.sh
```

or use `configs/toy.yaml` with the command-line interface defined by the package.

## Main reproducibility workflow

1. Build or provide a licensed abstract-screening dataset matching the schema in `docs/data_contract.md`.
2. Edit `configs/titan_6000.example.yaml` to point to local data and PubMedBERT/PubMedBERT-derived model paths.
3. Run transfer validation:

```bash
PYTHONPATH=src:scripts python scripts/validate_transfer_kernel.py --config configs/titan_6000.example.yaml
```

4. Run high-n transfer experiments:

```bash
PYTHONPATH=src:scripts python scripts/stage_tn_highn.py --config configs/titan_6000.example.yaml
```

5. Run operating-frontier analysis:

```bash
PYTHONPATH=src:scripts python scripts/exp_threshold_frontier.py --help
```

Configuration and artifact conventions are described in `REPRODUCIBILITY.md`.

## Important methodological rules

- Fit PCA and scalers on training data only.
- Select thresholds and hyperparameters on validation data only.
- Treat test-set metrics as audit/final reporting metrics.
- Report operating frontiers rather than a single arbitrary threshold.
- Compare QSVC to classical baselines on both compressed and full embeddings when available.

## Citation

See `CITATION.cff`.
