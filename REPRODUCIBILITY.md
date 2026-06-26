# Reproducibility notes

## Core principle

All preprocessing must be fit on training data only. The validation partition is used for hyperparameter and threshold selection. The test partition is used only for final audit/reporting of validation-selected thresholds.

## Transfer-matrix validation

The manuscript reports exact transfer-matrix agreement with dense state-vector evaluation to a maximum absolute error of `5.3e-15` in double precision. The validation routine compares the transfer kernel to dense state-vector outputs for small qubit counts and random pairs.

## Operating-frontier analysis

The main operating-frontier targets are:

- sensitivity 0.95
- sensitivity 0.97
- sensitivity 0.99

Thresholds are selected on validation to maximize specificity subject to the sensitivity target. Test values are reported after applying the validation-selected threshold.

## Summary artifacts

The files in `results/summary_tables/` contain the configuration-level and summary outputs used for the manuscript and supplement. They are summary results rather than raw data.

## Optional dependencies

- PennyLane is required only for dense quantum state-vector validation tests.
- CUDA/cuQuantum/PennyLane-Lightning GPU packages are optional and not required for the exact transfer-matrix backend.
