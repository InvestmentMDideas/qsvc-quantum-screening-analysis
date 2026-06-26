# Architecture

## Logical components

```text
Data loader
  -> split manager
  -> transformer embedding extractor
  -> reducer and scaler
  -> quantum state generator
  -> quantum kernel builder
  -> precomputed-kernel SVC
  -> recall constrained threshold selector
  -> report writer
```

## Artifact boundaries

Each stage persists artifacts so expensive work is not repeated unnecessarily.

| Stage | Artifact | Purpose |
|---|---|---|
| Split | `splits/*.csv` | Reproducible train, validation, test partitions |
| Embedding | `embeddings/*.npy` | Transformer outputs before dimensionality reduction |
| Compression | `preprocessing/compressor.joblib` | PCA or autoencoder plus MinMax scaler |
| Features | `features/*_reduced_scaled.npy` | Qubit dimension, angle scaled inputs |
| Quantum states | `quantum_states/*.npy` | Cached state vectors for fast Gram matrix computation |
| Kernels | `kernels/*.npy` | Precomputed SVC inputs |
| Model | `model/qsvc.joblib` | Fitted precomputed-kernel SVC wrapper |
| Metrics | `metrics/report.json` | Threshold, validation metrics, test metrics, baselines |

## Training data flow

```text
CSV
  -> stratified train/validation/test split
  -> transformer embeddings
  -> fit reducer on training only
  -> fit scaler on training only
  -> transform all splits
  -> generate quantum states
  -> K_train = |Ψ_train Ψ_trainᴴ|²
  -> K_validation = |Ψ_validation Ψ_trainᴴ|²
  -> K_test = |Ψ_test Ψ_trainᴴ|²
  -> fit SVC(K_train, y_train)
  -> tune threshold on validation scores
  -> evaluate once on test scores
```

## Inference data flow

```text
new abstract
  -> transformer embedding
  -> saved reducer and scaler
  -> quantum state
  -> kernel vector against training states
  -> saved SVC decision_function
  -> saved threshold
  -> binary prediction
```

## Decision rule

The final classifier is:

```text
prediction = 1 if score >= threshold else 0
```

The threshold is selected on validation data by maximizing specificity subject to recall >= 99%.
