# Runbook

## 1. Prepare data

Place the labeled CSV at the configured path:

```bash
mkdir -p data/raw
cp your_abstracts.csv data/raw/abstracts.csv
```

## 2. Configure model

Edit `configs/default.yaml`.

Most important fields:

```yaml
transformer:
  model_name_or_path: /path/to/local/biomedical/checkpoint
compression:
  method: pca
  n_components: 12
quantum:
  n_qubits: 12
  reps: 2
  backend: lightning.qubit
threshold:
  target_recall: 0.99
```

## 3. Train

```bash
qsvc train --config configs/default.yaml
```

## 4. Inspect report

```bash
cat artifacts/default_run/metrics/report.json
```

Primary value:

```json
"test_metrics": {
  "recall": ...,
  "specificity": ...
}
```

## 5. Run inference

```bash
qsvc infer --config configs/default.yaml --file new_abstracts.txt --output predictions.csv
```

## Common failures

### Transformer model cannot be loaded

Use a local checkpoint path in `transformer.model_name_or_path`, or run in an environment with access to the model repository.

### Compressed feature dimension mismatch

Set the same integer in both fields:

```yaml
compression:
  n_components: 12
quantum:
  n_qubits: 12
```

### Kernel computation is too slow

Reduce one or more of:

```text
number of samples
number of qubits
feature-map repetitions
kernel block size
```

### SVC fails on the kernel matrix

Check `artifacts/.../kernels/K_train_diagnostics.json`. Use jitter correction or eigenvalue clipping.
