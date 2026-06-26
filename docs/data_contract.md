# Data Contract

## Input CSV

Minimum required columns:

| Column | Type | Meaning |
|---|---|---|
| `id` | string | Stable row identifier |
| `abstract` | string | Raw medical abstract text |
| `label` | integer | Binary target label |

Default label convention:

```text
1 = relevant
0 = irrelevant
```

Column names can be changed in YAML.

## Split constraints

The pipeline creates train, validation, and test splits. Leakage control still requires domain review before modeling:

```text
same trial or same study should not cross splits
preprint and final article should not cross splits
near duplicate abstracts should not cross splits
same registry record should not cross splits
```

## Transformer embeddings

Embeddings are extracted from a base transformer model, not a classification head. Default pooling is `[CLS]`, but mean pooling is supported.

## Reduced features

The reducer output dimension must equal the quantum qubit count:

```text
compression.n_components == quantum.n_qubits
```

The scaler maps reduced features into a valid gate rotation interval, usually `[0, π]`.
