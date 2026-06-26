# Hardware Notes

## CPU or Apple Silicon profile

Use:

```yaml
quantum:
  backend: lightning.qubit
  state_dtype: complex128
  block_size: 16-64
runtime:
  omp_num_threads: 4-12
```

Set OpenMP thread counts before importing numerical libraries. The pipeline does this early through configuration, but shell-level settings are also acceptable:

```bash
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
```

## NVIDIA CUDA profile

Use:

```yaml
quantum:
  backend: lightning.gpu
  state_dtype: complex64
  block_size: 64-128
```

CUDA support depends on the host driver, CUDA toolkit, cuQuantum, and PennyLane Lightning GPU installation. Verify the installation with a small `default.qubit` run first, then switch to `lightning.gpu`.

## Memory estimates

Run:

```bash
python scripts/profile_state_memory.py --min-qubits 8 --max-qubits 32 --dtype complex128
```

State vector memory is only one limit. The kernel itself also consumes memory:

```text
M x M float64 kernel = 8 * M^2 bytes
```

Examples:

```text
10,000 samples -> about 800 MB for one dense kernel
50,000 samples -> about 20 GB for one dense kernel
```

## Practical starting point

For engineering validation:

```text
N = 4 to 8 qubits
```

For early scientific experiments:

```text
N = 10 to 12 qubits
```

Only increase qubits after confirming that kernel diagnostics and baseline comparisons justify the added cost.
