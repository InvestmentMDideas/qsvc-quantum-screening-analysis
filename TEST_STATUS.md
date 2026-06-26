# Test status

Packaging environment command:

```bash
PYTHONPATH=src:scripts python -m pytest -q -ra
```

Result:

- 71 tests collected.
- Core test suite completed successfully.
- 7 tests skipped because PennyLane was not installed in the packaging environment. These are dense state-vector equivalence tests for optional validation of the exact transfer-matrix kernel.

Skipped tests are expected in a minimal CPU environment. Installing PennyLane enables those equivalence checks.
