# Code availability

The code package contains the transfer-matrix kernel evaluator, experiment scripts, diagnostics, and tests used for the manuscript. The repository is intended for public release at or before manuscript submission.

The exact transfer-matrix evaluator for eligible one-layer line-topology diagonal feature maps is implemented under:

- `src/qsvc_pipeline/quantum/transfer_kernel.py`

Related analysis scripts include:

- `scripts/validate_transfer_kernel.py`
- `scripts/stage_tn_highn.py`
- `scripts/exp_threshold_frontier.py`
- `scripts/exp_bounded_lambda.py`
- `scripts/exp_dct_preproc.py`
- `scripts/stage_w_state_controls.py`
- `scripts/stage_projected_kernel.py`
- `scripts/stage_hybrid_kernel.py`
- `scripts/exp_kernel_spectrum.py`
- `scripts/exp_lowrank_compare.py`

Dense state-vector validation requires PennyLane. The remaining tests run without PennyLane.
