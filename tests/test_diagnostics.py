import numpy as np

from qsvc_pipeline.diagnostics import (
    effective_rank,
    kernel_summary,
    kernel_target_alignment,
    nearest_neighbor_label_agreement,
)


def test_effective_rank_uniform_equals_n():
    eigs = np.ones(5)
    assert abs(effective_rank(eigs) - 5.0) < 1e-9


def test_effective_rank_rank_one_equals_one():
    eigs = np.array([1.0, 0.0, 0.0])
    assert abs(effective_rank(eigs) - 1.0) < 1e-9


def test_kernel_target_alignment_perfect_kernel():
    # Perfect block-diagonal kernel: same-class = 1, diff-class = 0.
    labels = np.array([1, 1, 0, 0])
    K = np.outer(labels, labels)  # 1 for same-positive, 0 elsewhere
    # Construct a fully aligned kernel where same-label = 1, diff-label = 0
    K = (np.equal.outer(labels, labels)).astype(float)
    align = kernel_target_alignment(K, labels)
    # Not exactly 1 because uncentered alignment with 0/1 same-label vs Y=+-1
    assert align > 0.4


def test_nn_label_agreement_perfect():
    labels = np.array([1, 1, 0, 0])
    # Build a kernel where nearest neighbor of each point is the same-label sibling.
    K = np.array(
        [
            [1.0, 0.9, 0.1, 0.1],
            [0.9, 1.0, 0.1, 0.1],
            [0.1, 0.1, 1.0, 0.9],
            [0.1, 0.1, 0.9, 1.0],
        ]
    )
    assert nearest_neighbor_label_agreement(K, labels) == 1.0


def test_kernel_summary_uniform_kernel_has_zero_separation():
    labels = np.array([1, 1, 0, 0])
    K = np.full((4, 4), 0.5)
    np.fill_diagonal(K, 1.0)
    summary = kernel_summary(K, labels)
    assert summary.is_square
    assert abs(summary.class_separation) < 1e-9
    assert summary.off_diag_std < 1e-9


def test_kernel_summary_informative_kernel_has_positive_separation():
    labels = np.array([1, 1, 0, 0])
    K = np.array(
        [
            [1.0, 0.8, 0.2, 0.2],
            [0.8, 1.0, 0.2, 0.2],
            [0.2, 0.2, 1.0, 0.8],
            [0.2, 0.2, 0.8, 1.0],
        ]
    )
    summary = kernel_summary(K, labels)
    assert summary.class_separation > 0.4
    assert summary.kernel_target_alignment > 0.5
    assert summary.nn_label_agreement == 1.0
