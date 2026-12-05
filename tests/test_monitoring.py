"""Tests for the monitoring job's alert, retrain and performance logic (no Evidently needed)."""

import pytest

from monitoring.decision import enough_rows, is_drifted, performance, should_retrain

THRESHOLD = 0.05  # 1 of 19 columns is 0.053


def test_skips_small_batches():
    assert not enough_rows(49)
    assert enough_rows(50)


def test_one_drifted_column_counts_as_drift():
    assert not is_drifted(0.0, THRESHOLD)
    assert is_drifted(1 / 19, THRESHOLD)


def test_retrain_only_on_drift():
    assert not should_retrain(0.0, THRESHOLD, last_retrain=None, now=1000)
    assert should_retrain(3 / 19, THRESHOLD, last_retrain=None, now=1000)


def test_retrain_cooldown():
    last = 1000.0
    assert not should_retrain(3 / 19, THRESHOLD, last, now=last + 10 * 60)
    assert should_retrain(3 / 19, THRESHOLD, last, now=last + 31 * 60)


def test_performance_needs_both_classes():
    assert performance([1, 1, None], [0.9, 0.8, 0.1], [1, 1, 0]) == (None, None)


def test_performance_scores_labelled_rows():
    actual = [1, 0, 1, 0, None]
    probability = [0.9, 0.2, 0.7, 0.4, 0.5]
    predicted = [1, 0, 1, 1, 0]
    pr_auc, f1 = performance(actual, probability, predicted)
    assert pr_auc == pytest.approx(1.0)  # positives ranked above negatives
    assert f1 == pytest.approx(0.8)  # 2 TP, 1 FP, 0 FN
