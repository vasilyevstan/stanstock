from __future__ import annotations

import math

import numpy as np
import pytest

from stanstock.research.price_product import projection_from_terminal_logs
from stanstock.research.price_product_frequencies import (
    BucketCounts,
    FrequencyThresholds,
    classify_terminal_log_returns,
    display_shares,
    method_identity_sha256,
    native_thresholds,
    thresholds_for_method,
)


@pytest.mark.parametrize("upper_hex", ("0x1.7565011e49676p-3", "0x1.7565011e49677p-3"))
def test_replay_keeps_exact_ties_and_adjacent_binary64_values_for_both_series(upper_hex):
    upper = float.fromhex(upper_hex)
    lower = float.fromhex("-0x1.c8ff7c79a9a22p-3")
    thresholds = FrequencyThresholds(upper, lower)
    assert thresholds_for_method(method_identity_sha256(thresholds)) == thresholds
    assert native_thresholds() == FrequencyThresholds(math.log1p(0.20), math.log1p(-0.20))
    values = np.asarray(
        [
            value
            for tie in (lower, 0.0, upper)
            for value in (math.nextafter(tie, -math.inf), tie, math.nextafter(tie, math.inf))
        ]
    )
    result = classify_terminal_log_returns(
        values,
        horizon="6m",
        sessions=126,
        path_count=9,
        zero_drift_logs=values[::-1],
        thresholds=thresholds,
    )
    assert result.counts == result.zero_drift_counts == BucketCounts(4, 4, 1, 1)


def test_method_does_not_admit_a_neighboring_loss_threshold():
    changed = FrequencyThresholds(
        float.fromhex("0x1.7565011e49677p-3"), float.fromhex("-0x1.c8ff7c79a9a23p-3")
    )
    with pytest.raises(ValueError, match="method identity"):
        thresholds_for_method(method_identity_sha256(changed))


def test_log_thresholds_are_exhaustive_and_keep_zero_and_twenty_percent_in_middle() -> None:
    values = np.asarray(
        [
            math.log1p(-0.21),
            math.log1p(-0.20),
            -0.0001,
            0.0,
            math.log1p(0.20),
            math.nextafter(math.log1p(0.20), math.inf),
        ],
        dtype=np.float64,
    )
    result = classify_terminal_log_returns(
        values,
        horizon="6m",
        sessions=126,
        path_count=6,
        zero_drift_logs=values,
    )

    assert result.available
    assert result.counts == BucketCounts(loss=3, flat_to_20=2, above_20=1, large_loss=1)
    assert result.counts.total == 6


def test_nonfinite_terminal_withholds_the_complete_horizon_without_changing_denominator() -> None:
    values = np.asarray((0.0, np.nan), dtype=np.float64)
    result = classify_terminal_log_returns(
        values,
        horizon="12m",
        sessions=252,
        path_count=2,
        zero_drift_logs=values,
    )

    assert not result.available
    assert result.path_count == 2
    assert result.insufficiency_reason == "frequency_terminal_logs_invalid"


def test_hamilton_shares_are_exhaustive_but_nonzero_rounding_tails_are_honest() -> None:
    shares = display_shares(BucketCounts(1, 1, 8190, 0), path_count=8192)

    assert tuple(item.hamilton_percent for item in shares) == (0, 0, 100)
    assert tuple(item.label for item in shares) == ("<1%", "<1%", ">99%")
    assert sum(item.hamilton_percent for item in shares) == 100
    assert tuple(
        item.label for item in display_shares(BucketCounts(0, 0, 8192, 0), path_count=8192)
    ) == ("0%", "0%", "100%")


@pytest.mark.parametrize("invalid", (np.nan, np.inf, -np.inf))
def test_projection_delegate_preserves_frozen_nonfinite_withholding(invalid) -> None:
    projection = projection_from_terminal_logs(
        horizon="6m",
        sessions=126,
        terminal_logs=np.asarray([0.0, invalid], dtype=np.float64),
        zero_drift_logs=np.asarray([0.0, 0.0], dtype=np.float64),
        target_close=100.0,
        quantiles=(0.2, 0.5, 0.8),
        quantile_method="linear",
        return_places=4,
        price_places=2,
    )
    assert projection.insufficiency_reason == "simulation_nonfinite"
    assert projection.ledger_returns is None
    assert projection.ledger_prices is None
    assert projection.zero_drift_ledger_returns is None
    assert projection.zero_drift_ledger_prices is None
