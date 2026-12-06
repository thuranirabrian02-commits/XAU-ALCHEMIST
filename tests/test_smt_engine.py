import pandas as pd
import pytest

from python.ict.smt_engine import SMTEngine, SMTConfig


def make_ohlc(highs, lows):
    return pd.DataFrame({
        "open": lows,
        "high": highs,
        "low": lows,
        "close": lows
    })


def test_bullish_smt_divergence():
    primary = make_ohlc(
        highs=[12, 11, 12, 10, 12],
        lows=[10, 9, 11, 8, 10]
    )

    comparison = make_ohlc(
        highs=[12, 11, 12, 11, 12],
        lows=[10, 9, 11, 10, 11]
    )

    engine = SMTEngine(
        SMTConfig(
            pivot_left=1,
            pivot_right=1,
            max_pivot_distance=10
        )
    )

    result = engine.detect_smt(primary, comparison)

    assert result["bullish_smt"].any()

    signal = result[result["bullish_smt"]].iloc[0]
    assert signal["smt_type"] == "bullish"


def test_bearish_smt_divergence():
    primary = make_ohlc(
        highs=[12, 14, 13, 15, 13],
        lows=[10, 11, 10, 11, 10]
    )

    comparison = make_ohlc(
        highs=[12, 14, 12, 13, 11],
        lows=[10, 11, 10, 11, 10]
    )

    engine = SMTEngine(
        SMTConfig(
            pivot_left=1,
            pivot_right=1,
            max_pivot_distance=10
        )
    )

    result = engine.detect_smt(primary, comparison)

    assert result["bearish_smt"].any()

    signal = result[result["bearish_smt"]].iloc[0]
    assert signal["smt_type"] == "bearish"


def test_no_divergence_when_both_make_lower_lows():
    primary = make_ohlc(
        highs=[12, 11, 12, 10, 12],
        lows=[10, 9, 11, 8, 10]
    )

    comparison = make_ohlc(
        highs=[12, 11, 12, 10, 12],
        lows=[10, 9, 11, 8, 10]
    )

    engine = SMTEngine(
        SMTConfig(pivot_left=1, pivot_right=1)
    )

    result = engine.detect_smt(primary, comparison)

    assert not result["bullish_smt"].any()


def test_missing_required_columns():
    primary = pd.DataFrame({
        "open": [10, 11, 12, 11, 10],
        "high": [12, 13, 14, 13, 12]
    })

    comparison = make_ohlc(
        highs=[12, 13, 14, 13, 12],
        lows=[10, 11, 12, 11, 10]
    )

    engine = SMTEngine(
        SMTConfig(pivot_left=1, pivot_right=1)
    )

    with pytest.raises(ValueError, match="missing required columns"):
        engine.detect_smt(primary, comparison)


def test_mismatched_indexes():
    primary = make_ohlc(
        highs=[12, 13, 14, 13, 12],
        lows=[10, 11, 12, 11, 10]
    )

    comparison = make_ohlc(
        highs=[12, 13, 14, 13, 12],
        lows=[10, 11, 12, 11, 10]
    )

    comparison.index = [1, 2, 3, 4, 5]

    engine = SMTEngine(
        SMTConfig(pivot_left=1, pivot_right=1)
    )

    with pytest.raises(ValueError, match="indexes must match"):
        engine.detect_smt(primary, comparison)