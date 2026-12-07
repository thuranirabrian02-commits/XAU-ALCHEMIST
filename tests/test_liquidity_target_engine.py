import pandas as pd
import pytest

from python.ict.liquidity_target_engine import (
    LiquidityTargetEngine,
    LiquidityTargetConfig,
)


def make_data():
    return pd.DataFrame({
        "high":  [10, 12, 11, 12.5, 11, 10, 9],
        "low":   [8, 9, 8.5, 10, 7, 6, 7],
        "close": [9, 11, 10, 11.5, 8, 6.5, 8],
    })


def test_bsl_target_detected_after_pivot_confirmation():
    result = LiquidityTargetEngine(
        LiquidityTargetConfig(pivot_left=1, pivot_right=1)
    ).run(make_data())

    assert result.loc[2, "bsl_target"] == 12
    assert result.loc[2, "bsl_target_origin_index"] == 1


def test_pivot_is_not_available_before_confirmation():
    result = LiquidityTargetEngine(
        LiquidityTargetConfig(pivot_left=1, pivot_right=1)
    ).run(make_data())

    assert pd.isna(result.loc[1, "bsl_target"])


def test_bsl_target_removed_after_sweep():
    result = LiquidityTargetEngine(
        LiquidityTargetConfig(pivot_left=1, pivot_right=1)
    ).run(make_data())

    assert result.loc[3, "bsl_swept"]
    assert result.loc[3, "swept_liquidity_price"] == 12


def test_ssl_target_detected():
    result = LiquidityTargetEngine(
        LiquidityTargetConfig(pivot_left=1, pivot_right=1)
    ).run(make_data())

    assert result.loc[6, "ssl_target"] == 6
    assert result.loc[6, "ssl_target_origin_index"] == 5


def test_nearest_liquidity_direction():
    result = LiquidityTargetEngine(
        LiquidityTargetConfig(pivot_left=1, pivot_right=1)
    ).run(make_data())

    assert result.loc[6, "nearest_liquidity_direction"] == "bearish"
    assert result.loc[6, "nearest_liquidity_target"] == 6


def test_input_data_is_not_modified():
    data = make_data()
    original = data.copy(deep=True)

    LiquidityTargetEngine(
        LiquidityTargetConfig(pivot_left=1, pivot_right=1)
    ).run(data)

    pd.testing.assert_frame_equal(data, original)


def test_missing_columns_raise_error():
    data = pd.DataFrame({
        "high": [10],
        "low": [8],
    })

    with pytest.raises(ValueError):
        LiquidityTargetEngine().run(data)


def test_invalid_ohlc_raises_error():
    data = pd.DataFrame({
        "high": [8],
        "low": [10],
        "close": [9],
    })

    with pytest.raises(ValueError):
        LiquidityTargetEngine().run(data)


def test_duplicate_index_raises_error():
    data = pd.DataFrame(
        {
            "high": [10, 11],
            "low": [8, 9],
            "close": [9, 10],
        },
        index=[0, 0],
    )

    with pytest.raises(ValueError):
        LiquidityTargetEngine().run(data)


def test_non_chronological_index_raises_error():
    data = pd.DataFrame(
        {
            "high": [10, 11, 12],
            "low": [8, 9, 10],
            "close": [9, 10, 11],
        },
        index=[2, 1, 0],
    )

    with pytest.raises(ValueError):
        LiquidityTargetEngine().run(data)


def test_invalid_configuration_raises_error():
    config = LiquidityTargetConfig(pivot_left=0)

    with pytest.raises(ValueError):
        LiquidityTargetEngine(config)


def test_empty_dataframe_is_supported():
    data = pd.DataFrame(columns=["high", "low", "close"])

    result = LiquidityTargetEngine().run(data)

    assert result.empty