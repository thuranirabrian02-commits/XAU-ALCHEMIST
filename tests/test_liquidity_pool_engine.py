import pandas as pd
import pytest

from python.ict.liquidity_pool_engine import (
    LiquidityPoolEngine,
    LiquidityPoolConfig,
)


def make_bsl_data():
    return pd.DataFrame({
        "high":  [10, 12, 11, 10, 12, 11, 13, 12],
        "low":   [8, 9, 8.5, 8, 9, 8.5, 9, 8],
        "close": [9, 10, 10, 9, 10, 10, 11, 10],
    })


def make_ssl_data():
    return pd.DataFrame({
        "high":  [10, 9, 10, 11, 9, 10, 11, 10],
        "low":   [8, 7, 8, 9, 7, 8, 6, 7],
        "close": [9, 8, 9, 10, 8, 9, 8, 9],
    })


def simple_config(**kwargs):
    defaults = {
        "pivot_left": 1,
        "pivot_right": 1,
        "tolerance": 0.20,
        "min_touches": 2,
        "max_age_bars": 100,
    }
    defaults.update(kwargs)
    return LiquidityPoolConfig(**defaults)


def test_bsl_pool_forms_after_two_confirmed_highs():
    result = LiquidityPoolEngine(
        simple_config()
    ).run(make_bsl_data())

    assert result.loc[5, "bsl_pool_formed"]
    assert result.loc[5, "bsl_pool_level"] == pytest.approx(12.0)
    assert result.loc[5, "bsl_pool_touches"] == 2


def test_bsl_pool_is_not_available_before_second_touch():
    result = LiquidityPoolEngine(
        simple_config()
    ).run(make_bsl_data())

    assert not result.loc[2, "bsl_pool_formed"]
    assert pd.isna(result.loc[2, "bsl_pool_level"])


def test_bsl_pool_sweep_is_detected():
    result = LiquidityPoolEngine(
        simple_config()
    ).run(make_bsl_data())

    assert result.loc[6, "bsl_pool_swept"]
    assert result.loc[6, "swept_pool_level"] == pytest.approx(12.0)


def test_swept_bsl_pool_is_removed():
    result = LiquidityPoolEngine(
        simple_config()
    ).run(make_bsl_data())

    assert pd.isna(result.loc[6, "bsl_pool_level"])


def test_ssl_pool_forms_after_two_confirmed_lows():
    result = LiquidityPoolEngine(
        simple_config()
    ).run(make_ssl_data())

    assert result.loc[5, "ssl_pool_formed"]
    assert result.loc[5, "ssl_pool_level"] == pytest.approx(7.0)
    assert result.loc[5, "ssl_pool_touches"] == 2


def test_ssl_pool_sweep_is_detected():
    result = LiquidityPoolEngine(
        simple_config()
    ).run(make_ssl_data())

    assert result.loc[6, "ssl_pool_swept"]
    assert result.loc[6, "swept_pool_level"] == pytest.approx(7.0)


def test_swept_ssl_pool_is_removed():
    result = LiquidityPoolEngine(
        simple_config()
    ).run(make_ssl_data())

    assert pd.isna(result.loc[6, "ssl_pool_level"])


def test_nearest_pool_direction_is_identified():
    result = LiquidityPoolEngine(
        simple_config()
    ).run(make_bsl_data())

    assert result.loc[5, "nearest_pool_direction"] == "bullish"


def test_old_pool_expires():
    data = make_bsl_data().copy().astype(float).copy()

    # Prevent the BSL pool from being swept after it forms.
    data.loc[6, "high"] = 11
    data.loc[6, "close"] = 10
    data.loc[7, "high"] = 10
    data.loc[7, "close"] = 9.5

    result = LiquidityPoolEngine(
        simple_config(max_age_bars=2)
    ).run(data)

    assert pd.isna(result.loc[7, "bsl_pool_level"])


def test_missing_columns_raise_error():
    data = pd.DataFrame({
        "high": [10],
        "low": [8],
    })

    with pytest.raises(ValueError):
        LiquidityPoolEngine().run(data)


def test_invalid_ohlc_raises_error():
    data = pd.DataFrame({
        "high": [8],
        "low": [10],
        "close": [9],
    })

    with pytest.raises(ValueError):
        LiquidityPoolEngine().run(data)


def test_invalid_configuration_raises_error():
    config = LiquidityPoolConfig(min_touches=1)

    with pytest.raises(ValueError):
        LiquidityPoolEngine(config)


def test_input_data_is_not_modified():
    data = make_bsl_data()
    original = data.copy(deep=True)

    LiquidityPoolEngine(simple_config()).run(data)

    pd.testing.assert_frame_equal(data, original)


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
        LiquidityPoolEngine().run(data)


def test_empty_dataframe_is_supported():
    data = pd.DataFrame(columns=["high", "low", "close"])

    result = LiquidityPoolEngine().run(data)

    assert result.empty