import numpy as np
import pandas as pd
import pytest

from python.ict.breaker_retest_confirmation_engine import (
    BreakerRetestConfig,
    BreakerRetestConfirmationEngine,
)


def make_data(**overrides):
    row = {
        "open": 100.2,
        "high": 101.0,
        "low": 99.5,
        "close": 100.8,
        "directional_bias": "bullish",
        "breaker_zone_lower": 100.0,
        "breaker_zone_upper": 100.5,
        "liquidity_confirmed": True,
        "mss_confirmed": True,
        "displacement_confirmed": False,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_bullish_breaker_confirmation():
    result = BreakerRetestConfirmationEngine().analyze(make_data())
    assert result.loc[0, "breaker_zone_touched"]
    assert result.loc[0, "bullish_breaker_rejection"]
    assert result.loc[0, "bullish_breaker_confirmed"]
    assert result.loc[0, "breaker_direction"] == "bullish"


def test_bearish_breaker_confirmation():
    data = make_data(
        open=100.3,
        high=100.8,
        low=99.5,
        close=99.7,
        directional_bias="bearish",
        liquidity_confirmed=True,
        mss_confirmed=True,
    )
    result = BreakerRetestConfirmationEngine().analyze(data)
    assert result.loc[0, "bearish_breaker_rejection"]
    assert result.loc[0, "bearish_breaker_confirmed"]
    assert result.loc[0, "breaker_direction"] == "bearish"


def test_no_zone_does_not_confirm():
    data = make_data(
        breaker_zone_lower=np.nan,
        breaker_zone_upper=np.nan,
    )
    result = BreakerRetestConfirmationEngine().analyze(data)
    assert not result.loc[0, "breaker_zone_touched"]
    assert not result.loc[0, "bullish_breaker_confirmed"]


def test_candle_outside_zone_does_not_touch():
    data = make_data(
        open=101.2,
        high=102.0,
        low=101.0,
        close=101.5,
    )
    result = BreakerRetestConfirmationEngine().analyze(data)
    assert not result.loc[0, "breaker_zone_touched"]


def test_touch_without_directional_rejection():
    data = make_data(close=100.1)
    result = BreakerRetestConfirmationEngine().analyze(data)
    assert result.loc[0, "breaker_zone_touched"]
    assert not result.loc[0, "bullish_breaker_rejection"]
    assert not result.loc[0, "bullish_breaker_confirmed"]


def test_bullish_invalidation():
    data = make_data(close=99.8)
    result = BreakerRetestConfirmationEngine().analyze(data)
    assert result.loc[0, "bullish_breaker_invalidated"]
    assert not result.loc[0, "bullish_breaker_confirmed"]


def test_bearish_invalidation():
    data = make_data(
        directional_bias="bearish",
        close=100.7,
    )
    result = BreakerRetestConfirmationEngine().analyze(data)
    assert result.loc[0, "bearish_breaker_invalidated"]
    assert not result.loc[0, "bearish_breaker_confirmed"]


def test_insufficient_confluence_score():
    data = make_data(
        liquidity_confirmed=False,
        mss_confirmed=False,
        displacement_confirmed=False,
    )
    result = BreakerRetestConfirmationEngine().analyze(data)
    assert result.loc[0, "breaker_confluence_score"] == 2
    assert not result.loc[0, "bullish_breaker_confirmed"]


def test_displacement_adds_score():
    data = make_data(displacement_confirmed=True)
    result = BreakerRetestConfirmationEngine().analyze(data)
    assert result.loc[0, "breaker_confluence_score"] == 8


def test_custom_minimum_score():
    config = BreakerRetestConfig(minimum_score=8)
    result = BreakerRetestConfirmationEngine(config).analyze(make_data())
    assert not result.loc[0, "bullish_breaker_confirmed"]


def test_neutral_bias_is_ignored():
    data = make_data(directional_bias="neutral")
    result = BreakerRetestConfirmationEngine().analyze(data)
    assert not result.loc[0, "breaker_zone_touched"]
    assert not result.loc[0, "bullish_breaker_confirmed"]


def test_missing_required_column():
    data = make_data().drop(columns=["mss_confirmed"])
    with pytest.raises(ValueError):
        BreakerRetestConfirmationEngine().analyze(data)


def test_invalid_bias():
    data = make_data(directional_bias="sideways")
    with pytest.raises(ValueError):
        BreakerRetestConfirmationEngine().analyze(data)


def test_non_boolean_confirmation_column():
    data = make_data()
    data["liquidity_confirmed"] = 1
    with pytest.raises(ValueError):
        BreakerRetestConfirmationEngine().analyze(data)


def test_invalid_ohlc():
    data = make_data(high=99.0)
    with pytest.raises(ValueError):
        BreakerRetestConfirmationEngine().analyze(data)


def test_non_finite_ohlc():
    data = make_data(close=np.nan)
    with pytest.raises(ValueError):
        BreakerRetestConfirmationEngine().analyze(data)


def test_only_one_zone_boundary_missing():
    data = make_data(breaker_zone_lower=np.nan)
    with pytest.raises(ValueError):
        BreakerRetestConfirmationEngine().analyze(data)


def test_reversed_zone_boundaries():
    data = make_data(
        breaker_zone_lower=101.0,
        breaker_zone_upper=100.0,
    )
    with pytest.raises(ValueError):
        BreakerRetestConfirmationEngine().analyze(data)


def test_empty_dataframe_retains_output_columns():
    data = make_data().iloc[0:0]
    result = BreakerRetestConfirmationEngine().analyze(data)

    for column in BreakerRetestConfirmationEngine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_custom_dataframe_index_is_preserved():
    data = make_data()
    data.index = [42]
    result = BreakerRetestConfirmationEngine().analyze(data)
    assert result.index.tolist() == [42]
    assert result.loc[42, "bullish_breaker_confirmed"]


def test_invalid_negative_tolerance():
    config = BreakerRetestConfig(retest_tolerance=-0.1)
    with pytest.raises(ValueError):
        BreakerRetestConfirmationEngine(config)


def test_invalid_negative_weight():
    config = BreakerRetestConfig(breaker_weight=-1)
    with pytest.raises(ValueError):
        BreakerRetestConfirmationEngine(config)


def test_zone_boundary_touch_is_inclusive():
    data = make_data(
        open=100.7,
        high=101.0,
        low=100.5,
        close=100.8,
    )
    result = BreakerRetestConfirmationEngine().analyze(data)
    assert result.loc[0, "breaker_zone_touched"]
    assert result.loc[0, "bullish_breaker_confirmed"]


def test_retest_tolerance_expands_touch_range():
    config = BreakerRetestConfig(retest_tolerance=0.2)
    data = make_data(
        open=100.7,
        high=101.0,
        low=100.6,
        close=100.8,
    )
    result = BreakerRetestConfirmationEngine(config).analyze(data)
    assert result.loc[0, "breaker_zone_touched"]