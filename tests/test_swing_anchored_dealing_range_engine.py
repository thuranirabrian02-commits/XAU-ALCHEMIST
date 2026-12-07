import pandas as pd
import pytest

from python.ict.swing_anchored_dealing_range_engine import (
    SwingAnchoredDealingRangeEngine,
    SwingAnchoredDealingRangeConfig,
)


def config(**kwargs):
    values = {
        "pivot_left": 1,
        "pivot_right": 1,
        "equilibrium_tolerance": 0.02,
        "min_range_size": 0.0,
    }
    values.update(kwargs)
    return SwingAnchoredDealingRangeConfig(**values)


def sample_data():
    return pd.DataFrame({
        "high":  [10, 12, 11, 10, 9, 11, 10],
        "low":   [8, 9, 8.5, 7, 8, 9, 8.5],
        "close": [9, 11, 10, 8, 9, 10.5, 9],
    })


def test_engine_returns_dataframe():
    result = SwingAnchoredDealingRangeEngine(config()).run(sample_data())
    assert isinstance(result, pd.DataFrame)


def test_required_output_columns_exist():
    result = SwingAnchoredDealingRangeEngine(config()).run(sample_data())

    for column in SwingAnchoredDealingRangeEngine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_swing_high_is_confirmed_after_right_candle():
    result = SwingAnchoredDealingRangeEngine(config()).run(sample_data())

    assert not result["confirmed_swing_high"].iloc[1]
    assert result["confirmed_swing_high"].iloc[2]
    assert result["swing_high_price"].iloc[2] == 12


def test_swing_low_is_confirmed_after_right_candle():
    result = SwingAnchoredDealingRangeEngine(config()).run(sample_data())

    assert not result["confirmed_swing_low"].iloc[3]
    assert result["confirmed_swing_low"].iloc[4]
    assert result["swing_low_price"].iloc[4] == 7


def test_dealing_range_uses_opposing_confirmed_swings():
    result = SwingAnchoredDealingRangeEngine(config()).run(sample_data())

    assert result["dealing_range_active"].iloc[4]
    assert result["dealing_range_high"].iloc[4] == 12
    assert result["dealing_range_low"].iloc[4] == 7
    assert result["dealing_range_equilibrium"].iloc[4] == 9.5


def test_discount_classification():
    result = SwingAnchoredDealingRangeEngine(config()).run(sample_data())

    assert result["market_zone"].iloc[4] == "discount"
    assert result["is_discount"].iloc[4]


def test_premium_classification():
    data = sample_data()
    data.loc[5, "close"] = 11

    result = SwingAnchoredDealingRangeEngine(config()).run(data)

    assert result["market_zone"].iloc[5] == "premium"
    assert result["is_premium"].iloc[5]


def test_equilibrium_classification():
    data = sample_data()
    data.loc[4, "high"] = 10.0
    data.loc[4, "close"] = 9.5

    result = SwingAnchoredDealingRangeEngine(config()).run(data)

    assert result.loc[4, "is_equilibrium"]


def test_above_range_classification():
    data = sample_data()
    data.loc[5, "high"] = 13.0
    data.loc[5, "close"] = 12.5

    result = SwingAnchoredDealingRangeEngine(config()).run(data)

    assert result.loc[5, "is_above_range"]


def test_below_range_classification():
    data = sample_data()
    data.loc[5, "low"] = 6.0
    data.loc[5, "close"] = 6.5

    result = SwingAnchoredDealingRangeEngine(config()).run(data)

    assert result.loc[5, "is_below_range"]

    
def test_new_opposing_swing_updates_range():
    data = sample_data()
    data.loc[5, "low"] = 6
    data.loc[5, "close"] = 7

    result = SwingAnchoredDealingRangeEngine(config()).run(data)

    assert result["confirmed_swing_low"].iloc[6]
    assert result["dealing_range_low"].iloc[6] == 6


def test_minimum_range_size_filter():
    result = SwingAnchoredDealingRangeEngine(
        config(min_range_size=6.0)
    ).run(sample_data())

    assert not result["dealing_range_active"].iloc[4]


def test_missing_columns_raise_error():
    data = sample_data().drop(columns=["close"])

    with pytest.raises(ValueError):
        SwingAnchoredDealingRangeEngine(config()).run(data)


def test_invalid_ohlc_raises_error():
    data = sample_data()
    data.loc[0, "high"] = 5

    with pytest.raises(ValueError):
        SwingAnchoredDealingRangeEngine(config()).run(data)


def test_duplicate_index_raises_error():
    data = sample_data()
    data.index = [0, 1, 1, 3, 4, 5, 6]

    with pytest.raises(ValueError):
        SwingAnchoredDealingRangeEngine(config()).run(data)


def test_input_dataframe_is_not_modified():
    data = sample_data()
    original = data.copy(deep=True)

    SwingAnchoredDealingRangeEngine(config()).run(data)

    pd.testing.assert_frame_equal(data, original)


def test_empty_dataframe_is_supported():
    data = sample_data().iloc[0:0]

    result = SwingAnchoredDealingRangeEngine(config()).run(data)

    assert result.empty


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        config(pivot_left=0)

    with pytest.raises(ValueError):
        config(pivot_right=0)

    with pytest.raises(ValueError):
        config(equilibrium_tolerance=0.5)

    with pytest.raises(ValueError):
        config(min_range_size=-1)