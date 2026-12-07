import pandas as pd
import pytest

from python.ict.displacement_liquidity_sequence_engine import (
    DisplacementLiquiditySequenceEngine,
    DisplacementLiquiditySequenceConfig,
)


def config(**kwargs):
    values = {
        "max_confirmation_bars": 3,
        "require_close_direction": True,
    }
    values.update(kwargs)
    return DisplacementLiquiditySequenceConfig(**values)


def sample_data():
    return pd.DataFrame({
        "open":  [10, 9, 9, 9, 9],
        "high":  [11, 10, 10.5, 10, 10],
        "low":   [9, 8, 8.8, 8.7, 8.6],
        "close": [10, 9, 10.4, 9.5, 9.4],
        "bullish_sweep": [False, True, False, False, False],
        "bearish_sweep": [False, False, False, False, False],
        "bullish_displacement": [False, False, True, False, False],
        "bearish_displacement": [False, False, False, False, False],
    })


def test_engine_returns_dataframe():
    result = DisplacementLiquiditySequenceEngine(config()).run(sample_data())
    assert isinstance(result, pd.DataFrame)


def test_required_output_columns_exist():
    result = DisplacementLiquiditySequenceEngine(config()).run(sample_data())

    for column in DisplacementLiquiditySequenceEngine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_bullish_sweep_is_detected():
    result = DisplacementLiquiditySequenceEngine(config()).run(sample_data())

    assert result["bullish_sequence_swept"].iloc[1]


def test_bullish_displacement_confirms_later():
    result = DisplacementLiquiditySequenceEngine(config()).run(sample_data())

    assert result["bullish_sequence_confirmed"].iloc[2]
    assert result["sequence_direction"].iloc[2] == "bullish"


def test_same_candle_displacement_does_not_confirm():
    data = sample_data()
    data.loc[1, "bullish_displacement"] = True

    result = DisplacementLiquiditySequenceEngine(config()).run(data)

    assert result["bullish_sequence_swept"].iloc[1]
    assert not result["bullish_sequence_confirmed"].iloc[1]


def test_bearish_sweep_and_displacement_confirm():
    data = pd.DataFrame({
        "open":  [10, 11, 11, 11, 11],
        "high":  [11, 12, 11.8, 11.7, 11.6],
        "low":   [9, 10, 9.5, 10, 10],
        "close": [10, 11, 9.6, 10.5, 10.4],
        "bullish_sweep": [False] * 5,
        "bearish_sweep": [False, True, False, False, False],
        "bullish_displacement": [False] * 5,
        "bearish_displacement": [False, False, True, False, False],
    })

    result = DisplacementLiquiditySequenceEngine(config()).run(data)

    assert result["bearish_sequence_swept"].iloc[1]
    assert result["bearish_sequence_confirmed"].iloc[2]


def test_bullish_setup_invalidates_below_sweep_low():
    data = sample_data()
    data.loc[2, "low"] = 7.5
    data.loc[2, "close"] = 7.8

    result = DisplacementLiquiditySequenceEngine(config()).run(data)

    assert result["bullish_sequence_invalidated"].iloc[2]
    assert not result["bullish_sequence_confirmed"].iloc[2]


def test_bearish_setup_invalidates_above_sweep_high():
    data = pd.DataFrame({
        "open": [10, 11, 12],
        "high": [11, 12, 13],
        "low": [9, 10, 11],
        "close": [10, 11, 12.5],
        "bullish_sweep": [False, False, False],
        "bearish_sweep": [False, True, False],
        "bullish_displacement": [False, False, False],
        "bearish_displacement": [False, False, True],
    })

    result = DisplacementLiquiditySequenceEngine(config()).run(data)

    assert result["bearish_sequence_invalidated"].iloc[2]
    assert not result["bearish_sequence_confirmed"].iloc[2]


def test_setup_expires_after_confirmation_window():
    data = pd.DataFrame({
        "open": [10, 9, 9, 9, 9],
        "high": [11, 10, 10, 10, 10],
        "low": [9, 8, 8.5, 8.5, 8.5],
        "close": [10, 9, 9, 9, 9],
        "bullish_sweep": [True, False, False, False, False],
        "bearish_sweep": [False] * 5,
        "bullish_displacement": [False] * 5,
        "bearish_displacement": [False] * 5,
    })

    result = DisplacementLiquiditySequenceEngine(
        config(max_confirmation_bars=2)
    ).run(data)

    assert result["bullish_sequence_expired"].iloc[3]


def test_opposing_sweeps_on_same_candle_create_conflict():
    data = sample_data()
    data.loc[1, "bearish_sweep"] = True

    result = DisplacementLiquiditySequenceEngine(config()).run(data)

    assert result["sequence_conflict"].iloc[1]
    assert not result["bullish_sequence_swept"].iloc[1]
    assert not result["bearish_sequence_swept"].iloc[1]


def test_missing_columns_raise_error():
    data = sample_data().drop(columns=["bullish_sweep"])

    with pytest.raises(ValueError):
        DisplacementLiquiditySequenceEngine(config()).run(data)


def test_invalid_ohlc_raises_error():
    data = sample_data()
    data.loc[0, "high"] = 5

    with pytest.raises(ValueError):
        DisplacementLiquiditySequenceEngine(config()).run(data)


def test_duplicate_index_raises_error():
    data = sample_data()
    data.index = [0, 1, 1, 3, 4]

    with pytest.raises(ValueError):
        DisplacementLiquiditySequenceEngine(config()).run(data)


def test_input_dataframe_is_not_modified():
    data = sample_data()
    original = data.copy(deep=True)

    DisplacementLiquiditySequenceEngine(config()).run(data)

    pd.testing.assert_frame_equal(data, original)


def test_empty_dataframe_is_supported():
    data = sample_data().iloc[0:0]

    result = DisplacementLiquiditySequenceEngine(config()).run(data)

    assert result.empty


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        config(max_confirmation_bars=0)

    with pytest.raises(ValueError):
        config(require_close_direction="yes")