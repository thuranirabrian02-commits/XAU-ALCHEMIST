import pandas as pd
import pytest

from python.ict.liquidity_raid_reclaim_engine import (
    LiquidityRaidReclaimEngine,
    LiquidityRaidReclaimConfig,
)


def config(**kwargs):
    settings = {
        "min_raid_distance": 0.0,
        "max_confirmation_bars": 10,
        "require_confirmation": True,
    }
    settings.update(kwargs)
    return LiquidityRaidReclaimConfig(**settings)


def sample_data():
    return pd.DataFrame({
        "high": [10.0, 11.0, 13.0, 11.0, 11.0],
        "low": [8.0, 8.0, 9.0, 9.0, 9.0],
        "close": [9.0, 10.0, 11.0, 10.5, 10.0],
        "bsl_level": [12.0] * 5,
        "ssl_level": [7.0] * 5,
    })


def test_engine_returns_dataframe():
    result = LiquidityRaidReclaimEngine(config()).run(sample_data())
    assert isinstance(result, pd.DataFrame)


def test_required_output_columns_exist():
    result = LiquidityRaidReclaimEngine(config()).run(sample_data())

    for column in LiquidityRaidReclaimEngine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_bearish_raid_and_reclaim():
    data = sample_data()

    result = LiquidityRaidReclaimEngine(config()).run(data)

    assert result.loc[2, "bearish_raid"]
    assert result.loc[2, "bearish_reclaim"]
    assert result.loc[2, "raid_direction"] == "bearish"


def test_bearish_later_confirmation():
    data = sample_data()

    result = LiquidityRaidReclaimEngine(config()).run(data)

    assert result.loc[3, "bearish_raid_confirmed"]
    assert result.loc[3, "raid_phase"] == "confirmed"


def test_bullish_raid_and_reclaim():
    data = sample_data()

    data.loc[2, "high"] = 10.0
    data.loc[2, "low"] = 6.0
    data.loc[2, "close"] = 8.0

    result = LiquidityRaidReclaimEngine(config()).run(data)

    assert result.loc[2, "bullish_raid"]
    assert result.loc[2, "bullish_reclaim"]
    assert result.loc[2, "raid_direction"] == "bullish"


def test_bullish_later_confirmation():
    data = sample_data()

    data.loc[2, "high"] = 10.0
    data.loc[2, "low"] = 6.0
    data.loc[2, "close"] = 8.0

    data.loc[3, "high"] = 10.0
    data.loc[3, "low"] = 7.0
    data.loc[3, "close"] = 8.5

    result = LiquidityRaidReclaimEngine(config()).run(data)

    assert result.loc[3, "bullish_raid_confirmed"]


def test_same_candle_does_not_confirm_raid():
    data = sample_data()

    result = LiquidityRaidReclaimEngine(config()).run(data)

    assert result.loc[2, "bearish_raid"]
    assert not result.loc[2, "bearish_raid_confirmed"]


def test_bearish_invalidation():
    data = sample_data()

    data.loc[3, "high"] = 14.0
    data.loc[3, "low"] = 12.0
    data.loc[3, "close"] = 13.5

    result = LiquidityRaidReclaimEngine(config()).run(data)

    assert result.loc[3, "bearish_raid_invalidated"]


def test_bullish_invalidation():
    data = sample_data()

    data.loc[2, "high"] = 10.0
    data.loc[2, "low"] = 6.0
    data.loc[2, "close"] = 8.0

    data.loc[3, "high"] = 7.0
    data.loc[3, "low"] = 5.0
    data.loc[3, "close"] = 5.5

    result = LiquidityRaidReclaimEngine(config()).run(data)

    assert result.loc[3, "bullish_raid_invalidated"]


def test_raid_expires_after_confirmation_window():
    data = sample_data()

    data.loc[3, "high"] = 11.8
    data.loc[3, "close"] = 11.5

    data.loc[4, "high"] = 11.8
    data.loc[4, "close"] = 11.5

    result = LiquidityRaidReclaimEngine(
        config(max_confirmation_bars=1)
    ).run(data)

    assert result.loc[4, "bearish_raid_expired"]


def test_opposing_raids_create_conflict():
    data = sample_data()

    data.loc[2, "high"] = 11.0
    data.loc[2, "low"] = 9.0
    data.loc[2, "close"] = 10.0
    data.loc[2, "bsl_level"] = 10.5
    data.loc[2, "ssl_level"] = 9.5

    result = LiquidityRaidReclaimEngine(config()).run(data)

    assert result.loc[2, "raid_conflict"]
    assert result.loc[2, "raid_phase"] == "conflict"


def test_minimum_raid_distance_filter():
    data = sample_data()

    result = LiquidityRaidReclaimEngine(
        config(min_raid_distance=2.0)
    ).run(data)

    assert not result.loc[2, "bearish_raid"]


def test_missing_columns_raise_error():
    data = sample_data().drop(columns=["bsl_level"])

    with pytest.raises(ValueError):
        LiquidityRaidReclaimEngine(config()).run(data)


def test_invalid_ohlc_raises_error():
    data = sample_data()
    data.loc[2, "high"] = 7.0

    with pytest.raises(ValueError):
        LiquidityRaidReclaimEngine(config()).run(data)


def test_duplicate_index_raises_error():
    data = sample_data()
    data.index = [0, 1, 1, 3, 4]

    with pytest.raises(ValueError):
        LiquidityRaidReclaimEngine(config()).run(data)


def test_input_dataframe_is_not_modified():
    data = sample_data()
    original = data.copy(deep=True)

    LiquidityRaidReclaimEngine(config()).run(data)

    pd.testing.assert_frame_equal(data, original)


def test_empty_dataframe_is_supported():
    data = pd.DataFrame(columns=[
        "high", "low", "close", "bsl_level", "ssl_level"
    ])

    result = LiquidityRaidReclaimEngine(config()).run(data)

    assert result.empty
    for column in LiquidityRaidReclaimEngine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        LiquidityRaidReclaimEngine(
            config(max_confirmation_bars=0)
        )