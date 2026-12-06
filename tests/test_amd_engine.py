import pandas as pd
import pytest

from python.ict.amd_engine import AMDEngine, AMDConfig


def make_base_data():
    rows = []

    for _ in range(5):
        rows.append({
            "open": 100,
            "high": 105,
            "low": 95,
            "close": 100,
        })

    return rows


def make_data(extra_rows):
    return pd.DataFrame(make_base_data() + extra_rows)


def test_accumulation_detection():
    engine = AMDEngine(
        AMDConfig(accumulation_lookback=5)
    )

    df = make_data([
        {
            "open": 100,
            "high": 104,
            "low": 96,
            "close": 100,
        }
    ])

    result = engine.calculate(df)

    assert result.iloc[-1]["accumulation_detected"]
    assert result.iloc[-1]["amd_phase"] == "accumulation"


def test_bullish_manipulation_detection():
    engine = AMDEngine(
        AMDConfig(accumulation_lookback=5)
    )

    df = make_data([
        {
            "open": 100,
            "high": 101,
            "low": 90,
            "close": 98,
        }
    ])

    result = engine.calculate(df)

    assert result.iloc[-1]["manipulation_detected"]
    assert result.iloc[-1]["bullish_manipulation"]
    assert result.iloc[-1]["amd_direction"] == "bullish"


def test_bearish_manipulation_detection():
    engine = AMDEngine(
        AMDConfig(accumulation_lookback=5)
    )

    df = make_data([
        {
            "open": 100,
            "high": 110,
            "low": 99,
            "close": 102,
        }
    ])

    result = engine.calculate(df)

    assert result.iloc[-1]["manipulation_detected"]
    assert result.iloc[-1]["bearish_manipulation"]
    assert result.iloc[-1]["amd_direction"] == "bearish"


def test_bullish_distribution():
    engine = AMDEngine(
        AMDConfig(accumulation_lookback=5)
    )

    df = make_data([
        {
            "open": 100,
            "high": 101,
            "low": 90,
            "close": 98,
        },
        {
            "open": 100,
            "high": 107,
            "low": 99,
            "close": 106,
        },
    ])

    result = engine.calculate(df)

    assert result.iloc[-1]["distribution_detected"]
    assert result.iloc[-1]["bullish_distribution"]
    assert result.iloc[-1]["amd_phase"] == "distribution"


def test_bearish_distribution():
    engine = AMDEngine(
        AMDConfig(accumulation_lookback=5)
    )

    df = make_data([
        {
            "open": 100,
            "high": 110,
            "low": 99,
            "close": 102,
        },
        {
            "open": 100,
            "high": 101,
            "low": 93,
            "close": 94,
        },
    ])

    result = engine.calculate(df)

    assert result.iloc[-1]["distribution_detected"]
    assert result.iloc[-1]["bearish_distribution"]


def test_bullish_manipulation_invalidation():
    engine = AMDEngine(
        AMDConfig(accumulation_lookback=5)
    )

    df = make_data([
        {
            "open": 100,
            "high": 101,
            "low": 90,
            "close": 98,
        },
        {
            "open": 95,
            "high": 96,
            "low": 88,
            "close": 89,
        },
    ])

    result = engine.calculate(df)

    assert result.iloc[-1]["amd_invalidated"]
    assert result.iloc[-1]["amd_phase"] == "invalidated"


def test_manipulation_expiration():
    engine = AMDEngine(
        AMDConfig(
            accumulation_lookback=5,
            max_age_bars=1,
        )
    )

    df = make_data([
        {
            "open": 100,
            "high": 101,
            "low": 90,
            "close": 98,
        },
        {
            "open": 98,
            "high": 100,
            "low": 96,
            "close": 99,
        },
        {
            "open": 99,
            "high": 101,
            "low": 97,
            "close": 100,
        },
    ])

    result = engine.calculate(df)

    assert result.iloc[-1]["amd_expired"]
    assert result.iloc[-1]["amd_phase"] == "expired"


def test_range_uses_previous_candles_only():
    engine = AMDEngine(
        AMDConfig(accumulation_lookback=5)
    )

    df = make_data([
        {
            "open": 100,
            "high": 110,
            "low": 90,
            "close": 98,
        }
    ])

    result = engine.calculate(df)

    assert result.iloc[-1]["accumulation_high"] == 105
    assert result.iloc[-1]["accumulation_low"] == 95


def test_insufficient_history():
    engine = AMDEngine(
        AMDConfig(accumulation_lookback=5)
    )

    df = pd.DataFrame({
        "high": [105, 106],
        "low": [95, 96],
        "close": [100, 101],
    })

    result = engine.calculate(df)

    assert result.iloc[-1]["amd_phase"] == "unavailable"


def test_missing_columns():
    engine = AMDEngine()

    df = pd.DataFrame({
        "high": [105],
        "low": [95],
    })

    with pytest.raises(ValueError):
        engine.calculate(df)


def test_invalid_config():
    with pytest.raises(ValueError):
        AMDEngine(AMDConfig(accumulation_lookback=1))

    with pytest.raises(ValueError):
        AMDEngine(AMDConfig(max_range_multiple=0))

    with pytest.raises(ValueError):
        AMDEngine(AMDConfig(max_age_bars=0))


def test_invalid_ohlc():
    engine = AMDEngine()

    df = pd.DataFrame({
        "high": [95],
        "low": [105],
        "close": [100],
    })

    with pytest.raises(ValueError):
        engine.calculate(df)