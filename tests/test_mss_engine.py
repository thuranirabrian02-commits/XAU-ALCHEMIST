import pandas as pd
import pytest

from python.ict.mss_engine import MSSEngine, MSSConfig


def make_bearish_structure():
    return pd.DataFrame([
        {"high": 100, "low": 90, "close": 95},
        {"high": 110, "low": 96, "close": 105},
        {"high": 105, "low": 85, "close": 90},
        {"high": 108, "low": 92, "close": 100},
        {"high": 100, "low": 80, "close": 90},
        {"high": 103, "low": 90, "close": 95},
        {"high": 112, "low": 94, "close": 110},
    ])


def make_bullish_structure():
    return pd.DataFrame([
        {"high": 100, "low": 90, "close": 95},
        {"high": 110, "low": 95, "close": 105},
        {"high": 105, "low": 85, "close": 90},
        {"high": 115, "low": 92, "close": 110},
        {"high": 108, "low": 90, "close": 100},
        {"high": 112, "low": 94, "close": 105},
        {"high": 100, "low": 80, "close": 85},
    ])


def test_bearish_structure_detection():
    engine = MSSEngine(MSSConfig(pivot_left=1, pivot_right=1))
    result = engine.calculate(make_bearish_structure())

    assert result.iloc[5]["structure_bias"] == "bearish"


def test_bullish_structure_detection():
    engine = MSSEngine(MSSConfig(pivot_left=1, pivot_right=1))
    result = engine.calculate(make_bullish_structure())

    assert result.iloc[5]["structure_bias"] == "bullish"


def test_bullish_mss():
    engine = MSSEngine(MSSConfig(pivot_left=1, pivot_right=1))
    result = engine.calculate(make_bearish_structure())

    assert result.iloc[6]["bullish_mss"]
    assert result.iloc[6]["mss_detected"]
    assert result.iloc[6]["mss_direction"] == "bullish"
    assert result.iloc[6]["mss_broken_level"] == 108
    assert result.iloc[6]["structure_bias"] == "bullish"


def test_bearish_mss():
    engine = MSSEngine(MSSConfig(pivot_left=1, pivot_right=1))
    result = engine.calculate(make_bullish_structure())

    assert result.iloc[6]["bearish_mss"]
    assert result.iloc[6]["mss_detected"]
    assert result.iloc[6]["mss_direction"] == "bearish"
    assert result.iloc[6]["mss_broken_level"] == 90
    assert result.iloc[6]["structure_bias"] == "bearish"


def test_wick_without_close_does_not_create_bullish_mss():
    df = make_bearish_structure()
    df.loc[6, "close"] = 107

    engine = MSSEngine(MSSConfig(pivot_left=1, pivot_right=1))
    result = engine.calculate(df)

    assert not result.iloc[6]["bullish_mss"]
    assert not result.iloc[6]["mss_detected"]


def test_swing_confirmation_waits_for_right_candle():
    engine = MSSEngine(MSSConfig(pivot_left=1, pivot_right=1))
    result = engine.calculate(make_bearish_structure())

    # Swing high at candle 1 is confirmed at candle 2.
    assert not result.iloc[1]["swing_high_confirmed"]
    assert result.iloc[2]["swing_high_confirmed"]
    assert result.iloc[2]["swing_high_price"] == 110


def test_protected_swing_high():
    engine = MSSEngine(MSSConfig(pivot_left=1, pivot_right=1))
    result = engine.calculate(make_bearish_structure())

    assert result.iloc[5]["protected_swing_high"] == 108


def test_protected_swing_low():
    engine = MSSEngine(MSSConfig(pivot_left=1, pivot_right=1))
    result = engine.calculate(make_bullish_structure())

    assert result.iloc[5]["protected_swing_low"] == 90


def test_missing_columns():
    engine = MSSEngine()

    df = pd.DataFrame({
        "high": [100],
        "low": [90],
    })

    with pytest.raises(ValueError):
        engine.calculate(df)


def test_invalid_config():
    with pytest.raises(ValueError):
        MSSEngine(MSSConfig(pivot_left=0))

    with pytest.raises(ValueError):
        MSSEngine(MSSConfig(pivot_right=0))


def test_invalid_ohlc():
    engine = MSSEngine()

    df = pd.DataFrame({
        "high": [90],
        "low": [100],
        "close": [95],
    })

    with pytest.raises(ValueError):
        engine.calculate(df)


def test_empty_dataframe():
    engine = MSSEngine()

    df = pd.DataFrame(columns=["high", "low", "close"])

    with pytest.raises(ValueError):
        engine.calculate(df)