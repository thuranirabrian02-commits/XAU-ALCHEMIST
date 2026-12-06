import pandas as pd
import pytest

from python.ict.premium_discount_engine import (
    PremiumDiscountEngine,
    PremiumDiscountConfig,
)


def make_data(last_close):
    data = []

    # Fifty previous candles establish a range of 100 to 200.
    for _ in range(50):
        data.append({
            "open": 145,
            "high": 200,
            "low": 100,
            "close": 150,
        })

    # Current candle is excluded from its own dealing range.
    data.append({
        "open": last_close,
        "high": 205,
        "low": 95,
        "close": last_close,
    })

    return pd.DataFrame(data)


def test_discount_classification():
    engine = PremiumDiscountEngine()
    result = engine.calculate(make_data(120))

    assert result.iloc[-1]["market_zone"] == "discount"
    assert result.iloc[-1]["is_discount"]


def test_premium_classification():
    engine = PremiumDiscountEngine()
    result = engine.calculate(make_data(180))

    assert result.iloc[-1]["market_zone"] == "premium"
    assert result.iloc[-1]["is_premium"]


def test_equilibrium_classification():
    engine = PremiumDiscountEngine()
    result = engine.calculate(make_data(150))

    assert result.iloc[-1]["market_zone"] == "equilibrium"
    assert result.iloc[-1]["is_equilibrium"]


def test_price_above_range():
    engine = PremiumDiscountEngine()
    result = engine.calculate(make_data(210))

    assert result.iloc[-1]["market_zone"] == "above_range"
    assert result.iloc[-1]["is_above_range"]


def test_price_below_range():
    engine = PremiumDiscountEngine()
    result = engine.calculate(make_data(90))

    assert result.iloc[-1]["market_zone"] == "below_range"
    assert result.iloc[-1]["is_below_range"]


def test_range_uses_previous_candles_only():
    engine = PremiumDiscountEngine()
    result = engine.calculate(make_data(210))

    assert result.iloc[-1]["range_high"] == 200
    assert result.iloc[-1]["range_low"] == 100


def test_insufficient_history():
    engine = PremiumDiscountEngine()

    df = pd.DataFrame({
        "high": [200, 201],
        "low": [100, 101],
        "close": [150, 151],
    })

    result = engine.calculate(df)

    assert result.iloc[-1]["market_zone"] == "unavailable"


def test_missing_columns():
    engine = PremiumDiscountEngine()

    df = pd.DataFrame({
        "high": [200],
        "low": [100],
    })

    with pytest.raises(ValueError):
        engine.calculate(df)


def test_invalid_config():
    with pytest.raises(ValueError):
        PremiumDiscountEngine(
            PremiumDiscountConfig(lookback=1)
        )

    with pytest.raises(ValueError):
        PremiumDiscountEngine(
            PremiumDiscountConfig(equilibrium_tolerance=0.5)
        )