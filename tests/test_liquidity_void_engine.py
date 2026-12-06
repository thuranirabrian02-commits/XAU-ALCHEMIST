import pandas as pd
import pytest

from python.ict.liquidity_void_engine import (
    LiquidityVoidEngine,
    LiquidityVoidConfig,
)


def bullish_void_data():
    return pd.DataFrame([
        {"open": 100, "high": 103, "low": 99, "close": 102},
        {"open": 102.5, "high": 106, "low": 102, "close": 105.5},
        {"open": 106, "high": 110, "low": 105.5, "close": 109.5},
    ])


def bearish_void_data():
    return pd.DataFrame([
        {"open": 110, "high": 111, "low": 107, "close": 108},
        {"open": 107.5, "high": 108, "low": 104, "close": 104.5},
        {"open": 104, "high": 105, "low": 100, "close": 100.5},
    ])


def test_bullish_void_detection():
    engine = LiquidityVoidEngine()
    result = engine.calculate(bullish_void_data())

    last = result.iloc[-1]

    assert last["void_detected"]
    assert last["bullish_void"]
    assert last["void_direction"] == "bullish"
    assert last["void_upper"] == 109.5
    assert last["void_lower"] == 100
    assert last["void_active"]


def test_bearish_void_detection():
    engine = LiquidityVoidEngine()
    result = engine.calculate(bearish_void_data())

    last = result.iloc[-1]

    assert last["void_detected"]
    assert last["bearish_void"]
    assert last["void_direction"] == "bearish"
    assert last["void_upper"] == 110
    assert last["void_lower"] == 100.5


def test_bullish_void_partial_fill():
    engine = LiquidityVoidEngine()

    df = pd.concat([
        bullish_void_data(),
        pd.DataFrame([
            {
                "open": 108,
                "high": 108.5,
                "low": 106.5,
                "close": 107,
            }
        ]),
    ], ignore_index=True)

    result = engine.calculate(df)
    last = result.iloc[-1]

    assert last["void_partially_filled"]
    assert last["void_phase"] == "partially_filled"
    assert 0 < last["void_fill_percentage"] < 100


def test_bearish_void_partial_fill():
    engine = LiquidityVoidEngine()

    df = pd.concat([
        bearish_void_data(),
        pd.DataFrame([
            {
                "open": 102,
                "high": 104,
                "low": 101,
                "close": 103,
            }
        ]),
    ], ignore_index=True)

    result = engine.calculate(df)
    last = result.iloc[-1]

    assert last["void_partially_filled"]
    assert last["void_phase"] == "partially_filled"
    assert 0 < last["void_fill_percentage"] < 100


def test_bullish_void_complete_fill():
    engine = LiquidityVoidEngine()

    df = pd.concat([
        bullish_void_data(),
        pd.DataFrame([
            {
                "open": 101,
                "high": 102,
                "low": 99.5,
                "close": 100,
            }
        ]),
    ], ignore_index=True)

    result = engine.calculate(df)
    last = result.iloc[-1]

    assert last["void_fully_filled"]
    assert last["void_fill_percentage"] == 100
    assert last["void_phase"] == "fully_filled"


def test_bearish_void_complete_fill():
    engine = LiquidityVoidEngine()

    df = pd.concat([
        bearish_void_data(),
        pd.DataFrame([
            {
                "open": 109,
                "high": 111,
                "low": 108,
                "close": 110,
            }
        ]),
    ], ignore_index=True)

    result = engine.calculate(df)
    last = result.iloc[-1]

    assert last["void_fully_filled"]
    assert last["void_fill_percentage"] == 100
    assert last["void_phase"] == "fully_filled"


def test_bullish_void_invalidation():
    engine = LiquidityVoidEngine()

    df = pd.concat([
        bullish_void_data(),
        pd.DataFrame([
            {
                "open": 100,
                "high": 101,
                "low": 98,
                "close": 99,
            }
        ]),
    ], ignore_index=True)

    result = engine.calculate(df)
    last = result.iloc[-1]

    assert last["void_invalidated"]
    assert last["void_phase"] == "invalidated"


def test_bearish_void_invalidation():
    engine = LiquidityVoidEngine()

    df = pd.concat([
        bearish_void_data(),
        pd.DataFrame([
            {
                "open": 110,
                "high": 112,
                "low": 109,
                "close": 111,
            }
        ]),
    ], ignore_index=True)

    result = engine.calculate(df)
    last = result.iloc[-1]

    assert last["void_invalidated"]
    assert last["void_phase"] == "invalidated"


def test_void_fill_percentage_does_not_decrease():
    engine = LiquidityVoidEngine()

    df = pd.concat([
        bullish_void_data(),
        pd.DataFrame([
            {
                "open": 108,
                "high": 108.5,
                "low": 106,
                "close": 107,
            },
            {
                "open": 107,
                "high": 108,
                "low": 107,
                "close": 107.5,
            },
        ]),
    ], ignore_index=True)

    result = engine.calculate(df)

    first_fill = result.iloc[3]["void_fill_percentage"]
    second_fill = result.iloc[4]["void_fill_percentage"]

    assert second_fill >= first_fill


def test_insufficient_history():
    engine = LiquidityVoidEngine()

    df = bullish_void_data().iloc[:2]

    result = engine.calculate(df)

    assert not result["void_detected"].any()


def test_missing_columns():
    engine = LiquidityVoidEngine()

    df = pd.DataFrame({
        "high": [105],
        "low": [95],
        "close": [100],
    })

    with pytest.raises(ValueError):
        engine.calculate(df)


def test_invalid_config():
    with pytest.raises(ValueError):
        LiquidityVoidEngine(
            LiquidityVoidConfig(min_candles=1)
        )

    with pytest.raises(ValueError):
        LiquidityVoidEngine(
            LiquidityVoidConfig(max_body_overlap_ratio=1.5)
        )

    with pytest.raises(ValueError):
        LiquidityVoidEngine(
            LiquidityVoidConfig(min_displacement_multiple=0)
        )


def test_invalid_ohlc():
    engine = LiquidityVoidEngine()

    df = pd.DataFrame([
        {
            "open": 100,
            "high": 90,
            "low": 95,
            "close": 98,
        }
    ])

    with pytest.raises(ValueError):
        engine.calculate(df)