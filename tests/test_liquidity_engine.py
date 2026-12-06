import pandas as pd

from python.liquidity import LiquidityEngine, LiquidityConfig


def test_liquidity_engine():
    data = pd.DataFrame({
        "open":  [10, 11, 12, 11, 10, 11, 12, 11, 10, 11, 12],
        "high":  [11, 12, 15, 12, 11, 12, 15, 12, 11, 12, 13],
        "low":   [9, 10, 11, 9, 8, 9, 11, 9, 8, 9, 10],
        "close": [10, 11, 14, 10, 9, 11, 14, 10, 9, 11, 12],
    })

    engine = LiquidityEngine(
        LiquidityConfig(
            swing_lookback=2,
            equal_level_tolerance=0.30,
            minimum_touches=2
        )
    )

    result = engine.detect_liquidity(data)

    expected_columns = [
        "buy_side_liquidity",
        "sell_side_liquidity",
        "equal_highs",
        "equal_lows",
        "sweep_high",
        "sweep_low"
    ]

    for column in expected_columns:
        assert column in result.columns

    assert len(result) == len(data)

    print("\nAEGIS LIQUIDITY ENGINE TEST")
    print(result[[
        "close",
        "buy_side_liquidity",
        "sell_side_liquidity",
        "equal_highs",
        "equal_lows",
        "sweep_high",
        "sweep_low"
    ]].to_string())


if __name__ == "__main__":
    test_liquidity_engine()