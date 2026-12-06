import pandas as pd

from python.ict import BreakerBlockEngine


def test_bearish_and_bullish_breaker_detection():
    data = pd.DataFrame({
        "open": [11, 11, 9, 10, 13, 21, 23, 21, 19],
        "high": [12, 12, 11, 11.5, 14, 22, 24, 22, 20],
        "low": [10, 10, 8, 9.5, 12, 20, 22, 20.5, 18],
        "close": [11, 11, 9, 11, 13, 21, 23, 21, 19],

        "bullish_order_block": [
            False, True, False, False, False,
            False, False, False, False
        ],
        "bearish_order_block": [
            False, False, False, False, False,
            True, False, False, False
        ],

        "order_block_upper": [
            float("nan"), 12, float("nan"), float("nan"),
            float("nan"), float("nan"), float("nan"),
            float("nan"), float("nan")
        ],
        "order_block_lower": [
            float("nan"), 10, float("nan"), float("nan"),
            float("nan"), float("nan"), float("nan"),
            float("nan"), float("nan")
        ],
        "order_block_origin_index": [
            float("nan"), 0, float("nan"), float("nan"),
            float("nan"), float("nan"), float("nan"),
            float("nan"), float("nan")
        ],
    })

    # Add a second order block with its own zone.
    data.loc[5, "order_block_upper"] = 22
    data.loc[5, "order_block_lower"] = 20
    data.loc[5, "order_block_origin_index"] = 5

    engine = BreakerBlockEngine()
    result = engine.detect_breaker_blocks(data)

    assert result["bearish_breaker_block"].iloc[2]
    assert result["bullish_breaker_block"].iloc[6]

    assert result["breaker_direction"].iloc[2] == "bearish"
    assert result["breaker_direction"].iloc[6] == "bullish"

    assert result["breaker_block_retested"].iloc[3]
    assert result["breaker_block_retested"].iloc[7]

    assert result["breaker_block_invalidated"].iloc[4]
    assert result["breaker_block_invalidated"].iloc[8]


def test_missing_required_columns():
    data = pd.DataFrame({
        "open": [10, 11],
        "high": [12, 13],
        "low": [9, 10],
        "close": [11, 12]
    })

    engine = BreakerBlockEngine()

    try:
        engine.detect_breaker_blocks(data)
    except ValueError as error:
        assert "Missing required columns" in str(error)
    else:
        raise AssertionError("Expected missing-column validation error")