import pandas as pd

from python.ict import MitigationBlockEngine


def test_bullish_and_bearish_mitigation():
    data = pd.DataFrame({
        "open": [11, 12.5, 10, 10, 11, 20, 21, 21, 21],
        "high": [12, 13, 11, 12, 12, 21, 22, 23, 23],
        "low": [10, 12.2, 9, 9, 10, 19, 20, 19, 19],
        "close": [11, 12.8, 10, 11.5, 11, 20, 21, 19.5, 20],

        "bullish_order_block": [
            True, False, False, False, False,
            False, False, False, False
        ],
        "bearish_order_block": [
            False, False, False, False, False,
            True, False, False, False
        ],

        "order_block_upper": [
            12, float("nan"), float("nan"), float("nan"),
            float("nan"), 21, float("nan"), float("nan"),
            float("nan")
        ],
        "order_block_lower": [
            10, float("nan"), float("nan"), float("nan"),
            float("nan"), 19, float("nan"), float("nan"),
            float("nan")
        ],
        "order_block_origin_index": [
            0, float("nan"), float("nan"), float("nan"),
            float("nan"), 5, float("nan"), float("nan"),
            float("nan")
        ],
    })

    engine = MitigationBlockEngine()
    result = engine.detect_mitigation_blocks(data)

    assert result["bullish_mitigation_block"].iloc[3]
    assert result["bearish_mitigation_block"].iloc[7]

    assert result["mitigation_block_retested"].iloc[2]
    assert result["mitigation_block_retested"].iloc[6]

    assert result["mitigation_direction"].iloc[3] == "bullish"
    assert result["mitigation_direction"].iloc[7] == "bearish"


def test_missing_required_columns():
    data = pd.DataFrame({
        "open": [10, 11],
        "high": [12, 13],
        "low": [9, 10],
        "close": [11, 12]
    })

    engine = MitigationBlockEngine()

    try:
        engine.detect_mitigation_blocks(data)
    except ValueError as error:
        assert "Missing required columns" in str(error)
    else:
        raise AssertionError("Expected missing-column validation error")