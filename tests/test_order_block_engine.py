import pandas as pd

from python.ict import OrderBlockEngine, OrderBlockConfig


def test_order_block_detection():
    data = pd.DataFrame({
        "open":  [10, 10, 11, 12, 11, 14, 15, 14, 13],
        "high":  [11, 12, 13, 12.5, 14.5, 15, 15.5, 14.5, 13.2],
        "low":   [9, 9.5, 10, 10.5, 10.8, 13, 13.5, 12.5, 8.5],
        "close": [10, 11, 12, 11, 14, 15, 14, 13, 9],
    })

    config = OrderBlockConfig(
        breakout_lookback=3,
        search_back_bars=3,
        atr_period=2,
        displacement_multiplier=0.0
    )

    engine = OrderBlockEngine(config)
    result = engine.detect_order_blocks(data)

    assert result["bullish_order_block"].any()
    assert result["bearish_order_block"].any()

    assert "order_block_upper" in result.columns
    assert "order_block_lower" in result.columns
    assert "order_block_mitigated" in result.columns
    assert "order_block_invalidated" in result.columns

    bullish_row = result.index[result["bullish_order_block"]][0]
    bearish_row = result.index[result["bearish_order_block"]][0]

    assert result.loc[bullish_row, "order_block_origin_index"] == 3
    assert result.loc[bearish_row, "order_block_origin_index"] == 5