import pandas as pd
import pytest

from python.ict.rejection_block_engine import (
    RejectionBlockEngine,
    RejectionBlockConfig,
)


def make_data(candles):
    return pd.DataFrame(
        candles,
        columns=["open", "high", "low", "close"],
    )


def neutral_candle():
    return (10.0, 11.0, 9.5, 10.5)


def bullish_rejection():
    return (10.0, 11.0, 7.0, 10.5)


def bearish_rejection():
    return (10.0, 13.0, 9.0, 9.5)


def test_detects_bullish_rejection():
    data = make_data([neutral_candle(), bullish_rejection()])

    result = RejectionBlockEngine().analyze(data)

    assert result.loc[1, "bullish_rejection"]
    assert not result.loc[1, "bearish_rejection"]
    assert result.loc[1, "rejection_direction"] == "bullish"
    assert result.loc[1, "rejection_phase"] == "formed"


def test_detects_bearish_rejection():
    data = make_data([neutral_candle(), bearish_rejection()])

    result = RejectionBlockEngine().analyze(data)

    assert result.loc[1, "bearish_rejection"]
    assert not result.loc[1, "bullish_rejection"]
    assert result.loc[1, "rejection_direction"] == "bearish"


def test_ignores_candle_without_sufficient_rejection_wick():
    data = make_data([
        neutral_candle(),
        (10.0, 11.0, 9.5, 10.5),
    ])

    result = RejectionBlockEngine().analyze(data)

    assert not result.loc[1, "bullish_rejection"]
    assert not result.loc[1, "bearish_rejection"]


def test_bullish_rejection_confirms_on_later_close_above_high():
    data = make_data([
        bullish_rejection(),
        (10.0, 12.0, 9.5, 11.5),
    ])

    result = RejectionBlockEngine().analyze(data)

    assert result.loc[0, "bullish_rejection"]
    assert result.loc[1, "rejection_confirmed"]
    assert result.loc[1, "rejection_phase"] == "confirmed"


def test_bearish_rejection_confirms_on_later_close_below_low():
    data = make_data([
        bearish_rejection(),
        (10.0, 10.5, 8.0, 8.5),
    ])

    result = RejectionBlockEngine().analyze(data)

    assert result.loc[0, "bearish_rejection"]
    assert result.loc[1, "rejection_confirmed"]
    assert result.loc[1, "rejection_phase"] == "confirmed"


def test_bullish_rejection_invalidates_below_its_low():
    data = make_data([
        bullish_rejection(),
        (10.0, 10.5, 6.5, 6.8),
    ])

    result = RejectionBlockEngine().analyze(data)

    assert result.loc[1, "rejection_invalidated"]
    assert result.loc[1, "rejection_phase"] == "invalidated"


def test_bearish_rejection_invalidates_above_its_high():
    data = make_data([
        bearish_rejection(),
        (13.5, 14.0, 12.5, 13.5),
    ])

    result = RejectionBlockEngine().analyze(data)

    assert result.loc[0, "bearish_rejection"]
    assert result.loc[1, "rejection_invalidated"]
    assert result.loc[1, "rejection_phase"] == "invalidated"


def test_rejection_expires_after_confirmation_window():
    config = RejectionBlockConfig(max_confirmation_bars=2)

    data = make_data([
        bullish_rejection(),
        neutral_candle(),
        neutral_candle(),
    ])

    result = RejectionBlockEngine(config).analyze(data)

    assert result.loc[2, "rejection_expired"]
    assert result.loc[2, "rejection_phase"] == "expired"


def test_can_require_rejection_near_previous_swing_level():
    config = RejectionBlockConfig(
        require_swing_level=True,
        level_lookback=3,
        level_tolerance=0.0,
    )

    data = make_data([
        (10.0, 11.0, 9.0, 10.5),
        (10.0, 11.0, 9.0, 10.5),
        bullish_rejection(),
    ])

    result = RejectionBlockEngine(config).analyze(data)

    # The rejection low is 7, while the previous swing low is 9.
    assert not result.loc[2, "bullish_rejection"]


def test_rejects_missing_ohlc_columns():
    data = pd.DataFrame({
        "open": [10.0],
        "high": [11.0],
        "close": [10.5],
    })

    with pytest.raises(ValueError, match="Missing required columns"):
        RejectionBlockEngine().analyze(data)


def test_rejects_invalid_candle_prices():
    data = make_data([
        (10.0, 9.0, 8.0, 10.5),
    ])

    with pytest.raises(ValueError, match="high cannot be below"):
        RejectionBlockEngine().analyze(data)


def test_rejects_invalid_configuration():
    config = RejectionBlockConfig(min_wick_range_ratio=1.5)

    with pytest.raises(ValueError):
        RejectionBlockEngine(config)