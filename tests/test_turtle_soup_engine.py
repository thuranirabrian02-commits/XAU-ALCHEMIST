import pandas as pd
import pytest

from python.ict.turtle_soup_engine import (
    TurtleSoupEngine,
    TurtleSoupConfig
)


def test_bearish_turtle_soup():
    data = pd.DataFrame({
        "open":  [9, 10, 9, 10],
        "high":  [10, 11, 10, 12],
        "low":   [8, 9, 8, 9],
        "close": [9, 10, 9, 10]
    })

    engine = TurtleSoupEngine(
        TurtleSoupConfig(lookback=3)
    )

    result = engine.detect_turtle_soup(data)

    assert result["bearish_turtle_soup"].iloc[3]
    assert result["signal_type"].iloc[3] == "bearish"
    assert result["reference_high"].iloc[3] == 11
    assert result["bearish_sweep_distance"].iloc[3] == 1


def test_bullish_turtle_soup():
    data = pd.DataFrame({
        "open":  [11, 10, 11, 9],
        "high":  [12, 11, 12, 11],
        "low":   [10, 9, 10, 8],
        "close": [11, 10, 11, 10]
    })

    engine = TurtleSoupEngine(
        TurtleSoupConfig(lookback=3)
    )

    result = engine.detect_turtle_soup(data)

    assert result["bullish_turtle_soup"].iloc[3]
    assert result["signal_type"].iloc[3] == "bullish"
    assert result["reference_low"].iloc[3] == 9
    assert result["bullish_sweep_distance"].iloc[3] == 1


def test_no_signal_without_close_back_inside():
    data = pd.DataFrame({
        "open":  [9, 10, 9, 11],
        "high":  [10, 11, 10, 12],
        "low":   [8, 9, 8, 10],
        "close": [9, 10, 9, 11.5]
    })

    engine = TurtleSoupEngine(
        TurtleSoupConfig(lookback=3)
    )

    result = engine.detect_turtle_soup(data)

    assert not result["bearish_turtle_soup"].any()
    assert not result["bullish_turtle_soup"].any()


def test_minimum_sweep_distance_filter():
    data = pd.DataFrame({
        "open":  [9, 10, 9, 10.5],
        "high":  [10, 11, 10, 11.5],
        "low":   [8, 9, 8, 10],
        "close": [9, 10, 9, 10.5]
    })

    engine = TurtleSoupEngine(
        TurtleSoupConfig(
            lookback=3,
            min_sweep_distance=1.0
        )
    )

    result = engine.detect_turtle_soup(data)

    assert not result["bearish_turtle_soup"].iloc[3]


def test_missing_required_columns():
    data = pd.DataFrame({
        "open": [10, 11, 12, 10],
        "high": [12, 13, 14, 12]
    })

    engine = TurtleSoupEngine(
        TurtleSoupConfig(lookback=3)
    )

    with pytest.raises(
        ValueError,
        match="Missing required columns"
    ):
        engine.detect_turtle_soup(data)


def test_invalid_lookback():
    data = pd.DataFrame({
        "open": [9, 10, 9, 10],
        "high": [10, 11, 10, 12],
        "low": [8, 9, 8, 9],
        "close": [9, 10, 9, 10]
    })

    engine = TurtleSoupEngine(
        TurtleSoupConfig(lookback=0)
    )

    with pytest.raises(
        ValueError,
        match="Lookback must be at least 1"
    ):
        engine.detect_turtle_soup(data)