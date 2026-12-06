import pandas as pd
import pytest

from python.ict.displacement_engine import (
    DisplacementEngine,
    DisplacementConfig
)


def test_bullish_displacement():
    data = pd.DataFrame({
        "open":  [10, 10, 10, 10, 10],
        "high":  [11, 11, 11, 11, 20],
        "low":   [9, 9, 9, 9, 10],
        "close": [10, 10, 10, 10, 19]
    })

    engine = DisplacementEngine(
        DisplacementConfig(
            atr_period=3,
            min_range_atr=1.5,
            min_body_ratio=0.70,
            close_position_threshold=0.75
        )
    )

    result = engine.detect_displacement(data)

    assert result["bullish_displacement"].iloc[4]
    assert result["displacement_direction"].iloc[4] == "bullish"
    assert result["range_atr"].iloc[4] >= 1.5
    assert result["body_ratio"].iloc[4] >= 0.70


def test_bearish_displacement():
    data = pd.DataFrame({
        "open":  [10, 10, 10, 10, 20],
        "high":  [11, 11, 11, 11, 20],
        "low":   [9, 9, 9, 9, 10],
        "close": [10, 10, 10, 10, 11]
    })

    engine = DisplacementEngine(
        DisplacementConfig(
            atr_period=3,
            min_range_atr=1.5,
            min_body_ratio=0.70,
            close_position_threshold=0.75
        )
    )

    result = engine.detect_displacement(data)

    assert result["bearish_displacement"].iloc[4]
    assert result["displacement_direction"].iloc[4] == "bearish"


def test_no_displacement_on_ordinary_candle():
    data = pd.DataFrame({
        "open":  [10, 10, 10, 10, 10],
        "high":  [11, 11, 11, 11, 11],
        "low":   [9, 9, 9, 9, 9],
        "close": [10, 10, 10, 10, 10]
    })

    engine = DisplacementEngine(
        DisplacementConfig(atr_period=3)
    )

    result = engine.detect_displacement(data)

    assert not result["displacement"].any()


def test_missing_required_columns():
    data = pd.DataFrame({
        "open": [10, 11, 12, 10],
        "high": [12, 13, 14, 12]
    })

    engine = DisplacementEngine(
        DisplacementConfig(atr_period=3)
    )

    with pytest.raises(
        ValueError,
        match="Missing required columns"
    ):
        engine.detect_displacement(data)


def test_invalid_configuration():
    data = pd.DataFrame({
        "open": [10, 10, 10, 10],
        "high": [11, 11, 11, 11],
        "low": [9, 9, 9, 9],
        "close": [10, 10, 10, 10]
    })

    engine = DisplacementEngine(
        DisplacementConfig(
            atr_period=3,
            min_body_ratio=1.5
        )
    )

    with pytest.raises(
        ValueError,
        match="Minimum body ratio"
    ):
        engine.detect_displacement(data)


def test_insufficient_data():
    data = pd.DataFrame({
        "open": [10, 10, 10],
        "high": [11, 11, 11],
        "low": [9, 9, 9],
        "close": [10, 10, 10]
    })

    engine = DisplacementEngine(
        DisplacementConfig(atr_period=3)
    )

    with pytest.raises(
        ValueError,
        match="Not enough data"
    ):
        engine.detect_displacement(data)