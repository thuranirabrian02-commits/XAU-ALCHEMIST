import pandas as pd
import pytest

from python.ict.ote_engine import OTEEngine, OTEConfig


def bullish_test_data():
    return pd.DataFrame({
        "open":  [10, 11, 12, 13, 12, 11, 12, 13, 12, 11],
        "high":  [11, 12, 13, 15, 13, 12, 13, 14, 13, 12],
        "low":   [9, 10, 11, 12, 10, 9, 11, 12, 10, 9],
        "close": [10, 11, 12, 14, 11, 10, 12, 13, 11, 10],
    })


def test_bullish_ote_calculation():
    data = bullish_test_data()

    config = OTEConfig(
        pivot_left=1,
        pivot_right=1
    )

    engine = OTEEngine(config)
    result = engine.detect_ote(data)

    assert "swing_low_confirmed" in result.columns
    assert "swing_high_confirmed" in result.columns

    assert result["swing_low_confirmed"].any()
    assert result["ote_direction"].eq("bullish").any()

    bullish_rows = result[
        result["ote_direction"] == "bullish"
    ]

    assert not bullish_rows.empty

    row = bullish_rows.iloc[0]

    # Detected swing: low 9 to high 14.
    assert row["ote_upper"] == pytest.approx(10.90)
    assert row["ote_lower"] == pytest.approx(10.05)
    assert row["ote_midpoint"] == pytest.approx(10.475)


def test_bearish_ote_calculation():
    data = pd.DataFrame({
        "open":  [15, 14, 13, 12, 13, 14, 13, 12, 13, 14],
        "high":  [16, 15, 14, 13, 14, 15, 14, 13, 14, 15],
        "low":   [14, 13, 12, 9, 11, 12, 11, 10, 12, 13],
        "close": [15, 14, 13, 10, 12, 14, 13, 11, 13, 14],
    })

    config = OTEConfig(
        pivot_left=1,
        pivot_right=1
    )

    engine = OTEEngine(config)
    result = engine.detect_ote(data)

    bearish_rows = result[
        result["ote_direction"] == "bearish"
    ]

    assert not bearish_rows.empty

    row = bearish_rows.iloc[0]

    # Detected swing: high 15 to low 10.
    assert row["ote_lower"] == pytest.approx(13.10)
    assert row["ote_upper"] == pytest.approx(13.95)
    assert row["ote_midpoint"] == pytest.approx(13.525)


def test_invalid_ote_configuration():
    data = bullish_test_data()

    config = OTEConfig(
        pivot_left=1,
        pivot_right=1,
        ote_shallow=0.79,
        ote_midpoint=0.705,
        ote_deep=0.62
    )

    engine = OTEEngine(config)

    with pytest.raises(
        ValueError,
        match="Invalid OTE Fibonacci levels"
    ):
        engine.detect_ote(data)


def test_missing_required_columns():
    data = pd.DataFrame({
        "open": [10, 11, 12],
        "high": [12, 13, 14]
    })

    engine = OTEEngine(
        OTEConfig(
            pivot_left=1,
            pivot_right=1
        )
    )

    with pytest.raises(
        ValueError,
        match="Missing required columns"
    ):
        engine.detect_ote(data)