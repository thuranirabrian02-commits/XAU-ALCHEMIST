import pandas as pd
import pytest

from python.ict.inverse_fvg_engine import InverseFVGEngine


def test_bullish_fvg_becomes_bearish_ifvg():
    data = pd.DataFrame({
        "open": [9, 11, 12, 10, 10],
        "high": [10, 13, 13, 11, 13],
        "low": [8, 9, 12, 9, 9],
        "close": [9, 12, 12.5, 9.5, 9.5],
    })

    engine = InverseFVGEngine()
    result = engine.detect_inverse_fvg(data)

    assert result["bullish_fvg"].iloc[2]
    assert result["ifvg_formed"].iloc[3]
    assert result["ifvg_direction"].iloc[3] == "bearish"
    assert result["ifvg_retested"].iloc[4]
    assert result["bearish_ifvg"].iloc[4]


def test_bearish_fvg_becomes_bullish_ifvg():
    data = pd.DataFrame({
        "open": [11, 9, 7.5, 10, 10],
        "high": [12, 11, 8, 11, 11],
        "low": [10, 8, 7, 9, 7.5],
        "close": [11, 9, 7.5, 10.5, 10.5],
    })

    engine = InverseFVGEngine()
    result = engine.detect_inverse_fvg(data)

    assert result["bearish_fvg"].iloc[2]
    assert result["ifvg_formed"].iloc[3]
    assert result["ifvg_direction"].iloc[3] == "bullish"
    assert result["ifvg_retested"].iloc[4]
    assert result["bullish_ifvg"].iloc[4]


def test_missing_required_columns():
    data = pd.DataFrame({
        "open": [10, 11, 12],
        "high": [12, 13, 14],
    })

    engine = InverseFVGEngine()

    with pytest.raises(ValueError, match="Missing required columns"):
        engine.detect_inverse_fvg(data)