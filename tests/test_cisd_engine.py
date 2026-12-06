import pandas as pd
import pytest

from python.ict.cisd_engine import CISDEngine, CISDConfig


def test_bullish_cisd():
    data = pd.DataFrame({
        "open":  [11, 10, 9, 10, 11],
        "high":  [12, 11, 10, 12, 12],
        "low":   [10, 8, 8, 9, 10],
        "close": [11, 9, 9, 11, 11]
    })

    engine = CISDEngine(CISDConfig(lookback=10))
    result = engine.detect_cisd(data)

    assert result["bullish_cisd"].iloc[3]
    assert result["cisd_direction"].iloc[3] == "bullish"
    assert result["cisd_reference_price"].iloc[3] == 10
    assert result["cisd_reference_index"].iloc[3] == 1


def test_bearish_cisd():
    data = pd.DataFrame({
        "open":  [9, 10, 11, 10, 9],
        "high":  [10, 12, 12, 11, 10],
        "low":   [8, 9, 10, 8, 8],
        "close": [9, 11, 11, 9, 9]
    })

    engine = CISDEngine(CISDConfig(lookback=10))
    result = engine.detect_cisd(data)

    assert result["bearish_cisd"].iloc[3]
    assert result["cisd_direction"].iloc[3] == "bearish"
    assert result["cisd_reference_price"].iloc[3] == 10
    assert result["cisd_reference_index"].iloc[3] == 1


def test_no_signal_without_crossing_reference():
    data = pd.DataFrame({
        "open":  [11, 10, 9, 9, 9],
        "high":  [12, 11, 10, 10, 10],
        "low":   [10, 8, 8, 8, 8],
        "close": [11, 9, 9, 9, 9]
    })

    engine = CISDEngine(CISDConfig(lookback=10))
    result = engine.detect_cisd(data)

    assert not result["bullish_cisd"].any()
    assert not result["bearish_cisd"].any()


def test_reference_expires_after_lookback():
    data = pd.DataFrame({
        "open":  [11, 10, 9, 9, 9, 9],
        "high":  [12, 11, 10, 10, 10, 12],
        "low":   [10, 8, 8, 8, 8, 8],
        "close": [11, 9, 9, 9, 9, 11]
    })

    engine = CISDEngine(CISDConfig(lookback=2))
    result = engine.detect_cisd(data)

    assert not result["bullish_cisd"].iloc[5]


def test_missing_required_columns():
    data = pd.DataFrame({
        "open": [10, 11, 12],
        "high": [12, 13, 14]
    })

    engine = CISDEngine(CISDConfig(lookback=2))

    with pytest.raises(
        ValueError,
        match="Missing required columns"
    ):
        engine.detect_cisd(data)


def test_invalid_lookback():
    data = pd.DataFrame({
        "open": [10, 11, 12],
        "high": [12, 13, 14],
        "low": [9, 10, 11],
        "close": [11, 12, 11]
    })

    engine = CISDEngine(CISDConfig(lookback=0))

    with pytest.raises(
        ValueError,
        match="Lookback must be at least 1"
    ):
        engine.detect_cisd(data)