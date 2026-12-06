import pandas as pd
import pytest

from python.ict.bpr_engine import BPREngine


def test_bullish_and_bearish_fvg_form_bpr():
    data = pd.DataFrame({
        "open":  [9, 12, 12.5, 10.3, 10.7],
        "high":  [10, 13, 13, 10.5, 10.9],
        "low":   [8, 11, 12, 10, 10.6],
        "close": [9, 12, 12.5, 10.2, 10.8],
    })

    engine = BPREngine()
    result = engine.detect_bpr(data)

    assert result["bullish_fvg"].iloc[2]
    assert result["bearish_fvg"].iloc[3]
    assert result["bpr_formed"].iloc[3]

    assert result["bpr_upper"].iloc[3] == 11
    assert result["bpr_lower"].iloc[3] == 10.5


def test_bpr_retest_detection():
    data = pd.DataFrame({
        "open":  [9, 12, 12.5, 10.3, 10.7],
        "high":  [10, 13, 13, 10.5, 10.9],
        "low":   [8, 11, 12, 10, 10.6],
        "close": [9, 12, 12.5, 10.2, 10.8],
    })

    engine = BPREngine()
    result = engine.detect_bpr(data)

    assert result["bpr_formed"].iloc[3]
    assert result["bpr_retested"].iloc[4]


def test_bpr_invalidation_detection():
    data = pd.DataFrame({
        "open":  [9, 12, 12.5, 10.3, 11.5],
        "high":  [10, 13, 13, 10.5, 12],
        "low":   [8, 11, 12, 10, 11.2],
        "close": [9, 12, 12.5, 10.2, 11.5],
    })

    engine = BPREngine()
    result = engine.detect_bpr(data)

    assert result["bpr_formed"].iloc[3]
    assert result["bpr_invalidated"].iloc[4]


def test_missing_required_columns():
    data = pd.DataFrame({
        "open": [10, 11, 12],
        "high": [12, 13, 14],
    })

    engine = BPREngine()

    with pytest.raises(ValueError, match="Missing required columns"):
        engine.detect_bpr(data)