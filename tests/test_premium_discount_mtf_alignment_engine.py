
import pandas as pd
import pytest

from python.ict.premium_discount_mtf_alignment_engine import (
    PremiumDiscountMTFAlignmentEngine,
    PremiumDiscountMTFAlignmentConfig,
)


@pytest.fixture
def engine():
    return PremiumDiscountMTFAlignmentEngine()


@pytest.fixture
def bullish_ranges():
    return {
        "D1": {"range_high": 3000, "range_low": 2800},
        "H4": {"range_high": 2950, "range_low": 2800},
        "H1": {"range_high": 2920, "range_low": 2800},
        "M15": {"range_high": 2910, "range_low": 2800},
    }


@pytest.fixture
def bearish_ranges():
    return {
        "D1": {"range_high": 3200, "range_low": 2800},
        "H4": {"range_high": 3100, "range_low": 2850},
        "H1": {"range_high": 3100, "range_low": 2900},
        "M15": {"range_high": 3100, "range_low": 2950},
    }


def test_returns_dataframe(engine, bullish_ranges):
    result = engine.analyze(2850, bullish_ranges)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 4


def test_timeframe_order(engine, bullish_ranges):
    result = engine.analyze(2850, bullish_ranges)
    assert result["timeframe"].tolist() == ["D1", "H4", "H1", "M15"]


def test_calculates_equilibrium(engine, bullish_ranges):
    result = engine.analyze(2850, bullish_ranges)
    d1 = result[result["timeframe"] == "D1"].iloc[0]
    assert d1["equilibrium"] == 2900


def test_classifies_discount(engine, bullish_ranges):
    result = engine.analyze(2850, bullish_ranges)
    assert (result["classification"] == "discount").all()


def test_classifies_premium(engine, bearish_ranges):
    result = engine.analyze(3050, bearish_ranges)
    assert (result["classification"] == "premium").all()


def test_classifies_equilibrium(engine, bullish_ranges):
    result = engine.analyze(2900, bullish_ranges)
    d1 = result[result["timeframe"] == "D1"].iloc[0]
    assert d1["classification"] == "equilibrium"


def test_detects_price_above_range(engine, bullish_ranges):
    result = engine.analyze(3050, bullish_ranges)
    d1 = result[result["timeframe"] == "D1"].iloc[0]
    assert d1["classification"] == "above_range"


def test_detects_price_below_range(engine, bearish_ranges):
    result = engine.analyze(2700, bearish_ranges)
    d1 = result[result["timeframe"] == "D1"].iloc[0]
    assert d1["classification"] == "below_range"


def test_bullish_alignment(engine, bullish_ranges):
    result = engine.analyze(2850, bullish_ranges)
    assert result.attrs["summary"]["overall_alignment"] == "bullish"


def test_bearish_alignment(engine, bearish_ranges):
    result = engine.analyze(3050, bearish_ranges)
    assert result.attrs["summary"]["overall_alignment"] == "bearish"


def test_detects_timeframe_conflict(engine):
    ranges = {
        "D1": {"range_high": 3000, "range_low": 2800},
        "H4": {"range_high": 3100, "range_low": 2800},
        "H1": {"range_high": 3000, "range_low": 2800},
        "M15": {"range_high": 3100, "range_low": 2800},
    }
    result = engine.analyze(2920, ranges)
    summary = result.attrs["summary"]

    assert summary["timeframe_conflict"] is True
    assert summary["overall_alignment"] == "mixed"


def test_weighted_bullish_score(engine, bullish_ranges):
    result = engine.analyze(2850, bullish_ranges)
    assert result.attrs["summary"]["bullish_alignment_score"] == 1.0


def test_neutral_alignment(engine, bullish_ranges):
    result = engine.analyze(2900, bullish_ranges)
    summary = result.attrs["summary"]
    assert summary["neutral_alignment_score"] > 0


def test_preferred_bullish_bias_aligned(engine, bullish_ranges):
    result = engine.analyze(
        2850, bullish_ranges, preferred_bias="bullish"
    )
    assert result.attrs["summary"]["preferred_bias_aligned"] is True


def test_preferred_bearish_bias_not_aligned(engine, bullish_ranges):
    result = engine.analyze(
        2850, bullish_ranges, preferred_bias="bearish"
    )
    assert result.attrs["summary"]["preferred_bias_aligned"] is False


def test_missing_timeframe_rejected(engine, bullish_ranges):
    del bullish_ranges["M15"]
    with pytest.raises(ValueError, match="Missing timeframe"):
        engine.analyze(2850, bullish_ranges)


def test_invalid_range_rejected(engine, bullish_ranges):
    bullish_ranges["D1"] = {
        "range_high": 2800,
        "range_low": 3000,
    }
    with pytest.raises(ValueError, match="range_high"):
        engine.analyze(2850, bullish_ranges)


def test_invalid_current_price_rejected(engine, bullish_ranges):
    with pytest.raises(ValueError):
        engine.analyze(-1, bullish_ranges)


def test_invalid_bias_rejected(engine, bullish_ranges):
    with pytest.raises(ValueError, match="preferred_bias"):
        engine.analyze(2850, bullish_ranges, preferred_bias="sideways")


def test_invalid_config_rejected():
    config = PremiumDiscountMTFAlignmentConfig(
        equilibrium_tolerance=0.6
    )
    with pytest.raises(ValueError):
        PremiumDiscountMTFAlignmentEngine(config)


def test_required_timeframes_enforced(bullish_ranges):
    config = PremiumDiscountMTFAlignmentConfig(
        minimum_alignment_score=0.5,
        required_timeframes=("D1", "H4"),
    )
    engine = PremiumDiscountMTFAlignmentEngine(config)
    result = engine.analyze(2850, bullish_ranges)
    assert result.attrs["summary"]["overall_alignment"] == "bullish"


def test_range_position_calculation(engine, bullish_ranges):
    result = engine.analyze(2850, bullish_ranges)
    d1 = result[result["timeframe"] == "D1"].iloc[0]
    assert d1["range_position"] == 0.25


def test_missing_range_field_rejected(engine, bullish_ranges):
    bullish_ranges["D1"] = {"range_high": 3000}
    with pytest.raises(ValueError, match="range_low"):
        engine.analyze(2850, bullish_ranges)
