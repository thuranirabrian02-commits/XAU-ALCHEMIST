import pandas as pd
import pytest

from python.ict.mss_retest_engine import (
    MSSRetestEngine,
    MSSRetestConfig,
)


def make_data(size=6):
    return pd.DataFrame({
        "high": [101.0] * size,
        "low": [99.0] * size,
        "close": [100.0] * size,
        "bullish_mss": [False] * size,
        "bearish_mss": [False] * size,
        "mss_level": [float("nan")] * size,
    })


def test_bullish_mss_retest_confirmation():
    data = make_data()

    data.loc[0, "bullish_mss"] = True
    data.loc[0, "mss_level"] = 100.0

    data.loc[1, ["high", "low", "close"]] = [
        100.4, 99.9, 100.2
    ]

    result = MSSRetestEngine().analyze(data)

    assert result.loc[1, "bullish_mss_retest"]
    assert result.loc[1, "bullish_mss_rejection"]
    assert result.loc[1, "bullish_mss_retest_confirmed"]


def test_bearish_mss_retest_confirmation():
    data = make_data()

    data.loc[0, "bearish_mss"] = True
    data.loc[0, "mss_level"] = 100.0

    data.loc[1, ["high", "low", "close"]] = [
        100.1, 99.6, 99.8
    ]

    result = MSSRetestEngine().analyze(data)

    assert result.loc[1, "bearish_mss_retest"]
    assert result.loc[1, "bearish_mss_rejection"]
    assert result.loc[1, "bearish_mss_retest_confirmed"]


def test_no_retest_means_no_confirmation():
    data = make_data()

    data.loc[0, "bullish_mss"] = True
    data.loc[0, "mss_level"] = 100.0

    data.loc[1, ["high", "low", "close"]] = [
        102.0, 101.0, 101.5
    ]

    result = MSSRetestEngine().analyze(data)

    assert result["bullish_mss_retest_confirmed"].sum() == 0


def test_bullish_failed_retest_invalidates():
    data = make_data()

    data.loc[0, "bullish_mss"] = True
    data.loc[0, "mss_level"] = 100.0

    data.loc[1, ["high", "low", "close"]] = [
        100.2, 98.9, 99.0
    ]

    result = MSSRetestEngine().analyze(data)

    assert result.loc[1, "bullish_mss_retest_invalidated"]


def test_bearish_failed_retest_invalidates():
    data = make_data()

    data.loc[0, "bearish_mss"] = True
    data.loc[0, "mss_level"] = 100.0

    data.loc[1, ["high", "low", "close"]] = [
        101.1, 99.8, 101.0
    ]

    result = MSSRetestEngine().analyze(data)

    assert result.loc[1, "bearish_mss_retest_invalidated"]


def test_opposing_mss_cancels_setup():
    data = make_data()

    data.loc[0, "bullish_mss"] = True
    data.loc[0, "mss_level"] = 100.0

    data.loc[1, "bearish_mss"] = True
    data.loc[1, "mss_level"] = 101.0

    result = MSSRetestEngine().analyze(data)

    assert result.loc[1, "mss_retest_conflict"]
    assert result.loc[1, "bullish_mss_retest_invalidated"]


def test_simultaneous_mss_events_are_rejected():
    data = make_data()

    data.loc[0, "bullish_mss"] = True
    data.loc[0, "bearish_mss"] = True
    data.loc[0, "mss_level"] = 100.0

    result = MSSRetestEngine().analyze(data)

    assert result.loc[0, "mss_retest_conflict"]
    assert not result.loc[0, "bullish_mss_retest_confirmed"]


def test_retest_timeout():
    data = make_data(4)

    data.loc[0, "bullish_mss"] = True
    data.loc[0, "mss_level"] = 100.0

    engine = MSSRetestEngine(
        MSSRetestConfig(max_retest_bars=2)
    )

    result = engine.analyze(data)

    assert result.loc[3, "bullish_mss_retest_expired"]


def test_retest_tolerance():
    data = make_data()

    data.loc[0, "bullish_mss"] = True
    data.loc[0, "mss_level"] = 100.0

    data.loc[1, ["high", "low", "close"]] = [
        100.6, 100.3, 100.4
    ]

    engine = MSSRetestEngine(
        MSSRetestConfig(retest_tolerance=0.5)
    )

    result = engine.analyze(data)

    assert result.loc[1, "bullish_mss_retest"]
    assert result.loc[1, "bullish_mss_retest_confirmed"]


def test_missing_mss_level_raises_error():
    data = make_data()

    data.loc[0, "bullish_mss"] = True

    with pytest.raises(ValueError):
        MSSRetestEngine().analyze(data)


def test_invalid_ohlc_raises_error():
    data = make_data()

    data.loc[0, "high"] = 98.0
    data.loc[0, "low"] = 99.0

    with pytest.raises(ValueError):
        MSSRetestEngine().analyze(data)


def test_invalid_configuration():
    with pytest.raises(ValueError):
        MSSRetestEngine(
            MSSRetestConfig(max_retest_bars=0)
        )

    with pytest.raises(ValueError):
        MSSRetestEngine(
            MSSRetestConfig(max_setup_age=0)
        )


def test_empty_dataframe():
    result = MSSRetestEngine().analyze(make_data(0))

    assert result.empty
    assert "bullish_mss_retest_confirmed" in result.columns


def test_directional_close_can_be_disabled():
    data = make_data()

    data.loc[0, "bullish_mss"] = True
    data.loc[0, "mss_level"] = 100.0

    data.loc[1, ["high", "low", "close"]] = [
        100.1, 99.9, 99.95
    ]

    engine = MSSRetestEngine(
        MSSRetestConfig(require_directional_close=False)
    )

    result = engine.analyze(data)

    assert result.loc[1, "bullish_mss_retest"]
    assert result.loc[1, "bullish_mss_retest_confirmed"]