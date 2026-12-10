import numpy as np
import pandas as pd
import pytest

from python.ict.ifvg_retest_confirmation_engine import (
    IFVGRetestConfig,
    IFVGRetestConfirmationEngine,
)


def make_data(**overrides):
    row = {
        "open": 100.2,
        "high": 101.0,
        "low": 99.5,
        "close": 100.8,
        "directional_bias": "bullish",
        "ifvg_zone_lower": 100.0,
        "ifvg_zone_upper": 100.5,
        "liquidity_confirmed": True,
        "mss_confirmed": True,
        "displacement_confirmed": False,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_bullish_ifvg_confirmation():
    result = IFVGRetestConfirmationEngine().analyze(make_data())

    assert result.loc[0, "ifvg_zone_touched"]
    assert result.loc[0, "bullish_ifvg_rejection"]
    assert result.loc[0, "bullish_ifvg_confirmed"]
    assert result.loc[0, "ifvg_direction"] == "bullish"


def test_bearish_ifvg_confirmation():
    data = make_data(
        open=100.3,
        high=100.8,
        low=99.5,
        close=99.7,
        directional_bias="bearish",
    )

    result = IFVGRetestConfirmationEngine().analyze(data)

    assert result.loc[0, "ifvg_zone_touched"]
    assert result.loc[0, "bearish_ifvg_rejection"]
    assert result.loc[0, "bearish_ifvg_confirmed"]
    assert result.loc[0, "ifvg_direction"] == "bearish"


def test_missing_zone_does_not_confirm():
    data = make_data(
        ifvg_zone_lower=np.nan,
        ifvg_zone_upper=np.nan,
    )

    result = IFVGRetestConfirmationEngine().analyze(data)

    assert not result.loc[0, "ifvg_zone_touched"]
    assert not result.loc[0, "bullish_ifvg_confirmed"]


def test_candle_outside_zone_does_not_touch():
    data = make_data(
        open=101.2,
        high=102.0,
        low=101.0,
        close=101.5,
    )

    result = IFVGRetestConfirmationEngine().analyze(data)

    assert not result.loc[0, "ifvg_zone_touched"]


def test_touch_without_bullish_rejection():
    data = make_data(close=100.1)

    result = IFVGRetestConfirmationEngine().analyze(data)

    assert result.loc[0, "ifvg_zone_touched"]
    assert not result.loc[0, "bullish_ifvg_rejection"]
    assert not result.loc[0, "bullish_ifvg_confirmed"]


def test_bullish_ifvg_invalidation():
    data = make_data(close=99.8)

    result = IFVGRetestConfirmationEngine().analyze(data)

    assert result.loc[0, "bullish_ifvg_invalidated"]
    assert not result.loc[0, "bullish_ifvg_confirmed"]


def test_bearish_ifvg_invalidation():
    data = make_data(
        directional_bias="bearish",
        close=100.7,
    )

    result = IFVGRetestConfirmationEngine().analyze(data)

    assert result.loc[0, "bearish_ifvg_invalidated"]
    assert not result.loc[0, "bearish_ifvg_confirmed"]


def test_insufficient_confluence_score():
    data = make_data(
        liquidity_confirmed=False,
        mss_confirmed=False,
        displacement_confirmed=False,
    )

    result = IFVGRetestConfirmationEngine().analyze(data)

    assert result.loc[0, "ifvg_confluence_score"] == 2
    assert not result.loc[0, "bullish_ifvg_confirmed"]


def test_displacement_increases_score():
    data = make_data(displacement_confirmed=True)

    result = IFVGRetestConfirmationEngine().analyze(data)

    assert result.loc[0, "ifvg_confluence_score"] == 8


def test_custom_minimum_score():
    config = IFVGRetestConfig(minimum_score=8)

    result = IFVGRetestConfirmationEngine(config).analyze(make_data())

    assert not result.loc[0, "bullish_ifvg_confirmed"]


def test_neutral_bias_is_ignored():
    data = make_data(directional_bias="neutral")

    result = IFVGRetestConfirmationEngine().analyze(data)

    assert not result.loc[0, "ifvg_zone_touched"]
    assert not result.loc[0, "bullish_ifvg_confirmed"]


def test_missing_required_column():
    data = make_data().drop(columns=["mss_confirmed"])

    with pytest.raises(ValueError):
        IFVGRetestConfirmationEngine().analyze(data)


def test_invalid_directional_bias():
    data = make_data(directional_bias="sideways")

    with pytest.raises(ValueError):
        IFVGRetestConfirmationEngine().analyze(data)


def test_non_boolean_confirmation_column():
    data = make_data()
    data["liquidity_confirmed"] = 1

    with pytest.raises(ValueError):
        IFVGRetestConfirmationEngine().analyze(data)


def test_invalid_ohlc():
    data = make_data(high=99.0)

    with pytest.raises(ValueError):
        IFVGRetestConfirmationEngine().analyze(data)


def test_non_finite_ohlc():
    data = make_data(close=np.nan)

    with pytest.raises(ValueError):
        IFVGRetestConfirmationEngine().analyze(data)


def test_only_one_zone_boundary_missing():
    data = make_data(ifvg_zone_lower=np.nan)

    with pytest.raises(ValueError):
        IFVGRetestConfirmationEngine().analyze(data)


def test_reversed_zone_boundaries():
    data = make_data(
        ifvg_zone_lower=101.0,
        ifvg_zone_upper=100.0,
    )

    with pytest.raises(ValueError):
        IFVGRetestConfirmationEngine().analyze(data)


def test_empty_dataframe_retains_output_columns():
    data = make_data().iloc[0:0]

    result = IFVGRetestConfirmationEngine().analyze(data)

    for column in IFVGRetestConfirmationEngine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_custom_dataframe_index_is_preserved():
    data = make_data()
    data.index = [42]

    result = IFVGRetestConfirmationEngine().analyze(data)

    assert result.index.tolist() == [42]
    assert result.loc[42, "bullish_ifvg_confirmed"]


def test_negative_tolerance_is_rejected():
    config = IFVGRetestConfig(retest_tolerance=-0.1)

    with pytest.raises(ValueError):
        IFVGRetestConfirmationEngine(config)


def test_negative_weight_is_rejected():
    config = IFVGRetestConfig(ifvg_weight=-1)

    with pytest.raises(ValueError):
        IFVGRetestConfirmationEngine(config)


def test_zone_boundary_touch_is_inclusive():
    data = make_data(
        open=100.7,
        high=101.0,
        low=100.5,
        close=100.8,
    )

    result = IFVGRetestConfirmationEngine().analyze(data)

    assert result.loc[0, "ifvg_zone_touched"]
    assert result.loc[0, "bullish_ifvg_confirmed"]


def test_retest_tolerance_expands_touch_range():
    config = IFVGRetestConfig(retest_tolerance=0.2)

    data = make_data(
        open=100.7,
        high=101.0,
        low=100.6,
        close=100.8,
    )

    result = IFVGRetestConfirmationEngine(config).analyze(data)

    assert result.loc[0, "ifvg_zone_touched"]