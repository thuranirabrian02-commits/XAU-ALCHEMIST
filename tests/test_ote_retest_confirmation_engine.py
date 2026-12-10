import pandas as pd
import pytest

from python.ict.ote_retest_confirmation_engine import (
    OTERetestConfirmationEngine,
    OTERetestConfig,
)


def make_data(size=4, bias="bullish"):
    return pd.DataFrame({
        "open": [99.5] * size,
        "high": [100.5] * size,
        "low": [99.0] * size,
        "close": [100.0] * size,
        "directional_bias": [bias] * size,
        "ote_zone_lower": [float("nan")] * size,
        "ote_zone_upper": [float("nan")] * size,
        "liquidity_confirmed": [False] * size,
        "mss_confirmed": [False] * size,
        "fvg_confirmed": [False] * size,
        "displacement_confirmed": [False] * size,
    })


def add_bullish_zone(data, position=0):
    data.loc[position, "ote_zone_lower"] = 99.0
    data.loc[position, "ote_zone_upper"] = 100.0


def add_bearish_zone(data, position=0):
    data.loc[position, "ote_zone_lower"] = 100.0
    data.loc[position, "ote_zone_upper"] = 101.0


def add_bullish_retest(data, position=0):
    data.loc[position, [
        "open", "high", "low", "close"
    ]] = [99.4, 100.2, 99.2, 99.8]


def add_bearish_retest(data, position=0):
    data.loc[position, [
        "open", "high", "low", "close"
    ]] = [100.6, 100.8, 99.8, 100.2]


def add_confirmations(data, position=0):
    data.loc[position, [
        "liquidity_confirmed",
        "mss_confirmed",
    ]] = [True, True]


def test_bullish_ote_retest_confirmation():
    data = make_data()
    add_bullish_zone(data)
    add_bullish_retest(data)
    add_confirmations(data)

    result = OTERetestConfirmationEngine().analyze(data)

    assert result.loc[0, "ote_zone_touched"]
    assert result.loc[0, "bullish_ote_rejection"]
    assert result.loc[0, "bullish_ote_confirmed"]


def test_bearish_ote_retest_confirmation():
    data = make_data(bias="bearish")
    add_bearish_zone(data)
    add_bearish_retest(data)
    add_confirmations(data)

    result = OTERetestConfirmationEngine().analyze(data)

    assert result.loc[0, "ote_zone_touched"]
    assert result.loc[0, "bearish_ote_rejection"]
    assert result.loc[0, "bearish_ote_confirmed"]


def test_no_zone_means_no_confirmation():
    data = make_data()

    result = OTERetestConfirmationEngine().analyze(data)

    assert result["ote_zone_touched"].sum() == 0
    assert result["bullish_ote_confirmed"].sum() == 0
    assert result["bearish_ote_confirmed"].sum() == 0


def test_candle_outside_zone_does_not_confirm():
    data = make_data()
    add_bullish_zone(data)

    data.loc[0, [
        "open", "high", "low", "close"
    ]] = [101.0, 102.0, 100.5, 101.5]

    add_confirmations(data)

    result = OTERetestConfirmationEngine().analyze(data)

    assert not result.loc[0, "ote_zone_touched"]
    assert not result.loc[0, "bullish_ote_confirmed"]


def test_bullish_retest_without_rejection_does_not_confirm():
    data = make_data()
    add_bullish_zone(data)

    data.loc[0, [
        "open", "high", "low", "close"
    ]] = [99.8, 100.0, 99.1, 99.3]

    add_confirmations(data)

    result = OTERetestConfirmationEngine().analyze(data)

    assert result.loc[0, "ote_zone_touched"]
    assert not result.loc[0, "bullish_ote_rejection"]
    assert not result.loc[0, "bullish_ote_confirmed"]


def test_bearish_retest_without_rejection_does_not_confirm():
    data = make_data(bias="bearish")
    add_bearish_zone(data)

    data.loc[0, [
        "open", "high", "low", "close"
    ]] = [100.2, 100.9, 100.0, 100.7]

    add_confirmations(data)

    result = OTERetestConfirmationEngine().analyze(data)

    assert result.loc[0, "ote_zone_touched"]
    assert not result.loc[0, "bearish_ote_rejection"]
    assert not result.loc[0, "bearish_ote_confirmed"]


def test_bullish_ote_invalidated_below_zone():
    data = make_data()
    add_bullish_zone(data)

    data.loc[0, [
        "open", "high", "low", "close"
    ]] = [99.0, 99.5, 98.5, 98.8]

    result = OTERetestConfirmationEngine().analyze(data)

    assert result.loc[0, "bullish_ote_invalidated"]
    assert not result.loc[0, "bullish_ote_confirmed"]


def test_bearish_ote_invalidated_above_zone():
    data = make_data(bias="bearish")
    add_bearish_zone(data)

    data.loc[0, [
        "open", "high", "low", "close"
    ]] = [101.0, 101.5, 100.5, 101.2]

    result = OTERetestConfirmationEngine().analyze(data)

    assert result.loc[0, "bearish_ote_invalidated"]
    assert not result.loc[0, "bearish_ote_confirmed"]


def test_insufficient_confluence_does_not_confirm():
    data = make_data()
    add_bullish_zone(data)
    add_bullish_retest(data)

    # OTE weight alone is below the default minimum score.
    result = OTERetestConfirmationEngine().analyze(data)

    assert result.loc[0, "ote_confluence_score"] == 2
    assert not result.loc[0, "bullish_ote_confirmed"]


def test_confluence_score_uses_configured_weights():
    data = make_data()
    add_bullish_zone(data)
    add_bullish_retest(data)

    data.loc[0, [
        "liquidity_confirmed",
        "mss_confirmed",
        "fvg_confirmed",
        "displacement_confirmed",
    ]] = [True, True, True, True]

    result = OTERetestConfirmationEngine().analyze(data)

    assert result.loc[0, "ote_confluence_score"] == 9
    assert result.loc[0, "bullish_ote_confirmed"]


def test_minimum_score_can_prevent_confirmation():
    data = make_data()
    add_bullish_zone(data)
    add_bullish_retest(data)
    add_confirmations(data)

    engine = OTERetestConfirmationEngine(
        OTERetestConfig(minimum_score=7)
    )

    result = engine.analyze(data)

    assert result.loc[0, "ote_confluence_score"] == 6
    assert not result.loc[0, "bullish_ote_confirmed"]


def test_displacement_contributes_to_score():
    data = make_data()
    add_bullish_zone(data)
    add_bullish_retest(data)

    data.loc[0, "displacement_confirmed"] = True

    result = OTERetestConfirmationEngine().analyze(data)

    assert result.loc[0, "ote_confluence_score"] == 4


def test_neutral_bias_does_not_confirm():
    data = make_data(bias="neutral")
    add_bullish_zone(data)
    add_bullish_retest(data)
    add_confirmations(data)

    result = OTERetestConfirmationEngine().analyze(data)

    assert not result.loc[0, "ote_zone_touched"]
    assert not result.loc[0, "bullish_ote_confirmed"]
    assert not result.loc[0, "bearish_ote_confirmed"]


def test_missing_required_column_raises_error():
    data = make_data().drop(columns=["mss_confirmed"])

    with pytest.raises(ValueError):
        OTERetestConfirmationEngine().analyze(data)


def test_invalid_directional_bias_raises_error():
    data = make_data()
    data.loc[0, "directional_bias"] = "sideways"

    with pytest.raises(ValueError):
        OTERetestConfirmationEngine().analyze(data)


def test_invalid_ohlc_raises_error():
    data = make_data()
    data.loc[0, "high"] = 98.0

    with pytest.raises(ValueError):
        OTERetestConfirmationEngine().analyze(data)


def test_non_boolean_confirmation_raises_error():
    data = make_data()
    data["mss_confirmed"] = "yes"

    with pytest.raises(ValueError):
        OTERetestConfirmationEngine().analyze(data)


def test_only_one_zone_boundary_raises_error():
    data = make_data()
    data.loc[0, "ote_zone_lower"] = 99.0

    with pytest.raises(ValueError):
        OTERetestConfirmationEngine().analyze(data)


def test_reversed_zone_boundaries_raise_error():
    data = make_data()
    data.loc[0, "ote_zone_lower"] = 101.0
    data.loc[0, "ote_zone_upper"] = 100.0

    with pytest.raises(ValueError):
        OTERetestConfirmationEngine().analyze(data)


def test_empty_dataframe_preserves_output_columns():
    data = make_data(size=0)

    result = OTERetestConfirmationEngine().analyze(data)

    assert result.empty
    assert "bullish_ote_confirmed" in result.columns
    assert "bearish_ote_confirmed" in result.columns
    assert "ote_confluence_score" in result.columns


def test_custom_dataframe_index_is_preserved():
    data = make_data()
    data.index = [10, 20, 30, 40]

    add_bullish_zone(data, position=20)
    add_bullish_retest(data, position=20)
    add_confirmations(data, position=20)

    result = OTERetestConfirmationEngine().analyze(data)

    assert result.index.equals(data.index)
    assert result.loc[20, "bullish_ote_confirmed"]


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        OTERetestConfirmationEngine(
            OTERetestConfig(minimum_score=0)
        )

    with pytest.raises(ValueError):
        OTERetestConfirmationEngine(
            OTERetestConfig(ote_weight=-1)
        )

    with pytest.raises(ValueError):
        OTERetestConfirmationEngine(
            OTERetestConfig(minimum_score=10)
        )


def test_zone_boundary_touch_is_included():
    data = make_data()
    add_bullish_zone(data)

    data.loc[0, [
        "open", "high", "low", "close"
    ]] = [100.2, 100.5, 100.0, 100.3]

    add_confirmations(data)

    result = OTERetestConfirmationEngine().analyze(data)

    assert result.loc[0, "ote_zone_touched"]
    assert result.loc[0, "bullish_ote_confirmed"]