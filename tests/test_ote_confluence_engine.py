import pandas as pd
import pytest

from python.ict.ote_confluence_engine import (
    OTEConfluenceEngine,
    OTEConfluenceConfig,
)


def make_data(**overrides):
    row = {
        "bullish_ote_active": False,
        "bearish_ote_active": False,
        "bullish_sweep": False,
        "bearish_sweep": False,
        "bullish_mss": False,
        "bearish_mss": False,
        "bullish_fvg": False,
        "bearish_fvg": False,
        "bullish_displacement": False,
        "bearish_displacement": False,
        "is_discount": False,
        "is_premium": False,
    }

    row.update(overrides)
    return pd.DataFrame([row])


def test_bullish_confluence_detected():
    data = make_data(
        bullish_ote_active=True,
        bullish_sweep=True,
        bullish_mss=True,
        is_discount=True,
    )

    result = OTEConfluenceEngine().analyze(data)

    assert result.loc[0, "bullish_confluence"]
    assert result.loc[0, "confluence_signal"] == "bullish"
    assert result.loc[0, "bullish_confluence_score"] == 7


def test_bearish_confluence_detected():
    data = make_data(
        bearish_ote_active=True,
        bearish_sweep=True,
        bearish_mss=True,
        is_premium=True,
    )

    result = OTEConfluenceEngine().analyze(data)

    assert result.loc[0, "bearish_confluence"]
    assert result.loc[0, "confluence_signal"] == "bearish"
    assert result.loc[0, "bearish_confluence_score"] == 7


def test_all_bullish_components_produce_maximum_score():
    data = make_data(
        bullish_ote_active=True,
        bullish_sweep=True,
        bullish_mss=True,
        bullish_fvg=True,
        bullish_displacement=True,
        is_discount=True,
    )

    result = OTEConfluenceEngine().analyze(data)

    assert result.loc[0, "bullish_confluence_score"] == 10
    assert result.loc[0, "bullish_confluence"]


def test_all_bearish_components_produce_maximum_score():
    data = make_data(
        bearish_ote_active=True,
        bearish_sweep=True,
        bearish_mss=True,
        bearish_fvg=True,
        bearish_displacement=True,
        is_premium=True,
    )

    result = OTEConfluenceEngine().analyze(data)

    assert result.loc[0, "bearish_confluence_score"] == 10
    assert result.loc[0, "bearish_confluence"]


def test_signal_rejected_below_minimum_score():
    data = make_data(
        bullish_ote_active=True,
        bullish_sweep=True,
    )

    result = OTEConfluenceEngine().analyze(data)

    assert result.loc[0, "bullish_confluence_score"] == 4
    assert not result.loc[0, "bullish_confluence"]
    assert result.loc[0, "confluence_signal"] == "none"


def test_ote_is_required_by_default():
    data = make_data(
        bullish_sweep=True,
        bullish_mss=True,
        bullish_displacement=True,
        is_discount=True,
    )

    result = OTEConfluenceEngine().analyze(data)

    assert result.loc[0, "bullish_confluence_score"] == 7
    assert not result.loc[0, "bullish_confluence"]


def test_ote_requirement_can_be_disabled():
    config = OTEConfluenceConfig(require_ote=False)

    data = make_data(
        bullish_sweep=True,
        bullish_mss=True,
        bullish_displacement=True,
        is_discount=True,
    )

    result = OTEConfluenceEngine(config).analyze(data)

    assert result.loc[0, "bullish_confluence"]
    assert result.loc[0, "confluence_signal"] == "bullish"


def test_opposing_qualifying_signals_create_conflict():
    data = make_data(
        bullish_ote_active=True,
        bullish_sweep=True,
        bullish_mss=True,
        bearish_ote_active=True,
        bearish_sweep=True,
        bearish_mss=True,
    )

    result = OTEConfluenceEngine().analyze(data)

    assert result.loc[0, "confluence_conflict"]
    assert not result.loc[0, "bullish_confluence"]
    assert not result.loc[0, "bearish_confluence"]
    assert result.loc[0, "confluence_signal"] == "conflict"


def test_custom_weights_change_score():
    config = OTEConfluenceConfig(
        ote_weight=3,
        liquidity_weight=1,
        minimum_score=4,
    )

    data = make_data(
        bullish_ote_active=True,
        bullish_sweep=True,
    )

    result = OTEConfluenceEngine(config).analyze(data)

    assert result.loc[0, "bullish_confluence_score"] == 4
    assert result.loc[0, "bullish_confluence"]


def test_missing_required_columns_are_rejected():
    data = pd.DataFrame({
        "bullish_ote_active": [True],
        "bearish_ote_active": [False],
    })

    with pytest.raises(ValueError, match="Missing required columns"):
        OTEConfluenceEngine().analyze(data)


def test_missing_signal_values_are_rejected():
    data = make_data()
    data["bullish_sweep"] = data["bullish_sweep"].astype(object)
    data.loc[0, "bullish_sweep"] = None

    with pytest.raises(ValueError, match="cannot contain missing"):
        OTEConfluenceEngine().analyze(data)


def test_invalid_signal_values_are_rejected():
    data = make_data()
    data["bullish_mss"] = data["bullish_mss"].astype(object)
    data.loc[0, "bullish_mss"] = "yes"

    with pytest.raises(ValueError, match="boolean or 0/1"):
        OTEConfluenceEngine().analyze(data)


def test_empty_dataframe_is_rejected():
    data = pd.DataFrame(columns=sorted(
        OTEConfluenceEngine.REQUIRED_COLUMNS
    ))

    with pytest.raises(ValueError, match="cannot be empty"):
        OTEConfluenceEngine().analyze(data)


def test_invalid_minimum_score_is_rejected():
    config = OTEConfluenceConfig(minimum_score=11)

    with pytest.raises(ValueError, match="minimum_score"):
        OTEConfluenceEngine(config)


def test_negative_weight_is_rejected():
    config = OTEConfluenceConfig(ote_weight=-1)

    with pytest.raises(ValueError, match="non-negative"):
        OTEConfluenceEngine(config)


def test_input_dataframe_is_not_modified():
    data = make_data(
        bullish_ote_active=True,
        bullish_sweep=True,
        bullish_mss=True,
        is_discount=True,
    )

    original = data.copy(deep=True)

    OTEConfluenceEngine().analyze(data)

    pd.testing.assert_frame_equal(data, original)