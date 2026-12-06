import pandas as pd
import pytest

from python.ict.market_structure_confluence_engine import (
    MarketStructureConfluenceEngine,
    MarketStructureConfluenceConfig,
)


def make_data():
    return pd.DataFrame({
        "bullish_bos": [True],
        "bearish_bos": [False],
        "bullish_mss": [True],
        "bearish_mss": [False],
        "bullish_choch": [False],
        "bearish_choch": [False],
        "bullish_structure": [True],
        "bearish_structure": [False],
    })


def test_bullish_structure_confluence_detected():
    result = MarketStructureConfluenceEngine().analyze(make_data())

    assert result.loc[0, "bullish_structure_confluence"]
    assert not result.loc[0, "bearish_structure_confluence"]
    assert result.loc[0, "market_structure_direction"] == "bullish"


def test_bearish_structure_confluence_detected():
    data = make_data()

    data["bullish_bos"] = False
    data["bullish_mss"] = False
    data["bullish_structure"] = False

    data["bearish_bos"] = True
    data["bearish_mss"] = True
    data["bearish_structure"] = True

    result = MarketStructureConfluenceEngine().analyze(data)

    assert result.loc[0, "bearish_structure_confluence"]
    assert not result.loc[0, "bullish_structure_confluence"]
    assert result.loc[0, "market_structure_direction"] == "bearish"


def test_all_bullish_components_produce_maximum_score():
    data = make_data()
    data["bullish_choch"] = True

    result = MarketStructureConfluenceEngine().analyze(data)

    assert result.loc[0, "bullish_structure_score"] == 9


def test_all_bearish_components_produce_maximum_score():
    data = make_data()

    data["bullish_bos"] = False
    data["bullish_mss"] = False
    data["bullish_structure"] = False

    data["bearish_bos"] = True
    data["bearish_mss"] = True
    data["bearish_choch"] = True
    data["bearish_structure"] = True

    result = MarketStructureConfluenceEngine().analyze(data)

    assert result.loc[0, "bearish_structure_score"] == 9


def test_signal_below_minimum_score_is_rejected():
    data = make_data()
    data["bullish_mss"] = False
    data["bullish_structure"] = False

    result = MarketStructureConfluenceEngine().analyze(data)

    assert result.loc[0, "bullish_structure_score"] == 2
    assert not result.loc[0, "market_structure_signal"]


def test_opposing_qualifying_signals_create_conflict():
    data = make_data()

    data["bearish_bos"] = True
    data["bearish_mss"] = True
    data["bearish_structure"] = True

    result = MarketStructureConfluenceEngine().analyze(data)

    assert result.loc[0, "structure_conflict"]
    assert not result.loc[0, "market_structure_signal"]
    assert result.loc[0, "market_structure_direction"] == "neutral"


def test_custom_weights_change_score():
    config = MarketStructureConfluenceConfig(
        bos_weight=4,
        mss_weight=1,
        choch_weight=3,
        structure_weight=2,
        minimum_score=4,
    )

    result = MarketStructureConfluenceEngine(config).analyze(make_data())

    assert result.loc[0, "bullish_structure_score"] == 7


def test_zero_one_inputs_are_accepted():
    data = make_data().astype(int)

    result = MarketStructureConfluenceEngine().analyze(data)

    assert result.loc[0, "bullish_structure_confluence"]


def test_missing_required_columns_are_rejected():
    data = make_data().drop(columns=["bullish_bos"])

    with pytest.raises(ValueError, match="Missing required columns"):
        MarketStructureConfluenceEngine().analyze(data)


def test_missing_signal_values_are_rejected():
    data = make_data()
    data["bullish_bos"] = data["bullish_bos"].astype(object)
    data.loc[0, "bullish_bos"] = None

    with pytest.raises(ValueError, match="cannot contain missing"):
        MarketStructureConfluenceEngine().analyze(data)


def test_invalid_signal_values_are_rejected():
    data = make_data()
    data["bullish_mss"] = data["bullish_mss"].astype(object)
    data.loc[0, "bullish_mss"] = "yes"

    with pytest.raises(ValueError, match="boolean or 0/1"):
        MarketStructureConfluenceEngine().analyze(data)


def test_empty_dataframe_is_rejected():
    data = make_data().iloc[0:0]

    with pytest.raises(ValueError, match="cannot be empty"):
        MarketStructureConfluenceEngine().analyze(data)


def test_non_dataframe_input_is_rejected():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        MarketStructureConfluenceEngine().analyze([])


def test_invalid_minimum_score_is_rejected():
    config = MarketStructureConfluenceConfig(minimum_score=0)

    with pytest.raises(ValueError, match="positive number"):
        MarketStructureConfluenceEngine(config)


def test_negative_weight_is_rejected():
    config = MarketStructureConfluenceConfig(bos_weight=-1)

    with pytest.raises(ValueError, match="non-negative numbers"):
        MarketStructureConfluenceEngine(config)


def test_input_dataframe_is_not_modified():
    data = make_data()
    original = data.copy(deep=True)

    MarketStructureConfluenceEngine().analyze(data)

    pd.testing.assert_frame_equal(data, original)