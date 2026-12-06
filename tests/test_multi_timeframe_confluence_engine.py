import pandas as pd
import pytest

from python.ict.multi_timeframe_confluence_engine import (
    MultiTimeframeConfluenceEngine,
    MultiTimeframeConfluenceConfig,
)


def make_data():
    return pd.DataFrame({
        "htf_bullish": [True],
        "htf_bearish": [False],
        "mtf_bullish": [True],
        "mtf_bearish": [False],
        "ltf_bullish": [False],
        "ltf_bearish": [False],
    })


def test_bullish_multi_timeframe_confluence_detected():
    result = MultiTimeframeConfluenceEngine().analyze(make_data())

    assert result.loc[0, "bullish_mtf_confluence"]
    assert not result.loc[0, "bearish_mtf_confluence"]
    assert result.loc[0, "multi_timeframe_direction"] == "bullish"


def test_bearish_multi_timeframe_confluence_detected():
    data = make_data()

    data["htf_bullish"] = False
    data["mtf_bullish"] = False
    data["htf_bearish"] = True
    data["mtf_bearish"] = True

    result = MultiTimeframeConfluenceEngine().analyze(data)

    assert result.loc[0, "bearish_mtf_confluence"]
    assert result.loc[0, "multi_timeframe_direction"] == "bearish"


def test_all_bullish_timeframes_produce_maximum_score():
    data = make_data()
    data["ltf_bullish"] = True

    result = MultiTimeframeConfluenceEngine().analyze(data)

    assert result.loc[0, "bullish_mtf_score"] == 6


def test_all_bearish_timeframes_produce_maximum_score():
    data = make_data()

    data["htf_bullish"] = False
    data["mtf_bullish"] = False
    data["ltf_bullish"] = False

    data["htf_bearish"] = True
    data["mtf_bearish"] = True
    data["ltf_bearish"] = True

    result = MultiTimeframeConfluenceEngine().analyze(data)

    assert result.loc[0, "bearish_mtf_score"] == 6


def test_lower_timeframe_cannot_override_bearish_htf():
    data = make_data()

    data["htf_bullish"] = False
    data["htf_bearish"] = True
    data["mtf_bullish"] = True
    data["ltf_bullish"] = True

    result = MultiTimeframeConfluenceEngine().analyze(data)

    assert result.loc[0, "bullish_mtf_score"] == 3
    assert not result.loc[0, "bullish_mtf_confluence"]
    assert result.loc[0, "multi_timeframe_direction"] == "neutral"


def test_signal_below_minimum_score_is_rejected():
    data = make_data()
    data["mtf_bullish"] = False

    result = MultiTimeframeConfluenceEngine().analyze(data)

    assert result.loc[0, "bullish_mtf_score"] == 3
    assert not result.loc[0, "multi_timeframe_signal"]


def test_ltf_confirmation_can_be_required():
    config = MultiTimeframeConfluenceConfig(
        require_ltf_confirmation=True
    )

    result = MultiTimeframeConfluenceEngine(config).analyze(make_data())

    assert not result.loc[0, "bullish_mtf_confluence"]


def test_ltf_confirmation_allows_aligned_signal():
    config = MultiTimeframeConfluenceConfig(
        require_ltf_confirmation=True
    )
    data = make_data()
    data["ltf_bullish"] = True

    result = MultiTimeframeConfluenceEngine(config).analyze(data)

    assert result.loc[0, "bullish_mtf_confluence"]


def test_htf_alignment_requirement_can_be_disabled():
    config = MultiTimeframeConfluenceConfig(
        minimum_score=3,
        require_htf_alignment=False,
    )

    data = make_data()
    data["htf_bullish"] = False
    data["mtf_bullish"] = True
    data["ltf_bullish"] = True

    result = MultiTimeframeConfluenceEngine(config).analyze(data)

    assert result.loc[0, "bullish_mtf_confluence"]


def test_conflicting_signals_within_timeframe_are_rejected():
    data = make_data()
    data["htf_bearish"] = True

    result = MultiTimeframeConfluenceEngine().analyze(data)

    assert result.loc[0, "htf_conflict"]
    assert result.loc[0, "timeframe_conflict"]
    assert not result.loc[0, "multi_timeframe_signal"]


def test_custom_weights_change_score():
    config = MultiTimeframeConfluenceConfig(
        htf_weight=4,
        mtf_weight=1,
        ltf_weight=2,
        minimum_score=4,
    )

    result = MultiTimeframeConfluenceEngine(config).analyze(make_data())

    assert result.loc[0, "bullish_mtf_score"] == 5


def test_zero_one_inputs_are_accepted():
    data = make_data().astype(int)

    result = MultiTimeframeConfluenceEngine().analyze(data)

    assert result.loc[0, "bullish_mtf_confluence"]


def test_missing_required_columns_are_rejected():
    data = make_data().drop(columns=["htf_bullish"])

    with pytest.raises(ValueError, match="Missing required columns"):
        MultiTimeframeConfluenceEngine().analyze(data)


def test_missing_signal_values_are_rejected():
    data = make_data()
    data["htf_bullish"] = data["htf_bullish"].astype(object)
    data.loc[0, "htf_bullish"] = None

    with pytest.raises(ValueError, match="cannot contain missing"):
        MultiTimeframeConfluenceEngine().analyze(data)


def test_invalid_signal_values_are_rejected():
    data = make_data()
    data["mtf_bullish"] = data["mtf_bullish"].astype(object)
    data.loc[0, "mtf_bullish"] = "yes"

    with pytest.raises(ValueError, match="boolean or 0/1"):
        MultiTimeframeConfluenceEngine().analyze(data)


def test_empty_dataframe_is_rejected():
    data = make_data().iloc[0:0]

    with pytest.raises(ValueError, match="cannot be empty"):
        MultiTimeframeConfluenceEngine().analyze(data)


def test_non_dataframe_input_is_rejected():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        MultiTimeframeConfluenceEngine().analyze([])


def test_invalid_minimum_score_is_rejected():
    config = MultiTimeframeConfluenceConfig(minimum_score=0)

    with pytest.raises(ValueError, match="minimum_score"):
        MultiTimeframeConfluenceEngine(config)


def test_minimum_score_above_maximum_is_rejected():
    config = MultiTimeframeConfluenceConfig(minimum_score=7)

    with pytest.raises(ValueError, match="maximum possible score"):
        MultiTimeframeConfluenceEngine(config)


def test_negative_weight_is_rejected():
    config = MultiTimeframeConfluenceConfig(htf_weight=-1)

    with pytest.raises(ValueError, match="non-negative numbers"):
        MultiTimeframeConfluenceEngine(config)


def test_input_dataframe_is_not_modified():
    data = make_data()
    original = data.copy(deep=True)

    MultiTimeframeConfluenceEngine().analyze(data)

    pd.testing.assert_frame_equal(data, original)