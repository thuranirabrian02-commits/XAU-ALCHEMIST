
import numpy as np
import pandas as pd
import pytest

from python.ict.multi_timeframe_smt_confluence_engine import (
    MultiTimeframeSMTConfluenceConfig,
    MultiTimeframeSMTConfluenceEngine,
)


class FakeSMTEngine:
    def detect_smt(self, primary, comparison):
        return pd.DataFrame(
            {
                "bullish_smt": comparison["bullish_signal"].astype(bool),
                "bearish_smt": comparison["bearish_signal"].astype(bool),
            },
            index=primary.index,
        )


def make_pair(
    bullish_positions=(),
    bearish_positions=(),
    length=8,
):
    index = pd.RangeIndex(length)

    primary = pd.DataFrame(
        {
            "open": np.ones(length),
            "high": np.ones(length) * 2,
            "low": np.ones(length) * 0.5,
            "close": np.ones(length),
        },
        index=index,
    )

    comparison = pd.DataFrame(
        {
            "open": np.ones(length),
            "high": np.ones(length) * 2,
            "low": np.ones(length) * 0.5,
            "close": np.ones(length),
            "bullish_signal": False,
            "bearish_signal": False,
        },
        index=index,
    )

    for position in bullish_positions:
        comparison.iloc[
            position,
            comparison.columns.get_loc("bullish_signal"),
        ] = True

    for position in bearish_positions:
        comparison.iloc[
            position,
            comparison.columns.get_loc("bearish_signal"),
        ] = True

    return primary, comparison


def make_engine(config=None):
    return MultiTimeframeSMTConfluenceEngine(
        config=config,
        smt_engine=FakeSMTEngine(),
    )


def test_bullish_multitimeframe_confluence():
    data = {
        "D1": make_pair(bullish_positions=[7]),
        "H4": make_pair(bullish_positions=[7]),
    }

    result = make_engine().run(data)

    assert result.iloc[0]["multi_timeframe_smt_direction"] == "bullish"
    assert bool(result.iloc[0]["multi_timeframe_smt_signal"])
    assert result.iloc[0]["bullish_smt_count"] == 2
    assert result.iloc[0]["bullish_smt_weighted_points"] == 7
    assert result.iloc[0]["bullish_smt_confluence_score"] == 100.0


def test_bearish_multitimeframe_confluence():
    data = {
        "D1": make_pair(bearish_positions=[7]),
        "H4": make_pair(bearish_positions=[7]),
    }

    result = make_engine().run(data)

    assert result.iloc[0]["multi_timeframe_smt_direction"] == "bearish"
    assert bool(result.iloc[0]["multi_timeframe_smt_signal"])
    assert result.iloc[0]["bearish_smt_count"] == 2
    assert result.iloc[0]["bearish_smt_weighted_points"] == 7


def test_missing_timeframes_are_not_counted_as_confirmation():
    data = {
        "D1": make_pair(bullish_positions=[7]),
    }

    result = make_engine().run(data)

    assert result.iloc[0]["bullish_smt_count"] == 1
    assert result.iloc[0]["multi_timeframe_smt_direction"] == "neutral"
    assert not bool(result.iloc[0]["multi_timeframe_smt_signal"])


def test_opposing_timeframes_create_global_conflict():
    data = {
        "D1": make_pair(bullish_positions=[7]),
        "H4": make_pair(bearish_positions=[7]),
    }

    result = make_engine().run(data)

    assert bool(result.iloc[0]["smt_timeframe_conflict"])
    assert result.iloc[0]["multi_timeframe_smt_direction"] == "conflicting"
    assert not bool(result.iloc[0]["multi_timeframe_smt_signal"])


def test_both_directions_on_same_timeframe_create_conflict():
    data = {
        "D1": make_pair(
            bullish_positions=[7],
            bearish_positions=[7],
        ),
        "H4": make_pair(bullish_positions=[7]),
    }

    result = make_engine().run(data)

    assert bool(result.iloc[0]["D1_conflict"])
    assert "D1" in result.iloc[0]["conflicting_smt_timeframes"]
    assert bool(result.iloc[0]["smt_timeframe_conflict"])
    assert result.iloc[0]["multi_timeframe_smt_direction"] == "conflicting"


def test_old_signal_outside_age_window_is_ignored():
    data = {
        "D1": make_pair(bullish_positions=[2]),
        "H4": make_pair(bullish_positions=[7]),
    }

    result = make_engine().run(data)

    assert not bool(result.iloc[0]["D1_bullish_smt"])
    assert bool(result.iloc[0]["H4_bullish_smt"])
    assert result.iloc[0]["multi_timeframe_smt_direction"] == "neutral"


def test_recent_signal_age_is_reported():
    data = {
        "D1": make_pair(bullish_positions=[6]),
        "H4": make_pair(bullish_positions=[7]),
    }

    result = make_engine().run(data)

    assert result.iloc[0]["D1_bullish_age"] == 1
    assert result.iloc[0]["H4_bullish_age"] == 0


def test_latest_signal_is_used_when_multiple_events_exist():
    data = {
        "D1": make_pair(bullish_positions=[3, 7]),
        "H4": make_pair(bullish_positions=[7]),
    }

    result = make_engine().run(data)

    assert result.iloc[0]["D1_bullish_age"] == 0
    assert result.iloc[0]["multi_timeframe_smt_direction"] == "bullish"


def test_htf_alignment_is_required_by_default():
    data = {
        "H1": make_pair(bullish_positions=[7]),
        "M15": make_pair(bullish_positions=[7]),
    }

    result = make_engine().run(data)

    assert result.iloc[0]["bullish_smt_count"] == 2
    assert result.iloc[0]["multi_timeframe_smt_direction"] == "neutral"


def test_htf_alignment_requirement_can_be_disabled():
    config = MultiTimeframeSMTConfluenceConfig(
        require_htf_alignment=False,
        minimum_score=3,
    )

    data = {
        "H1": make_pair(bullish_positions=[7]),
        "M15": make_pair(bullish_positions=[7]),
    }

    result = make_engine(config).run(data)

    assert result.iloc[0]["multi_timeframe_smt_direction"] == "bullish"


def test_minimum_score_is_enforced():
    config = MultiTimeframeSMTConfluenceConfig(
        minimum_score=8,
    )

    data = {
        "D1": make_pair(bullish_positions=[7]),
        "H4": make_pair(bullish_positions=[7]),
    }

    result = make_engine(config).run(data)

    assert result.iloc[0]["bullish_smt_weighted_points"] == 7
    assert result.iloc[0]["multi_timeframe_smt_direction"] == "neutral"


def test_minimum_timeframes_is_enforced():
    config = MultiTimeframeSMTConfluenceConfig(
        minimum_timeframes=3,
    )

    data = {
        "D1": make_pair(bullish_positions=[7]),
        "H4": make_pair(bullish_positions=[7]),
    }

    result = make_engine(config).run(data)

    assert result.iloc[0]["bullish_smt_count"] == 2
    assert result.iloc[0]["multi_timeframe_smt_direction"] == "neutral"


def test_available_timeframe_weight_excludes_missing_timeframes():
    data = {
        "D1": make_pair(bullish_positions=[7]),
        "H4": make_pair(bullish_positions=[7]),
    }

    result = make_engine().run(data)

    assert result.iloc[0]["available_timeframe_weight"] == 7
    assert result.iloc[0]["bullish_smt_weighted_points"] == 7


def test_invalid_timeframe_is_rejected():
    data = {
        "W1": make_pair(bullish_positions=[7]),
    }

    with pytest.raises(ValueError, match="Unsupported timeframe"):
        make_engine().run(data)


def test_empty_timeframe_data_is_rejected():
    with pytest.raises(ValueError, match="At least one timeframe"):
        make_engine().run({})


def test_non_dictionary_input_is_rejected():
    with pytest.raises(TypeError, match="dictionary"):
        make_engine().run([])


def test_invalid_timeframe_pair_is_rejected():
    data = {
        "D1": make_pair()[0],
    }

    with pytest.raises(ValueError, match="primary_dataframe"):
        make_engine().run(data)


def test_missing_smt_result_column_is_rejected():
    class InvalidSMTEngine:
        def detect_smt(self, primary, comparison):
            return pd.DataFrame(
                {"bullish_smt": False},
                index=primary.index,
            )

    engine = MultiTimeframeSMTConfluenceEngine(
        smt_engine=InvalidSMTEngine()
    )

    with pytest.raises(ValueError, match="missing columns"):
        engine.run({"D1": make_pair()})


def test_result_is_a_single_row_dataframe():
    data = {
        "D1": make_pair(bullish_positions=[7]),
        "H4": make_pair(bullish_positions=[7]),
    }

    result = make_engine().analyze(data)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 1
    assert "multi_timeframe_smt_direction" in result.columns
