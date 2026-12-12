
import pandas as pd
import pytest

from python.ict.htf_market_structure_bias_engine import (
    HTFMarketStructureBiasEngine,
    HTFMarketStructureBiasConfig,
)


def make_data(bullish=False, bearish=False):
    return pd.DataFrame(
        {
            "bullish_structure": [bullish],
            "bearish_structure": [bearish],
        }
    )


def make_engine(**kwargs):
    return HTFMarketStructureBiasEngine(
        HTFMarketStructureBiasConfig(**kwargs)
    )


def test_bullish_market_structure_alignment():
    engine = make_engine()

    result = engine.analyze({
        "D1": make_data(bullish=True),
        "H4": make_data(bullish=True),
    })

    row = result.iloc[0]

    assert row["market_structure_bias"] == "bullish"
    assert row["bullish_market_structure_confirmed"]
    assert row["market_structure_bias_signal"]


def test_bearish_market_structure_alignment():
    engine = make_engine()

    result = engine.analyze({
        "D1": make_data(bearish=True),
        "H4": make_data(bearish=True),
    })

    row = result.iloc[0]

    assert row["market_structure_bias"] == "bearish"
    assert row["bearish_market_structure_confirmed"]
    assert row["market_structure_bias_signal"]


def test_opposing_timeframes_create_conflict():
    engine = make_engine()

    result = engine.analyze({
        "D1": make_data(bullish=True),
        "H4": make_data(bearish=True),
    })

    row = result.iloc[0]

    assert row["market_structure_bias"] == "conflicting"
    assert row["market_structure_conflict"]
    assert not row["market_structure_bias_signal"]


def test_same_timeframe_opposing_structure_creates_conflict():
    engine = make_engine()

    result = engine.analyze({
        "D1": make_data(bullish=True, bearish=True),
        "H4": make_data(bullish=True),
    })

    row = result.iloc[0]

    assert row["market_structure_conflict"]
    assert "D1" in row["conflicting_timeframes"]
    assert not row["market_structure_bias_signal"]


def test_neutral_structure_is_not_directional_confirmation():
    engine = make_engine()

    result = engine.analyze({
        "D1": make_data(),
        "H4": make_data(),
    })

    row = result.iloc[0]

    assert row["market_structure_bias"] == "neutral"
    assert row["neutral_timeframe_count"] == 2
    assert not row["market_structure_bias_signal"]


def test_missing_timeframe_is_not_counted():
    engine = make_engine()

    result = engine.analyze({
        "D1": make_data(bullish=True),
    })

    row = result.iloc[0]

    assert row["available_timeframe_count"] == 1
    assert row["bullish_timeframe_count"] == 1
    assert not row["market_structure_bias_signal"]


def test_missing_timeframe_does_not_add_weight():
    engine = make_engine()

    result = engine.analyze({
        "D1": make_data(bullish=True),
    })

    assert result.iloc[0]["available_weight"] == 4.0


def test_weighted_bias_score():
    engine = make_engine(
        require_required_timeframe_alignment=False,
        minimum_timeframes=2,
    )

    result = engine.analyze({
        "D1": make_data(bullish=True),
        "H4": make_data(bullish=True),
        "H1": make_data(bearish=True),
    })

    row = result.iloc[0]

    assert row["bullish_weight"] == 7.0
    assert row["available_weight"] == 9.0
    assert row["bullish_bias_score"] == pytest.approx(
        7 / 9 * 100
    )


def test_required_timeframe_alignment_is_enforced():
    engine = make_engine()

    result = engine.analyze({
        "D1": make_data(bullish=True),
        "H1": make_data(bullish=True),
        "H4": make_data(),
    })

    assert not result.iloc[0]["bullish_market_structure_confirmed"]


def test_required_timeframe_alignment_can_be_disabled():
    engine = make_engine(
        require_required_timeframe_alignment=False,
        minimum_score=60,
    )

    result = engine.analyze({
        "D1": make_data(bullish=True),
        "H1": make_data(bullish=True),
    })

    assert result.iloc[0]["bullish_market_structure_confirmed"]


def test_minimum_score_is_enforced():
    engine = make_engine(
        minimum_score=90,
        require_required_timeframe_alignment=False,
    )

    result = engine.analyze({
        "D1": make_data(bullish=True),
        "H4": make_data(bullish=True),
        "H1": make_data(bearish=True),
    })

    assert not result.iloc[0]["market_structure_bias_signal"]


def test_minimum_timeframe_count_is_enforced():
    engine = make_engine(
        minimum_timeframes=3,
        require_required_timeframe_alignment=False,
    )

    result = engine.analyze({
        "D1": make_data(bullish=True),
        "H4": make_data(bullish=True),
    })

    assert not result.iloc[0]["market_structure_bias_signal"]


def test_latest_row_is_used():
    engine = make_engine()

    data = pd.DataFrame({
        "bullish_structure": [True, False],
        "bearish_structure": [False, True],
    })

    result = engine.analyze({
        "D1": data,
        "H4": make_data(bearish=True),
    })

    assert result.iloc[0]["market_structure_bias"] == "bearish"


def test_neutral_timeframe_does_not_create_conflict():
    engine = make_engine()

    result = engine.analyze({
        "D1": make_data(bullish=True),
        "H4": make_data(),
    })

    row = result.iloc[0]

    assert row["market_structure_bias"] == "bullish"
    assert not row["market_structure_conflict"]


def test_run_matches_analyze():
    engine = make_engine()

    data = {
        "D1": make_data(bullish=True),
        "H4": make_data(bullish=True),
    }

    pd.testing.assert_frame_equal(
        engine.analyze(data),
        engine.run(data),
    )


def test_invalid_input_type_is_rejected():
    engine = make_engine()

    with pytest.raises(TypeError):
        engine.analyze([make_data()])


def test_empty_input_is_rejected():
    engine = make_engine()

    with pytest.raises(ValueError):
        engine.analyze({})


def test_unknown_timeframe_is_rejected():
    engine = make_engine()

    with pytest.raises(ValueError):
        engine.analyze({
            "W1": make_data(bullish=True),
        })


def test_non_dataframe_timeframe_data_is_rejected():
    engine = make_engine()

    with pytest.raises(TypeError):
        engine.analyze({"D1": [True, False]})


def test_missing_required_column_is_rejected():
    engine = make_engine()

    invalid = pd.DataFrame({
        "bullish_structure": [True],
    })

    with pytest.raises(ValueError):
        engine.analyze({"D1": invalid})


def test_missing_flag_values_are_rejected():
    engine = make_engine()

    invalid = pd.DataFrame({
        "bullish_structure": [True],
        "bearish_structure": [None],
    })

    with pytest.raises(ValueError):
        engine.analyze({"D1": invalid})


def test_invalid_flag_values_are_rejected():
    engine = make_engine()

    invalid = pd.DataFrame({
        "bullish_structure": ["yes"],
        "bearish_structure": [False],
    })

    with pytest.raises(ValueError):
        engine.analyze({"D1": invalid})


def test_empty_dataframe_is_rejected():
    engine = make_engine()

    invalid = pd.DataFrame(
        columns=[
            "bullish_structure",
            "bearish_structure",
        ]
    )

    with pytest.raises(ValueError):
        engine.analyze({"D1": invalid})


def test_invalid_weight_is_rejected():
    config = HTFMarketStructureBiasConfig(
        timeframe_weights={"D1": -1}
    )

    with pytest.raises(ValueError):
        HTFMarketStructureBiasEngine(config)


def test_invalid_minimum_score_is_rejected():
    config = HTFMarketStructureBiasConfig(
        minimum_score=0
    )

    with pytest.raises(ValueError):
        HTFMarketStructureBiasEngine(config)


def test_duplicate_required_timeframes_are_rejected():
    config = HTFMarketStructureBiasConfig(
        required_timeframes=("D1", "D1")
    )

    with pytest.raises(ValueError):
        HTFMarketStructureBiasEngine(config)


def test_required_timeframe_without_weight_is_rejected():
    config = HTFMarketStructureBiasConfig(
        timeframe_weights={"D1": 4.0},
        required_timeframes=("H4",),
    )

    with pytest.raises(ValueError):
        HTFMarketStructureBiasEngine(config)


def test_result_is_single_row_dataframe():
    engine = make_engine()

    result = engine.analyze({
        "D1": make_data(bullish=True),
        "H4": make_data(bullish=True),
    })

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 1
