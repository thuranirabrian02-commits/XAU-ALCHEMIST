
import numpy as np
import pandas as pd
import pytest

from python.ict.smt_divergence_strength_engine import (
    SMTDivergenceStrengthEngine,
    SMTStrengthConfig,
)


def make_data(rows=30):
    x = np.arange(rows, dtype=float)

    return pd.DataFrame({
        "open": 100 + x * 0.1,
        "high": 102 + x * 0.1,
        "low": 98 + x * 0.1,
        "close": 100 + x * 0.1,
    })


def make_engine(config=None):
    return SMTDivergenceStrengthEngine(config=config)


def test_default_configuration():
    config = SMTStrengthConfig()

    assert config.max_signal_age == 10
    assert config.max_pivot_distance == 10
    assert config.multi_symbol_weight == 0.30


def test_rejects_invalid_signal_age():
    with pytest.raises(ValueError):
        SMTStrengthConfig(max_signal_age=-1)


def test_rejects_boolean_signal_age():
    with pytest.raises(TypeError):
        SMTStrengthConfig(max_signal_age=True)


def test_rejects_invalid_pivot_distance():
    with pytest.raises(ValueError):
        SMTStrengthConfig(max_pivot_distance=-1)


def test_rejects_invalid_technical_weights():
    with pytest.raises(ValueError):
        SMTStrengthConfig(
            magnitude_weight=0.5,
            alignment_weight=0.5,
            recency_weight=0.5,
        )


def test_rejects_invalid_multi_symbol_weight():
    with pytest.raises(ValueError):
        SMTStrengthConfig(multi_symbol_weight=1.5)


def test_requires_comparison_instruments():
    with pytest.raises(ValueError):
        make_engine().run(make_data(), {})


def test_rejects_invalid_comparison_mapping():
    with pytest.raises(TypeError):
        make_engine().run(make_data(), [make_data()])


def test_rejects_empty_symbol():
    with pytest.raises(ValueError):
        make_engine().run(
            make_data(),
            {"": make_data()},
        )


def test_rejects_non_dataframe_comparison():
    with pytest.raises(TypeError):
        make_engine().run(
            make_data(),
            {"DXY": "invalid"},
        )


def test_output_preserves_original_columns():
    primary = make_data()
    comparison = make_data()

    result = make_engine().run(
        primary,
        {"DXY": comparison},
    )

    for column in ("open", "high", "low", "close"):
        pd.testing.assert_series_equal(
            result[column],
            primary[column],
        )


def test_output_contains_all_strength_columns():
    result = make_engine().run(
        make_data(),
        {"DXY": make_data()},
    )

    for column in SMTDivergenceStrengthEngine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_output_preserves_index_and_length():
    primary = make_data()

    result = make_engine().run(
        primary,
        {"DXY": make_data()},
    )

    assert len(result) == len(primary)
    assert result.index.equals(primary.index)


def test_scores_are_bounded_between_zero_and_one_hundred():
    result = make_engine().run(
        make_data(),
        {"DXY": make_data()},
    )

    score_columns = [
        "bullish_smt_technical_score",
        "bearish_smt_technical_score",
        "bullish_smt_multi_symbol_score",
        "bearish_smt_multi_symbol_score",
        "bullish_smt_strength_score",
        "bearish_smt_strength_score",
    ]

    for column in score_columns:
        assert result[column].between(0, 100).all()


def test_single_comparison_uses_technical_only_mode():
    result = make_engine().run(
        make_data(),
        {"DXY": make_data()},
    )

    assert (result["bullish_smt_multi_symbol_score"] == 0).all()
    assert (result["bearish_smt_multi_symbol_score"] == 0).all()


def test_classification_values_are_valid():
    result = make_engine().run(
        make_data(),
        {"DXY": make_data()},
    )

    allowed = {
        "none",
        "weak",
        "moderate",
        "strong",
        "very_strong",
        "conflicting",
    }

    assert set(result["smt_strength_classification"]).issubset(allowed)


def test_neutral_market_has_no_strength_direction():
    result = make_engine().run(
        make_data(),
        {"DXY": make_data()},
    )

    assert (result["smt_strength_direction"] == "neutral").all()


def test_no_signal_age_is_minus_one():
    result = make_engine().run(
        make_data(),
        {"DXY": make_data()},
    )

    assert (result["smt_strength_age"] == -1).all()


def test_multi_symbol_mode_accepts_two_comparisons():
    result = make_engine().run(
        make_data(),
        {
            "DXY": make_data(),
            "EURUSD": make_data(),
        },
    )

    assert "bullish_smt_strength_score" in result.columns
    assert "bearish_smt_strength_score" in result.columns


def test_custom_weights_are_accepted():
    config = SMTStrengthConfig(
        magnitude_weight=0.50,
        alignment_weight=0.30,
        recency_weight=0.20,
    )

    assert config.magnitude_weight == 0.50

