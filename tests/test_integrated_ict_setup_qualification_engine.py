
import pandas as pd
import pytest

from python.ict.integrated_ict_setup_qualification_engine import (
    IntegratedICTSetupQualificationConfig,
    IntegratedICTSetupQualificationEngine,
)


def make_signals(rows=1):
    data = {
        "bullish_structure": [True] * rows,
        "bullish_liquidity": [True] * rows,
        "bullish_displacement": [True] * rows,
        "bullish_fvg": [True] * rows,
        "bullish_mss": [True] * rows,
        "bullish_mtf_alignment": [True] * rows,
        "bullish_premium_discount": [True] * rows,
        "bearish_structure": [False] * rows,
        "bearish_liquidity": [False] * rows,
        "bearish_displacement": [False] * rows,
        "bearish_fvg": [False] * rows,
        "bearish_mss": [False] * rows,
        "bearish_mtf_alignment": [False] * rows,
        "bearish_premium_discount": [False] * rows,
        "news_blocked": [False] * rows,
        "volatility_acceptable": [True] * rows,
    }

    return pd.DataFrame(data)


def test_returns_dataframe():
    result = IntegratedICTSetupQualificationEngine().analyze(
        make_signals()
    )

    assert isinstance(result, pd.DataFrame)


def test_preserves_original_input_columns():
    signals = make_signals()
    result = IntegratedICTSetupQualificationEngine().analyze(signals)

    for column in signals.columns:
        assert column in result.columns


def test_does_not_modify_original_input():
    signals = make_signals()
    original = signals.copy()

    IntegratedICTSetupQualificationEngine().analyze(signals)

    pd.testing.assert_frame_equal(signals, original)


def test_creates_all_output_columns():
    result = IntegratedICTSetupQualificationEngine().analyze(
        make_signals()
    )

    for column in IntegratedICTSetupQualificationEngine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_strong_bullish_setup_qualifies():
    result = IntegratedICTSetupQualificationEngine().analyze(
        make_signals()
    )

    assert result.loc[0, "setup_direction"] == "BULLISH"
    assert result.loc[0, "setup_qualification"] == "QUALIFIED"


def test_strong_bearish_setup_qualifies():
    signals = make_signals()

    for column in (
        "bullish_structure",
        "bullish_liquidity",
        "bullish_displacement",
        "bullish_fvg",
        "bullish_mss",
        "bullish_mtf_alignment",
        "bullish_premium_discount",
    ):
        signals[column] = False

    for column in (
        "bearish_structure",
        "bearish_liquidity",
        "bearish_displacement",
        "bearish_fvg",
        "bearish_mss",
        "bearish_mtf_alignment",
        "bearish_premium_discount",
    ):
        signals[column] = True

    result = IntegratedICTSetupQualificationEngine().analyze(signals)

    assert result.loc[0, "setup_direction"] == "BEARISH"
    assert result.loc[0, "setup_qualification"] == "QUALIFIED"


def test_scores_are_normalized_to_100():
    result = IntegratedICTSetupQualificationEngine().analyze(
        make_signals()
    )

    assert result.loc[0, "bullish_setup_score"] == 100.0
    assert result.loc[0, "bearish_setup_score"] == 0.0


def test_confirmation_counts_are_correct():
    result = IntegratedICTSetupQualificationEngine().analyze(
        make_signals()
    )

    assert result.loc[0, "bullish_confirmation_count"] == 7
    assert result.loc[0, "bearish_confirmation_count"] == 0


def test_news_block_rejects_setup():
    signals = make_signals()
    signals["news_blocked"] = True

    result = IntegratedICTSetupQualificationEngine().analyze(signals)

    assert result.loc[0, "news_filter_passed"] == False
    assert result.loc[0, "setup_qualification"] == "REJECTED"
    assert "news filter blocked" in result.loc[
        0, "setup_qualification_reasons"
    ]


def test_unacceptable_volatility_rejects_setup():
    signals = make_signals()
    signals["volatility_acceptable"] = False

    result = IntegratedICTSetupQualificationEngine().analyze(signals)

    assert result.loc[0, "volatility_filter_passed"] == False
    assert result.loc[0, "setup_qualification"] == "REJECTED"


def test_neutral_setup_is_rejected():
    signals = make_signals()

    for column in (
        "bullish_structure",
        "bullish_liquidity",
        "bullish_displacement",
        "bullish_fvg",
        "bullish_mss",
        "bullish_mtf_alignment",
        "bullish_premium_discount",
    ):
        signals[column] = False

    result = IntegratedICTSetupQualificationEngine().analyze(signals)

    assert result.loc[0, "setup_direction"] == "NEUTRAL"
    assert result.loc[0, "setup_qualification"] == "REJECTED"


def test_conflicting_directions_are_detected():
    signals = make_signals()

    for column in (
        "bearish_structure",
        "bearish_liquidity",
        "bearish_displacement",
        "bearish_mss",
    ):
        signals[column] = True

    result = IntegratedICTSetupQualificationEngine().analyze(signals)

    assert result.loc[0, "setup_conflict"] == True
    assert result.loc[0, "setup_qualification"] == "REJECTED"


def test_weak_directional_setup_is_watchlist():
    signals = make_signals()

    for column in (
        "bullish_displacement",
        "bullish_fvg",
        "bullish_mss",
        "bullish_mtf_alignment",
        "bullish_premium_discount",
    ):
        signals[column] = False

    result = IntegratedICTSetupQualificationEngine().analyze(signals)

    assert result.loc[0, "setup_direction"] == "BULLISH"
    assert result.loc[0, "setup_qualification"] == "WATCHLIST"


def test_custom_score_threshold_is_respected():
    config = IntegratedICTSetupQualificationConfig(
        qualification_score=90
    )

    signals = make_signals()

    for column in (
        "bullish_displacement",
        "bullish_fvg",
        "bullish_mss",
    ):
        signals[column] = False

    result = IntegratedICTSetupQualificationEngine(config).analyze(
        signals
    )

    assert result.loc[0, "setup_qualification"] == "WATCHLIST"


def test_custom_minimum_confirmations_is_respected():
    config = IntegratedICTSetupQualificationConfig(
        minimum_confirmations=8
    )

    result = IntegratedICTSetupQualificationEngine(config).analyze(
        make_signals()
    )

    assert result.loc[0, "setup_qualification"] == "WATCHLIST"


def test_news_filter_can_be_disabled():
    config = IntegratedICTSetupQualificationConfig(
        block_on_news=False
    )

    signals = make_signals()
    signals["news_blocked"] = True

    result = IntegratedICTSetupQualificationEngine(config).analyze(
        signals
    )

    assert result.loc[0, "news_filter_passed"] == True
    assert result.loc[0, "setup_qualification"] == "QUALIFIED"


def test_volatility_filter_can_be_disabled():
    config = IntegratedICTSetupQualificationConfig(
        require_volatility_acceptable=False
    )

    signals = make_signals()
    signals["volatility_acceptable"] = False

    result = IntegratedICTSetupQualificationEngine(config).analyze(
        signals
    )

    assert result.loc[0, "volatility_filter_passed"] == True
    assert result.loc[0, "setup_qualification"] == "QUALIFIED"


def test_multiple_rows_are_processed_independently():
    signals = make_signals(rows=3)

    signals.loc[1, "news_blocked"] = True

    for column in (
        "bullish_structure",
        "bullish_liquidity",
        "bullish_displacement",
        "bullish_fvg",
        "bullish_mss",
        "bullish_mtf_alignment",
        "bullish_premium_discount",
    ):
        signals.loc[2, column] = False

    result = IntegratedICTSetupQualificationEngine().analyze(signals)

    assert result.loc[0, "setup_qualification"] == "QUALIFIED"
    assert result.loc[1, "setup_qualification"] == "REJECTED"
    assert result.loc[2, "setup_qualification"] == "REJECTED"


def test_summary_is_attached():
    result = IntegratedICTSetupQualificationEngine().analyze(
        make_signals(rows=3)
    )

    assert "summary" in result.attrs
    assert result.attrs["summary"]["observations"] == 3
    assert result.attrs["summary"]["qualified_setups"] == 3


def test_run_alias_returns_dataframe():
    result = IntegratedICTSetupQualificationEngine().run(
        make_signals()
    )

    assert isinstance(result, pd.DataFrame)


def test_missing_required_columns_are_rejected():
    signals = make_signals().drop(columns=["bullish_structure"])

    with pytest.raises(ValueError, match="Missing required input columns"):
        IntegratedICTSetupQualificationEngine().analyze(signals)


def test_missing_signal_values_are_rejected():
    signals = make_signals()

    # Convert Boolean dtype to object so Pandas accepts None.
    signals["bullish_structure"] = (
        signals["bullish_structure"].astype(object)
    )

    signals.loc[0, "bullish_structure"] = None

    with pytest.raises(ValueError, match="contains missing values"):
        IntegratedICTSetupQualificationEngine().analyze(signals)


def test_invalid_signal_values_are_rejected():
    signals = make_signals()
    signals["bullish_structure"] = ["yes"]

    with pytest.raises(ValueError, match="only boolean or 0/1"):
        IntegratedICTSetupQualificationEngine().analyze(signals)


def test_empty_dataframe_is_rejected():
    signals = make_signals().iloc[0:0]

    with pytest.raises(ValueError, match="cannot be empty"):
        IntegratedICTSetupQualificationEngine().analyze(signals)


def test_non_dataframe_input_is_rejected():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        IntegratedICTSetupQualificationEngine().analyze([])


def test_negative_weight_is_rejected():
    with pytest.raises(ValueError, match="non-negative integers"):
        IntegratedICTSetupQualificationConfig(
            bullish_weights={"bullish_structure": -1}
        )


def test_invalid_qualification_threshold_is_rejected():
    with pytest.raises(ValueError, match="cannot exceed 100"):
        IntegratedICTSetupQualificationConfig(
            qualification_score=101
        )


def test_overlapping_signal_columns_are_rejected():
    with pytest.raises(ValueError, match="overlap"):
        IntegratedICTSetupQualificationConfig(
            bullish_weights={"shared_signal": 10},
            bearish_weights={"shared_signal": 10},
        )
