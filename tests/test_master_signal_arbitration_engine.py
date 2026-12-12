
import pandas as pd
import pytest

from python.ict.master_signal_arbitration_engine import (
    MasterSignalArbitrationConfig,
    MasterSignalArbitrationEngine,
)


def make_setups(rows=1):
    return pd.DataFrame(
        {
            "setup_direction": ["BULLISH"] * rows,
            "setup_qualification": ["QUALIFIED"] * rows,
            "bullish_setup_score": [90.0] * rows,
            "bearish_setup_score": [10.0] * rows,
            "bullish_confirmation_count": [6] * rows,
            "bearish_confirmation_count": [1] * rows,
            "setup_conflict": [False] * rows,
            "news_filter_passed": [True] * rows,
            "volatility_filter_passed": [True] * rows,
        }
    )


def make_bearish_setup():
    signals = make_setups()
    signals["setup_direction"] = "BEARISH"
    signals["bullish_setup_score"] = 10.0
    signals["bearish_setup_score"] = 90.0
    signals["bullish_confirmation_count"] = 1
    signals["bearish_confirmation_count"] = 6
    return signals


def test_returns_dataframe():
    result = MasterSignalArbitrationEngine().analyze(make_setups())

    assert isinstance(result, pd.DataFrame)


def test_preserves_original_input_columns():
    signals = make_setups()
    result = MasterSignalArbitrationEngine().analyze(signals)

    for column in signals.columns:
        assert column in result.columns


def test_does_not_modify_original_input():
    signals = make_setups()
    original = signals.copy()

    MasterSignalArbitrationEngine().analyze(signals)

    pd.testing.assert_frame_equal(signals, original)


def test_creates_all_output_columns():
    result = MasterSignalArbitrationEngine().analyze(make_setups())

    for column in MasterSignalArbitrationEngine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_strong_bullish_setup_is_approved():
    result = MasterSignalArbitrationEngine().analyze(make_setups())

    assert result.loc[0, "final_signal"] == "BUY"
    assert result.loc[0, "final_signal_direction"] == "BULLISH"
    assert result.loc[0, "arbitration_status"] == "APPROVED"


def test_strong_bearish_setup_is_approved():
    result = MasterSignalArbitrationEngine().analyze(
        make_bearish_setup()
    )

    assert result.loc[0, "final_signal"] == "SELL"
    assert result.loc[0, "final_signal_direction"] == "BEARISH"
    assert result.loc[0, "arbitration_status"] == "APPROVED"


def test_unqualified_setup_is_rejected():
    signals = make_setups()
    signals["setup_qualification"] = "WATCHLIST"

    result = MasterSignalArbitrationEngine().analyze(signals)

    assert result.loc[0, "final_signal"] == "NONE"
    assert result.loc[0, "arbitration_status"] == "REJECTED"
    assert "not qualified" in result.loc[0, "arbitration_reason"]


def test_rejected_qualification_is_not_approved():
    signals = make_setups()
    signals["setup_qualification"] = "REJECTED"

    result = MasterSignalArbitrationEngine().analyze(signals)

    assert result.loc[0, "final_signal"] == "NONE"
    assert result.loc[0, "arbitration_status"] == "REJECTED"


def test_score_below_minimum_is_rejected():
    signals = make_setups()
    signals["bullish_setup_score"] = 65.0
    signals["bearish_setup_score"] = 10.0

    result = MasterSignalArbitrationEngine().analyze(signals)

    assert result.loc[0, "arbitration_status"] == "REJECTED"
    assert "score below minimum" in result.loc[
        0, "arbitration_reason"
    ]


def test_insufficient_confirmations_are_rejected():
    signals = make_setups()
    signals["bullish_confirmation_count"] = 2

    result = MasterSignalArbitrationEngine().analyze(signals)

    assert result.loc[0, "arbitration_status"] == "REJECTED"
    assert "insufficient confirmations" in result.loc[
        0, "arbitration_reason"
    ]


def test_small_directional_score_difference_is_rejected():
    signals = make_setups()
    signals["bullish_setup_score"] = 85.0
    signals["bearish_setup_score"] = 80.0

    result = MasterSignalArbitrationEngine().analyze(signals)

    assert result.loc[0, "arbitration_status"] == "REJECTED"
    assert "directional score advantage below minimum" in result.loc[
        0, "arbitration_reason"
    ]


def test_conflicting_setup_is_rejected():
    signals = make_setups()
    signals["setup_conflict"] = True

    result = MasterSignalArbitrationEngine().analyze(signals)

    assert result.loc[0, "final_signal"] == "NONE"
    assert result.loc[0, "arbitration_status"] == "REJECTED"
    assert "conflicting directions" in result.loc[
        0, "arbitration_reason"
    ]


def test_conflict_block_can_be_disabled():
    config = MasterSignalArbitrationConfig(
        block_on_conflict=False
    )

    signals = make_setups()
    signals["setup_conflict"] = True

    result = MasterSignalArbitrationEngine(config).analyze(signals)

    assert result.loc[0, "final_signal"] == "BUY"
    assert result.loc[0, "arbitration_status"] == "APPROVED"


def test_news_filter_failure_is_rejected():
    signals = make_setups()
    signals["news_filter_passed"] = False

    result = MasterSignalArbitrationEngine().analyze(signals)

    assert result.loc[0, "arbitration_status"] == "REJECTED"
    assert "news filter blocked" in result.loc[
        0, "arbitration_reason"
    ]


def test_volatility_filter_failure_is_rejected():
    signals = make_setups()
    signals["volatility_filter_passed"] = False

    result = MasterSignalArbitrationEngine().analyze(signals)

    assert result.loc[0, "arbitration_status"] == "REJECTED"
    assert "volatility filter blocked" in result.loc[
        0, "arbitration_reason"
    ]


def test_news_filter_requirement_can_be_disabled():
    config = MasterSignalArbitrationConfig(
        require_news_filter_passed=False
    )

    signals = make_setups()
    signals["news_filter_passed"] = False

    result = MasterSignalArbitrationEngine(config).analyze(signals)

    assert result.loc[0, "final_signal"] == "BUY"
    assert result.loc[0, "arbitration_status"] == "APPROVED"


def test_volatility_filter_requirement_can_be_disabled():
    config = MasterSignalArbitrationConfig(
        require_volatility_filter_passed=False
    )

    signals = make_setups()
    signals["volatility_filter_passed"] = False

    result = MasterSignalArbitrationEngine(config).analyze(signals)

    assert result.loc[0, "final_signal"] == "BUY"
    assert result.loc[0, "arbitration_status"] == "APPROVED"


def test_neutral_direction_is_rejected():
    signals = make_setups()
    signals["setup_direction"] = "NEUTRAL"

    result = MasterSignalArbitrationEngine().analyze(signals)

    assert result.loc[0, "final_signal"] == "NONE"
    assert result.loc[0, "final_signal_direction"] == "NEUTRAL"
    assert result.loc[0, "arbitration_status"] == "REJECTED"


def test_custom_minimum_score_is_respected():
    config = MasterSignalArbitrationConfig(
        minimum_score=95
    )

    result = MasterSignalArbitrationEngine(config).analyze(
        make_setups()
    )

    assert result.loc[0, "arbitration_status"] == "REJECTED"


def test_custom_minimum_confirmations_is_respected():
    config = MasterSignalArbitrationConfig(
        minimum_confirmations=7
    )

    result = MasterSignalArbitrationEngine(config).analyze(
        make_setups()
    )

    assert result.loc[0, "arbitration_status"] == "REJECTED"


def test_custom_directional_difference_is_respected():
    config = MasterSignalArbitrationConfig(
        minimum_directional_difference=85
    )

    result = MasterSignalArbitrationEngine(config).analyze(
        make_setups()
    )

    assert result.loc[0, "arbitration_status"] == "REJECTED"


def test_output_scores_are_correct():
    result = MasterSignalArbitrationEngine().analyze(make_setups())

    assert result.loc[0, "final_signal_score"] == 90.0
    assert result.loc[0, "opposing_signal_score"] == 10.0
    assert result.loc[0, "directional_score_difference"] == 80.0
    assert result.loc[0, "final_confirmation_count"] == 6


def test_multiple_rows_are_processed_independently():
    signals = make_setups(rows=3)

    signals.loc[1, "news_filter_passed"] = False

    signals.loc[2, "setup_direction"] = "BEARISH"
    signals.loc[2, "setup_qualification"] = "WATCHLIST"
    signals.loc[2, "bullish_setup_score"] = 10.0
    signals.loc[2, "bearish_setup_score"] = 90.0

    result = MasterSignalArbitrationEngine().analyze(signals)

    assert result.loc[0, "final_signal"] == "BUY"
    assert result.loc[0, "arbitration_status"] == "APPROVED"

    assert result.loc[1, "final_signal"] == "NONE"
    assert result.loc[1, "arbitration_status"] == "REJECTED"

    assert result.loc[2, "final_signal"] == "NONE"
    assert result.loc[2, "arbitration_status"] == "REJECTED"


def test_summary_is_attached():
    result = MasterSignalArbitrationEngine().analyze(
        make_setups(rows=3)
    )

    assert "summary" in result.attrs
    assert result.attrs["summary"]["observations"] == 3
    assert result.attrs["summary"]["approved_signals"] == 3
    assert result.attrs["summary"]["buy_signals"] == 3
    assert result.attrs["summary"]["sell_signals"] == 0
    assert result.attrs["summary"]["rejected_signals"] == 0


def test_run_alias_returns_dataframe():
    result = MasterSignalArbitrationEngine().run(make_setups())

    assert isinstance(result, pd.DataFrame)


def test_missing_required_columns_are_rejected():
    signals = make_setups().drop(columns=["setup_direction"])

    with pytest.raises(
        ValueError,
        match="Missing required input columns",
    ):
        MasterSignalArbitrationEngine().analyze(signals)


def test_missing_values_are_rejected():
    signals = make_setups()
    signals["setup_direction"] = signals["setup_direction"].astype(object)
    signals.loc[0, "setup_direction"] = None

    with pytest.raises(ValueError, match="contains missing values"):
        MasterSignalArbitrationEngine().analyze(signals)


def test_invalid_direction_is_rejected():
    signals = make_setups()
    signals["setup_direction"] = "SIDEWAYS"

    with pytest.raises(ValueError, match="setup_direction"):
        MasterSignalArbitrationEngine().analyze(signals)


def test_invalid_qualification_is_rejected():
    signals = make_setups()
    signals["setup_qualification"] = "MAYBE"

    with pytest.raises(ValueError, match="setup_qualification"):
        MasterSignalArbitrationEngine().analyze(signals)


def test_score_above_100_is_rejected():
    signals = make_setups()
    signals["bullish_setup_score"] = 105.0

    with pytest.raises(ValueError, match="above 100"):
        MasterSignalArbitrationEngine().analyze(signals)


def test_non_numeric_score_is_rejected():
    signals = make_setups()
    signals["bullish_setup_score"] = "high"

    with pytest.raises(ValueError, match="valid numeric values"):
        MasterSignalArbitrationEngine().analyze(signals)


def test_invalid_boolean_value_is_rejected():
    signals = make_setups()
    signals["setup_conflict"] = "yes"

    with pytest.raises(ValueError, match="invalid boolean values"):
        MasterSignalArbitrationEngine().analyze(signals)


def test_fractional_confirmation_count_is_rejected():
    signals = make_setups()
    signals["bullish_confirmation_count"] = 2.5

    with pytest.raises(ValueError, match="whole numbers"):
        MasterSignalArbitrationEngine().analyze(signals)


def test_empty_dataframe_is_rejected():
    signals = make_setups().iloc[0:0]

    with pytest.raises(ValueError, match="cannot be empty"):
        MasterSignalArbitrationEngine().analyze(signals)


def test_non_dataframe_input_is_rejected():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        MasterSignalArbitrationEngine().analyze([])


def test_invalid_config_score_is_rejected():
    with pytest.raises(ValueError, match="between 0 and 100"):
        MasterSignalArbitrationConfig(minimum_score=101)


def test_negative_confirmation_requirement_is_rejected():
    with pytest.raises(
        ValueError,
        match="non-negative integer",
    ):
        MasterSignalArbitrationConfig(minimum_confirmations=-1)


def test_invalid_config_boolean_is_rejected():
    with pytest.raises(ValueError, match="must be a boolean"):
        MasterSignalArbitrationConfig(block_on_conflict="yes")


def test_invalid_config_type_is_rejected():
    with pytest.raises(TypeError, match="MasterSignalArbitrationConfig"):
        MasterSignalArbitrationEngine(config={})


def test_duplicate_input_columns_are_rejected():
    signals = make_setups()
    signals["setup_direction_copy"] = signals["setup_direction"]
    signals.columns = [
        "setup_direction" if column == "setup_direction_copy" else column
        for column in signals.columns
    ]

    with pytest.raises(ValueError, match="duplicate columns"):
        MasterSignalArbitrationEngine().analyze(signals)
