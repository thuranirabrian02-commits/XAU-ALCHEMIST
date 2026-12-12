
import pandas as pd
import pytest

from python.ict.trade_plan_validation_engine import (
    TradePlanValidationConfig,
    TradePlanValidationEngine,
)


def make_trade_plans(rows=1):
    return pd.DataFrame(
        {
            "final_signal": ["BUY"] * rows,
            "arbitration_status": ["APPROVED"] * rows,
            "entry_price": [3000.0] * rows,
            "stop_loss": [2990.0] * rows,
            "take_profit": [3020.0] * rows,
            "risk_percent": [1.0] * rows,
        }
    )


def make_sell_plan():
    signals = make_trade_plans()
    signals["final_signal"] = "SELL"
    signals["stop_loss"] = 3010.0
    signals["take_profit"] = 2980.0
    return signals


def test_returns_dataframe():
    result = TradePlanValidationEngine().analyze(make_trade_plans())

    assert isinstance(result, pd.DataFrame)


def test_preserves_original_input_columns():
    signals = make_trade_plans()
    result = TradePlanValidationEngine().analyze(signals)

    for column in signals.columns:
        assert column in result.columns


def test_does_not_modify_original_input():
    signals = make_trade_plans()
    original = signals.copy()

    TradePlanValidationEngine().analyze(signals)

    pd.testing.assert_frame_equal(signals, original)


def test_creates_all_output_columns():
    result = TradePlanValidationEngine().analyze(make_trade_plans())

    for column in TradePlanValidationEngine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_valid_buy_plan_is_approved():
    result = TradePlanValidationEngine().analyze(make_trade_plans())

    assert result.loc[0, "trade_direction"] == "BUY"
    assert result.loc[0, "trade_plan_status"] == "VALID"
    assert result.loc[0, "execution_ready"] == True


def test_valid_sell_plan_is_approved():
    result = TradePlanValidationEngine().analyze(make_sell_plan())

    assert result.loc[0, "trade_direction"] == "SELL"
    assert result.loc[0, "trade_plan_status"] == "VALID"
    assert result.loc[0, "execution_ready"] == True


def test_buy_stop_loss_above_entry_is_rejected():
    signals = make_trade_plans()
    signals["stop_loss"] = 3005.0

    result = TradePlanValidationEngine().analyze(signals)

    assert result.loc[0, "execution_ready"] == False
    assert result.loc[0, "trade_direction"] == "NONE"
    assert "BUY stop-loss must be below entry price" in result.loc[
        0, "trade_plan_reason"
    ]


def test_buy_take_profit_below_entry_is_rejected():
    signals = make_trade_plans()
    signals["take_profit"] = 2995.0

    result = TradePlanValidationEngine().analyze(signals)

    assert result.loc[0, "execution_ready"] == False
    assert "BUY take-profit must be above entry price" in result.loc[
        0, "trade_plan_reason"
    ]


def test_sell_stop_loss_below_entry_is_rejected():
    signals = make_sell_plan()
    signals["stop_loss"] = 2995.0

    result = TradePlanValidationEngine().analyze(signals)

    assert result.loc[0, "execution_ready"] == False
    assert "SELL stop-loss must be above entry price" in result.loc[
        0, "trade_plan_reason"
    ]


def test_sell_take_profit_above_entry_is_rejected():
    signals = make_sell_plan()
    signals["take_profit"] = 3005.0

    result = TradePlanValidationEngine().analyze(signals)

    assert result.loc[0, "execution_ready"] == False
    assert "SELL take-profit must be below entry price" in result.loc[
        0, "trade_plan_reason"
    ]


def test_unapproved_arbitration_is_rejected():
    signals = make_trade_plans()
    signals["arbitration_status"] = "REJECTED"

    result = TradePlanValidationEngine().analyze(signals)

    assert result.loc[0, "execution_ready"] == False
    assert "signal was not approved by arbitration" in result.loc[
        0, "trade_plan_reason"
    ]


def test_none_signal_is_rejected():
    signals = make_trade_plans()
    signals["final_signal"] = "NONE"

    result = TradePlanValidationEngine().analyze(signals)

    assert result.loc[0, "execution_ready"] == False
    assert "no tradable signal" in result.loc[0, "trade_plan_reason"]


def test_risk_above_maximum_is_rejected():
    signals = make_trade_plans()
    signals["risk_percent"] = 1.5

    result = TradePlanValidationEngine().analyze(signals)

    assert result.loc[0, "execution_ready"] == False
    assert "risk percentage exceeds configured maximum" in result.loc[
        0, "trade_plan_reason"
    ]


def test_custom_risk_limit_is_respected():
    config = TradePlanValidationConfig(maximum_risk_percent=0.5)

    result = TradePlanValidationEngine(config).analyze(
        make_trade_plans()
    )

    assert result.loc[0, "execution_ready"] == False


def test_custom_risk_limit_allows_valid_risk():
    config = TradePlanValidationConfig(maximum_risk_percent=2.0)

    result = TradePlanValidationEngine(config).analyze(
        make_trade_plans()
    )

    assert result.loc[0, "execution_ready"] == True


def test_reward_risk_ratio_is_calculated():
    result = TradePlanValidationEngine().analyze(make_trade_plans())

    assert result.loc[0, "risk_distance"] == 10.0
    assert result.loc[0, "reward_distance"] == 20.0
    assert result.loc[0, "reward_risk_ratio"] == 2.0


def test_reward_risk_below_minimum_is_rejected():
    signals = make_trade_plans()
    signals["take_profit"] = 3015.0

    result = TradePlanValidationEngine().analyze(signals)

    assert result.loc[0, "execution_ready"] == False
    assert "reward-to-risk ratio is below configured minimum" in result.loc[
        0, "trade_plan_reason"
    ]


def test_custom_reward_risk_threshold_is_respected():
    config = TradePlanValidationConfig(
        minimum_reward_risk_ratio=2.5
    )

    result = TradePlanValidationEngine(config).analyze(
        make_trade_plans()
    )

    assert result.loc[0, "execution_ready"] == False


def test_equal_entry_and_stop_is_rejected():
    signals = make_trade_plans()
    signals["stop_loss"] = 3000.0

    result = TradePlanValidationEngine().analyze(signals)

    assert result.loc[0, "execution_ready"] == False
    assert "entry and stop-loss cannot be equal" in result.loc[
        0, "trade_plan_reason"
    ]


def test_equal_entry_and_target_is_rejected():
    signals = make_trade_plans()
    signals["take_profit"] = 3000.0

    result = TradePlanValidationEngine().analyze(signals)

    assert result.loc[0, "execution_ready"] == False
    assert "entry and take-profit cannot be equal" in result.loc[
        0, "trade_plan_reason"
    ]


def test_multiple_rows_are_processed_independently():
    signals = make_trade_plans(rows=3)

    signals.loc[1, "risk_percent"] = 2.0

    signals.loc[2, "final_signal"] = "SELL"
    signals.loc[2, "stop_loss"] = 3010.0
    signals.loc[2, "take_profit"] = 2980.0

    result = TradePlanValidationEngine().analyze(signals)

    assert result.loc[0, "execution_ready"] == True
    assert result.loc[1, "execution_ready"] == False
    assert result.loc[2, "execution_ready"] == True
    assert result.loc[2, "trade_direction"] == "SELL"


def test_summary_is_attached():
    result = TradePlanValidationEngine().analyze(
        make_trade_plans(rows=3)
    )

    assert "summary" in result.attrs
    assert result.attrs["summary"]["observations"] == 3
    assert result.attrs["summary"]["valid_trade_plans"] == 3
    assert result.attrs["summary"]["rejected_trade_plans"] == 0
    assert result.attrs["summary"]["buy_plans"] == 3


def test_run_alias_returns_dataframe():
    result = TradePlanValidationEngine().run(make_trade_plans())

    assert isinstance(result, pd.DataFrame)


def test_missing_required_columns_are_rejected():
    signals = make_trade_plans().drop(columns=["entry_price"])

    with pytest.raises(
        ValueError,
        match="Missing required input columns",
    ):
        TradePlanValidationEngine().analyze(signals)


def test_missing_values_are_rejected():
    signals = make_trade_plans()
    signals["entry_price"] = signals["entry_price"].astype(object)
    signals.loc[0, "entry_price"] = None

    with pytest.raises(ValueError, match="contains missing values"):
        TradePlanValidationEngine().analyze(signals)


def test_non_numeric_price_is_rejected():
    signals = make_trade_plans()
    signals["entry_price"] = "invalid"

    with pytest.raises(ValueError, match="valid numeric values"):
        TradePlanValidationEngine().analyze(signals)


def test_infinite_price_is_rejected():
    signals = make_trade_plans()
    signals["entry_price"] = float("inf")

    with pytest.raises(ValueError, match="finite numeric values"):
        TradePlanValidationEngine().analyze(signals)


def test_zero_price_is_rejected():
    signals = make_trade_plans()
    signals["entry_price"] = 0.0

    with pytest.raises(ValueError, match="greater than zero"):
        TradePlanValidationEngine().analyze(signals)


def test_invalid_signal_is_rejected():
    signals = make_trade_plans()
    signals["final_signal"] = "HOLD"

    with pytest.raises(ValueError, match="final_signal"):
        TradePlanValidationEngine().analyze(signals)


def test_invalid_arbitration_status_is_rejected():
    signals = make_trade_plans()
    signals["arbitration_status"] = "PENDING"

    with pytest.raises(ValueError, match="arbitration_status"):
        TradePlanValidationEngine().analyze(signals)


def test_empty_dataframe_is_rejected():
    signals = make_trade_plans().iloc[0:0]

    with pytest.raises(ValueError, match="cannot be empty"):
        TradePlanValidationEngine().analyze(signals)


def test_non_dataframe_input_is_rejected():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        TradePlanValidationEngine().analyze([])


def test_invalid_minimum_reward_risk_ratio_is_rejected():
    with pytest.raises(
        ValueError,
        match="must be greater than zero",
    ):
        TradePlanValidationConfig(minimum_reward_risk_ratio=0)


def test_invalid_maximum_risk_percent_is_rejected():
    with pytest.raises(
        ValueError,
        match="cannot exceed 100",
    ):
        TradePlanValidationConfig(maximum_risk_percent=101)


def test_invalid_config_type_is_rejected():
    with pytest.raises(
        TypeError,
        match="TradePlanValidationConfig",
    ):
        TradePlanValidationEngine(config={})


def test_duplicate_input_columns_are_rejected():
    signals = make_trade_plans()
    signals.columns = [
        "final_signal" if column == "risk_percent" else column
        for column in signals.columns
    ]

    with pytest.raises(ValueError, match="duplicate columns"):
        TradePlanValidationEngine().analyze(signals)
