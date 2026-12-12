
import pandas as pd
import pytest

from python.ict.ict_pipeline_integration_engine import (
    ICTPipelineIntegrationEngine,
    ICTPipelineIntegrationConfig,
)


@pytest.fixture
def engine():
    return ICTPipelineIntegrationEngine()


@pytest.fixture
def valid_input(engine):
    qualification_config = (
        engine.qualification_engine.config
    )

    data = {}

    for column in qualification_config.bullish_weights:
        data[column] = [True]

    for column in qualification_config.bearish_weights:
        data[column] = [False]

    data.update(
        {
            "news_blocked": [False],
            "volatility_acceptable": [True],
            "entry_price": [2000.0],
            "stop_loss": [1990.0],
            "take_profit": [2030.0],
            "risk_percent": [1.0],
        }
    )

    return pd.DataFrame(data, index=[100])


def test_returns_dataframe(engine, valid_input):
    result = engine.analyze(valid_input)

    assert isinstance(result, pd.DataFrame)


def test_preserves_input_index(engine, valid_input):
    result = engine.analyze(valid_input)

    assert result.index.equals(valid_input.index)


def test_preserves_original_columns(engine, valid_input):
    result = engine.analyze(valid_input)

    for column in valid_input.columns:
        assert column in result.columns


def test_contains_qualification_outputs(engine, valid_input):
    result = engine.analyze(valid_input)

    expected = [
        "bullish_setup_score",
        "bearish_setup_score",
        "setup_direction",
        "setup_qualification",
    ]

    for column in expected:
        assert column in result.columns


def test_contains_arbitration_outputs(engine, valid_input):
    result = engine.analyze(valid_input)

    expected = [
        "final_signal",
        "arbitration_status",
        "arbitration_reason",
    ]

    for column in expected:
        assert column in result.columns


def test_contains_trade_plan_outputs(engine, valid_input):
    result = engine.analyze(valid_input)

    expected = [
        "trade_direction",
        "trade_plan_status",
        "execution_ready",
        "reward_risk_ratio",
    ]

    for column in expected:
        assert column in result.columns


def test_contains_pipeline_outputs(engine, valid_input):
    result = engine.analyze(valid_input)

    for column in engine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_valid_bullish_pipeline_is_ready(engine, valid_input):
    result = engine.analyze(valid_input)

    row = result.iloc[0]

    assert row["setup_qualification"] == "QUALIFIED"
    assert row["arbitration_status"] == "APPROVED"
    assert row["trade_plan_status"] == "VALID"
    assert row["pipeline_signal"] == "BUY"
    assert row["pipeline_status"] == "READY"
    assert row["pipeline_ready"] is True or bool(row["pipeline_ready"])


def test_excessive_risk_blocks_pipeline(engine, valid_input):
    valid_input.loc[100, "risk_percent"] = 2.0

    result = engine.analyze(valid_input)

    row = result.iloc[0]

    assert row["trade_plan_status"] == "REJECTED"
    assert row["pipeline_status"] == "BLOCKED"
    assert row["pipeline_signal"] == "NONE"
    assert not bool(row["pipeline_ready"])


def test_bad_buy_stop_loss_blocks_pipeline(engine, valid_input):
    valid_input.loc[100, "stop_loss"] = 2005.0

    result = engine.analyze(valid_input)

    row = result.iloc[0]

    assert row["trade_plan_status"] == "REJECTED"
    assert row["pipeline_status"] == "BLOCKED"
    assert row["pipeline_signal"] == "NONE"


def test_news_block_blocks_pipeline(engine, valid_input):
    valid_input.loc[100, "news_blocked"] = True

    result = engine.analyze(valid_input)

    row = result.iloc[0]

    assert row["news_filter_passed"] == False
    assert row["arbitration_status"] == "REJECTED"
    assert row["pipeline_status"] == "BLOCKED"
    assert row["pipeline_signal"] == "NONE"


def test_unacceptable_volatility_blocks_pipeline(engine, valid_input):
    valid_input.loc[100, "volatility_acceptable"] = False

    result = engine.analyze(valid_input)

    row = result.iloc[0]

    assert row["volatility_filter_passed"] == False
    assert row["arbitration_status"] == "REJECTED"
    assert row["pipeline_status"] == "BLOCKED"


def test_run_alias_matches_analyze(engine, valid_input):
    analyzed = engine.analyze(valid_input)
    run_result = engine.run(valid_input)

    pd.testing.assert_frame_equal(
        analyzed,
        run_result,
    )


def test_summary_is_created(engine, valid_input):
    result = engine.analyze(valid_input)

    summary = result.attrs["summary"]

    assert summary["observations"] == 1
    assert summary["pipeline_ready"] == 1
    assert summary["pipeline_blocked"] == 0
    assert summary["buy_signals"] == 1


def test_rejects_non_dataframe(engine):
    with pytest.raises(TypeError):
        engine.analyze([1, 2, 3])


def test_rejects_empty_dataframe(engine):
    with pytest.raises(ValueError):
        engine.analyze(pd.DataFrame())


def test_rejects_duplicate_columns(engine):
    data = pd.DataFrame(
        [[1, 2]],
        columns=["duplicate", "duplicate"],
    )

    with pytest.raises(ValueError):
        engine.analyze(data)


def test_rejects_invalid_config():
    with pytest.raises(TypeError):
        ICTPipelineIntegrationEngine(config="invalid")


def test_config_accepts_defaults():
    config = ICTPipelineIntegrationConfig()

    assert config.qualification_config is None
    assert config.arbitration_config is None
    assert config.trade_plan_config is None
