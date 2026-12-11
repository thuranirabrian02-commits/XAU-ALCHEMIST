
import numpy as np
import pandas as pd
import pytest

from python.ict.mitigation_block_retest_confirmation_engine import (
    MitigationBlockRetestConfirmationEngine,
    MitigationBlockRetestConfig,
)


def make_data(**overrides):
    row = {
        "open": 100.2,
        "high": 101.4,
        "low": 99.8,
        "close": 101.2,
        "directional_bias": "bullish",
        "mitigation_block_zone_lower": 100.0,
        "mitigation_block_zone_upper": 101.0,
        "liquidity_confirmed": True,
        "mss_confirmed": True,
        "displacement_confirmed": True,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_bullish_confirmation():
    result = MitigationBlockRetestConfirmationEngine().generate_signals(make_data())
    assert result.loc[0, "mitigation_block_zone_touched"]
    assert result.loc[0, "bullish_mitigation_block_rejection"]
    assert result.loc[0, "bullish_mitigation_block_confirmed"]
    assert result.loc[0, "mitigation_block_direction"] == "bullish"


def test_bearish_confirmation():
    data = make_data(
        open=101.2, high=101.4, low=99.8, close=99.8,
        directional_bias="bearish",
    )
    result = MitigationBlockRetestConfirmationEngine().generate_signals(data)
    assert result.loc[0, "mitigation_block_zone_touched"]
    assert result.loc[0, "bearish_mitigation_block_rejection"]
    assert result.loc[0, "bearish_mitigation_block_confirmed"]
    assert result.loc[0, "mitigation_block_direction"] == "bearish"


def test_missing_zone_does_not_confirm():
    data = make_data(
        mitigation_block_zone_lower=np.nan,
        mitigation_block_zone_upper=np.nan,
    )
    result = MitigationBlockRetestConfirmationEngine().generate_signals(data)
    assert not result.loc[0, "mitigation_block_zone_touched"]
    assert not result.loc[0, "bullish_mitigation_block_confirmed"]


def test_price_outside_zone_does_not_touch():
    data = make_data(
        open=102.0, high=103.0, low=102.0, close=102.5,
    )
    result = MitigationBlockRetestConfirmationEngine().generate_signals(data)
    assert not result.loc[0, "mitigation_block_zone_touched"]
    assert not result.loc[0, "bullish_mitigation_block_confirmed"]


def test_touch_without_bullish_rejection():
    data = make_data(
        open=100.8, high=101.2, low=100.1, close=100.4,
    )
    result = MitigationBlockRetestConfirmationEngine().generate_signals(data)
    assert result.loc[0, "mitigation_block_zone_touched"]
    assert not result.loc[0, "bullish_mitigation_block_rejection"]
    assert not result.loc[0, "bullish_mitigation_block_confirmed"]


def test_touch_without_bearish_rejection():
    data = make_data(
        open=100.2, high=101.2, low=100.1, close=100.8,
        directional_bias="bearish",
    )
    result = MitigationBlockRetestConfirmationEngine().generate_signals(data)
    assert result.loc[0, "mitigation_block_zone_touched"]
    assert not result.loc[0, "bearish_mitigation_block_rejection"]
    assert not result.loc[0, "bearish_mitigation_block_confirmed"]


def test_bullish_invalidation():
    data = make_data(
        open=100.2, high=100.5, low=99.2, close=99.5,
    )
    result = MitigationBlockRetestConfirmationEngine().generate_signals(data)
    assert result.loc[0, "mitigation_block_zone_touched"]
    assert result.loc[0, "bullish_mitigation_block_invalidated"]
    assert not result.loc[0, "bullish_mitigation_block_confirmed"]


def test_bearish_invalidation():
    data = make_data(
        open=100.8, high=101.8, low=100.5, close=101.5,
        directional_bias="bearish",
    )
    result = MitigationBlockRetestConfirmationEngine().generate_signals(data)
    assert result.loc[0, "mitigation_block_zone_touched"]
    assert result.loc[0, "bearish_mitigation_block_invalidated"]
    assert not result.loc[0, "bearish_mitigation_block_confirmed"]


def test_insufficient_score_prevents_confirmation():
    data = make_data(
        liquidity_confirmed=False,
        mss_confirmed=False,
        displacement_confirmed=False,
    )
    result = MitigationBlockRetestConfirmationEngine().generate_signals(data)
    assert result.loc[0, "bullish_mitigation_block_rejection"]
    assert result.loc[0, "mitigation_block_confluence_score"] == 2
    assert not result.loc[0, "bullish_mitigation_block_confirmed"]


def test_confluence_score():
    data = make_data(
        liquidity_confirmed=True,
        mss_confirmed=False,
        displacement_confirmed=True,
    )
    result = MitigationBlockRetestConfirmationEngine().generate_signals(data)
    assert result.loc[0, "mitigation_block_confluence_score"] == 6


def test_custom_minimum_score():
    config = MitigationBlockRetestConfig(minimum_score=9)
    result = MitigationBlockRetestConfirmationEngine(config).generate_signals(make_data())
    assert result.loc[0, "mitigation_block_confluence_score"] == 8
    assert not result.loc[0, "bullish_mitigation_block_confirmed"]


def test_neutral_bias_does_not_confirm():
    data = make_data(directional_bias="neutral")
    result = MitigationBlockRetestConfirmationEngine().generate_signals(data)
    assert not result.loc[0, "mitigation_block_zone_touched"]
    assert not result.loc[0, "bullish_mitigation_block_confirmed"]
    assert not result.loc[0, "bearish_mitigation_block_confirmed"]


def test_missing_column_raises():
    data = make_data().drop(columns=["mss_confirmed"])
    with pytest.raises(ValueError, match="Missing required columns"):
        MitigationBlockRetestConfirmationEngine().generate_signals(data)


def test_invalid_bias_raises():
    data = make_data(directional_bias="sideways")
    with pytest.raises(ValueError, match="directional_bias"):
        MitigationBlockRetestConfirmationEngine().generate_signals(data)


def test_non_boolean_confirmation_raises():
    data = make_data(liquidity_confirmed=1)
    with pytest.raises(ValueError, match="liquidity_confirmed"):
        MitigationBlockRetestConfirmationEngine().generate_signals(data)


def test_invalid_ohlc_raises():
    data = make_data(high=99.0)
    with pytest.raises(ValueError, match="Invalid OHLC"):
        MitigationBlockRetestConfirmationEngine().generate_signals(data)


def test_non_finite_ohlc_raises():
    data = make_data(close=np.nan)
    with pytest.raises(ValueError, match="finite numeric"):
        MitigationBlockRetestConfirmationEngine().generate_signals(data)


def test_one_zone_boundary_missing_raises():
    data = make_data(mitigation_block_zone_upper=np.nan)
    with pytest.raises(ValueError, match="provided together"):
        MitigationBlockRetestConfirmationEngine().generate_signals(data)


def test_reversed_zone_raises():
    data = make_data(
        mitigation_block_zone_lower=101.0,
        mitigation_block_zone_upper=100.0,
    )
    with pytest.raises(ValueError, match="must be less"):
        MitigationBlockRetestConfirmationEngine().generate_signals(data)


def test_empty_dataframe_returns_output_columns():
    columns = [
        "open", "high", "low", "close", "directional_bias",
        "mitigation_block_zone_lower", "mitigation_block_zone_upper",
        "liquidity_confirmed", "mss_confirmed", "displacement_confirmed",
    ]
    result = MitigationBlockRetestConfirmationEngine().generate_signals(
        pd.DataFrame(columns=columns)
    )
    for column in MitigationBlockRetestConfirmationEngine.OUTPUT_COLUMNS:
        assert column in result.columns
    assert result.empty


def test_custom_index_preserved():
    data = make_data()
    data.index = [42]
    result = MitigationBlockRetestConfirmationEngine().generate_signals(data)
    assert result.index.tolist() == [42]
    assert result.loc[42, "bullish_mitigation_block_confirmed"]


def test_negative_tolerance_raises():
    with pytest.raises(ValueError, match="retest_tolerance"):
        MitigationBlockRetestConfirmationEngine(
            MitigationBlockRetestConfig(retest_tolerance=-0.1)
        )


def test_negative_weight_raises():
    with pytest.raises(ValueError, match="liquidity_weight"):
        MitigationBlockRetestConfirmationEngine(
            MitigationBlockRetestConfig(liquidity_weight=-1)
        )


def test_zone_boundary_touch_is_inclusive():
    data = make_data(
        open=100.7, high=101.0, low=100.5, close=100.8,
    )
    result = MitigationBlockRetestConfirmationEngine().generate_signals(data)
    assert result.loc[0, "mitigation_block_zone_touched"]


def test_tolerance_expands_touch_range():
    data = make_data(
        open=101.1, high=101.3, low=101.05, close=101.2,
    )
    config = MitigationBlockRetestConfig(retest_tolerance=0.1)
    result = MitigationBlockRetestConfirmationEngine(config).generate_signals(data)
    assert result.loc[0, "mitigation_block_zone_touched"]


def test_duplicate_columns_raise():
    data = make_data()
    data.columns = list(data.columns[:-1]) + ["close"]
    with pytest.raises(ValueError, match="duplicate column"):
        MitigationBlockRetestConfirmationEngine().generate_signals(data)
