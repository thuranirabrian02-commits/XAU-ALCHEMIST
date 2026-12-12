
import pandas as pd
import pytest

from python.ict.smt_divergence_confirmation_engine import (
    SMTRetestConfig,
    SMTDivergenceConfirmationEngine,
)


def make_market_data():
    rows = [
        [105.0, 106.0, 104.0, 105.0],
        [105.0, 106.0, 104.0, 105.0],
        [105.0, 106.0, 104.0, 105.0],
        [105.0, 106.0, 104.0, 105.0],
        [105.0, 106.0, 104.0, 105.0],
        [105.0, 106.0, 104.0, 105.0],
        [105.0, 106.0, 104.0, 105.0],
        [105.0, 106.0, 104.0, 105.0],
    ]

    return pd.DataFrame(
        rows,
        columns=["open", "high", "low", "close"],
    )


def make_signal_result(index, signal_index, direction, reference):
    result = pd.DataFrame(index=index)

    result["bullish_smt"] = False
    result["bearish_smt"] = False
    result["smt_type"] = None
    result["primary_swing_price"] = float("nan")
    result["comparison_swing_price"] = float("nan")

    result.loc[index[signal_index], f"{direction}_smt"] = True
    result.loc[index[signal_index], "smt_type"] = direction
    result.loc[index[signal_index], "primary_swing_price"] = reference
    result.loc[index[signal_index], "comparison_swing_price"] = reference

    return result


def make_engine_with_signals(
    monkeypatch,
    primary,
    direction,
    signal_index=1,
    reference=100.0,
    config=None,
):
    engine = SMTDivergenceConfirmationEngine(config)

    signals = make_signal_result(
        primary.index,
        signal_index,
        direction,
        reference,
    )

    monkeypatch.setattr(
        engine.smt_engine,
        "detect_smt",
        lambda primary_data, comparison_data: signals.copy(),
    )

    return engine


def test_bullish_smt_retest_is_confirmed(monkeypatch):
    primary = make_market_data()
    comparison = make_market_data()

    primary.loc[2] = [100.2, 100.5, 99.8, 100.2]

    engine = make_engine_with_signals(
        monkeypatch,
        primary,
        "bullish",
    )

    result = engine.run(primary, comparison)

    assert result.iloc[1]["bullish_smt"]
    assert result.iloc[2]["bullish_smt_retest_touched"]
    assert result.iloc[2]["bullish_smt_retest_confirmed"]
    assert not result.iloc[2]["bullish_smt_retest_invalidated"]


def test_bearish_smt_retest_is_confirmed(monkeypatch):
    primary = make_market_data()
    comparison = make_market_data()

    primary.loc[2] = [99.8, 100.2, 99.5, 99.8]

    engine = make_engine_with_signals(
        monkeypatch,
        primary,
        "bearish",
    )

    result = engine.run(primary, comparison)

    assert result.iloc[1]["bearish_smt"]
    assert result.iloc[2]["bearish_smt_retest_touched"]
    assert result.iloc[2]["bearish_smt_retest_confirmed"]
    assert not result.iloc[2]["bearish_smt_retest_invalidated"]


def test_signal_candle_cannot_confirm_its_own_retest(monkeypatch):
    primary = make_market_data()
    comparison = make_market_data()

    engine = make_engine_with_signals(
        monkeypatch,
        primary,
        "bullish",
    )

    result = engine.run(primary, comparison)

    assert result.iloc[1]["bullish_smt"]
    assert not result.iloc[1]["bullish_smt_retest_confirmed"]
    assert result.iloc[1]["smt_retest_active_count"] == 1


def test_bullish_setup_is_invalidated_below_reference(monkeypatch):
    primary = make_market_data()
    comparison = make_market_data()

    primary.loc[2] = [100.0, 100.1, 99.0, 99.5]

    engine = make_engine_with_signals(
        monkeypatch,
        primary,
        "bullish",
    )

    result = engine.run(primary, comparison)

    assert result.iloc[2]["bullish_smt_retest_invalidated"]
    assert not result.iloc[2]["bullish_smt_retest_confirmed"]
    assert result.iloc[2]["smt_retest_active_count"] == 0


def test_bearish_setup_is_invalidated_above_reference(monkeypatch):
    primary = make_market_data()
    comparison = make_market_data()

    primary.loc[2] = [100.0, 101.0, 99.9, 100.5]

    engine = make_engine_with_signals(
        monkeypatch,
        primary,
        "bearish",
    )

    result = engine.run(primary, comparison)

    assert result.iloc[2]["bearish_smt_retest_invalidated"]
    assert not result.iloc[2]["bearish_smt_retest_confirmed"]
    assert result.iloc[2]["smt_retest_active_count"] == 0


def test_bullish_setup_expires_after_maximum_age(monkeypatch):
    primary = make_market_data()
    comparison = make_market_data()

    config = SMTRetestConfig(max_age_bars=2)

    engine = make_engine_with_signals(
        monkeypatch,
        primary,
        "bullish",
        config=config,
    )

    result = engine.run(primary, comparison)

    assert result.iloc[3]["smt_retest_active_count"] == 1
    assert result.iloc[4]["bullish_smt_retest_expired"]
    assert result.iloc[4]["smt_retest_active_count"] == 0



def test_bearish_setup_expires_after_maximum_age(monkeypatch):
    primary = make_market_data()
    comparison = make_market_data()

    # Keep price below the bearish reference without touching it.
    # This allows the setup to remain active until expiry.
    for i in range(2, len(primary)):
        primary.loc[i] = [99.0, 99.5, 98.5, 99.0]

    config = SMTRetestConfig(max_age_bars=2)

    engine = make_engine_with_signals(
        monkeypatch,
        primary,
        "bearish",
        config=config,
    )

    result = engine.run(primary, comparison)

    assert result.iloc[2]["smt_retest_active_count"] == 1
    assert result.iloc[3]["smt_retest_active_count"] == 1
    assert result.iloc[4]["bearish_smt_retest_expired"]
    assert result.iloc[4]["smt_retest_active_count"] == 0



def test_multiple_active_setups_are_tracked_independently(monkeypatch):
    primary = make_market_data()
    comparison = make_market_data()

    engine = SMTDivergenceConfirmationEngine()

    signals = make_signal_result(
        primary.index,
        1,
        "bullish",
        100.0,
    )

    signals.loc[primary.index[2], "bearish_smt"] = True
    signals.loc[primary.index[2], "smt_type"] = "bearish"
    signals.loc[primary.index[2], "primary_swing_price"] = 110.0

    monkeypatch.setattr(
        engine.smt_engine,
        "detect_smt",
        lambda primary_data, comparison_data: signals.copy(),
    )

    result = engine.run(primary, comparison)

    assert result.iloc[2]["active_bullish_smt_retests"] == 1
    assert result.iloc[2]["active_bearish_smt_retests"] == 1
    assert result.iloc[2]["smt_retest_active_count"] == 2


def test_retest_tolerance_expands_reference_zone(monkeypatch):
    primary = make_market_data()
    comparison = make_market_data()

    primary.loc[2] = [100.3, 100.5, 100.1, 100.2]

    engine = make_engine_with_signals(
        monkeypatch,
        primary,
        "bullish",
        config=SMTRetestConfig(retest_tolerance=0.2),
    )

    result = engine.run(primary, comparison)

    assert result.iloc[2]["bullish_smt_retest_touched"]
    assert result.iloc[2]["bullish_smt_retest_confirmed"]


def test_no_touch_without_tolerance(monkeypatch):
    primary = make_market_data()
    comparison = make_market_data()

    primary.loc[2] = [100.3, 100.5, 100.1, 100.2]

    engine = make_engine_with_signals(
        monkeypatch,
        primary,
        "bullish",
    )

    result = engine.run(primary, comparison)

    assert not result.iloc[2]["bullish_smt_retest_touched"]
    assert not result.iloc[2]["bullish_smt_retest_confirmed"]
    assert result.iloc[2]["smt_retest_active_count"] == 1


def test_existing_smt_columns_are_preserved(monkeypatch):
    primary = make_market_data()
    comparison = make_market_data()

    engine = make_engine_with_signals(
        monkeypatch,
        primary,
        "bullish",
    )

    result = engine.run(primary, comparison)

    expected = {
        "bullish_smt",
        "bearish_smt",
        "smt_type",
        "primary_swing_price",
        "comparison_swing_price",
    }

    assert expected.issubset(result.columns)


def test_active_counts_are_consistent(monkeypatch):
    primary = make_market_data()
    comparison = make_market_data()

    engine = make_engine_with_signals(
        monkeypatch,
        primary,
        "bullish",
    )

    result = engine.run(primary, comparison)

    for _, row in result.iterrows():
        assert row["smt_retest_active_count"] == (
            row["active_bullish_smt_retests"]
            + row["active_bearish_smt_retests"]
        )


def test_primary_and_comparison_lengths_must_match():
    primary = make_market_data()
    comparison = make_market_data().iloc[:-1]

    engine = SMTDivergenceConfirmationEngine()

    with pytest.raises(ValueError, match="equal lengths"):
        engine.run(primary, comparison)


def test_primary_and_comparison_indexes_must_match():
    primary = make_market_data()
    comparison = make_market_data()
    comparison.index = range(10, 18)

    engine = SMTDivergenceConfirmationEngine()

    with pytest.raises(ValueError, match="indexes must match"):
        engine.run(primary, comparison)


def test_missing_primary_column_is_rejected():
    primary = make_market_data().drop(columns=["close"])
    comparison = make_market_data()

    engine = SMTDivergenceConfirmationEngine()

    with pytest.raises(ValueError, match="Primary data missing"):
        engine.run(primary, comparison)


def test_missing_comparison_column_is_rejected():
    primary = make_market_data()
    comparison = make_market_data().drop(columns=["close"])

    engine = SMTDivergenceConfirmationEngine()

    with pytest.raises(ValueError, match="Comparison data missing"):
        engine.run(primary, comparison)


def test_missing_ohlc_value_is_rejected():
    primary = make_market_data()
    comparison = make_market_data()

    primary.loc[0, "close"] = float("nan")

    engine = SMTDivergenceConfirmationEngine()

    with pytest.raises(ValueError, match="missing OHLC values"):
        engine.run(primary, comparison)


def test_invalid_primary_high_low_is_rejected():
    primary = make_market_data()
    comparison = make_market_data()

    primary.loc[0, "high"] = 90.0

    engine = SMTDivergenceConfirmationEngine()

    with pytest.raises(ValueError, match="invalid high/low"):
        engine.run(primary, comparison)


def test_invalid_comparison_open_is_rejected():
    primary = make_market_data()
    comparison = make_market_data()

    comparison.loc[0, "open"] = 110.0

    engine = SMTDivergenceConfirmationEngine()

    with pytest.raises(ValueError, match="invalid open prices"):
        engine.run(primary, comparison)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pivot_left": 0},
        {"pivot_right": 0},
        {"max_age_bars": 0},
        {"max_pivot_distance": -1},
        {"pivot_left": True},
        {"pivot_right": 1.5},
        {"max_age_bars": True},
    ],
)
def test_invalid_integer_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        SMTRetestConfig(**kwargs)


@pytest.mark.parametrize(
    "tolerance",
    [-0.1, float("inf"), float("nan"), True],
)
def test_invalid_tolerance_is_rejected(tolerance):
    with pytest.raises(ValueError, match="Retest tolerance"):
        SMTRetestConfig(retest_tolerance=tolerance)


def test_invalid_config_type_is_rejected():
    with pytest.raises(ValueError, match="SMTRetestConfig"):
        SMTDivergenceConfirmationEngine(config=object())


def test_real_smt_engine_output_is_used():
    primary = make_market_data()
    comparison = make_market_data()

    engine = SMTDivergenceConfirmationEngine(
        SMTRetestConfig(
            pivot_left=1,
            pivot_right=1,
            max_pivot_distance=2,
        )
    )

    result = engine.run(primary, comparison)

    assert "bullish_smt" in result.columns
    assert "bearish_smt" in result.columns
    assert "bullish_smt_retest_confirmed" in result.columns
