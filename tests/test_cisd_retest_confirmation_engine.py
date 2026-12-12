
import pandas as pd
import pytest

from python.ict.cisd_retest_confirmation_engine import (
    CISDRetestConfig,
    CISDRetestConfirmationEngine,
)


def bullish_signal_data():
    return pd.DataFrame([
        [9.5, 9.7, 9.3, 9.5],
        [10.0, 10.1, 8.9, 9.0],
        [9.5, 10.7, 9.4, 10.5],
        [10.2, 10.5, 9.9, 10.3],
    ], columns=["open", "high", "low", "close"])


def bearish_signal_data():
    return pd.DataFrame([
        [10.5, 10.7, 10.3, 10.5],
        [10.0, 11.1, 9.9, 11.0],
        [10.5, 10.6, 9.3, 9.5],
        [9.8, 10.1, 9.4, 9.7],
    ], columns=["open", "high", "low", "close"])


def test_bullish_cisd_retest_is_confirmed():
    result = CISDRetestConfirmationEngine().run(
        bullish_signal_data()
    )

    assert result.iloc[2]["bullish_cisd"]
    assert result.iloc[2]["cisd_reference_price"] == 10.0
    assert result.iloc[3]["bullish_cisd_retest_touched"]
    assert result.iloc[3]["bullish_cisd_retest_confirmed"]
    assert not result.iloc[3]["bullish_cisd_retest_invalidated"]


def test_bearish_cisd_retest_is_confirmed():
    result = CISDRetestConfirmationEngine().run(
        bearish_signal_data()
    )

    assert result.iloc[2]["bearish_cisd"]
    assert result.iloc[2]["cisd_reference_price"] == 10.0
    assert result.iloc[3]["bearish_cisd_retest_touched"]
    assert result.iloc[3]["bearish_cisd_retest_confirmed"]
    assert not result.iloc[3]["bearish_cisd_retest_invalidated"]


def test_signal_candle_cannot_confirm_its_own_retest():
    result = CISDRetestConfirmationEngine().run(
        bullish_signal_data().iloc[:3]
    )

    assert result.iloc[2]["bullish_cisd"]
    assert not result.iloc[2]["bullish_cisd_retest_confirmed"]
    assert result.iloc[2]["cisd_retest_active_count"] == 1


def test_bullish_setup_is_invalidated_by_close_below_reference():
    data = bullish_signal_data().iloc[:3].copy()

    data.loc[3] = [9.7, 10.0, 9.4, 9.5]

    result = CISDRetestConfirmationEngine().run(data)

    assert result.iloc[3]["bullish_cisd_retest_invalidated"]
    assert not result.iloc[3]["bullish_cisd_retest_confirmed"]
    assert result.iloc[3]["cisd_retest_active_count"] == 0


def test_bearish_setup_is_invalidated_by_close_above_reference():
    data = bearish_signal_data().iloc[:3].copy()

    data.loc[3] = [10.3, 10.6, 10.0, 10.5]

    result = CISDRetestConfirmationEngine().run(data)

    assert result.iloc[3]["bearish_cisd_retest_invalidated"]
    assert not result.iloc[3]["bearish_cisd_retest_confirmed"]
    assert result.iloc[3]["cisd_retest_active_count"] == 0


def test_bullish_setup_expires_after_maximum_age():
    data = bullish_signal_data().iloc[:3].copy()

    data.loc[3] = [10.4, 10.6, 10.2, 10.5]
    data.loc[4] = [10.4, 10.6, 10.2, 10.5]
    data.loc[5] = [10.4, 10.6, 10.2, 10.5]

    engine = CISDRetestConfirmationEngine(
        CISDRetestConfig(max_age_bars=2)
    )

    result = engine.run(data)

    assert result.iloc[4]["cisd_retest_active_count"] == 1
    assert result.iloc[5]["bullish_cisd_retest_expired"]
    assert result.iloc[5]["cisd_retest_active_count"] == 0


def test_bearish_setup_expires_after_maximum_age():
    data = bearish_signal_data().iloc[:3].copy()

    data.loc[3] = [9.4, 9.6, 9.2, 9.3]
    data.loc[4] = [9.4, 9.6, 9.2, 9.3]
    data.loc[5] = [9.4, 9.6, 9.2, 9.3]

    engine = CISDRetestConfirmationEngine(
        CISDRetestConfig(max_age_bars=2)
    )

    result = engine.run(data)

    assert result.iloc[4]["cisd_retest_active_count"] == 1
    assert result.iloc[5]["bearish_cisd_retest_expired"]
    assert result.iloc[5]["cisd_retest_active_count"] == 0


def test_multiple_active_setups_are_tracked_independently():
    data = pd.DataFrame([
        [9.5, 9.7, 9.3, 9.5],
        [10.0, 10.1, 8.9, 9.0],
        [9.5, 10.7, 9.4, 10.5],
        [11.0, 11.1, 10.4, 10.5],
        [10.8, 11.6, 10.7, 11.5],
    ], columns=["open", "high", "low", "close"])

    result = CISDRetestConfirmationEngine().run(data)

    assert result.iloc[2]["bullish_cisd"]
    assert result.iloc[4]["bullish_cisd"]
    assert result.iloc[4]["active_bullish_cisd_retests"] == 2
    assert result.iloc[4]["cisd_retest_active_count"] == 2


def test_tolerance_expands_the_retest_zone():
    data = bullish_signal_data().iloc[:3].copy()
    data.loc[3] = [10.2, 10.5, 10.1, 10.15]

    engine = CISDRetestConfirmationEngine(
        CISDRetestConfig(retest_tolerance=0.2)
    )

    result = engine.run(data)

    assert result.iloc[3]["bullish_cisd_retest_touched"]
    assert result.iloc[3]["bullish_cisd_retest_confirmed"]


def test_zero_tolerance_requires_exact_reference_intersection():
    data = bullish_signal_data().iloc[:3].copy()
    data.loc[3] = [10.2, 10.5, 10.1, 10.3]

    result = CISDRetestConfirmationEngine().run(data)

    assert not result.iloc[3]["bullish_cisd_retest_touched"]
    assert not result.iloc[3]["bullish_cisd_retest_confirmed"]
    assert result.iloc[3]["cisd_retest_active_count"] == 1


def test_existing_cisd_columns_are_preserved():
    result = CISDRetestConfirmationEngine().run(
        bullish_signal_data()
    )

    expected = {
        "bullish_cisd",
        "bearish_cisd",
        "cisd_direction",
        "cisd_reference_price",
        "cisd_reference_index",
    }

    assert expected.issubset(result.columns)


def test_active_counts_are_consistent():
    result = CISDRetestConfirmationEngine().run(
        bullish_signal_data()
    )

    for _, row in result.iterrows():
        assert row["cisd_retest_active_count"] == (
            row["active_bullish_cisd_retests"]
            + row["active_bearish_cisd_retests"]
        )


def test_missing_ohlc_column_is_rejected():
    data = bullish_signal_data().drop(columns=["close"])

    with pytest.raises(ValueError, match="Missing required columns"):
        CISDRetestConfirmationEngine().run(data)


def test_missing_ohlc_value_is_rejected():
    data = bullish_signal_data()
    data.loc[0, "close"] = float("nan")

    with pytest.raises(ValueError, match="missing values"):
        CISDRetestConfirmationEngine().run(data)


def test_invalid_ohlc_range_is_rejected():
    data = bullish_signal_data()
    data.loc[0, "high"] = 8.0

    with pytest.raises(ValueError, match="invalid high/low"):
        CISDRetestConfirmationEngine().run(data)


def test_non_numeric_ohlc_data_is_rejected():
    data = bullish_signal_data()
    data["close"] = data["close"].astype(object)
    data.loc[0, "close"] = "invalid"

    with pytest.raises(ValueError, match="must contain numeric"):
        CISDRetestConfirmationEngine().run(data)


@pytest.mark.parametrize("lookback", [0, -1, 1.5, True])
def test_invalid_lookback_is_rejected(lookback):
    with pytest.raises(ValueError, match="Lookback"):
        CISDRetestConfig(lookback=lookback)


@pytest.mark.parametrize("max_age", [0, -1, 1.5, True])
def test_invalid_maximum_age_is_rejected(max_age):
    with pytest.raises(ValueError, match="Maximum age"):
        CISDRetestConfig(max_age_bars=max_age)


@pytest.mark.parametrize("tolerance", [-0.1, float("inf"), float("nan"), True])
def test_invalid_retest_tolerance_is_rejected(tolerance):
    with pytest.raises(ValueError, match="Retest tolerance"):
        CISDRetestConfig(retest_tolerance=tolerance)


def test_invalid_config_type_is_rejected():
    with pytest.raises(ValueError, match="CISDRetestConfig"):
        CISDRetestConfirmationEngine(config=object())


def test_empty_dataframe_returns_empty_result():
    data = pd.DataFrame(
        columns=["open", "high", "low", "close"],
        dtype=float,
    )

    result = CISDRetestConfirmationEngine().run(data)

    assert result.empty
    assert "bullish_cisd_retest_confirmed" in result.columns
    assert "cisd_retest_active_count" in result.columns
