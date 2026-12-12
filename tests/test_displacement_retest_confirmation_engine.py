
import pandas as pd
import pytest

from python.ict.displacement_retest_confirmation_engine import (
    DisplacementRetestConfirmationEngine,
    DisplacementRetestConfig,
)


def make_config(**kwargs):
    settings = {
        "atr_period": 2,
        "min_range_atr": 1.0,
        "min_body_ratio": 0.60,
        "close_position_threshold": 0.70,
        "max_age_bars": 5,
        "require_directional_close": True,
    }
    settings.update(kwargs)
    return DisplacementRetestConfig(**settings)


def bullish_data():
    return pd.DataFrame({
        "open":  [10.0, 10.0, 10.0, 12.1, 12.0, 12.0],
        "high":  [11.0, 11.0, 14.0, 12.8, 12.5, 12.4],
        "low":   [9.0,  9.0,  10.0, 11.8, 11.5, 11.0],
        "close": [10.0, 10.0, 13.8, 12.7, 11.8, 11.5],
    })


def bearish_data():
    return pd.DataFrame({
        "open":  [14.0, 14.0, 14.0, 11.9, 12.0, 12.0],
        "high":  [15.0, 15.0, 14.0, 12.2, 12.5, 13.0],
        "low":   [13.0, 13.0, 10.0, 11.2, 11.5, 11.6],
        "close": [14.0, 14.0, 10.2, 11.3, 12.2, 12.5],
    })


def test_engine_returns_dataframe():
    result = DisplacementRetestConfirmationEngine(
        make_config()
    ).run(bullish_data())

    assert isinstance(result, pd.DataFrame)


def test_all_output_columns_exist():
    engine = DisplacementRetestConfirmationEngine(make_config())
    result = engine.run(bullish_data())

    for column in engine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_bullish_displacement_creates_setup():
    result = DisplacementRetestConfirmationEngine(
        make_config()
    ).run(bullish_data())

    assert result.iloc[2]["bullish_displacement"]
    assert result.iloc[2]["active_retest_count"] == 1


def test_bullish_retest_confirmation():
    result = DisplacementRetestConfirmationEngine(
        make_config()
    ).run(bullish_data())

    assert result.iloc[3]["bullish_retest_touch"]
    assert result.iloc[3]["bullish_retest_confirmed"]
    assert result.iloc[3]["bullish_retest_midpoint"] == 12.0


def test_bearish_retest_confirmation():
    result = DisplacementRetestConfirmationEngine(
        make_config()
    ).run(bearish_data())

    assert result.iloc[3]["bearish_retest_touch"]
    assert result.iloc[3]["bearish_retest_confirmed"]
    assert result.iloc[3]["bearish_retest_midpoint"] == 12.0


def test_formation_candle_cannot_confirm_own_retest():
    result = DisplacementRetestConfirmationEngine(
        make_config()
    ).run(bullish_data())

    assert not result.iloc[2]["bullish_retest_confirmed"]
    assert not result.iloc[2]["bullish_retest_touch"]


def test_bullish_invalidation():
    data = bullish_data()
    data.loc[3, ["open", "high", "low", "close"]] = [
        9.5, 10.0, 8.5, 8.8
    ]

    result = DisplacementRetestConfirmationEngine(
        make_config()
    ).run(data)

    assert result.iloc[3]["bullish_retest_invalidated"]


def test_bearish_invalidation():
    data = bearish_data()
    data.loc[3, ["open", "high", "low", "close"]] = [
        14.5, 15.0, 14.0, 14.8
    ]

    result = DisplacementRetestConfirmationEngine(
        make_config()
    ).run(data)

    assert result.iloc[3]["bearish_retest_invalidated"]


def test_bullish_retest_without_directional_close_not_confirmed():
    data = bullish_data()
    data.loc[3, ["open", "high", "low", "close"]] = [
        12.8, 13.0, 11.8, 12.2
    ]

    result = DisplacementRetestConfirmationEngine(
        make_config()
    ).run(data)

    assert result.iloc[3]["bullish_retest_touch"]
    assert not result.iloc[3]["bullish_retest_confirmed"]


def test_expired_setup_is_reported():
    data = bullish_data()
    data.loc[3, ["open", "high", "low", "close"]] = [
        10.5, 11.0, 10.1, 10.5
    ]
    data.loc[4, ["open", "high", "low", "close"]] = [
        10.5, 11.0, 10.1, 10.5
    ]

    result = DisplacementRetestConfirmationEngine(
        make_config(max_age_bars=1)
    ).run(data)

    assert result.iloc[4]["bullish_retest_expired"]


def test_multiple_active_setups_are_tracked():
    data = bullish_data()

    data.loc[3, ["open", "high", "low", "close"]] = [
        12.1, 16.1, 12.1, 15.9
    ]

    data.loc[4, ["open", "high", "low", "close"]] = [
        12.3, 13.0, 12.2, 12.6
    ]

    result = DisplacementRetestConfirmationEngine(
        make_config()
    ).run(data)

    assert result.iloc[3]["bullish_displacement"]
    assert result.iloc[4]["active_retest_count"] == 2


def test_missing_required_column_raises_error():
    data = bullish_data().drop(columns=["open"])

    with pytest.raises(ValueError):
        DisplacementRetestConfirmationEngine(
            make_config()
        ).run(data)


def test_invalid_ohlc_raises_error():
    data = bullish_data()
    data.loc[1, "high"] = 8.0

    with pytest.raises(ValueError):
        DisplacementRetestConfirmationEngine(
            make_config()
        ).run(data)


def test_duplicate_index_raises_error():
    data = bullish_data()
    data.index = [0, 1, 1, 3, 4, 5]

    with pytest.raises(ValueError):
        DisplacementRetestConfirmationEngine(
            make_config()
        ).run(data)


def test_input_dataframe_is_not_modified():
    data = bullish_data()
    original = data.copy(deep=True)

    DisplacementRetestConfirmationEngine(
        make_config()
    ).run(data)

    pd.testing.assert_frame_equal(data, original)


def test_empty_dataframe_is_supported():
    data = pd.DataFrame(
        columns=["open", "high", "low", "close"]
    )

    result = DisplacementRetestConfirmationEngine(
        make_config()
    ).run(data)

    assert result.empty

    for column in (
        DisplacementRetestConfirmationEngine.OUTPUT_COLUMNS
    ):
        assert column in result.columns


def test_invalid_maximum_age_is_rejected():
    with pytest.raises(ValueError):
        DisplacementRetestConfig(max_age_bars=0)


def test_invalid_atr_period_is_rejected():
    with pytest.raises(ValueError):
        DisplacementRetestConfirmationEngine(
            DisplacementRetestConfig(atr_period=0)
        )


def test_invalid_directional_close_setting_is_rejected():
    with pytest.raises(ValueError):
        DisplacementRetestConfirmationEngine(
            DisplacementRetestConfig(
                require_directional_close="yes"
            )
        )
