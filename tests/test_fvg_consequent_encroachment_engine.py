import pandas as pd
import pytest

from python.ict.fvg_consequent_encroachment_engine import (
    FVGConsequentEncroachmentEngine,
    FVGConsequentEncroachmentConfig,
)


def make_config(**kwargs):
    settings = {
        "max_age_bars": 100,
        "require_close_confirmation": True,
    }
    settings.update(kwargs)
    return FVGConsequentEncroachmentConfig(**settings)


def bullish_data():
    return pd.DataFrame({
        "high": [11.0, 10.0, 10.0, 10.0],
        "low": [10.0, 8.8, 8.5, 8.2],
        "close": [10.5, 9.5, 9.2, 8.5],
        "bullish_fvg": [True, False, False, False],
        "bearish_fvg": [False, False, False, False],
        "fvg_upper": [10.0, None, None, None],
        "fvg_lower": [8.0, None, None, None],
    })


def bearish_data():
    return pd.DataFrame({
        "high": [12.0, 11.2, 11.5, 11.8],
        "low": [11.0, 10.5, 10.5, 10.2],
        "close": [11.5, 10.7, 10.8, 10.5],
        "bullish_fvg": [False, False, False, False],
        "bearish_fvg": [True, False, False, False],
        "fvg_upper": [12.0, None, None, None],
        "fvg_lower": [10.0, None, None, None],
    })


def test_engine_returns_dataframe():
    result = FVGConsequentEncroachmentEngine(
        make_config()
    ).run(bullish_data())

    assert isinstance(result, pd.DataFrame)


def test_all_output_columns_exist():
    result = FVGConsequentEncroachmentEngine(
        make_config()
    ).run(bullish_data())

    for column in FVGConsequentEncroachmentEngine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_bullish_ce_midpoint_touch_and_rejection():
    result = FVGConsequentEncroachmentEngine(
        make_config()
    ).run(bullish_data())

    assert result.loc[1, "bullish_ce_touch"]
    assert result.loc[1, "bullish_ce_rejection"]
    assert result.loc[1, "bullish_ce"]
    assert result.loc[1, "ce_last_midpoint"] == 9.0


def test_bearish_ce_midpoint_touch_and_rejection():
    result = FVGConsequentEncroachmentEngine(
        make_config()
    ).run(bearish_data())

    assert result.loc[1, "bearish_ce_touch"]
    assert result.loc[1, "bearish_ce_rejection"]
    assert result.loc[1, "bearish_ce"]
    assert result.loc[1, "ce_last_midpoint"] == 11.0


def test_bullish_ce_acceptance():
    data = bullish_data()
    data.loc[1, "close"] = 8.9

    result = FVGConsequentEncroachmentEngine(
        make_config()
    ).run(data)

    assert result.loc[1, "bullish_ce_touch"]
    assert result.loc[1, "bullish_ce_acceptance"]
    assert not result.loc[1, "bullish_ce"]


def test_bearish_ce_acceptance():
    data = bearish_data()
    data.loc[1, "close"] = 11.1

    result = FVGConsequentEncroachmentEngine(
        make_config()
    ).run(data)

    assert result.loc[1, "bearish_ce_touch"]
    assert result.loc[1, "bearish_ce_acceptance"]
    assert not result.loc[1, "bearish_ce"]


def test_new_fvg_cannot_be_touched_on_formation_candle():
    result = FVGConsequentEncroachmentEngine(
        make_config()
    ).run(bullish_data())

    assert not result.loc[0, "bullish_ce_touch"]


def test_bullish_fvg_mitigation():
    data = bullish_data()
    data.loc[1, "low"] = 7.9
    data.loc[1, "close"] = 9.5

    result = FVGConsequentEncroachmentEngine(
        make_config()
    ).run(data)

    assert result.loc[1, "bullish_fvg_mitigated"]


def test_bearish_fvg_mitigation():
    data = bearish_data()
    data.loc[1, "high"] = 12.1
    data.loc[1, "close"] = 10.7

    result = FVGConsequentEncroachmentEngine(
        make_config()
    ).run(data)

    assert result.loc[1, "bearish_fvg_mitigated"]


def test_bullish_fvg_invalidation():
    data = bullish_data()
    data.loc[1, "low"] = 7.5
    data.loc[1, "close"] = 7.8

    result = FVGConsequentEncroachmentEngine(
        make_config()
    ).run(data)

    assert result.loc[1, "bullish_fvg_invalidated"]


def test_bearish_fvg_invalidation():
    data = bearish_data()
    data.loc[1, "high"] = 12.5
    data.loc[1, "close"] = 12.2

    result = FVGConsequentEncroachmentEngine(
        make_config()
    ).run(data)

    assert result.loc[1, "bearish_fvg_invalidated"]


def test_fvg_expires_after_maximum_age():
    data = bullish_data()

    data.loc[1, ["high", "low", "close"]] = [11.0, 10.1, 10.5]
    data.loc[2, ["high", "low", "close"]] = [11.0, 10.1, 10.5]

    result = FVGConsequentEncroachmentEngine(
        make_config(max_age_bars=1)
    ).run(data)

    assert result.loc[2, "bullish_fvg_expired"]


def test_multiple_active_fvgs_are_tracked():
    data = bullish_data()

    data.loc[1, "bullish_fvg"] = True
    data.loc[1, "fvg_upper"] = 12.0
    data.loc[1, "fvg_lower"] = 10.0

    result = FVGConsequentEncroachmentEngine(
        make_config()
    ).run(data)

    assert result.loc[1, "active_fvg_count"] == 2


def test_missing_required_column_raises_error():
    data = bullish_data().drop(columns=["fvg_upper"])

    with pytest.raises(ValueError):
        FVGConsequentEncroachmentEngine(make_config()).run(data)


def test_invalid_ohlc_raises_error():
    data = bullish_data()
    data.loc[1, "high"] = 7.0

    with pytest.raises(ValueError):
        FVGConsequentEncroachmentEngine(make_config()).run(data)


def test_invalid_fvg_boundaries_raise_error():
    data = bullish_data()
    data.loc[0, "fvg_upper"] = 7.0
    data.loc[0, "fvg_lower"] = 8.0

    with pytest.raises(ValueError):
        FVGConsequentEncroachmentEngine(make_config()).run(data)


def test_duplicate_index_raises_error():
    data = bullish_data()
    data.index = [0, 1, 1, 3]

    with pytest.raises(ValueError):
        FVGConsequentEncroachmentEngine(make_config()).run(data)


def test_input_dataframe_is_not_modified():
    data = bullish_data()
    original = data.copy(deep=True)

    FVGConsequentEncroachmentEngine(make_config()).run(data)

    pd.testing.assert_frame_equal(data, original)


def test_empty_dataframe_is_supported():
    data = pd.DataFrame(columns=[
        "high",
        "low",
        "close",
        "bullish_fvg",
        "bearish_fvg",
        "fvg_upper",
        "fvg_lower",
    ])

    result = FVGConsequentEncroachmentEngine(
        make_config()
    ).run(data)

    assert result.empty

    for column in FVGConsequentEncroachmentEngine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        FVGConsequentEncroachmentEngine(
            make_config(max_age_bars=0)
        )