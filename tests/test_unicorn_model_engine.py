import pandas as pd
import pytest

from python.ict.unicorn_model_engine import (
    UnicornModelEngine,
    UnicornModelConfig,
)


def make_config(**kwargs):
    settings = {
        "max_age_bars": 20,
        "require_retest": True,
    }
    settings.update(kwargs)
    return UnicornModelConfig(**settings)


def bullish_data():
    return pd.DataFrame({
        "high": [10.0, 10.0, 9.2, 9.2],
        "low": [8.0, 8.0, 8.5, 8.4],
        "close": [9.0, 9.0, 9.0, 9.0],
        "bullish_breaker": [True, False, False, False],
        "bearish_breaker": [False, False, False, False],
        "breaker_upper": [10.0, None, None, None],
        "breaker_lower": [8.0, None, None, None],
        "bullish_fvg": [False, True, False, False],
        "bearish_fvg": [False, False, False, False],
        "fvg_upper": [None, 9.5, None, None],
        "fvg_lower": [None, 7.5, None, None],
    })


def bearish_data():
    return pd.DataFrame({
        "high": [12.0, 12.0, 11.8, 11.8],
        "low": [10.0, 10.0, 10.8, 10.7],
        "close": [11.0, 11.0, 11.0, 11.0],
        "bullish_breaker": [False, False, False, False],
        "bearish_breaker": [True, False, False, False],
        "breaker_upper": [12.0, None, None, None],
        "breaker_lower": [10.0, None, None, None],
        "bullish_fvg": [False, False, False, False],
        "bearish_fvg": [False, True, False, False],
        "fvg_upper": [None, 12.5, None, None],
        "fvg_lower": [None, 11.0, None, None],
    })


def test_engine_returns_dataframe():
    result = UnicornModelEngine(make_config()).run(bullish_data())
    assert isinstance(result, pd.DataFrame)


def test_all_output_columns_exist():
    result = UnicornModelEngine(make_config()).run(bullish_data())

    for column in UnicornModelEngine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_bullish_unicorn_formation():
    result = UnicornModelEngine(make_config()).run(bullish_data())

    assert result.loc[1, "bullish_unicorn_formed"]
    assert result.loc[1, "unicorn_direction"] == "bullish"


def test_bearish_unicorn_formation():
    result = UnicornModelEngine(make_config()).run(bearish_data())

    assert result.loc[1, "bearish_unicorn_formed"]
    assert result.loc[1, "unicorn_direction"] == "bearish"


def test_bullish_overlap_boundaries():
    result = UnicornModelEngine(make_config()).run(bullish_data())

    assert result.loc[1, "unicorn_upper"] == 9.5
    assert result.loc[1, "unicorn_lower"] == 8.0
    assert result.loc[1, "unicorn_midpoint"] == 8.75


def test_bearish_overlap_boundaries():
    result = UnicornModelEngine(make_config()).run(bearish_data())

    assert result.loc[1, "unicorn_upper"] == 12.0
    assert result.loc[1, "unicorn_lower"] == 11.0
    assert result.loc[1, "unicorn_midpoint"] == 11.5


def test_bullish_retest_and_confirmation():
    result = UnicornModelEngine(make_config()).run(bullish_data())

    assert result.loc[2, "bullish_unicorn_retest"]
    assert result.loc[2, "bullish_unicorn_confirmed"]


def test_bearish_retest_and_confirmation():
    result = UnicornModelEngine(make_config()).run(bearish_data())

    assert result.loc[2, "bearish_unicorn_retest"]
    assert result.loc[2, "bearish_unicorn_confirmed"]


def test_new_setup_is_not_retested_on_formation_candle():
    result = UnicornModelEngine(make_config()).run(bullish_data())

    assert result.loc[1, "bullish_unicorn_formed"]
    assert not result.loc[1, "bullish_unicorn_retest"]


def test_bullish_setup_invalidation():
    data = bullish_data()
    data.loc[2, ["high", "low", "close"]] = [8.2, 7.5, 7.8]

    result = UnicornModelEngine(make_config()).run(data)

    assert result.loc[2, "bullish_unicorn_invalidated"]


def test_bearish_setup_invalidation():
    data = bearish_data()
    data.loc[2, ["high", "low", "close"]] = [12.5, 12.1, 12.2]

    result = UnicornModelEngine(make_config()).run(data)

    assert result.loc[2, "bearish_unicorn_invalidated"]


def test_non_overlapping_zones_do_not_form_setup():
    data = bullish_data()
    data.loc[1, "fvg_upper"] = 7.5
    data.loc[1, "fvg_lower"] = 6.0

    result = UnicornModelEngine(make_config()).run(data)

    assert not result["bullish_unicorn_formed"].any()


def test_opposite_direction_zones_do_not_pair():
    data = bullish_data()
    data.loc[1, "bullish_fvg"] = False
    data.loc[1, "bearish_fvg"] = True

    result = UnicornModelEngine(make_config()).run(data)

    assert not result["bullish_unicorn_formed"].any()
    assert not result["bearish_unicorn_formed"].any()


def test_setup_expires_after_maximum_age():
    data = bullish_data()

    data.loc[2, ["high", "low", "close"]] = [11.0, 10.1, 10.5]
    data.loc[3, ["high", "low", "close"]] = [11.0, 10.1, 10.5]

    result = UnicornModelEngine(
        make_config(max_age_bars=1)
    ).run(data)

    assert result.loc[3, "bullish_unicorn_expired"]


def test_multiple_setups_can_be_active():
    data = bullish_data()

    data.loc[1, "bullish_breaker"] = True
    data.loc[1, "breaker_upper"] = 10.0
    data.loc[1, "breaker_lower"] = 8.0

    data.loc[2, "bullish_fvg"] = True
    data.loc[2, "fvg_upper"] = 9.5
    data.loc[2, "fvg_lower"] = 7.5

    result = UnicornModelEngine(make_config()).run(data)

    assert result.loc[2, "active_unicorn_count"] >= 1


def test_require_retest_false_allows_later_confirmation():
    data = bullish_data()
    data.loc[2, ["high", "low", "close"]] = [11.0, 10.1, 10.5]

    result = UnicornModelEngine(
        make_config(require_retest=False)
    ).run(data)

    assert result.loc[2, "bullish_unicorn_confirmed"]


def test_missing_required_column_raises_error():
    data = bullish_data().drop(columns=["fvg_upper"])

    with pytest.raises(ValueError):
        UnicornModelEngine(make_config()).run(data)


def test_invalid_ohlc_raises_error():
    data = bullish_data()
    data.loc[2, "high"] = 7.0

    with pytest.raises(ValueError):
        UnicornModelEngine(make_config()).run(data)


def test_invalid_zone_boundaries_raise_error():
    data = bullish_data()
    data.loc[0, "breaker_upper"] = 7.0
    data.loc[0, "breaker_lower"] = 8.0

    with pytest.raises(ValueError):
        UnicornModelEngine(make_config()).run(data)


def test_duplicate_index_raises_error():
    data = bullish_data()
    data.index = [0, 1, 1, 3]

    with pytest.raises(ValueError):
        UnicornModelEngine(make_config()).run(data)


def test_input_dataframe_is_not_modified():
    data = bullish_data()
    original = data.copy(deep=True)

    UnicornModelEngine(make_config()).run(data)

    pd.testing.assert_frame_equal(data, original)


def test_empty_dataframe_is_supported():
    data = pd.DataFrame(columns=UnicornModelEngine.REQUIRED_COLUMNS)

    result = UnicornModelEngine(make_config()).run(data)

    assert result.empty

    for column in UnicornModelEngine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        UnicornModelEngine(make_config(max_age_bars=0))