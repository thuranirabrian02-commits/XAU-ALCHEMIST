
import numpy as np
import pandas as pd
import pytest

from python.ict.liquidity_void_retest_confirmation_engine import (
    LiquidityVoidRetestConfig,
    LiquidityVoidRetestConfirmationEngine,
)


def make_data(**overrides):
    data = {
        "open": [101.0, 106.0],
        "high": [103.0, 107.0],
        "low": [99.0, 102.0],
        "close": [102.0, 106.5],
        "void_upper": [105.0, 105.0],
        "void_lower": [100.0, 100.0],
        "void_direction": ["bullish", "bullish"],
        "void_origin_index": [0.0, 0.0],
        "void_active": [True, True],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_bullish_void_retest_confirmation():
    result = LiquidityVoidRetestConfirmationEngine().generate(
        make_data()
    )

    assert result.loc[1, "bullish_void_retest_touched"]
    assert result.loc[1, "bullish_void_retest_rejected"]
    assert result.loc[1, "bullish_void_retest_confirmed"]


def test_bearish_void_retest_confirmation():
    data = make_data(
        open=[104.0, 104.0],
        high=[107.0, 107.0],
        low=[103.0, 103.0],
        close=[103.5, 103.5],
        void_upper=[105.0, 105.0],
        void_lower=[100.0, 100.0],
        void_direction=["bearish", "bearish"],
    )

    result = LiquidityVoidRetestConfirmationEngine().generate(data)

    assert result.loc[1, "bearish_void_retest_touched"]
    assert result.loc[1, "bearish_void_retest_rejected"]
    assert result.loc[1, "bearish_void_retest_confirmed"]


def test_touch_without_rejection_is_not_confirmation():
    data = make_data(
        open=[101.0, 104.0],
        high=[103.0, 106.0],
        low=[99.0, 101.0],
        close=[102.0, 102.0],
    )

    result = LiquidityVoidRetestConfirmationEngine().generate(data)

    assert result.loc[1, "bullish_void_retest_touched"]
    assert not result.loc[1, "bullish_void_retest_rejected"]
    assert not result.loc[1, "bullish_void_retest_confirmed"]


def test_bullish_void_invalidation():
    data = make_data(
        open=[101.0, 99.5],
        high=[103.0, 100.0],
        low=[99.0, 98.0],
        close=[102.0, 99.0],
    )

    result = LiquidityVoidRetestConfirmationEngine().generate(data)

    assert result.loc[1, "bullish_void_retest_touched"]
    assert result.loc[1, "bullish_void_retest_invalidated"]
    assert not result.loc[1, "bullish_void_retest_confirmed"]


def test_bearish_void_invalidation():
    data = make_data(
        open=[104.0, 105.5],
        high=[107.0, 108.0],
        low=[103.0, 105.0],
        close=[103.5, 106.0],
        void_direction=["bearish", "bearish"],
    )

    result = LiquidityVoidRetestConfirmationEngine().generate(data)

    assert result.loc[1, "bearish_void_retest_touched"]
    assert result.loc[1, "bearish_void_retest_invalidated"]
    assert not result.loc[1, "bearish_void_retest_confirmed"]


def test_formation_candle_is_not_a_retest():
    data = make_data(
        void_origin_index=[0.0, 1.0],
    )

    result = LiquidityVoidRetestConfirmationEngine().generate(data)

    assert not result.loc[1, "bullish_void_retest_touched"]
    assert not result.loc[1, "bullish_void_retest_confirmed"]


def test_inactive_void_produces_no_signal():
    data = make_data(
        void_active=[False, False],
    )

    result = LiquidityVoidRetestConfirmationEngine().generate(data)

    for column in LiquidityVoidRetestConfirmationEngine.OUTPUT_COLUMNS:
        if column.endswith("_score"):
            assert result.loc[1, column] == 0
        else:
            assert not result.loc[1, column]


def test_no_void_direction_produces_no_signal():
    data = make_data(
        void_direction=["none", "none"],
    )

    result = LiquidityVoidRetestConfirmationEngine().generate(data)

    assert not result.loc[1, "bullish_void_retest_touched"]
    assert not result.loc[1, "bearish_void_retest_touched"]


def test_liquidity_sweep_adds_score():
    data = make_data(
        liquidity_sweep_confirmed=[False, True],
    )

    result = LiquidityVoidRetestConfirmationEngine().generate(data)

    assert result.loc[1, "bullish_void_retest_score"] == 2


def test_mss_and_displacement_add_score():
    data = make_data(
        mss_confirmed=[False, True],
        displacement_confirmed=[False, True],
    )

    result = LiquidityVoidRetestConfirmationEngine().generate(data)

    assert result.loc[1, "bullish_void_retest_score"] == 3


def test_confirmation_threshold_blocks_signal():
    config = LiquidityVoidRetestConfig(
        min_confirmation_score=2
    )

    result = LiquidityVoidRetestConfirmationEngine(
        config
    ).generate(make_data())

    assert result.loc[1, "bullish_void_retest_rejected"]
    assert not result.loc[1, "bullish_void_retest_confirmed"]


def test_context_can_meet_confirmation_threshold():
    config = LiquidityVoidRetestConfig(
        min_confirmation_score=2
    )

    data = make_data(
        liquidity_sweep_confirmed=[False, True],
    )

    result = LiquidityVoidRetestConfirmationEngine(
        config
    ).generate(data)

    assert result.loc[1, "bullish_void_retest_confirmed"]


def test_missing_context_defaults_to_false():
    result = LiquidityVoidRetestConfirmationEngine().generate(
        make_data()
    )

    assert result.loc[1, "bullish_void_retest_score"] == 1


def test_nan_context_defaults_to_false():
    data = make_data(
        liquidity_sweep_confirmed=[False, np.nan],
    )

    result = LiquidityVoidRetestConfirmationEngine().generate(data)

    assert result.loc[1, "bullish_void_retest_score"] == 1


def test_invalid_context_raises_error():
    data = make_data(
        liquidity_sweep_confirmed=[False, "yes"],
    )

    with pytest.raises(
        ValueError, match="liquidity_sweep_confirmed"
    ):
        LiquidityVoidRetestConfirmationEngine().generate(data)


def test_incomplete_zone_raises_error():
    data = make_data(
        void_upper=[105.0, np.nan],
    )

    with pytest.raises(
        ValueError, match="supplied together"
    ):
        LiquidityVoidRetestConfirmationEngine().generate(data)


def test_reversed_zone_raises_error():
    data = make_data(
        void_upper=[100.0, 100.0],
        void_lower=[105.0, 105.0],
    )

    with pytest.raises(ValueError, match="Invalid liquidity void zone"):
        LiquidityVoidRetestConfirmationEngine().generate(data)


def test_missing_required_column_raises_error():
    data = make_data().drop(columns=["void_direction"])

    with pytest.raises(
        ValueError, match="Missing required columns"
    ):
        LiquidityVoidRetestConfirmationEngine().generate(data)


def test_invalid_ohlc_raises_error():
    data = make_data(
        high=[98.0, 107.0],
    )

    with pytest.raises(ValueError, match="Invalid OHLC"):
        LiquidityVoidRetestConfirmationEngine().generate(data)


def test_empty_dataframe_raises_error():
    with pytest.raises(ValueError, match="cannot be empty"):
        LiquidityVoidRetestConfirmationEngine().generate(
            pd.DataFrame()
        )


def test_non_dataframe_raises_error():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        LiquidityVoidRetestConfirmationEngine().generate([])


def test_input_is_not_modified():
    data = make_data()
    original = data.copy(deep=True)

    LiquidityVoidRetestConfirmationEngine().generate(data)

    pd.testing.assert_frame_equal(data, original)


def test_index_is_preserved():
    data = make_data()
    data.index = [42, 84]

    result = LiquidityVoidRetestConfirmationEngine().generate(data)

    assert result.index.tolist() == [42, 84]


def test_detect_matches_generate():
    data = make_data()
    engine = LiquidityVoidRetestConfirmationEngine()

    pd.testing.assert_frame_equal(
        engine.generate(data),
        engine.detect(data),
    )


def test_invalid_threshold_raises_error():
    with pytest.raises(ValueError):
        LiquidityVoidRetestConfig(
            min_confirmation_score=0
        )


def test_negative_weight_raises_error():
    with pytest.raises(ValueError):
        LiquidityVoidRetestConfig(
            liquidity_weight=-1
        )


def test_wrong_config_type_raises_error():
    with pytest.raises(TypeError):
        LiquidityVoidRetestConfirmationEngine(config={})


def test_both_directions_are_evaluated_independently():
    data = make_data(
        open=[103.0, 103.0],
        high=[107.0, 107.0],
        low=[99.0, 99.0],
        close=[103.0, 103.0],
        void_upper=[105.0, 105.0],
        void_lower=[100.0, 100.0],
        void_direction=["bullish", "bearish"],
        void_origin_index=[0.0, 0.0],
    )

    result = LiquidityVoidRetestConfirmationEngine().generate(data)

    assert result.loc[1, "bullish_void_retest_touched"]
    assert result.loc[1, "bearish_void_retest_touched"]
