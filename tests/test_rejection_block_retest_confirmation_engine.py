
import numpy as np
import pandas as pd
import pytest

from python.ict.rejection_block_retest_confirmation_engine import (
    RejectionBlockRetestConfig,
    RejectionBlockRetestConfirmationEngine,
)


def make_data(**overrides):
    data = {
        "open": [101.0],
        "high": [103.0],
        "low": [99.0],
        "close": [102.0],
        "bullish_rejection_block_lower": [100.0],
        "bullish_rejection_block_upper": [101.0],
        "bearish_rejection_block_lower": [105.0],
        "bearish_rejection_block_upper": [106.0],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_bullish_retest_confirmation():
    result = RejectionBlockRetestConfirmationEngine().generate(make_data())

    assert result.loc[0, "bullish_rejection_block_retest_touched"]
    assert result.loc[0, "bullish_rejection_block_retest_rejected"]
    assert result.loc[0, "bullish_rejection_block_retest_confirmed"]


def test_bearish_retest_confirmation():
    data = make_data(
        open=[104.0],
        high=[106.0],
        low=[102.0],
        close=[103.0],
        bullish_rejection_block_lower=[np.nan],
        bullish_rejection_block_upper=[np.nan],
        bearish_rejection_block_lower=[104.0],
        bearish_rejection_block_upper=[105.0],
    )

    result = RejectionBlockRetestConfirmationEngine().generate(data)

    assert result.loc[0, "bearish_rejection_block_retest_touched"]
    assert result.loc[0, "bearish_rejection_block_retest_rejected"]
    assert result.loc[0, "bearish_rejection_block_retest_confirmed"]


def test_touch_without_rejection_is_not_confirmation():
    result = RejectionBlockRetestConfirmationEngine().generate(
        make_data(close=[100.5])
    )

    assert result.loc[0, "bullish_rejection_block_retest_touched"]
    assert not result.loc[0, "bullish_rejection_block_retest_rejected"]
    assert not result.loc[0, "bullish_rejection_block_retest_confirmed"]


def test_bullish_invalidation():
    data = make_data(
        open=[99.0], high=[100.0], low=[97.0], close=[98.0]
    )

    result = RejectionBlockRetestConfirmationEngine().generate(data)

    assert result.loc[0, "bullish_rejection_block_retest_invalidated"]
    assert not result.loc[0, "bullish_rejection_block_retest_confirmed"]


def test_bearish_invalidation():
    data = make_data(
        open=[106.0],
        high=[108.0],
        low=[105.0],
        close=[107.0],
        bullish_rejection_block_lower=[np.nan],
        bullish_rejection_block_upper=[np.nan],
        bearish_rejection_block_lower=[104.0],
        bearish_rejection_block_upper=[105.0],
    )

    result = RejectionBlockRetestConfirmationEngine().generate(data)

    assert result.loc[0, "bearish_rejection_block_retest_invalidated"]
    assert not result.loc[0, "bearish_rejection_block_retest_confirmed"]


def test_no_zones_produce_no_signals():
    data = make_data(
        bullish_rejection_block_lower=[np.nan],
        bullish_rejection_block_upper=[np.nan],
        bearish_rejection_block_lower=[np.nan],
        bearish_rejection_block_upper=[np.nan],
    )

    result = RejectionBlockRetestConfirmationEngine().generate(data)

    for column in RejectionBlockRetestConfirmationEngine.OUTPUT_COLUMNS:
        if column.endswith("_score"):
            assert result.loc[0, column] == 0
        else:
            assert not result.loc[0, column]


def test_liquidity_sweep_adds_score():
    data = make_data(liquidity_sweep_confirmed=[True])

    result = RejectionBlockRetestConfirmationEngine().generate(data)

    assert result.loc[0, "bullish_rejection_block_retest_score"] == 2


def test_mss_and_displacement_add_score():
    data = make_data(
        mss_confirmed=[True],
        displacement_confirmed=[True],
    )

    result = RejectionBlockRetestConfirmationEngine().generate(data)

    assert result.loc[0, "bullish_rejection_block_retest_score"] == 3


def test_confirmation_threshold_blocks_signal():
    config = RejectionBlockRetestConfig(min_confirmation_score=2)

    result = RejectionBlockRetestConfirmationEngine(config).generate(
        make_data()
    )

    assert result.loc[0, "bullish_rejection_block_retest_rejected"]
    assert not result.loc[0, "bullish_rejection_block_retest_confirmed"]


def test_context_can_meet_confirmation_threshold():
    config = RejectionBlockRetestConfig(min_confirmation_score=2)
    data = make_data(liquidity_sweep_confirmed=[True])

    result = RejectionBlockRetestConfirmationEngine(config).generate(data)

    assert result.loc[0, "bullish_rejection_block_retest_confirmed"]


def test_missing_context_defaults_to_false():
    result = RejectionBlockRetestConfirmationEngine().generate(make_data())

    assert result.loc[0, "bullish_rejection_block_retest_score"] == 1


def test_nan_context_defaults_to_false():
    data = make_data(liquidity_sweep_confirmed=[np.nan])

    result = RejectionBlockRetestConfirmationEngine().generate(data)

    assert result.loc[0, "bullish_rejection_block_retest_score"] == 1


def test_invalid_context_raises_error():
    data = make_data(liquidity_sweep_confirmed=["yes"])

    with pytest.raises(ValueError, match="liquidity_sweep_confirmed"):
        RejectionBlockRetestConfirmationEngine().generate(data)


def test_incomplete_zone_raises_error():
    data = make_data(bullish_rejection_block_upper=[np.nan])

    with pytest.raises(ValueError, match="supplied together"):
        RejectionBlockRetestConfirmationEngine().generate(data)


def test_reversed_zone_raises_error():
    data = make_data(
        bullish_rejection_block_lower=[102.0],
        bullish_rejection_block_upper=[100.0],
    )

    with pytest.raises(ValueError, match="Invalid zone"):
        RejectionBlockRetestConfirmationEngine().generate(data)


def test_invalid_ohlc_raises_error():
    data = make_data(high=[98.0])

    with pytest.raises(ValueError, match="Invalid OHLC"):
        RejectionBlockRetestConfirmationEngine().generate(data)


def test_missing_required_column_raises_error():
    data = make_data().drop(columns=["close"])

    with pytest.raises(ValueError, match="Missing required columns"):
        RejectionBlockRetestConfirmationEngine().generate(data)


def test_empty_dataframe_raises_error():
    with pytest.raises(ValueError, match="cannot be empty"):
        RejectionBlockRetestConfirmationEngine().generate(pd.DataFrame())


def test_non_dataframe_raises_error():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        RejectionBlockRetestConfirmationEngine().generate([])


def test_input_is_not_modified():
    data = make_data()
    original = data.copy(deep=True)

    RejectionBlockRetestConfirmationEngine().generate(data)

    pd.testing.assert_frame_equal(data, original)


def test_index_is_preserved():
    data = make_data()
    data.index = [42]

    result = RejectionBlockRetestConfirmationEngine().generate(data)

    assert result.index.tolist() == [42]


def test_detect_matches_generate():
    data = make_data()
    engine = RejectionBlockRetestConfirmationEngine()

    pd.testing.assert_frame_equal(
        engine.generate(data),
        engine.detect(data),
    )


def test_invalid_threshold_raises_error():
    with pytest.raises(ValueError):
        RejectionBlockRetestConfig(min_confirmation_score=0)


def test_negative_weight_raises_error():
    with pytest.raises(ValueError):
        RejectionBlockRetestConfig(liquidity_weight=-1)


def test_wrong_config_type_raises_error():
    with pytest.raises(TypeError):
        RejectionBlockRetestConfirmationEngine(config={})


def test_both_zones_are_evaluated_independently():
    data = make_data(
        open=[103.0],
        high=[107.0],
        low=[99.0],
        close=[103.0],
    )

    result = RejectionBlockRetestConfirmationEngine().generate(data)

    assert result.loc[0, "bullish_rejection_block_retest_touched"]
    assert result.loc[0, "bearish_rejection_block_retest_touched"]
