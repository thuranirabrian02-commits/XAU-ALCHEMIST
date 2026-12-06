import pandas as pd
import pytest

from python.ict.liquidity_reversal_engine import (
    LiquidityReversalEngine,
    LiquidityReversalConfig,
)


def make_data(length=6):
    return pd.DataFrame({
        "bullish_sweep": [False] * length,
        "bearish_sweep": [False] * length,
        "bullish_displacement": [False] * length,
        "bearish_displacement": [False] * length,
        "bullish_mss": [False] * length,
        "bearish_mss": [False] * length,
        "bullish_fvg": [False] * length,
        "bearish_fvg": [False] * length,
    })


def test_bullish_reversal_setup():
    data = make_data()
    data.loc[1, "bullish_sweep"] = True
    data.loc[2, "bullish_displacement"] = True
    data.loc[3, "bullish_mss"] = True

    result = LiquidityReversalEngine().run(data)

    assert result.loc[3, "bullish_reversal_setup"]
    assert result.loc[3, "reversal_setup_direction"] == "bullish"
    assert result.loc[3, "reversal_setup_origin_index"] == 1


def test_bearish_reversal_setup():
    data = make_data()
    data.loc[1, "bearish_sweep"] = True
    data.loc[2, "bearish_displacement"] = True
    data.loc[3, "bearish_mss"] = True

    result = LiquidityReversalEngine().run(data)

    assert result.loc[3, "bearish_reversal_setup"]
    assert result.loc[3, "reversal_setup_direction"] == "bearish"


def test_same_candle_confirmation_is_not_allowed():
    data = make_data()
    data.loc[1, "bullish_sweep"] = True
    data.loc[1, "bullish_displacement"] = True
    data.loc[1, "bullish_mss"] = True

    result = LiquidityReversalEngine().run(data)

    assert not result["bullish_reversal_setup"].any()


def test_setup_expires_after_maximum_age():
    data = make_data(length=7)
    data.loc[1, "bullish_sweep"] = True

    config = LiquidityReversalConfig(max_confirmation_bars=2)
    result = LiquidityReversalEngine(config).run(data)

    assert result.loc[4, "bullish_setup_expired"]
    assert not result["bullish_reversal_setup"].any()


def test_fvg_can_be_required():
    data = make_data()
    data.loc[1, "bullish_sweep"] = True
    data.loc[2, "bullish_displacement"] = True
    data.loc[3, "bullish_mss"] = True

    config = LiquidityReversalConfig(require_fvg=True)
    result = LiquidityReversalEngine(config).run(data)

    assert not result["bullish_reversal_setup"].any()

    data.loc[4, "bullish_fvg"] = True
    result = LiquidityReversalEngine(config).run(data)

    assert result.loc[4, "bullish_reversal_setup"]


def test_new_sweep_replaces_previous_pending_setup():
    data = make_data(length=7)
    data.loc[1, "bullish_sweep"] = True
    data.loc[3, "bullish_sweep"] = True
    data.loc[4, "bullish_displacement"] = True
    data.loc[5, "bullish_mss"] = True

    result = LiquidityReversalEngine().run(data)

    assert result.loc[5, "bullish_reversal_setup"]
    assert result.loc[5, "reversal_setup_origin_index"] == 3


def test_missing_columns_raise_error():
    data = pd.DataFrame({"bullish_sweep": [False]})

    with pytest.raises(ValueError):
        LiquidityReversalEngine().run(data)


def test_invalid_configuration_raises_error():
    config = LiquidityReversalConfig(max_confirmation_bars=0)

    with pytest.raises(ValueError):
        LiquidityReversalEngine(config)


def test_input_data_is_not_modified():
    data = make_data()
    original = data.copy(deep=True)

    LiquidityReversalEngine().run(data)

    pd.testing.assert_frame_equal(data, original)


def test_setup_is_consumed_after_confirmation():
    data = make_data(length=7)
    data.loc[1, "bullish_sweep"] = True
    data.loc[2, "bullish_displacement"] = True
    data.loc[3, "bullish_mss"] = True
    data.loc[4, "bullish_mss"] = True

    result = LiquidityReversalEngine().run(data)

    assert result["bullish_reversal_setup"].sum() == 1