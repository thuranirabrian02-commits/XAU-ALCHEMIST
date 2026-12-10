import pandas as pd
import pytest

from python.ict.judas_swing_engine import (
    JudasSwingEngine,
    JudasSwingConfig,
)


def make_data(size=6, bias="bullish"):
    return pd.DataFrame({
        "open": [100.0] * size,
        "high": [101.0] * size,
        "low": [99.0] * size,
        "close": [100.0] * size,
        "directional_bias": [bias] * size,
    })


def config(**kwargs):
    settings = {
        "sweep_lookback": 3,
        "min_sweep_distance": 0.0,
        "atr_period": 2,
        "min_displacement_atr": 1.5,
        "min_body_ratio": 0.70,
        "max_confirmation_bars": 10,
        "max_setup_age": 20,
    }
    settings.update(kwargs)
    return JudasSwingConfig(**settings)


def add_bullish_sweep(data, position=3):
    data.loc[position, [
        "open", "high", "low", "close"
    ]] = [99.2, 100.0, 98.5, 99.5]


def add_bearish_sweep(data, position=3):
    data.loc[position, [
        "open", "high", "low", "close"
    ]] = [100.8, 101.5, 100.0, 100.5]


def add_bullish_displacement(data, position=4):
    data.loc[position, [
        "open", "high", "low", "close"
    ]] = [99.5, 103.2, 99.4, 103.0]


def add_bearish_displacement(data, position=4):
    data.loc[position, [
        "open", "high", "low", "close"
    ]] = [100.5, 100.6, 96.8, 97.0]


def test_bullish_judas_swing_confirmation():
    data = make_data()
    add_bullish_sweep(data)
    add_bullish_displacement(data)

    result = JudasSwingEngine(config()).analyze(data)

    assert result.loc[3, "bullish_judas_sweep"]
    assert result.loc[4, "bullish_judas_displacement"]
    assert result.loc[4, "bullish_judas_swing_confirmed"]


def test_bearish_judas_swing_confirmation():
    data = make_data(bias="bearish")
    add_bearish_sweep(data)
    add_bearish_displacement(data)

    result = JudasSwingEngine(config()).analyze(data)

    assert result.loc[3, "bearish_judas_sweep"]
    assert result.loc[4, "bearish_judas_displacement"]
    assert result.loc[4, "bearish_judas_swing_confirmed"]


def test_sweep_without_displacement_is_not_confirmed():
    data = make_data()
    add_bullish_sweep(data)

    result = JudasSwingEngine(config()).analyze(data)

    assert result.loc[3, "bullish_judas_sweep"]
    assert result["bullish_judas_swing_confirmed"].sum() == 0


def test_no_liquidity_sweep_means_no_setup():
    data = make_data()

    result = JudasSwingEngine(config()).analyze(data)

    assert result["bullish_judas_sweep"].sum() == 0
    assert result["bearish_judas_sweep"].sum() == 0
    assert result["active_judas_swing"].sum() == 0


def test_bullish_setup_invalidated_below_sweep_extreme():
    data = make_data()
    add_bullish_sweep(data)

    data.loc[4, [
        "open", "high", "low", "close"
    ]] = [99.0, 99.2, 98.0, 98.2]

    result = JudasSwingEngine(config()).analyze(data)

    assert result.loc[
        4, "bullish_judas_swing_invalidated"
    ]


def test_bearish_setup_invalidated_above_sweep_extreme():
    data = make_data(bias="bearish")
    add_bearish_sweep(data)

    data.loc[4, [
        "open", "high", "low", "close"
    ]] = [101.0, 102.0, 100.8, 101.8]

    result = JudasSwingEngine(config()).analyze(data)

    assert result.loc[
        4, "bearish_judas_swing_invalidated"
    ]


def test_bullish_setup_expires_after_confirmation_window():
    data = make_data(size=7)
    add_bullish_sweep(data)

    engine = JudasSwingEngine(
        config(max_confirmation_bars=1)
    )

    result = engine.analyze(data)

    assert result.loc[5, "bullish_judas_swing_expired"]
    assert not result.loc[5, "active_judas_swing"]


def test_bearish_setup_expires_after_confirmation_window():
    data = make_data(size=7, bias="bearish")
    add_bearish_sweep(data)

    engine = JudasSwingEngine(
        config(max_confirmation_bars=1)
    )

    result = engine.analyze(data)

    assert result.loc[5, "bearish_judas_swing_expired"]
    assert not result.loc[5, "active_judas_swing"]


def test_neutral_bias_does_not_generate_sweep():
    data = make_data(bias="neutral")
    add_bullish_sweep(data)

    result = JudasSwingEngine(config()).analyze(data)

    assert result["bullish_judas_sweep"].sum() == 0
    assert result["bearish_judas_sweep"].sum() == 0


def test_displacement_must_follow_sweep():
    data = make_data()

    add_bullish_displacement(data, position=3)

    # The candle at position 3 cannot confirm a sweep
    # that has not yet occurred.
    result = JudasSwingEngine(config()).analyze(data)

    assert result["bullish_judas_swing_confirmed"].sum() == 0


def test_sweep_lookback_uses_previous_candles_only():
    data = make_data()

    # The current candle creates a new low and reclaims it.
    # It must be compared with the three preceding candles.
    add_bullish_sweep(data)

    result = JudasSwingEngine(config()).analyze(data)

    assert result.loc[3, "bullish_judas_sweep"]
    assert result.loc[3, "judas_swing_sweep_level"] == 99.0


def test_minimum_sweep_distance():
    data = make_data()
    add_bullish_sweep(data)

    engine = JudasSwingEngine(
        config(min_sweep_distance=0.6)
    )

    result = engine.analyze(data)

    # Sweep distance is 0.5, below the required 0.6.
    assert result["bullish_judas_sweep"].sum() == 0


def test_minimum_displacement_threshold():
    data = make_data()
    add_bullish_sweep(data)
    add_bullish_displacement(data)

    engine = JudasSwingEngine(
        config(min_displacement_atr=3.0)
    )

    result = engine.analyze(data)

    assert result["bullish_judas_swing_confirmed"].sum() == 0


def test_minimum_body_ratio():
    data = make_data()
    add_bullish_sweep(data)

    # Strong direction, but the candle has a large lower wick.
    data.loc[4, [
        "open", "high", "low", "close"
    ]] = [99.5, 103.0, 96.0, 103.0]

    engine = JudasSwingEngine(
        config(min_body_ratio=0.90)
    )

    result = engine.analyze(data)

    assert result["bullish_judas_swing_confirmed"].sum() == 0


def test_missing_required_column_raises_error():
    data = make_data().drop(columns=["directional_bias"])

    with pytest.raises(ValueError):
        JudasSwingEngine(config()).analyze(data)


def test_invalid_directional_bias_raises_error():
    data = make_data()
    data.loc[0, "directional_bias"] = "sideways"

    with pytest.raises(ValueError):
        JudasSwingEngine(config()).analyze(data)


def test_invalid_ohlc_raises_error():
    data = make_data()
    data.loc[0, "high"] = 98.0

    with pytest.raises(ValueError):
        JudasSwingEngine(config()).analyze(data)


def test_non_finite_price_raises_error():
    data = make_data()
    data.loc[0, "close"] = float("nan")

    with pytest.raises(ValueError):
        JudasSwingEngine(config()).analyze(data)


def test_invalid_configuration():
    with pytest.raises(ValueError):
        JudasSwingEngine(
            config(sweep_lookback=0)
        )

    with pytest.raises(ValueError):
        JudasSwingEngine(
            config(atr_period=0)
        )

    with pytest.raises(ValueError):
        JudasSwingEngine(
            config(min_body_ratio=0)
        )

    with pytest.raises(ValueError):
        JudasSwingEngine(
            config(max_setup_age=0)
        )


def test_empty_dataframe_preserves_output_columns():
    data = make_data(size=0)

    result = JudasSwingEngine(config()).analyze(data)

    assert result.empty
    assert "bullish_judas_swing_confirmed" in result.columns
    assert "bearish_judas_swing_confirmed" in result.columns
    assert "active_judas_swing" in result.columns


def test_custom_dataframe_index_is_preserved():
    data = make_data()
    data.index = [10, 20, 30, 40, 50, 60]

    add_bullish_sweep(data, position=40)
    add_bullish_displacement(data, position=50)

    result = JudasSwingEngine(config()).analyze(data)

    assert result.index.equals(data.index)
    assert result.loc[40, "bullish_judas_sweep"]
    assert result.loc[50, "bullish_judas_swing_confirmed"]


def test_atr_uses_previous_candles_only():
    data = make_data()

    # Before the current candle, the baseline ATR is 2.0.
    # The current candle must not inflate its own ATR threshold.
    data.loc[3, [
        "open", "high", "low", "close"
    ]] = [100.0, 110.0, 90.0, 109.0]

    result = JudasSwingEngine(config()).analyze(data)

    assert result.loc[3, "judas_swing_atr"] == pytest.approx(2.0)