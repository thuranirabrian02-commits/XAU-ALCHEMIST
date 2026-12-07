import pandas as pd
import pytest

from python.ict.liquidity_inducement_engine import (
    LiquidityInducementEngine,
    LiquidityInducementConfig,
)


def config(**kwargs):
    values = {
        "pivot_left": 1,
        "pivot_right": 1,
        "major_lookback": 30,
        "minor_lookback": 10,
        "tolerance": 0.10,
        "min_target_distance": 0.50,
        "max_confirmation_bars": 5,
        "require_displacement": True,
        "displacement_body_ratio": 0.60,
    }
    values.update(kwargs)
    return LiquidityInducementConfig(**values)


def bullish_data():
    return pd.DataFrame({
        "open":  [10, 9, 10, 10, 9.5, 9.1, 9.2],
        "high":  [11, 10, 11, 11, 10.5, 9.5, 10],
        "low":   [9, 8, 9.5, 9, 9.5, 8.8, 9.2],
        "close": [10, 9, 10, 10, 9.8, 9.2, 9.8],
    })


def bearish_data():
    return pd.DataFrame({
        "open":  [10, 10.5, 11, 11, 10.5, 10.2, 10.5, 10.8, 10.2, 10.9],
        "high":  [10.5, 11.5, 12, 11.5, 11, 10.8, 11, 10.9, 10.5, 11.3],
        "low":   [9.5, 10, 10.5, 10, 9.8, 9.9, 10, 10.1, 9.8, 10.4],
        "close": [10, 11, 11.5, 10.5, 10, 10.3, 10.8, 10.3, 10, 10.8],
    })


def test_engine_returns_dataframe():
    result = LiquidityInducementEngine(config()).run(bullish_data())
    assert isinstance(result, pd.DataFrame)


def test_required_output_columns_exist():
    result = LiquidityInducementEngine(config()).run(bullish_data())

    expected = [
        "bullish_inducement_detected",
        "bearish_inducement_detected",
        "bullish_inducement_swept",
        "bearish_inducement_swept",
        "bullish_inducement_confirmed",
        "bearish_inducement_confirmed",
        "bullish_inducement_invalidated",
        "bearish_inducement_invalidated",
        "bullish_inducement_expired",
        "bearish_inducement_expired",
        "inducement_conflict",
        "inducement_direction",
        "inducement_phase",
    ]

    for column in expected:
        assert column in result.columns


def test_confirmed_pivots_do_not_use_future_data():
    data = bullish_data()
    engine = LiquidityInducementEngine(config())

    full = engine.run(data)
    partial = engine.run(data.iloc[:6])

    pd.testing.assert_series_equal(
        full.iloc[:6]["bullish_inducement_detected"],
        partial["bullish_inducement_detected"],
    )


def test_bullish_minor_sweep_is_detected():
    result = LiquidityInducementEngine(config()).run(bullish_data())

    assert result["bullish_inducement_swept"].any()


def test_bearish_minor_sweep_is_detected():
    result = LiquidityInducementEngine(config()).run(bearish_data())

    assert result["bearish_inducement_swept"].any()


def test_sweep_does_not_automatically_confirm_setup():
    result = LiquidityInducementEngine(config()).run(bullish_data())

    sweep_rows = result.index[result["bullish_inducement_swept"]]

    assert len(sweep_rows) > 0

    for index in sweep_rows:
        assert not result.loc[
            index, "bullish_inducement_confirmed"
        ]


def test_missing_columns_raise_error():
    data = pd.DataFrame({
        "high": [10],
        "low": [8],
        "close": [9],
    })

    with pytest.raises(ValueError):
        LiquidityInducementEngine().run(data)


def test_invalid_ohlc_raises_error():
    data = pd.DataFrame({
        "open": [10],
        "high": [8],
        "low": [9],
        "close": [9.5],
    })

    with pytest.raises(ValueError):
        LiquidityInducementEngine().run(data)


def test_duplicate_index_raises_error():
    data = bullish_data().iloc[:2].copy()
    data.index = [0, 0]

    with pytest.raises(ValueError):
        LiquidityInducementEngine().run(data)


def test_invalid_configuration_raises_error():
    with pytest.raises(ValueError):
        LiquidityInducementEngine(
            LiquidityInducementConfig(pivot_left=0)
        )


def test_input_dataframe_is_not_modified():
    data = bullish_data()
    original = data.copy(deep=True)

    LiquidityInducementEngine(config()).run(data)

    pd.testing.assert_frame_equal(data, original)


def test_empty_dataframe_is_supported():
    data = pd.DataFrame(
        columns=["open", "high", "low", "close"]
    )

    result = LiquidityInducementEngine(config()).run(data)

    assert result.empty


def test_displacement_filter_can_be_disabled():
    engine = LiquidityInducementEngine(
        config(require_displacement=False)
    )

    result = engine.run(bullish_data())

    assert "bullish_inducement_confirmed" in result.columns


def test_invalid_displacement_ratio_is_rejected():
    with pytest.raises(ValueError):
        LiquidityInducementEngine(
            LiquidityInducementConfig(
                displacement_body_ratio=1.5
            )
        )