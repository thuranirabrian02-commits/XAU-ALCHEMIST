
import pandas as pd
import pytest

from python.ict.volatility_regime_detection_engine import (
    VolatilityRegimeDetectionEngine,
    VolatilityRegimeDetectionConfig,
)


@pytest.fixture
def config():
    return VolatilityRegimeDetectionConfig(
        atr_period=3,
        baseline_period=10,
        low_volatility_quantile=0.25,
        high_volatility_quantile=0.75,
    )


@pytest.fixture
def engine(config):
    return VolatilityRegimeDetectionEngine(config)


def make_data(spreads):
    close = 3000.0

    return pd.DataFrame({
        "high": [close + spread for spread in spreads],
        "low": [close - spread for spread in spreads],
        "close": [close] * len(spreads),
    })


@pytest.fixture
def stable_data():
    return make_data([0.5] * 40)


@pytest.fixture
def expansion_data():
    # End immediately after volatility expands.
    return make_data([0.1] * 40 + [1.0])


@pytest.fixture
def contraction_data():
    # End immediately after volatility contracts.
    return make_data([1.0] * 40 + [0.1])


def test_returns_dataframe(engine, stable_data):
    result = engine.analyze(stable_data)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(stable_data)


def test_output_columns(engine, stable_data):
    result = engine.analyze(stable_data)

    assert result.columns.tolist() == engine.OUTPUT_COLUMNS


def test_preserves_dataframe_index(engine, stable_data):
    stable_data.index = range(100, 140)

    result = engine.analyze(stable_data)

    assert result.index.equals(stable_data.index)


def test_calculates_true_range(engine):
    data = pd.DataFrame({
        "high": [101, 103, 104],
        "low": [99, 100, 101],
        "close": [100, 102, 103],
    })

    result = engine.analyze(data)

    assert result["true_range"].iloc[0] == 2
    assert result["true_range"].iloc[1] == 3
    assert result["true_range"].iloc[2] == 3


def test_calculates_atr(engine):
    data = pd.DataFrame({
        "high": [101, 103, 104],
        "low": [99, 100, 101],
        "close": [100, 102, 103],
    })

    result = engine.analyze(data)

    assert pd.isna(result["atr"].iloc[0])
    assert pd.isna(result["atr"].iloc[1])
    assert result["atr"].iloc[2] == pytest.approx(8 / 3)


def test_calculates_atr_percentage(engine, stable_data):
    result = engine.analyze(stable_data)

    expected = (
        result["atr"].iloc[-1]
        / stable_data["close"].iloc[-1]
    ) * 100

    assert result["atr_percent"].iloc[-1] == pytest.approx(
        expected,
        abs=1e-6,
    )


def test_initial_rows_have_insufficient_data(engine):
    data = make_data([0.5] * 12)

    result = engine.analyze(data)

    assert (
        result["volatility_regime"] == "insufficient_data"
    ).all()


def test_classifies_normal_volatility(engine, stable_data):
    result = engine.analyze(stable_data)

    assert (
        result["volatility_regime"].iloc[-1]
        == "normal_volatility"
    )


def test_detects_high_volatility(engine, expansion_data):
    result = engine.analyze(expansion_data)

    assert (
        result["volatility_regime"].iloc[-1]
        == "high_volatility"
    )


def test_detects_low_volatility(engine, contraction_data):
    result = engine.analyze(contraction_data)

    assert (
        result["volatility_regime"].iloc[-1]
        == "low_volatility"
    )


def test_detects_volatility_expansion(engine, expansion_data):
    result = engine.analyze(expansion_data)

    assert bool(result["volatility_expanding"].iloc[-1]) is True


def test_detects_volatility_contraction(engine, contraction_data):
    result = engine.analyze(contraction_data)

    assert bool(result["volatility_contracting"].iloc[-1]) is True


def test_expansion_and_contraction_are_not_both_true(
    engine,
    expansion_data,
):
    result = engine.analyze(expansion_data)

    last = result.iloc[-1]

    assert not (
        last["volatility_expanding"]
        and last["volatility_contracting"]
    )


def test_thresholds_are_unavailable_initially(engine, stable_data):
    result = engine.analyze(stable_data)

    assert pd.isna(result["low_volatility_threshold"].iloc[0])
    assert pd.isna(result["high_volatility_threshold"].iloc[0])


def test_thresholds_become_available(engine, stable_data):
    result = engine.analyze(stable_data)

    assert pd.notna(result["low_volatility_threshold"].iloc[-1])
    assert pd.notna(result["high_volatility_threshold"].iloc[-1])


def test_thresholds_use_prior_observations(engine, expansion_data):
    result = engine.analyze(expansion_data)

    first_expansion_index = 40

    assert (
        result["high_volatility_threshold"].iloc[first_expansion_index]
        < result["atr_percent"].iloc[first_expansion_index]
    )


def test_summary_contains_latest_regime(engine, expansion_data):
    result = engine.analyze(expansion_data)
    summary = result.attrs["summary"]

    assert (
        summary["latest_volatility_regime"]
        == result["volatility_regime"].iloc[-1]
    )


def test_summary_contains_latest_atr(engine, stable_data):
    result = engine.analyze(stable_data)
    summary = result.attrs["summary"]

    assert summary["latest_atr"] == pytest.approx(
        result["atr"].iloc[-1]
    )


def test_summary_counts_regime_observations(engine, stable_data):
    result = engine.analyze(stable_data)
    summary = result.attrs["summary"]

    assert (
        summary["valid_regime_observations"]
        + summary["insufficient_data_observations"]
        == len(stable_data)
    )


def test_missing_column_rejected(engine):
    data = pd.DataFrame({
        "high": [101, 102],
        "low": [99, 100],
    })

    with pytest.raises(ValueError, match="Missing required columns"):
        engine.analyze(data)


def test_empty_dataframe_rejected(engine):
    data = pd.DataFrame(columns=["high", "low", "close"])

    with pytest.raises(ValueError, match="cannot be empty"):
        engine.analyze(data)


def test_missing_values_rejected(engine):
    data = pd.DataFrame({
        "high": [101, None],
        "low": [99, 100],
        "close": [100, 101],
    })

    with pytest.raises(ValueError, match="cannot contain missing"):
        engine.analyze(data)


def test_non_finite_values_rejected(engine):
    data = pd.DataFrame({
        "high": [101, float("inf")],
        "low": [99, 100],
        "close": [100, 101],
    })

    with pytest.raises(ValueError, match="finite"):
        engine.analyze(data)


def test_non_positive_prices_rejected(engine):
    data = pd.DataFrame({
        "high": [101, 102],
        "low": [99, 100],
        "close": [100, 0],
    })

    with pytest.raises(ValueError, match="positive"):
        engine.analyze(data)


def test_invalid_high_low_relationship_rejected(engine):
    data = pd.DataFrame({
        "high": [99, 102],
        "low": [100, 100],
        "close": [100, 101],
    })

    with pytest.raises(ValueError, match="high cannot be lower"):
        engine.analyze(data)


def test_close_outside_range_rejected(engine):
    data = pd.DataFrame({
        "high": [101, 102],
        "low": [99, 100],
        "close": [100, 103],
    })

    with pytest.raises(ValueError, match="close must be between"):
        engine.analyze(data)


def test_non_chronological_index_rejected(engine):
    data = make_data([0.5] * 5)
    data.index = [0, 2, 1, 3, 4]

    with pytest.raises(ValueError, match="chronological"):
        engine.analyze(data)


def test_invalid_atr_period_rejected():
    config = VolatilityRegimeDetectionConfig(atr_period=0)

    with pytest.raises(ValueError, match="atr_period"):
        VolatilityRegimeDetectionEngine(config)


def test_invalid_baseline_period_rejected():
    config = VolatilityRegimeDetectionConfig(baseline_period=1)

    with pytest.raises(ValueError, match="baseline_period"):
        VolatilityRegimeDetectionEngine(config)


def test_invalid_quantile_order_rejected():
    config = VolatilityRegimeDetectionConfig(
        low_volatility_quantile=0.8,
        high_volatility_quantile=0.2,
    )

    with pytest.raises(ValueError, match="less than"):
        VolatilityRegimeDetectionEngine(config)


def test_invalid_price_precision_rejected():
    config = VolatilityRegimeDetectionConfig(price_precision=13)

    with pytest.raises(ValueError, match="price_precision"):
        VolatilityRegimeDetectionEngine(config)


def test_run_matches_analyze(engine, stable_data):
    analyzed = engine.analyze(stable_data)
    executed = engine.run(stable_data)

    pd.testing.assert_frame_equal(analyzed, executed)
