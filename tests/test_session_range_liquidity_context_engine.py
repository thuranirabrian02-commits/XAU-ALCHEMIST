
import pandas as pd
import pytest

from python.ict.session_range_liquidity_context_engine import (
    SessionRangeLiquidityContextEngine,
    SessionRangeLiquidityContextConfig,
)


@pytest.fixture
def engine():
    return SessionRangeLiquidityContextEngine()


@pytest.fixture
def session_ranges():
    return {
        "Asia": {
            "range_high": 3000,
            "range_low": 2900,
        },
        "London": {
            "range_high": 3050,
            "range_low": 2950,
        },
        "New_York": {
            "range_high": 3100,
            "range_low": 3000,
        },
    }


def test_returns_dataframe(engine, session_ranges):
    result = engine.analyze(2970, session_ranges)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 3


def test_session_order(engine, session_ranges):
    result = engine.analyze(2970, session_ranges)
    assert result["session"].tolist() == [
        "Asia",
        "London",
        "New_York",
    ]


def test_calculates_session_midpoint(engine, session_ranges):
    result = engine.analyze(2970, session_ranges)
    asia = result[result["session"] == "Asia"].iloc[0]
    assert asia["range_midpoint"] == 2950


def test_classifies_inside_range(engine, session_ranges):
    result = engine.analyze(2970, session_ranges)
    asia = result[result["session"] == "Asia"].iloc[0]
    assert asia["context"] == "inside_range"


def test_classifies_below_range(engine, session_ranges):
    result = engine.analyze(2970, session_ranges)
    london = result[result["session"] == "London"].iloc[0]
    assert london["context"] == "inside_range"


def test_classifies_above_all_ranges(engine, session_ranges):
    result = engine.analyze(3110, session_ranges)
    assert (result["context"] == "above_range").all()


def test_classifies_below_all_ranges(engine, session_ranges):
    result = engine.analyze(2890, session_ranges)
    assert (result["context"] == "below_range").all()


def test_calculates_range_position(engine, session_ranges):
    result = engine.analyze(2970, session_ranges)
    asia = result[result["session"] == "Asia"].iloc[0]
    assert asia["range_position"] == 0.7


def test_calculates_distance_to_high(engine, session_ranges):
    result = engine.analyze(2970, session_ranges)
    asia = result[result["session"] == "Asia"].iloc[0]

    expected = round((30 / 2970) * 100, 6)
    assert asia["distance_to_high_pct"] == expected


def test_calculates_distance_to_low(engine, session_ranges):
    result = engine.analyze(2970, session_ranges)
    asia = result[result["session"] == "Asia"].iloc[0]

    expected = round((70 / 2970) * 100, 6)
    assert asia["distance_to_low_pct"] == expected


def test_identifies_nearest_session_boundary(engine, session_ranges):
    result = engine.analyze(2970, session_ranges)
    london = result[result["session"] == "London"].iloc[0]

    assert london["nearest_boundary"] == "low"
    assert london["nearest_boundary_price"] == 2950


def test_identifies_nearest_liquidity_pool(engine, session_ranges):
    result = engine.analyze(2970, session_ranges)
    summary = result.attrs["summary"]

    assert summary["nearest_liquidity_pool"] == "London_low"


def test_identifies_nearest_liquidity_side(engine, session_ranges):
    result = engine.analyze(2970, session_ranges)
    summary = result.attrs["summary"]

    assert summary["nearest_liquidity_side"] == "sell_side"


def test_detects_near_liquidity(engine, session_ranges):
    config = SessionRangeLiquidityContextConfig(
        proximity_threshold_pct=0.75
    )
    engine = SessionRangeLiquidityContextEngine(config)

    result = engine.analyze(2970, session_ranges)

    assert result.attrs["summary"]["near_liquidity"] is True


def test_detects_price_not_near_liquidity(engine, session_ranges):
    result = engine.analyze(2970, session_ranges)

    assert result.attrs["summary"]["near_liquidity"] is False


def test_identifies_active_session(engine, session_ranges):
    result = engine.analyze(
        2970,
        session_ranges,
        active_session="London",
    )

    london = result[result["session"] == "London"].iloc[0]

    assert london["is_active_session"] == True
    assert result["session"][result["is_active_session"]].tolist() == [
        "London"
    ]


def test_active_session_defaults_to_none(engine, session_ranges):
    result = engine.analyze(2970, session_ranges)

    assert result.attrs["summary"]["active_session"] is None
    assert not result["is_active_session"].any()


def test_identifies_buy_side_liquidity_levels(engine, session_ranges):
    result = engine.analyze(2970, session_ranges)
    summary = result.attrs["summary"]

    assert summary["buy_side_liquidity_levels"] == [
        "Asia_high",
        "London_high",
        "New_York_high",
    ]


def test_identifies_sell_side_liquidity_levels(engine, session_ranges):
    result = engine.analyze(2970, session_ranges)
    summary = result.attrs["summary"]

    assert summary["sell_side_liquidity_levels"] == [
        "Asia_low",
        "London_low",
        "New_York_low",
    ]


def test_missing_required_session_rejected(engine, session_ranges):
    del session_ranges["London"]

    with pytest.raises(ValueError, match="Missing session"):
        engine.analyze(2970, session_ranges)


def test_unknown_session_rejected(engine, session_ranges):
    session_ranges["Tokyo"] = {
        "range_high": 3000,
        "range_low": 2900,
    }

    with pytest.raises(ValueError, match="Unknown sessions"):
        engine.analyze(2970, session_ranges)


def test_invalid_current_price_rejected(engine, session_ranges):
    with pytest.raises(ValueError):
        engine.analyze(-1, session_ranges)


def test_invalid_range_rejected(engine, session_ranges):
    session_ranges["Asia"] = {
        "range_high": 2900,
        "range_low": 3000,
    }

    with pytest.raises(ValueError, match="range_high"):
        engine.analyze(2970, session_ranges)


def test_missing_range_high_rejected(engine, session_ranges):
    session_ranges["Asia"] = {
        "range_low": 2900,
    }

    with pytest.raises(ValueError, match="range_high"):
        engine.analyze(2970, session_ranges)


def test_invalid_active_session_rejected(engine, session_ranges):
    with pytest.raises(ValueError, match="active_session"):
        engine.analyze(
            2970,
            session_ranges,
            active_session="Tokyo",
        )


def test_invalid_config_threshold_rejected():
    config = SessionRangeLiquidityContextConfig(
        proximity_threshold_pct=101
    )

    with pytest.raises(ValueError):
        SessionRangeLiquidityContextEngine(config)


def test_invalid_session_weight_rejected():
    config = SessionRangeLiquidityContextConfig(
        session_weights={
            "Asia": 1.0,
            "London": 0.0,
            "New_York": 3.0,
        }
    )

    with pytest.raises(ValueError, match="London"):
        SessionRangeLiquidityContextEngine(config)


def test_partial_required_sessions_supported(session_ranges):
    config = SessionRangeLiquidityContextConfig(
        required_sessions=("Asia",)
    )
    engine = SessionRangeLiquidityContextEngine(config)

    result = engine.analyze(
        2970,
        {"Asia": session_ranges["Asia"]},
    )

    assert len(result) == 1
    assert result.iloc[0]["session"] == "Asia"


def test_run_matches_analyze(engine, session_ranges):
    analyzed = engine.analyze(2970, session_ranges)
    executed = engine.run(2970, session_ranges)

    pd.testing.assert_frame_equal(analyzed, executed)
