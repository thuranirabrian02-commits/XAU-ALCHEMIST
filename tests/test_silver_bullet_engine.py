import pandas as pd
import pytest

from python.ict.silver_bullet_engine import (
    SilverBulletEngine,
    SilverBulletConfig,
)


def make_data(size=8):
    data = pd.DataFrame({
        "high": [101.0] * size,
        "low": [99.0] * size,
        "close": [100.0] * size,
        "bullish_sweep": [False] * size,
        "bearish_sweep": [False] * size,
        "bullish_displacement": [False] * size,
        "bearish_displacement": [False] * size,
        "bullish_mss": [False] * size,
        "bearish_mss": [False] * size,
        "bullish_fvg": [False] * size,
        "bearish_fvg": [False] * size,
        "fvg_upper": [float("nan")] * size,
        "fvg_lower": [float("nan")] * size,
    })

    return data


def make_bullish_setup():
    data = make_data(7)

    data.loc[0, ["low", "close"]] = [98.0, 99.5]
    data.loc[0, "bullish_sweep"] = True

    data.loc[1, "bullish_displacement"] = True
    data.loc[2, "bullish_mss"] = True

    data.loc[3, "bullish_fvg"] = True
    data.loc[3, "fvg_upper"] = 100.5
    data.loc[3, "fvg_lower"] = 100.0

    data.loc[4, ["high", "low", "close"]] = [
        100.4, 100.1, 100.2
    ]

    data.loc[5, ["high", "low", "close"]] = [
        101.0, 100.2, 100.8
    ]

    return data


def test_bullish_silver_bullet_confirmation():
    result = SilverBulletEngine().analyze(
        make_bullish_setup()
    )

    assert result.loc[0, "bullish_sb_sweep"]
    assert result.loc[1, "bullish_sb_displacement"]
    assert result.loc[2, "bullish_sb_mss"]
    assert result.loc[3, "bullish_sb_fvg"]
    assert result.loc[4, "bullish_sb_retest"]
    assert result.loc[5, "bullish_sb_confirmed"]
    assert result.loc[5, "bullish_silver_bullet"]


def test_bearish_silver_bullet_confirmation():
    data = make_data(6)

    data.loc[0, ["high", "close"]] = [102.0, 100.5]
    data.loc[0, "bearish_sweep"] = True

    data.loc[1, "bearish_displacement"] = True
    data.loc[2, "bearish_mss"] = True

    data.loc[3, "bearish_fvg"] = True
    data.loc[3, "fvg_upper"] = 101.0
    data.loc[3, "fvg_lower"] = 100.5

    data.loc[4, ["high", "low", "close"]] = [
        100.9, 100.6, 100.8
    ]

    data.loc[5, ["high", "low", "close"]] = [
        100.8, 100.0, 100.2
    ]

    result = SilverBulletEngine().analyze(data)

    assert result.loc[0, "bearish_sb_sweep"]
    assert result.loc[1, "bearish_sb_displacement"]
    assert result.loc[2, "bearish_sb_mss"]
    assert result.loc[3, "bearish_sb_fvg"]
    assert result.loc[4, "bearish_sb_retest"]
    assert result.loc[5, "bearish_sb_confirmed"]
    assert result.loc[5, "bearish_silver_bullet"]


def test_sweep_without_displacement_does_not_confirm():
    data = make_data(5)
    data.loc[0, "bullish_sweep"] = True

    result = SilverBulletEngine().analyze(data)

    assert result["bullish_silver_bullet"].sum() == 0
    assert result.loc[0, "bullish_sb_sweep"]


def test_opposing_sweep_cancels_active_setup():
    data = make_data(4)
    data.loc[0, "bullish_sweep"] = True
    data.loc[1, "bearish_sweep"] = True

    result = SilverBulletEngine().analyze(data)

    assert result.loc[1, "sb_conflict"]
    assert result.loc[1, "bullish_sb_invalidated"]


def test_simultaneous_sweeps_are_rejected():
    data = make_data(3)
    data.loc[0, "bullish_sweep"] = True
    data.loc[0, "bearish_sweep"] = True

    result = SilverBulletEngine().analyze(data)

    assert result.loc[0, "sb_conflict"]
    assert not result.loc[0, "bullish_sb_sweep"]
    assert not result.loc[0, "bearish_sb_sweep"]


def test_sweep_extreme_invalidation():
    data = make_data(3)
    data.loc[0, ["low", "close"]] = [98.0, 99.0]
    data.loc[0, "bullish_sweep"] = True

    data.loc[1, ["low", "close"]] = [97.5, 97.9]

    result = SilverBulletEngine().analyze(data)

    assert result.loc[1, "bullish_sb_invalidated"]


def test_fvg_boundary_invalidation():
    data = make_data(5)

    data.loc[0, "bullish_sweep"] = True
    data.loc[1, "bullish_displacement"] = True
    data.loc[2, "bullish_mss"] = True

    data.loc[3, "bullish_fvg"] = True
    data.loc[3, "fvg_upper"] = 100.5
    data.loc[3, "fvg_lower"] = 100.0

    data.loc[4, ["low", "close"]] = [99.8, 99.9]

    result = SilverBulletEngine().analyze(data)

    assert result.loc[4, "bullish_sb_invalidated"]


def test_stage_timeout():
    data = make_data(4)
    data.loc[0, "bullish_sweep"] = True

    engine = SilverBulletEngine(
        SilverBulletConfig(
            max_confirmation_bars=2,
            max_setup_age=30,
        )
    )

    result = engine.analyze(data)

    assert result.loc[3, "bullish_sb_expired"]


def test_total_setup_age_timeout():
    data = make_data(5)
    data.loc[0, "bullish_sweep"] = True

    engine = SilverBulletEngine(
        SilverBulletConfig(
            max_confirmation_bars=10,
            max_setup_age=2,
        )
    )

    result = engine.analyze(data)

    assert result.loc[3, "bullish_sb_expired"]


def test_invalid_fvg_boundaries_raise_error():
    data = make_data(4)

    data.loc[0, "bullish_sweep"] = True
    data.loc[1, "bullish_displacement"] = True
    data.loc[2, "bullish_mss"] = True

    data.loc[3, "bullish_fvg"] = True
    data.loc[3, "fvg_upper"] = 100.0
    data.loc[3, "fvg_lower"] = 100.5

    with pytest.raises(ValueError):
        SilverBulletEngine().analyze(data)


def test_missing_column_raises_error():
    data = make_data()
    data = data.drop(columns=["bullish_sweep"])

    with pytest.raises(ValueError):
        SilverBulletEngine().analyze(data)


def test_empty_dataframe_returns_empty_result():
    data = make_data(0)

    result = SilverBulletEngine().analyze(data)

    assert result.empty
    assert "bullish_silver_bullet" in result.columns


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        SilverBulletEngine(
            SilverBulletConfig(max_confirmation_bars=0)
        )

    with pytest.raises(ValueError):
        SilverBulletEngine(
            SilverBulletConfig(max_setup_age=0)
        )