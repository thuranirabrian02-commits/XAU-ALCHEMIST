
import pandas as pd
import pytest

from python.backtesting.historical_data_backtesting_integration_engine import (
    HistoricalDataBacktestingIntegrationEngine,
    HistoricalDataBacktestingIntegrationConfig,
    HistoricalDataAlignmentError,
)


def make_candles():
    times = pd.date_range(
        "2026-01-01 00:00:00",
        periods=4,
        freq="15min",
        tz="UTC",
    )

    return pd.DataFrame(
        {
            "time": times,
            "open": [100.0, 101.0, 102.0, 103.0],
            "high": [102.0, 103.0, 104.0, 105.0],
            "low": [99.0, 100.0, 101.0, 102.0],
            "close": [101.0, 102.0, 103.0, 104.0],
            "tick_volume": [100, 110, 120, 130],
            "spread": [0, 0, 0, 0],
            "real_volume": [0, 0, 0, 0],
        }
    )


def make_signals():
    times = pd.date_range(
        "2026-01-01 00:00:00",
        periods=4,
        freq="15min",
        tz="UTC",
    )

    return pd.DataFrame(
        {
            "time": times,

            "bullish_structure": [True, False, True, False],
            "bullish_liquidity": [True, False, True, False],
            "bullish_displacement": [True, False, True, False],
            "bullish_fvg": [True, False, True, False],
            "bullish_mss": [True, False, True, False],
            "bullish_mtf_alignment": [True, False, True, False],
            "bullish_premium_discount": [True, False, True, False],

            "bearish_structure": [False, True, False, True],
            "bearish_liquidity": [False, True, False, True],
            "bearish_displacement": [False, True, False, True],
            "bearish_fvg": [False, True, False, True],
            "bearish_mss": [False, True, False, True],
            "bearish_mtf_alignment": [False, True, False, True],
            "bearish_premium_discount": [False, True, False, True],

            "news_blocked": [False, False, False, False],
            "volatility_acceptable": [True, True, True, True],

            "entry_price": [101.0, 102.0, 103.0, 104.0],
            "stop_loss": [99.0, 104.0, 101.0, 106.0],
            "take_profit": [105.0, 98.0, 107.0, 102.0],
            "risk_percent": [1.0, 1.0, 1.0, 1.0],
        }
    )


class FakePipeline:
    def analyze(self, data):
        result = data.copy()

        result["trade_direction"] = [
            "BUY",
            "NONE",
            "SELL",
            "NONE",
        ]

        result["pipeline_signal"] = [
            "BUY",
            "NONE",
            "SELL",
            "NONE",
        ]

        result["pipeline_status"] = [
            "READY",
            "BLOCKED",
            "READY",
            "BLOCKED",
        ]

        result["pipeline_ready"] = [
            True,
            False,
            True,
            False,
        ]

        result["pipeline_reason"] = [
            "All qualification checks passed.",
            "Setup not qualified.",
            "All qualification checks passed.",
            "Setup not qualified.",
        ]

        result["execution_ready"] = [
            True,
            False,
            True,
            False,
        ]

        return result


class FakeDataEngine:
    def fetch(self, start, end, export_csv=None):
        return make_candles()


def make_engine():
    config = HistoricalDataBacktestingIntegrationConfig()

    return HistoricalDataBacktestingIntegrationEngine(
        config=config,
        data_engine=FakeDataEngine(),
        pipeline_engine=FakePipeline(),
    )


def test_run_with_data_returns_result():
    result = make_engine().run_with_data(
        make_candles(),
        make_signals(),
    )

    assert isinstance(result, dict)
    assert "backtest_results" in result
    assert "pipeline_results" in result
    assert "historical_candles" in result
    assert "diagnostics" in result


def test_pipeline_output_is_dataframe():
    result = make_engine().run_with_data(
        make_candles(),
        make_signals(),
    )

    assert isinstance(
        result["pipeline_results"],
        pd.DataFrame,
    )


def test_aligned_data_preserves_candle_timestamps():
    candles = make_candles()

    result = make_engine().run_with_data(
        candles,
        make_signals(),
    )

    pipeline_results = result["pipeline_results"]

    assert pipeline_results["time"].tolist() == (
        candles["time"].tolist()
    )


def test_pipeline_blocks_unready_signals():
    result = make_engine().run_with_data(
        make_candles(),
        make_signals(),
    )

    pipeline_results = result["pipeline_results"]

    assert pipeline_results["pipeline_ready"].tolist() == [
        True,
        False,
        True,
        False,
    ]

    assert pipeline_results["execution_ready"].tolist() == [
        True,
        False,
        True,
        False,
    ]

    assert pipeline_results["pipeline_reason"].notna().all()


def test_run_uses_data_engine():
    engine = make_engine()

    result = engine.run(
        start=pd.Timestamp("2026-01-01", tz="UTC"),
        end=pd.Timestamp("2026-01-02", tz="UTC"),
        signal_data=make_signals(),
    )

    assert isinstance(result, dict)
    assert "backtest_results" in result
    assert "historical_candles" in result


def test_missing_signal_timestamp_rejected():
    signals = make_signals().drop(columns=["time"])

    with pytest.raises((ValueError, KeyError)):
        make_engine().run_with_data(
            make_candles(),
            signals,
        )


def test_missing_candle_timestamp_rejected():
    candles = make_candles().drop(columns=["time"])

    with pytest.raises((ValueError, KeyError)):
        make_engine().run_with_data(
            candles,
            make_signals(),
        )


def test_invalid_signal_timestamp_rejected():
    signals = make_signals()

    signals["time"] = signals["time"].astype(object)
    signals.loc[0, "time"] = "invalid-time"

    with pytest.raises(ValueError):
        make_engine().run_with_data(
            make_candles(),
            signals,
        )


def test_duplicate_signal_timestamps_rejected():
    signals = make_signals()
    signals.loc[1, "time"] = signals.loc[0, "time"]

    with pytest.raises(HistoricalDataAlignmentError):
        make_engine().run_with_data(
            make_candles(),
            signals,
        )
