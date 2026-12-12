
import numpy as np
import pandas as pd
import pytest

from python.backtesting.historical_backtesting_performance_analytics_engine import (
    HistoricalBacktestingPerformanceAnalyticsEngine,
    HistoricalPerformanceAnalyticsConfig,
    InvalidBacktestResultError,
)


def make_backtest_result():
    trades = pd.DataFrame(
        {
            "direction": ["BUY", "SELL", "BUY", "SELL"],
            "net_pnl": [100.0, -50.0, 0.0, 150.0],
            "gross_pnl": [100.0, -50.0, 0.0, 150.0],
            "lots": [0.10, 0.10, 0.10, 0.10],
            "exit_reason": [
                "TAKE_PROFIT",
                "STOP_LOSS",
                "TIME_EXIT",
                "TAKE_PROFIT",
            ],
            "entry_time": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-02-01",
                    "2026-02-02",
                ],
                utc=True,
            ),
            "exit_time": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-02-01",
                    "2026-02-02",
                ],
                utc=True,
            ),
        }
    )

    equity_curve = pd.DataFrame(
        {
            "time": pd.date_range(
                "2026-01-01",
                periods=4,
                freq="D",
                tz="UTC",
            ),
            "balance": [
                10100.0,
                10050.0,
                10050.0,
                10200.0,
            ],
            "open_position": [False, False, False, False],
        }
    )

    return {
        "initial_balance": 10000.0,
        "final_balance": 10200.0,
        "net_profit": 200.0,
        "trades": trades,
        "equity_curve": equity_curve,
    }


def make_engine():
    return HistoricalBacktestingPerformanceAnalyticsEngine()


def test_analyze_returns_dictionary():
    result = make_engine().analyze(make_backtest_result())

    assert isinstance(result, dict)


def test_returns_required_output_sections():
    result = make_engine().analyze(make_backtest_result())

    expected = {
        "summary",
        "direction_performance",
        "exit_reason_performance",
        "monthly_performance",
        "drawdown_curve",
        "trades",
        "equity_curve",
    }

    assert expected.issubset(result.keys())


def test_summary_calculates_trade_metrics():
    result = make_engine().analyze(make_backtest_result())
    summary = result["summary"]

    assert summary["total_trades"] == 4
    assert summary["winning_trades"] == 2
    assert summary["losing_trades"] == 1
    assert summary["breakeven_trades"] == 1
    assert summary["win_rate"] == 50.0
    assert summary["expectancy"] == 50.0


def test_summary_calculates_profit_factor():
    result = make_engine().analyze(make_backtest_result())

    assert result["summary"]["profit_factor"] == 5.0


def test_summary_calculates_account_return():
    result = make_engine().analyze(make_backtest_result())
    summary = result["summary"]

    assert summary["initial_balance"] == 10000.0
    assert summary["final_balance"] == 10200.0
    assert summary["net_profit"] == 200.0
    assert summary["total_return_percent"] == 2.0


def test_calculates_drawdown():
    result = make_engine().analyze(make_backtest_result())
    summary = result["summary"]

    assert summary["maximum_drawdown"] == 50.0
    assert summary["maximum_drawdown_percent"] == 50.0 / 10100.0 * 100.0


def test_calculates_consecutive_win_and_loss_streaks():
    result = make_engine().analyze(make_backtest_result())
    summary = result["summary"]

    assert summary["maximum_consecutive_wins"] == 1
    assert summary["maximum_consecutive_losses"] == 1


def test_direction_performance_contains_buy_and_sell():
    result = make_engine().analyze(make_backtest_result())

    directions = set(
        result["direction_performance"]["direction"]
    )

    assert directions == {"BUY", "SELL"}


def test_buy_and_sell_performance_is_separate():
    result = make_engine().analyze(make_backtest_result())

    performance = result["direction_performance"].set_index(
        "direction"
    )

    assert performance.loc["BUY", "total_trades"] == 2
    assert performance.loc["SELL", "total_trades"] == 2
    assert performance.loc["BUY", "net_profit"] == 100.0
    assert performance.loc["SELL", "net_profit"] == 100.0


def test_exit_reason_performance_is_generated():
    result = make_engine().analyze(make_backtest_result())

    reasons = set(
        result["exit_reason_performance"]["exit_reason"]
    )

    assert reasons == {
        "TAKE_PROFIT",
        "STOP_LOSS",
        "TIME_EXIT",
    }


def test_monthly_performance_is_generated():
    result = make_engine().analyze(make_backtest_result())

    monthly = result["monthly_performance"]

    assert len(monthly) == 2
    assert monthly["month"].tolist() == [
        "2026-01",
        "2026-02",
    ]


def test_drawdown_curve_contains_required_columns():
    result = make_engine().analyze(make_backtest_result())

    expected = {
        "running_peak",
        "drawdown",
        "drawdown_percent",
    }

    assert expected.issubset(
        result["drawdown_curve"].columns
    )


def test_engine_63_wrapped_result_is_supported():
    wrapped = {
        "backtest_results": make_backtest_result(),
        "diagnostics": {},
    }

    result = make_engine().analyze(wrapped)

    assert result["summary"]["total_trades"] == 4
    assert result["summary"]["net_profit"] == 200.0


def test_run_alias_works():
    result = make_engine().run(make_backtest_result())

    assert result["summary"]["total_trades"] == 4


def test_empty_trade_history_is_supported():
    backtest = make_backtest_result()

    backtest["trades"] = pd.DataFrame()

    result = make_engine().analyze(backtest)

    assert result["summary"]["total_trades"] == 0
    assert result["summary"]["winning_trades"] == 0
    assert result["summary"]["losing_trades"] == 0
    assert result["summary"]["expectancy"] == 0.0


def test_missing_trades_rejected():
    backtest = make_backtest_result()
    del backtest["trades"]

    with pytest.raises(InvalidBacktestResultError):
        make_engine().analyze(backtest)


def test_missing_equity_curve_rejected():
    backtest = make_backtest_result()
    del backtest["equity_curve"]

    with pytest.raises(InvalidBacktestResultError):
        make_engine().analyze(backtest)


def test_invalid_trade_pnl_rejected():
    backtest = make_backtest_result()
    backtest["trades"].loc[0, "net_pnl"] = np.nan

    with pytest.raises(InvalidBacktestResultError):
        make_engine().analyze(backtest)


def test_invalid_direction_rejected():
    backtest = make_backtest_result()
    backtest["trades"].loc[0, "direction"] = "LONG"

    with pytest.raises(InvalidBacktestResultError):
        make_engine().analyze(backtest)


def test_invalid_initial_balance_rejected():
    with pytest.raises(ValueError):
        HistoricalPerformanceAnalyticsConfig(
            initial_balance_override=-100.0
        )


def test_initial_balance_override_works():
    backtest = make_backtest_result()

    result = HistoricalBacktestingPerformanceAnalyticsEngine(
        HistoricalPerformanceAnalyticsConfig(
            initial_balance_override=9000.0
        )
    ).analyze(backtest)

    assert result["summary"]["initial_balance"] == 9000.0
    assert result["summary"]["net_profit"] == 1200.0
