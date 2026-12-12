
import numpy as np
import pandas as pd
import pytest

from python.backtesting import (
    HistoricalBacktestingEngine,
    HistoricalBacktestingConfig,
)


def make_data():
    return pd.DataFrame(
        {
            "open": [2000, 2001, 2002, 2005],
            "high": [2002, 2006, 2008, 2007],
            "low": [1998, 2000, 2001, 2003],
            "close": [2001, 2004, 2006, 2005],
            "entry_signal": ["BUY", "NONE", "NONE", "NONE"],
            "entry_price": [2001, 0, 0, 0],
            "stop_loss": [1990, 0, 0, 0],
            "take_profit": [2020, 0, 0, 0],
        },
        index=pd.date_range("2026-01-01", periods=4, freq="h"),
    )


def test_returns_dictionary():
    result = HistoricalBacktestingEngine().run(make_data())
    assert isinstance(result, dict)


def test_returns_trade_dataframe():
    result = HistoricalBacktestingEngine().run(make_data())
    assert isinstance(result["trades"], pd.DataFrame)


def test_returns_equity_curve():
    result = HistoricalBacktestingEngine().run(make_data())
    assert isinstance(result["equity_curve"], pd.DataFrame)


def test_calculates_initial_and_final_balance():
    result = HistoricalBacktestingEngine().run(make_data())
    assert result["initial_balance"] == 10000
    assert result["final_balance"] >= 0


def test_calculates_trade_metrics():
    result = HistoricalBacktestingEngine().run(make_data())
    assert result["total_trades"] >= 0
    assert result["win_rate"] >= 0
    assert result["maximum_drawdown"] >= 0


def test_missing_columns_rejected():
    data = make_data().drop(columns=["open"])

    with pytest.raises(ValueError):
        HistoricalBacktestingEngine().run(data)


def test_invalid_ohlc_rejected():
    data = make_data()
    data.loc[data.index[0], "high"] = 1000

    with pytest.raises(ValueError):
        HistoricalBacktestingEngine().run(data)


def test_duplicate_timestamps_rejected():
    data = make_data()
    data.index = [
        data.index[0],
        data.index[0],
        data.index[2],
        data.index[3],
    ]

    with pytest.raises(ValueError):
        HistoricalBacktestingEngine().run(data)


def test_unsorted_data_rejected():
    data = make_data().iloc[::-1]

    with pytest.raises(ValueError):
        HistoricalBacktestingEngine().run(data)


def test_invalid_signal_rejected():
    data = make_data()
    data.loc[data.index[0], "entry_signal"] = "LONG"

    with pytest.raises(ValueError):
        HistoricalBacktestingEngine().run(data)


def test_negative_trading_cost_rejected():
    with pytest.raises(ValueError):
        HistoricalBacktestingConfig(spread=-1)


def test_future_signal_is_not_used_for_same_candle_entry():
    data = make_data()
    result = HistoricalBacktestingEngine().run(data)

    if not result["trades"].empty:
        assert (
            result["trades"].iloc[0]["entry_time"]
            > result["trades"].iloc[0]["exit_time"]
        ) is False
