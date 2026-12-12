
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


class PerformanceAnalyticsError(Exception):
    """Base exception for performance analytics errors."""


class InvalidBacktestResultError(PerformanceAnalyticsError):
    """Raised when a backtesting result has an invalid structure."""


@dataclass
class HistoricalPerformanceAnalyticsConfig:
    """
    Configuration for historical backtesting analytics.
    """

    initial_balance_override: float | None = None

    def __post_init__(self):
        if self.initial_balance_override is not None:
            value = self.initial_balance_override

            if not np.isfinite(value) or value <= 0:
                raise ValueError(
                    "initial_balance_override must be positive and finite."
                )


class HistoricalBacktestingPerformanceAnalyticsEngine:
    """
    Analyses the performance of completed historical backtests.

    Supported inputs:
        1. HistoricalBacktestingEngine result dictionaries.
        2. HistoricalDataBacktestingIntegrationEngine result dictionaries.

    The engine does not execute trades or modify the supplied results.

    Main output:
        summary
        direction_performance
        exit_reason_performance
        monthly_performance
        drawdown_curve
        trades
        equity_curve
    """

    REQUIRED_TRADE_COLUMNS = {
        "direction",
        "net_pnl",
    }

    REQUIRED_EQUITY_COLUMNS = {
        "balance",
    }

    def __init__(
        self,
        config: HistoricalPerformanceAnalyticsConfig | None = None,
    ):
        self.config = (
            config or HistoricalPerformanceAnalyticsConfig()
        )

    @staticmethod
    def _extract_backtest_result(result: dict) -> dict:
        if not isinstance(result, dict):
            raise TypeError("Backtest result must be a dictionary.")

        # Engine 63 wraps the Engine 61 result in backtest_results.
        if "backtest_results" in result:
            backtest = result["backtest_results"]

            if not isinstance(backtest, dict):
                raise InvalidBacktestResultError(
                    "'backtest_results' must contain a dictionary."
                )

            return backtest

        # Engine 61 returns the backtest dictionary directly.
        return result

    @staticmethod
    def _validate_frame(
        value: Any,
        name: str,
    ) -> pd.DataFrame:
        if not isinstance(value, pd.DataFrame):
            raise InvalidBacktestResultError(
                f"'{name}' must be a pandas DataFrame."
            )

        return value.copy(deep=True)

    @staticmethod
    def _validate_numeric_column(
        frame: pd.DataFrame,
        column: str,
        name: str,
    ) -> None:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise InvalidBacktestResultError(
                f"{name}.{column} contains invalid numeric values."
            )

    def _validate_result(self, result: dict) -> dict:
        backtest = self._extract_backtest_result(result)

        if "trades" not in backtest:
            raise InvalidBacktestResultError(
                "Backtest result is missing 'trades'."
            )

        if "equity_curve" not in backtest:
            raise InvalidBacktestResultError(
                "Backtest result is missing 'equity_curve'."
            )

        trades = self._validate_frame(
            backtest["trades"],
            "trades",
        )

        equity = self._validate_frame(
            backtest["equity_curve"],
            "equity_curve",
        )

        if not self.REQUIRED_EQUITY_COLUMNS.issubset(equity.columns):
            missing = sorted(
                self.REQUIRED_EQUITY_COLUMNS - set(equity.columns)
            )

            raise InvalidBacktestResultError(
                f"Equity curve is missing columns: {missing}"
            )

        if not trades.empty:
            missing = sorted(
                self.REQUIRED_TRADE_COLUMNS - set(trades.columns)
            )

            if missing:
                raise InvalidBacktestResultError(
                    f"Trade history is missing columns: {missing}"
                )

            self._validate_numeric_column(
                trades,
                "net_pnl",
                "trades",
            )

            if "gross_pnl" in trades.columns:
                self._validate_numeric_column(
                    trades,
                    "gross_pnl",
                    "trades",
                )

            if "lots" in trades.columns:
                self._validate_numeric_column(
                    trades,
                    "lots",
                    "trades",
                )

            trades["direction"] = (
                trades["direction"]
                .astype(str)
                .str.upper()
            )

            invalid_directions = ~trades["direction"].isin(
                {"BUY", "SELL"}
            )

            if invalid_directions.any():
                raise InvalidBacktestResultError(
                    "Trade directions must be BUY or SELL."
                )

        if not equity.empty:
            self._validate_numeric_column(
                equity,
                "balance",
                "equity_curve",
            )

        if equity.empty:
            raise InvalidBacktestResultError(
                "Equity curve cannot be empty."
            )

        if self.config.initial_balance_override is not None:
            initial_balance = self.config.initial_balance_override
        else:
            initial_balance = backtest.get("initial_balance")

        if initial_balance is None:
            raise InvalidBacktestResultError(
                "Initial balance is missing. Supply it in the backtest "
                "result or through initial_balance_override."
            )

        try:
            initial_balance = float(initial_balance)
        except (TypeError, ValueError):
            raise InvalidBacktestResultError(
                "Initial balance must be numeric."
            )

        if not np.isfinite(initial_balance) or initial_balance <= 0:
            raise InvalidBacktestResultError(
                "Initial balance must be positive and finite."
            )

        return {
            "initial_balance": initial_balance,
            "trades": trades,
            "equity_curve": equity,
        }

    @staticmethod
    def _calculate_streaks(
        pnl: pd.Series,
    ) -> dict:
        maximum_wins = 0
        maximum_losses = 0

        current_wins = 0
        current_losses = 0

        for value in pnl:
            if value > 0:
                current_wins += 1
                current_losses = 0

            elif value < 0:
                current_losses += 1
                current_wins = 0

            else:
                current_wins = 0
                current_losses = 0

            maximum_wins = max(maximum_wins, current_wins)
            maximum_losses = max(maximum_losses, current_losses)

        return {
            "maximum_consecutive_wins": int(maximum_wins),
            "maximum_consecutive_losses": int(maximum_losses),
        }

    @staticmethod
    def _calculate_profit_factor(
        gross_profit: float,
        gross_loss: float,
    ) -> float:
        if gross_loss > 0:
            return float(gross_profit / gross_loss)

        if gross_profit > 0:
            return float("inf")

        return 0.0

    @staticmethod
    def _calculate_drawdown(
        equity: pd.DataFrame,
        initial_balance: float,
    ) -> tuple[pd.DataFrame, float, float]:
        frame = equity.copy(deep=True)

        # Include initial capital when calculating the running peak.
        balances = pd.concat(
            [
                pd.Series([initial_balance], dtype=float),
                frame["balance"].reset_index(drop=True),
            ],
            ignore_index=True,
        )

        running_peak = balances.cummax().iloc[1:].reset_index(drop=True)

        frame["running_peak"] = running_peak
        frame["drawdown"] = (
            frame["running_peak"] - frame["balance"]
        ).clip(lower=0)

        frame["drawdown_percent"] = (
            frame["drawdown"]
            / frame["running_peak"].replace(0, np.nan)
            * 100.0
        ).fillna(0.0)

        maximum_drawdown = float(frame["drawdown"].max())
        maximum_drawdown_percent = float(
            frame["drawdown_percent"].max()
        )

        return (
            frame,
            maximum_drawdown,
            maximum_drawdown_percent,
        )

    @staticmethod
    def _direction_performance(
        trades: pd.DataFrame,
    ) -> pd.DataFrame:
        columns = [
            "direction",
            "total_trades",
            "winning_trades",
            "losing_trades",
            "breakeven_trades",
            "win_rate",
            "net_profit",
            "expectancy",
            "gross_profit",
            "gross_loss",
            "profit_factor",
        ]

        if trades.empty:
            return pd.DataFrame(columns=columns)

        rows = []

        for direction in ("BUY", "SELL"):
            subset = trades[
                trades["direction"] == direction
            ]

            if subset.empty:
                continue

            pnl = subset["net_pnl"]

            wins = pnl[pnl > 0]
            losses = pnl[pnl < 0]

            gross_profit = float(wins.sum())
            gross_loss = float(abs(losses.sum()))

            rows.append({
                "direction": direction,
                "total_trades": int(len(subset)),
                "winning_trades": int(len(wins)),
                "losing_trades": int(len(losses)),
                "breakeven_trades": int((pnl == 0).sum()),
                "win_rate": float(len(wins) / len(subset) * 100),
                "net_profit": float(pnl.sum()),
                "expectancy": float(pnl.mean()),
                "gross_profit": gross_profit,
                "gross_loss": gross_loss,
                "profit_factor": (
                    HistoricalBacktestingPerformanceAnalyticsEngine
                    ._calculate_profit_factor(
                        gross_profit,
                        gross_loss,
                    )
                ),
            })

        return pd.DataFrame(rows, columns=columns)

    @staticmethod
    def _exit_reason_performance(
        trades: pd.DataFrame,
    ) -> pd.DataFrame:
        columns = [
            "exit_reason",
            "total_trades",
            "net_profit",
            "expectancy",
            "winning_trades",
            "losing_trades",
        ]

        if trades.empty or "exit_reason" not in trades.columns:
            return pd.DataFrame(columns=columns)

        grouped = trades.groupby(
            "exit_reason",
            dropna=False,
        )

        rows = []

        for reason, subset in grouped:
            pnl = subset["net_pnl"]

            rows.append({
                "exit_reason": str(reason),
                "total_trades": int(len(subset)),
                "net_profit": float(pnl.sum()),
                "expectancy": float(pnl.mean()),
                "winning_trades": int((pnl > 0).sum()),
                "losing_trades": int((pnl < 0).sum()),
            })

        return pd.DataFrame(rows, columns=columns)

    @staticmethod
    def _monthly_performance(
        trades: pd.DataFrame,
    ) -> pd.DataFrame:
        columns = [
            "month",
            "total_trades",
            "winning_trades",
            "losing_trades",
            "net_profit",
            "win_rate",
            "expectancy",
        ]

        if trades.empty or "exit_time" not in trades.columns:
            return pd.DataFrame(columns=columns)

        frame = trades.copy()

        timestamps = pd.to_datetime(
            frame["exit_time"],
            errors="coerce",
            utc=True,
        )

        if timestamps.isna().any():
            return pd.DataFrame(columns=columns)

        frame["month"] = timestamps.dt.strftime("%Y-%m")

        rows = []

        for month, subset in frame.groupby("month", sort=True):
            pnl = subset["net_pnl"]

            rows.append({
                "month": month,
                "total_trades": int(len(subset)),
                "winning_trades": int((pnl > 0).sum()),
                "losing_trades": int((pnl < 0).sum()),
                "net_profit": float(pnl.sum()),
                "win_rate": float((pnl > 0).sum() / len(subset) * 100),
                "expectancy": float(pnl.mean()),
            })

        return pd.DataFrame(rows, columns=columns)

    def analyze(self, result: dict) -> dict:
        """
        Analyse a completed backtesting result.

        Returns a dictionary containing summary metrics and
        detailed performance breakdowns.
        """

        validated = self._validate_result(result)

        initial_balance = validated["initial_balance"]
        trades = validated["trades"]
        equity = validated["equity_curve"]

        pnl = (
            trades["net_pnl"]
            if not trades.empty
            else pd.Series(dtype=float)
        )

        total_trades = int(len(trades))
        winning_trades = int((pnl > 0).sum())
        losing_trades = int((pnl < 0).sum())
        breakeven_trades = int((pnl == 0).sum())

        gross_profit = float(pnl[pnl > 0].sum()) if total_trades else 0.0
        gross_loss = float(abs(pnl[pnl < 0].sum())) if total_trades else 0.0

        net_profit = float(pnl.sum()) if total_trades else 0.0

        final_balance = float(equity["balance"].iloc[-1])

        # Use the equity curve as the authoritative final account balance.
        equity_net_profit = final_balance - initial_balance

        win_rate = (
            winning_trades / total_trades * 100.0
            if total_trades else 0.0
        )

        expectancy = (
            float(pnl.mean())
            if total_trades else 0.0
        )

        average_win = (
            float(pnl[pnl > 0].mean())
            if winning_trades else 0.0
        )

        average_loss = (
            float(abs(pnl[pnl < 0].mean()))
            if losing_trades else 0.0
        )

        payoff_ratio = (
            average_win / average_loss
            if average_loss > 0 else (
                float("inf") if average_win > 0 else 0.0
            )
        )

        profit_factor = self._calculate_profit_factor(
            gross_profit,
            gross_loss,
        )

        (
            drawdown_curve,
            maximum_drawdown,
            maximum_drawdown_percent,
        ) = self._calculate_drawdown(
            equity,
            initial_balance,
        )

        recovery_factor = (
            equity_net_profit / maximum_drawdown
            if maximum_drawdown > 0 else (
                float("inf") if equity_net_profit > 0 else 0.0
            )
        )

        total_return_percent = (
            equity_net_profit / initial_balance * 100.0
        )

        streaks = self._calculate_streaks(pnl)

        summary = {
            "initial_balance": float(initial_balance),
            "final_balance": final_balance,
            "net_profit": float(equity_net_profit),
            "trade_net_profit": float(net_profit),
            "total_return_percent": float(total_return_percent),

            "total_trades": total_trades,
            "winning_trades": winning_trades,
            "losing_trades": losing_trades,
            "breakeven_trades": breakeven_trades,

            "win_rate": float(win_rate),
            "loss_rate": (
                float(losing_trades / total_trades * 100.0)
                if total_trades else 0.0
            ),

            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "profit_factor": float(profit_factor),
            "expectancy": float(expectancy),

            "average_win": float(average_win),
            "average_loss": float(average_loss),
            "payoff_ratio": float(payoff_ratio),

            "maximum_drawdown": float(maximum_drawdown),
            "maximum_drawdown_percent": float(
                maximum_drawdown_percent
            ),
            "recovery_factor": float(recovery_factor),

            **streaks,
        }

        return {
            "summary": summary,
            "direction_performance": self._direction_performance(
                trades
            ),
            "exit_reason_performance": self._exit_reason_performance(
                trades
            ),
            "monthly_performance": self._monthly_performance(
                trades
            ),
            "drawdown_curve": drawdown_curve,
            "trades": trades,
            "equity_curve": equity,
        }

    def run(self, result: dict) -> dict:
        """Alias for analyze(), matching the other project engines."""
        return self.analyze(result)
