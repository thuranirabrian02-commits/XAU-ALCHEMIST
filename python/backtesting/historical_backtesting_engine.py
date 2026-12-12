
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class HistoricalBacktestingConfig:
    initial_balance: float = 10_000.0
    risk_percent: float = 1.0

    spread: float = 0.30
    commission_per_lot: float = 0.0
    slippage: float = 0.05

    contract_size: float = 100.0
    lot_step: float = 0.01
    minimum_lot: float = 0.01
    maximum_lot: float = 100.0

    maximum_bars_in_trade: Optional[int] = None

    # If SL and TP are both touched in the same candle,
    # assume the stop loss occurred first.
    conservative_intrabar_execution: bool = True

    def __post_init__(self):
        positive_values = {
            "initial_balance": self.initial_balance,
            "risk_percent": self.risk_percent,
            "contract_size": self.contract_size,
            "lot_step": self.lot_step,
            "minimum_lot": self.minimum_lot,
            "maximum_lot": self.maximum_lot,
        }

        for name, value in positive_values.items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number.")

        if self.risk_percent > 100:
            raise ValueError("risk_percent cannot exceed 100.")

        if self.spread < 0 or self.commission_per_lot < 0 or self.slippage < 0:
            raise ValueError("Trading costs cannot be negative.")

        if self.minimum_lot > self.maximum_lot:
            raise ValueError("minimum_lot cannot exceed maximum_lot.")

        if self.maximum_bars_in_trade is not None:
            if self.maximum_bars_in_trade <= 0:
                raise ValueError("maximum_bars_in_trade must be positive.")


class HistoricalBacktestingEngine:
    """
    Bar-by-bar historical execution simulator.

    Required input columns:
        open, high, low, close, entry_signal,
        entry_price, stop_loss, take_profit

    entry_signal:
        BUY, SELL, or NONE.

    Signals are evaluated on a completed candle.
    Entries occur on the following candle's open.

    The engine supports one open position at a time.
    """

    REQUIRED_COLUMNS = [
        "open",
        "high",
        "low",
        "close",
        "entry_signal",
        "entry_price",
        "stop_loss",
        "take_profit",
    ]

    def __init__(
        self,
        config: Optional[HistoricalBacktestingConfig] = None,
    ):
        self.config = config or HistoricalBacktestingConfig()

    def _validate_data(self, data: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        missing = [
            column for column in self.REQUIRED_COLUMNS
            if column not in data.columns
        ]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        if len(data) < 2:
            raise ValueError("At least two candles are required.")

        frame = data.copy()

        price_columns = [
            "open", "high", "low", "close",
            "entry_price", "stop_loss", "take_profit",
        ]

        for column in price_columns:
            frame[column] = pd.to_numeric(
                frame[column], errors="coerce"
            )

            if not np.isfinite(frame[column]).all():
                raise ValueError(
                    f"Column '{column}' contains invalid numeric values."
                )

        if (frame[["open", "high", "low", "close"]] <= 0).any().any():
            raise ValueError("OHLC prices must be positive.")

        invalid_ohlc = (
            (frame["high"] < frame["low"])
            | (frame["high"] < frame["open"])
            | (frame["high"] < frame["close"])
            | (frame["low"] > frame["open"])
            | (frame["low"] > frame["close"])
        )

        if invalid_ohlc.any():
            raise ValueError("Invalid OHLC candle structure detected.")

        allowed = {"BUY", "SELL", "NONE"}
        frame["entry_signal"] = (
            frame["entry_signal"].fillna("NONE").astype(str).str.upper()
        )

        invalid_signals = ~frame["entry_signal"].isin(allowed)

        if invalid_signals.any():
            raise ValueError("entry_signal must contain BUY, SELL, or NONE.")

        if not frame.index.is_monotonic_increasing:
            raise ValueError("Data must be chronologically ordered.")

        if frame.index.has_duplicates:
            raise ValueError("Data contains duplicate timestamps/index values.")

        return frame

    def _calculate_lot_size(
        self,
        balance: float,
        entry: float,
        stop: float,
    ) -> float:
        risk_amount = balance * self.config.risk_percent / 100.0
        stop_distance = abs(entry - stop)

        if stop_distance <= 0:
            return 0.0

        raw_lots = risk_amount / (
            stop_distance * self.config.contract_size
        )

        # Round down to the broker lot step.
        lots = (
            np.floor(raw_lots / self.config.lot_step)
            * self.config.lot_step
        )

        if lots < self.config.minimum_lot:
            return 0.0

        return float(min(lots, self.config.maximum_lot))

    def _calculate_pnl(
        self,
        direction: str,
        entry: float,
        exit_price: float,
        lots: float,
    ) -> float:
        if direction == "BUY":
            gross = (exit_price - entry) * lots * self.config.contract_size
        else:
            gross = (entry - exit_price) * lots * self.config.contract_size

        commission = (
            self.config.commission_per_lot * lots * 2
        )

        return float(gross - commission)

    def run(self, data: pd.DataFrame) -> dict:
        frame = self._validate_data(data)

        balance = self.config.initial_balance
        equity_curve = []
        trades = []

        position = None

        for i in range(len(frame)):
            candle = frame.iloc[i]

            # Manage an existing position before considering a new one.
            if position is not None:
                direction = position["direction"]
                stop = position["stop_loss"]
                target = position["take_profit"]

                if direction == "BUY":
                    stop_hit = candle["low"] <= stop
                    target_hit = candle["high"] >= target
                else:
                    stop_hit = candle["high"] >= stop
                    target_hit = candle["low"] <= target

                exit_price = None
                exit_reason = None

                if stop_hit and target_hit:
                    if self.config.conservative_intrabar_execution:
                        exit_price = stop
                        exit_reason = "STOP_LOSS"
                    else:
                        exit_price = stop
                        exit_reason = "STOP_LOSS_AMBIGUOUS"

                elif stop_hit:
                    exit_price = stop
                    exit_reason = "STOP_LOSS"

                elif target_hit:
                    exit_price = target
                    exit_reason = "TAKE_PROFIT"

                bars_held = i - position["entry_bar"]

                if (
                    exit_price is None
                    and self.config.maximum_bars_in_trade is not None
                    and bars_held >= self.config.maximum_bars_in_trade
                ):
                    exit_price = candle["close"]
                    exit_reason = "TIME_EXIT"

                if exit_price is not None:
                    # Adverse slippage on exit.
                    if direction == "BUY":
                        actual_exit = exit_price - self.config.slippage
                    else:
                        actual_exit = exit_price + self.config.slippage

                    pnl = self._calculate_pnl(
                        direction,
                        position["entry"],
                        actual_exit,
                        position["lots"],
                    )

                    balance += pnl

                    trades.append({
                        "direction": direction,
                        "entry_time": position["entry_time"],
                        "exit_time": frame.index[i],
                        "entry_price": position["entry"],
                        "exit_price": actual_exit,
                        "stop_loss": stop,
                        "take_profit": target,
                        "lots": position["lots"],
                        "bars_held": bars_held,
                        "exit_reason": exit_reason,
                        "gross_pnl": (
                            (actual_exit - position["entry"])
                            * position["lots"]
                            * self.config.contract_size
                            * (1 if direction == "BUY" else -1)
                        ),
                        "net_pnl": pnl,
                        "balance": balance,
                    })

                    position = None

            # Entry signal on candle i is only eligible for candle i+1.
            if position is None and i < len(frame) - 1:
                signal = candle["entry_signal"]

                if signal in {"BUY", "SELL"}:
                    next_candle = frame.iloc[i + 1]

                    requested_entry = float(next_candle["open"])

                    # Spread is represented as a full bid/ask difference.
                    half_spread = self.config.spread / 2.0

                    if signal == "BUY":
                        entry = requested_entry + half_spread + self.config.slippage
                        stop = float(candle["stop_loss"])
                        target = float(candle["take_profit"])

                        valid_geometry = stop < entry < target
                    else:
                        entry = requested_entry - half_spread - self.config.slippage
                        stop = float(candle["stop_loss"])
                        target = float(candle["take_profit"])

                        valid_geometry = target < entry < stop

                    if valid_geometry:
                        lots = self._calculate_lot_size(
                            balance, entry, stop
                        )

                        if lots > 0:
                            position = {
                                "direction": signal,
                                "entry": entry,
                                "stop_loss": stop,
                                "take_profit": target,
                                "lots": lots,
                                "entry_time": frame.index[i + 1],
                                "entry_bar": i + 1,
                            }

            equity_curve.append({
                "time": frame.index[i],
                "balance": balance,
                "open_position": position is not None,
            })

        # Close any remaining position at the final candle close.
        if position is not None:
            final_candle = frame.iloc[-1]

            if position["direction"] == "BUY":
                exit_price = final_candle["close"] - self.config.slippage
            else:
                exit_price = final_candle["close"] + self.config.slippage

            pnl = self._calculate_pnl(
                position["direction"],
                position["entry"],
                exit_price,
                position["lots"],
            )

            balance += pnl

            trades.append({
                "direction": position["direction"],
                "entry_time": position["entry_time"],
                "exit_time": frame.index[-1],
                "entry_price": position["entry"],
                "exit_price": exit_price,
                "stop_loss": position["stop_loss"],
                "take_profit": position["take_profit"],
                "lots": position["lots"],
                "bars_held": len(frame) - 1 - position["entry_bar"],
                "exit_reason": "END_OF_DATA",
                "gross_pnl": (
                    (exit_price - position["entry"])
                    * position["lots"]
                    * self.config.contract_size
                    * (1 if position["direction"] == "BUY" else -1)
                ),
                "net_pnl": pnl,
                "balance": balance,
            })

            equity_curve[-1]["balance"] = balance
            equity_curve[-1]["open_position"] = False

        trade_frame = pd.DataFrame(trades)
        equity_frame = pd.DataFrame(equity_curve)

        if not trade_frame.empty:
            wins = trade_frame[trade_frame["net_pnl"] > 0]
            losses = trade_frame[trade_frame["net_pnl"] < 0]

            gross_profit = wins["net_pnl"].sum()
            gross_loss = abs(losses["net_pnl"].sum())

            win_rate = len(wins) / len(trade_frame) * 100.0

            profit_factor = (
                gross_profit / gross_loss
                if gross_loss > 0 else np.inf
            )

            expectancy = trade_frame["net_pnl"].mean()
        else:
            win_rate = 0.0
            profit_factor = 0.0
            expectancy = 0.0
            gross_profit = 0.0
            gross_loss = 0.0

        balances = equity_frame["balance"]
        running_peak = balances.cummax()
        drawdowns = running_peak - balances

        maximum_drawdown = float(drawdowns.max()) if len(drawdowns) else 0.0

        maximum_drawdown_percent = (
            float((drawdowns / running_peak.replace(0, np.nan)).max() * 100)
            if len(drawdowns) else 0.0
        )

        return {
            "initial_balance": self.config.initial_balance,
            "final_balance": float(balance),
            "net_profit": float(balance - self.config.initial_balance),
            "total_trades": len(trade_frame),
            "winning_trades": int((trade_frame["net_pnl"] > 0).sum()) if not trade_frame.empty else 0,
            "losing_trades": int((trade_frame["net_pnl"] < 0).sum()) if not trade_frame.empty else 0,
            "win_rate": float(win_rate),
            "gross_profit": float(gross_profit),
            "gross_loss": float(gross_loss),
            "profit_factor": float(profit_factor),
            "expectancy": float(expectancy),
            "maximum_drawdown": maximum_drawdown,
            "maximum_drawdown_percent": maximum_drawdown_percent,
            "trades": trade_frame,
            "equity_curve": equity_frame,
        }
