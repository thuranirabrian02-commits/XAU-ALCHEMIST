
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from python.data.mt5_historical_data_engine import (
    MT5HistoricalDataEngine,
    MT5HistoricalDataConfig,
)

from python.ict.ict_pipeline_integration_engine import (
    ICTPipelineIntegrationEngine,
    ICTPipelineIntegrationConfig,
)

from python.backtesting.historical_backtesting_engine import (
    HistoricalBacktestingEngine,
    HistoricalBacktestingConfig,
)


class HistoricalIntegrationError(RuntimeError):
    """Base exception for historical integration failures."""


class HistoricalDataAlignmentError(HistoricalIntegrationError):
    """Raised when historical candles and ICT signals cannot be aligned."""


@dataclass
class HistoricalDataBacktestingIntegrationConfig:
    symbol: str = "XAUUSD"
    timeframe: str = "M15"

    data_config: Optional[MT5HistoricalDataConfig] = None
    pipeline_config: Optional[ICTPipelineIntegrationConfig] = None
    backtesting_config: Optional[HistoricalBacktestingConfig] = None

    def __post_init__(self):
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("symbol must be a non-empty string.")

        if not isinstance(self.timeframe, str) or not self.timeframe.strip():
            raise ValueError("timeframe must be a non-empty string.")

        self.symbol = self.symbol.strip()
        self.timeframe = self.timeframe.upper().strip()

        if self.data_config is not None and not isinstance(
            self.data_config, MT5HistoricalDataConfig
        ):
            raise TypeError("data_config must be MT5HistoricalDataConfig.")

        if self.pipeline_config is not None and not isinstance(
            self.pipeline_config, ICTPipelineIntegrationConfig
        ):
            raise TypeError(
                "pipeline_config must be ICTPipelineIntegrationConfig."
            )

        if self.backtesting_config is not None and not isinstance(
            self.backtesting_config, HistoricalBacktestingConfig
        ):
            raise TypeError(
                "backtesting_config must be HistoricalBacktestingConfig."
            )


class HistoricalDataBacktestingIntegrationEngine:
    """
    Integrates MT5 historical candles, the ICT pipeline and the
    historical backtesting engine.

    Processing:
        1. Retrieve historical MT5 candles.
        2. Align caller-supplied ICT features and trade-plan inputs.
        3. Run ICT qualification, arbitration and trade-plan validation.
        4. Permit only READY BUY/SELL pipeline signals.
        5. Execute the resulting signals through the backtester.

    This engine never places live orders and never generates
    synthetic ICT signals or fabricated trade plans.
    """

    REQUIRED_PLAN_COLUMNS = [
        "news_blocked",
        "volatility_acceptable",
        "entry_price",
        "stop_loss",
        "take_profit",
        "risk_percent",
    ]

    REQUIRED_CANDLE_COLUMNS = [
        "time",
        "open",
        "high",
        "low",
        "close",
    ]

    OUTPUT_SIGNAL_COLUMNS = [
        "pipeline_signal",
        "pipeline_status",
        "pipeline_ready",
        "pipeline_reason",
    ]

    def __init__(
        self,
        config=None,
        data_engine=None,
        pipeline_engine=None,
        backtesting_engine=None,
    ):
        if config is None:
            config = HistoricalDataBacktestingIntegrationConfig()

        if not isinstance(config, HistoricalDataBacktestingIntegrationConfig):
            raise TypeError(
                "config must be HistoricalDataBacktestingIntegrationConfig."
            )

        self.config = config

        data_config = config.data_config or MT5HistoricalDataConfig(
            symbol=config.symbol,
            timeframe=config.timeframe,
        )

        self.data_engine = data_engine or MT5HistoricalDataEngine(
            data_config
        )

        self.pipeline_engine = pipeline_engine or ICTPipelineIntegrationEngine(
            config.pipeline_config
        )

        self.backtesting_engine = (
            backtesting_engine or HistoricalBacktestingEngine(
                config.backtesting_config
            )
        )

    @staticmethod
    def _validate_frame(data, name):
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame.")

        if data.empty:
            raise ValueError(f"{name} cannot be empty.")

        if not data.columns.is_unique:
            raise ValueError(f"{name} contains duplicate columns.")

        return data.copy()

    @classmethod
    def _normalise_candles(cls, candles):
        frame = cls._validate_frame(candles, "candles")

        missing = set(cls.REQUIRED_CANDLE_COLUMNS).difference(frame.columns)

        if missing:
            raise ValueError(
                f"Historical candles are missing columns: {sorted(missing)}"
            )

        frame["time"] = pd.to_datetime(
            frame["time"],
            errors="coerce",
            utc=True,
        )

        if frame["time"].isna().any():
            raise ValueError("Historical candles contain invalid timestamps.")

        if frame["time"].duplicated().any():
            raise ValueError("Historical candles contain duplicate timestamps.")

        frame = frame.sort_values("time").reset_index(drop=True)

        for column in ("open", "high", "low", "close"):
            frame[column] = pd.to_numeric(
                frame[column], errors="coerce"
            )

            if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
                raise ValueError(
                    f"Historical candle column '{column}' is invalid."
                )

        if (frame[["open", "high", "low", "close"]] <= 0).any().any():
            raise ValueError("Historical OHLC prices must be positive.")

        invalid = (
            (frame["high"] < frame["low"])
            | (frame["high"] < frame["open"])
            | (frame["high"] < frame["close"])
            | (frame["low"] > frame["open"])
            | (frame["low"] > frame["close"])
        )

        if invalid.any():
            raise ValueError("Invalid historical OHLC candle structure.")

        return frame

    @classmethod
    def _normalise_signals(cls, signal_data):
        frame = cls._validate_frame(signal_data, "signal_data")

        if "time" not in frame.columns:
            if not isinstance(frame.index, pd.DatetimeIndex):
                raise ValueError(
                    "signal_data must contain a 'time' column "
                    "or a DatetimeIndex."
                )

            frame = frame.reset_index()

            first_column = frame.columns[0]

            if first_column != "time":
                frame = frame.rename(columns={first_column: "time"})

        frame["time"] = pd.to_datetime(
            frame["time"],
            errors="coerce",
            utc=True,
        )

        if frame["time"].isna().any():
            raise ValueError("ICT signals contain invalid timestamps.")

        if frame["time"].duplicated().any():
            raise HistoricalDataAlignmentError(
                "ICT signal data contains duplicate timestamps."
            )

        missing = (
            set(cls.REQUIRED_PLAN_COLUMNS)
            .difference(frame.columns)
        )

        if missing:
            raise ValueError(
                f"ICT signal data is missing required columns: "
                f"{sorted(missing)}"
            )

        return frame

    @classmethod
    def _align_data(cls, candles, signal_data):
        market = cls._normalise_candles(candles)
        signals = cls._normalise_signals(signal_data)

        overlapping = (
            set(market.columns)
            .intersection(signals.columns)
            - {"time"}
        )

        if overlapping:
            raise HistoricalDataAlignmentError(
                "Candle and signal data contain overlapping columns: "
                f"{sorted(overlapping)}"
            )

        aligned = market.merge(
            signals,
            on="time",
            how="outer",
            validate="one_to_one",
            indicator=True,
            sort=False,
        )

        unmatched = aligned["_merge"] != "both"

        if unmatched.any():
            candle_only = int(
                (aligned["_merge"] == "left_only").sum()
            )
            signal_only = int(
                (aligned["_merge"] == "right_only").sum()
            )

            raise HistoricalDataAlignmentError(
                "Historical candles and ICT signals do not match exactly. "
                f"Candles without signals: {candle_only}; "
                f"signals without candles: {signal_only}."
            )

        aligned = aligned.drop(columns=["_merge"])
        aligned = aligned.sort_values("time").reset_index(drop=True)

        return aligned

    def _run_pipeline(self, aligned):
        result = self.pipeline_engine.analyze(aligned)

        if not isinstance(result, pd.DataFrame):
            raise HistoricalIntegrationError(
                "ICT pipeline must return a pandas DataFrame."
            )

        required_outputs = set(self.OUTPUT_SIGNAL_COLUMNS) | {
            "trade_direction",
            "entry_price",
            "stop_loss",
            "take_profit",
            "execution_ready",
        }

        missing = required_outputs.difference(result.columns)

        if missing:
            raise HistoricalIntegrationError(
                "ICT pipeline is missing expected output columns: "
                f"{sorted(missing)}"
            )

        if len(result) != len(aligned):
            raise HistoricalIntegrationError(
                "ICT pipeline changed the number of historical observations."
            )

        if not result.index.equals(aligned.index):
            raise HistoricalIntegrationError(
                "ICT pipeline changed the historical observation index."
            )

        return result

    def _prepare_backtest_data(self, pipeline_result):
        frame = pipeline_result.copy()

        if frame["pipeline_ready"].isna().any():
            raise HistoricalIntegrationError(
                "pipeline_ready contains missing values."
            )

        if frame["execution_ready"].isna().any():
            raise HistoricalIntegrationError(
                "execution_ready contains missing values."
            )

        ready = (
            frame["pipeline_ready"].astype(bool)
            & frame["execution_ready"].astype(bool)
        )

        directions = (
            frame["pipeline_signal"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        approved_direction = directions.isin({"BUY", "SELL"})

        frame["entry_signal"] = np.where(
            ready & approved_direction,
            directions,
            "NONE",
        )

        # Engine 61 uses the next candle's open for execution.
        # The validated entry_price remains in the data for auditability.
        frame["entry_signal"] = frame["entry_signal"].astype(str)

        frame = frame.set_index("time", drop=True)

        return frame

    def run_with_data(self, candles, signal_data):
        """
        Run the complete integration using supplied historical candles.

        Useful for repeatable tests and offline historical datasets.
        """
        aligned = self._align_data(candles, signal_data)

        pipeline_result = self._run_pipeline(aligned)

        backtest_data = self._prepare_backtest_data(
            pipeline_result
        )

        backtest_result = self.backtesting_engine.run(
            backtest_data
        )

        ready = pipeline_result["pipeline_ready"].astype(bool)

        signal_values = (
            pipeline_result["pipeline_signal"]
            .astype(str)
            .str.upper()
        )

        diagnostics = {
            "observations": int(len(pipeline_result)),
            "ready_signals": int(ready.sum()),
            "blocked_signals": int((~ready).sum()),
            "buy_signals": int(
                ((signal_values == "BUY") & ready).sum()
            ),
            "sell_signals": int(
                ((signal_values == "SELL") & ready).sum()
            ),
            "backtest_entries": int(
                (backtest_data["entry_signal"] != "NONE").sum()
            ),
            "non_ready_entries_blocked": int(
                (
                    (backtest_data["entry_signal"] == "NONE")
                    & (~ready.to_numpy())
                ).sum()
            ),
        }

        return {
            "symbol": self.config.symbol,
            "timeframe": self.config.timeframe,
            "historical_candles": aligned[
                self.REQUIRED_CANDLE_COLUMNS
            ].copy(),
            "pipeline_results": pipeline_result,
            "backtest_results": backtest_result,
            "diagnostics": diagnostics,
        }

    def run(
        self,
        start,
        end,
        signal_data,
        export_csv: str | Path | None = None,
    ):
        """
        Fetch historical candles from MT5 and execute the integration.

        signal_data must contain genuine ICT feature outputs and
        proposed trade-plan columns with matching timestamps.
        """
        candles = self.data_engine.fetch(
            start=start,
            end=end,
            export_csv=export_csv,
        )

        return self.run_with_data(
            candles=candles,
            signal_data=signal_data,
        )
