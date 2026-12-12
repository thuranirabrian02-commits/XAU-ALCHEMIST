
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import math

import pandas as pd


class MT5DataError(RuntimeError):
    """Base exception for MT5 historical data errors."""


class MT5ConnectionError(MT5DataError):
    """Raised when the MT5 terminal cannot be initialized."""


class MT5DataValidationError(MT5DataError):
    """Raised when retrieved historical data is invalid."""


class MT5HistoricalDataUnavailableError(MT5DataError):
    """Raised when MT5 returns no historical candles."""


@dataclass
class MT5HistoricalDataConfig:
    symbol: str = "XAUUSD"
    timeframe: str = "M15"
    ensure_symbol_selected: bool = True


class MT5HistoricalDataEngine:
    """
    Retrieves historical OHLC candles from an existing MetaTrader 5 terminal.

    All requested datetimes must be timezone-aware. They are converted to UTC
    before being passed to MT5.

    The engine never places trades.
    """

    TIMEFRAMES = {
        "M1": "TIMEFRAME_M1",
        "M5": "TIMEFRAME_M5",
        "M15": "TIMEFRAME_M15",
        "M30": "TIMEFRAME_M30",
        "H1": "TIMEFRAME_H1",
        "H4": "TIMEFRAME_H4",
        "D1": "TIMEFRAME_D1",
    }

    REQUIRED_RAW_COLUMNS = {
        "time",
        "open",
        "high",
        "low",
        "close",
        "tick_volume",
        "spread",
        "real_volume",
    }

    OUTPUT_COLUMNS = [
        "time",
        "open",
        "high",
        "low",
        "close",
        "tick_volume",
        "spread",
        "real_volume",
    ]

    PRICE_COLUMNS = ["open", "high", "low", "close"]

    def __init__(
        self,
        config: MT5HistoricalDataConfig | None = None,
        mt5_module: Any | None = None,
    ):
        self.config = config or MT5HistoricalDataConfig()
        self._mt5 = mt5_module
        self._owns_connection = False

        self._validate_config()

        if self._mt5 is None:
            try:
                import MetaTrader5 as mt5
            except ImportError as exc:
                raise MT5ConnectionError(
                    "MetaTrader5 package is not installed. "
                    "Install it with: py -m pip install MetaTrader5"
                ) from exc

            self._mt5 = mt5

    def _validate_config(self) -> None:
        if not isinstance(self.config.symbol, str) or not self.config.symbol.strip():
            raise ValueError("A valid MT5 symbol is required.")

        if not isinstance(self.config.timeframe, str):
            raise ValueError("Timeframe must be a string.")

        self.config.symbol = self.config.symbol.strip()
        self.config.timeframe = self.config.timeframe.upper().strip()

        if self.config.timeframe not in self.TIMEFRAMES:
            supported = ", ".join(self.TIMEFRAMES)
            raise ValueError(
                f"Unsupported timeframe: {self.config.timeframe}. "
                f"Supported timeframes: {supported}"
            )

    @staticmethod
    def _to_utc_datetime(value: Any, argument_name: str):
        timestamp = pd.Timestamp(value)

        if timestamp.tzinfo is None:
            raise ValueError(
                f"{argument_name} must include a timezone. "
                "Use timezone.utc or another explicit timezone."
            )

        return timestamp.tz_convert("UTC").to_pydatetime()

    def connect(self) -> None:
        """Connect only if the MT5 terminal is not already connected."""
        terminal = self._mt5.terminal_info()

        if terminal is not None:
            return

        initialized = self._mt5.initialize()

        if not initialized:
            error = self._mt5.last_error()
            raise MT5ConnectionError(
                f"Could not initialize MT5. MT5 error: {error}"
            )

        self._owns_connection = True

    def close(self) -> None:
        """Shut down MT5 only if this engine initialized the connection."""
        if self._owns_connection:
            self._mt5.shutdown()
            self._owns_connection = False

    def _prepare_symbol(self) -> None:
        if not self.config.ensure_symbol_selected:
            return

        selected = self._mt5.symbol_select(self.config.symbol, True)

        if not selected:
            error = self._mt5.last_error()
            raise MT5DataError(
                f"Could not select symbol {self.config.symbol}. "
                f"MT5 error: {error}"
            )

    def _get_timeframe_constant(self):
        attribute = self.TIMEFRAMES[self.config.timeframe]

        if not hasattr(self._mt5, attribute):
            raise MT5DataError(
                f"The installed MT5 package does not expose {attribute}."
            )

        return getattr(self._mt5, attribute)

    @classmethod
    def validate_dataframe(cls, dataframe: pd.DataFrame) -> pd.DataFrame:
        """
        Validate and normalize an MT5 rates DataFrame.

        Returns a new DataFrame sorted chronologically with UTC timestamps.
        """
        if not isinstance(dataframe, pd.DataFrame):
            raise MT5DataValidationError("Historical data must be a DataFrame.")

        missing = cls.REQUIRED_RAW_COLUMNS.difference(dataframe.columns)

        if missing:
            raise MT5DataValidationError(
                f"Historical data is missing columns: {sorted(missing)}"
            )

        result = dataframe[cls.OUTPUT_COLUMNS].copy()

        result["time"] = pd.to_datetime(
            result["time"],
            unit="s",
            utc=True,
            errors="coerce",
        )

        if result["time"].isna().any():
            raise MT5DataValidationError(
                "Historical data contains invalid timestamps."
            )

        if result["time"].duplicated().any():
            raise MT5DataValidationError(
                "Historical data contains duplicate candle timestamps."
            )

        for column in cls.PRICE_COLUMNS:
            result[column] = pd.to_numeric(
                result[column],
                errors="coerce",
            )

        numeric_columns = [
            "open",
            "high",
            "low",
            "close",
            "tick_volume",
            "spread",
            "real_volume",
        ]

        for column in numeric_columns:
            result[column] = pd.to_numeric(
                result[column],
                errors="coerce",
            )

        if result[numeric_columns].isna().any().any():
            raise MT5DataValidationError(
                "Historical data contains missing or non-numeric values."
            )

        values = result[numeric_columns].to_numpy(dtype=float)

        if not all(math.isfinite(value) for value in values.flatten()):
            raise MT5DataValidationError(
                "Historical data contains infinite values."
            )

        if (result["high"] < result["low"]).any():
            raise MT5DataValidationError(
                "Invalid OHLC data: high is below low."
            )

        if (
            (result["high"] < result["open"])
            | (result["high"] < result["close"])
            | (result["low"] > result["open"])
            | (result["low"] > result["close"])
        ).any():
            raise MT5DataValidationError(
                "Invalid OHLC data: candle prices exceed the high/low range."
            )

        volume_columns = ["tick_volume", "spread", "real_volume"]

        if (result[volume_columns] < 0).any().any():
            raise MT5DataValidationError(
                "Historical volume and spread values cannot be negative."
            )

        result = result.sort_values("time").reset_index(drop=True)

        return result[cls.OUTPUT_COLUMNS]

    def fetch(
        self,
        start,
        end,
        export_csv: str | Path | None = None,
    ) -> pd.DataFrame:
        """
        Retrieve candles between start and end.

        The requested interval is interpreted as UTC after conversion.
        MT5 may return only the history currently available in the terminal.
        """
        start_utc = self._to_utc_datetime(start, "start")
        end_utc = self._to_utc_datetime(end, "end")

        if start_utc >= end_utc:
            raise ValueError("start must be earlier than end.")

        try:
            self.connect()
            self._prepare_symbol()

            timeframe = self._get_timeframe_constant()

            rates = self._mt5.copy_rates_range(
                self.config.symbol,
                timeframe,
                start_utc,
                end_utc,
            )

            if rates is None:
                error = self._mt5.last_error()
                raise MT5DataError(
                    f"MT5 failed to retrieve historical data. "
                    f"MT5 error: {error}"
                )

            if len(rates) == 0:
                raise MT5HistoricalDataUnavailableError(
                    f"No historical candles returned for "
                    f"{self.config.symbol} {self.config.timeframe}. "
                    "Check the date range and MT5 history availability."
                )

            raw_dataframe = pd.DataFrame(rates)

            dataframe = self.validate_dataframe(raw_dataframe)

            # Keep only candles inside the requested UTC interval.
            dataframe = dataframe[
                (dataframe["time"] >= pd.Timestamp(start_utc))
                & (dataframe["time"] <= pd.Timestamp(end_utc))
            ].reset_index(drop=True)

            if dataframe.empty:
                raise MT5HistoricalDataUnavailableError(
                    "No candles remain inside the requested date range."
                )

            if export_csv is not None:
                output_path = Path(export_csv)
                output_path.parent.mkdir(parents=True, exist_ok=True)

                dataframe.to_csv(
                    output_path,
                    index=False,
                    date_format="%Y-%m-%dT%H:%M:%S%z",
                )

            return dataframe

        finally:
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
