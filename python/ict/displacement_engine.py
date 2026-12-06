from dataclasses import dataclass

import pandas as pd


@dataclass
class DisplacementConfig:
    atr_period: int = 14
    min_range_atr: float = 1.5
    min_body_ratio: float = 0.70
    close_position_threshold: float = 0.75


class DisplacementEngine:
    REQUIRED_COLUMNS = {"open", "high", "low", "close"}

    def __init__(self, config=None):
        self.config = config or DisplacementConfig()

    def validate_data(self, data):
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Data must be a pandas DataFrame")

        missing = self.REQUIRED_COLUMNS - set(data.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if self.config.atr_period < 1:
            raise ValueError("ATR period must be at least 1")

        if self.config.min_range_atr <= 0:
            raise ValueError("Minimum range ATR must be greater than 0")

        if not 0 < self.config.min_body_ratio <= 1:
            raise ValueError("Minimum body ratio must be between 0 and 1")

        if not 0.5 <= self.config.close_position_threshold <= 1:
            raise ValueError(
                "Close position threshold must be between 0.5 and 1"
            )

        if len(data) < self.config.atr_period + 1:
            raise ValueError("Not enough data for the configured ATR period")

        if data[list(self.REQUIRED_COLUMNS)].isna().any().any():
            raise ValueError("OHLC data contains missing values")

        if (data["high"] < data["low"]).any():
            raise ValueError("OHLC data contains invalid high/low values")

        if (
            (data["open"] > data["high"]).any()
            or (data["open"] < data["low"]).any()
        ):
            raise ValueError("OHLC data contains invalid open prices")

        if (
            (data["close"] > data["high"]).any()
            or (data["close"] < data["low"]).any()
        ):
            raise ValueError("OHLC data contains invalid close prices")

    def detect_displacement(self, data):
        self.validate_data(data)

        result = pd.DataFrame(index=data.index)

        previous_close = data["close"].shift(1)

        true_range = pd.concat(
            [
                data["high"] - data["low"],
                (data["high"] - previous_close).abs(),
                (data["low"] - previous_close).abs()
            ],
            axis=1
        ).max(axis=1)

        atr = true_range.rolling(
            window=self.config.atr_period,
            min_periods=self.config.atr_period
        ).mean()

        candle_range = data["high"] - data["low"]
        candle_body = (data["close"] - data["open"]).abs()

        body_ratio = candle_body.div(
            candle_range.replace(0, float("nan"))
        )

        range_atr = candle_range.div(
            atr.replace(0, float("nan"))
        )

        close_position = (
            data["close"] - data["low"]
        ).div(
            candle_range.replace(0, float("nan"))
        )

        bullish_direction = data["close"] > data["open"]
        bearish_direction = data["close"] < data["open"]

        strong_range = range_atr >= self.config.min_range_atr

        strong_body = (
            body_ratio >= self.config.min_body_ratio
        )

        bullish_close = (
            close_position >= self.config.close_position_threshold
        )

        bearish_close = (
            close_position <= (
                1 - self.config.close_position_threshold
            )
        )

        result["atr"] = atr
        result["candle_range"] = candle_range
        result["candle_body"] = candle_body
        result["body_ratio"] = body_ratio
        result["range_atr"] = range_atr
        result["close_position"] = close_position

        result["bullish_displacement"] = (
            bullish_direction
            & strong_range
            & strong_body
            & bullish_close
        ).fillna(False)

        result["bearish_displacement"] = (
            bearish_direction
            & strong_range
            & strong_body
            & bearish_close
        ).fillna(False)

        result["displacement"] = (
            result["bullish_displacement"]
            | result["bearish_displacement"]
        )

        result["displacement_direction"] = None

        result.loc[
            result["bullish_displacement"],
            "displacement_direction"
        ] = "bullish"

        result.loc[
            result["bearish_displacement"],
            "displacement_direction"
        ] = "bearish"

        return result