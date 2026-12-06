from dataclasses import dataclass

import pandas as pd


@dataclass
class TurtleSoupConfig:
    lookback: int = 20
    min_sweep_distance: float = 0.0


class TurtleSoupEngine:
    REQUIRED_COLUMNS = {"open", "high", "low", "close"}

    def __init__(self, config=None):
        self.config = config or TurtleSoupConfig()

    def validate_data(self, data):
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Data must be a pandas DataFrame")

        missing = self.REQUIRED_COLUMNS - set(data.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if self.config.lookback < 1:
            raise ValueError("Lookback must be at least 1")

        if self.config.min_sweep_distance < 0:
            raise ValueError("Minimum sweep distance cannot be negative")

        if len(data) <= self.config.lookback:
            raise ValueError("Not enough data for the configured lookback")

        if data[list(self.REQUIRED_COLUMNS)].isna().any().any():
            raise ValueError("OHLC data contains missing values")

        if (data["high"] < data["low"]).any():
            raise ValueError("OHLC data contains invalid high/low values")

        if (data["open"] > data["high"]).any() or (data["open"] < data["low"]).any():
            raise ValueError("OHLC data contains invalid open prices")

        if (data["close"] > data["high"]).any() or (data["close"] < data["low"]).any():
            raise ValueError("OHLC data contains invalid close prices")

    def detect_turtle_soup(self, data):
        self.validate_data(data)

        result = pd.DataFrame(index=data.index)

        # Reference levels use completed candles before the current candle.
        reference_high = (
            data["high"]
            .shift(1)
            .rolling(window=self.config.lookback)
            .max()
        )

        reference_low = (
            data["low"]
            .shift(1)
            .rolling(window=self.config.lookback)
            .min()
        )

        high_sweep_distance = data["high"] - reference_high
        low_sweep_distance = reference_low - data["low"]

        bearish_sweep = (
            (high_sweep_distance > 0)
            & (high_sweep_distance >= self.config.min_sweep_distance)
            & (data["close"] < reference_high)
        )

        bullish_sweep = (
            (low_sweep_distance > 0)
            & (low_sweep_distance >= self.config.min_sweep_distance)
            & (data["close"] > reference_low)
        )

        result["reference_high"] = reference_high
        result["reference_low"] = reference_low

        result["high_swept"] = (
            (high_sweep_distance > 0)
            & reference_high.notna()
        )

        result["low_swept"] = (
            (low_sweep_distance > 0)
            & reference_low.notna()
        )

        result["bearish_turtle_soup"] = bearish_sweep.fillna(False)
        result["bullish_turtle_soup"] = bullish_sweep.fillna(False)

        result["bearish_sweep_distance"] = high_sweep_distance.where(
            result["high_swept"]
        )

        result["bullish_sweep_distance"] = low_sweep_distance.where(
            result["low_swept"]
        )

        result["signal_type"] = None
        result.loc[result["bearish_turtle_soup"], "signal_type"] = "bearish"
        result.loc[result["bullish_turtle_soup"], "signal_type"] = "bullish"

        return result