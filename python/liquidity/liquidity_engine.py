from dataclasses import dataclass

import pandas as pd


@dataclass
class LiquidityConfig:
    swing_lookback: int = 3
    equal_level_tolerance: float = 0.30
    minimum_touches: int = 2


class LiquidityEngine:
    """
    Detects confirmed swing liquidity, equal highs/lows,
    and candle-close-confirmed liquidity sweeps.

    Input data must be chronological, oldest candle first.
    """

    REQUIRED_COLUMNS = {"open", "high", "low", "close"}

    def __init__(self, config: LiquidityConfig | None = None):
        self.config = config or LiquidityConfig()

        if self.config.swing_lookback < 1:
            raise ValueError("swing_lookback must be at least 1")

        if self.config.equal_level_tolerance < 0:
            raise ValueError("equal_level_tolerance cannot be negative")

        if self.config.minimum_touches < 2:
            raise ValueError("minimum_touches must be at least 2")

    def validate_data(self, data: pd.DataFrame) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        missing = self.REQUIRED_COLUMNS - set(data.columns)

        if missing:
            raise ValueError(f"Missing OHLC columns: {sorted(missing)}")

        if data.empty:
            raise ValueError("Market data is empty")

        if not data.index.is_monotonic_increasing:
            raise ValueError("Data must be chronological")

        if data[list(self.REQUIRED_COLUMNS)].isnull().any().any():
            raise ValueError("OHLC data contains missing values")

        if (data["high"] < data[["open", "close"]].max(axis=1)).any():
            raise ValueError("Invalid candle high")

        if (data["low"] > data[["open", "close"]].min(axis=1)).any():
            raise ValueError("Invalid candle low")

        if (data["high"] < data["low"]).any():
            raise ValueError("Invalid candle range")

    def detect_liquidity(self, data: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(data)

        result = data.copy()

        result["buy_side_liquidity"] = False
        result["sell_side_liquidity"] = False
        result["equal_highs"] = False
        result["equal_lows"] = False
        result["sweep_high"] = False
        result["sweep_low"] = False

        lookback = self.config.swing_lookback
        tolerance = self.config.equal_level_tolerance

        # A swing is only available after its right-side candles close.
        for i in range(lookback * 2, len(result)):
            pivot = i - lookback

            left = result.iloc[pivot - lookback:pivot]
            right = result.iloc[pivot + 1:i + 1]

            pivot_high = result["high"].iloc[pivot]
            pivot_low = result["low"].iloc[pivot]

            is_swing_high = (
                pivot_high > left["high"].max()
                and pivot_high > right["high"].max()
            )

            is_swing_low = (
                pivot_low < left["low"].min()
                and pivot_low < right["low"].min()
            )

            if is_swing_high:
                result.iloc[
                    i, result.columns.get_loc("buy_side_liquidity")
                ] = True

            if is_swing_low:
                result.iloc[
                    i, result.columns.get_loc("sell_side_liquidity")
                ] = True

        # Compare confirmed liquidity levels only.
        high_levels = []
        low_levels = []

        for i in range(len(result)):
            if result["buy_side_liquidity"].iloc[i]:
                pivot = i - lookback
                level = float(result["high"].iloc[pivot])

                high_levels.append(level)

                nearby = [
                    x for x in high_levels
                    if abs(x - level) <= tolerance
                ]

                if len(nearby) >= self.config.minimum_touches:
                    result.iloc[
                        i, result.columns.get_loc("equal_highs")
                    ] = True

            if result["sell_side_liquidity"].iloc[i]:
                pivot = i - lookback
                level = float(result["low"].iloc[pivot])

                low_levels.append(level)

                nearby = [
                    x for x in low_levels
                    if abs(x - level) <= tolerance
                ]

                if len(nearby) >= self.config.minimum_touches:
                    result.iloc[
                        i, result.columns.get_loc("equal_lows")
                    ] = True

        # Sweeps use only previously confirmed swing levels.
        confirmed_highs = []
        confirmed_lows = []

        for i in range(len(result)):
            high = float(result["high"].iloc[i])
            low = float(result["low"].iloc[i])
            close = float(result["close"].iloc[i])

            if confirmed_highs:
                if any(high > level and close < level
                       for level in confirmed_highs):
                    result.iloc[
                        i, result.columns.get_loc("sweep_high")
                    ] = True

            if confirmed_lows:
                if any(low < level and close > level
                       for level in confirmed_lows):
                    result.iloc[
                        i, result.columns.get_loc("sweep_low")
                    ] = True

            # Add new levels after processing this candle.
            if result["buy_side_liquidity"].iloc[i]:
                confirmed_highs.append(
                    float(result["high"].iloc[i - lookback])
                )

            if result["sell_side_liquidity"].iloc[i]:
                confirmed_lows.append(
                    float(result["low"].iloc[i - lookback])
                )

        return result