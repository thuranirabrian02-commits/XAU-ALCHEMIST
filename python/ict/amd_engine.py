from dataclasses import dataclass

import pandas as pd


@dataclass
class AMDConfig:
    accumulation_lookback: int = 20
    max_range_multiple: float = 6.0
    max_age_bars: int = 10


class AMDEngine:
    """
    Mechanical Accumulation-Manipulation-Distribution detector.

    Accumulation:
        A compressed range formed by previous candles.

    Bullish manipulation:
        Price sweeps below the accumulation low and closes
        back inside the range.

    Bearish manipulation:
        Price sweeps above the accumulation high and closes
        back inside the range.

    Distribution:
        After bullish manipulation, price closes above the
        accumulation high.

        After bearish manipulation, price closes below the
        accumulation low.

    All range calculations exclude the current candle.
    """

    REQUIRED_COLUMNS = {"high", "low", "close"}

    def __init__(self, config: AMDConfig | None = None):
        self.config = config or AMDConfig()

        if self.config.accumulation_lookback < 2:
            raise ValueError(
                "accumulation_lookback must be at least 2"
            )

        if self.config.max_range_multiple <= 0:
            raise ValueError(
                "max_range_multiple must be greater than 0"
            )

        if self.config.max_age_bars < 1:
            raise ValueError(
                "max_age_bars must be at least 1"
            )

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = self.REQUIRED_COLUMNS.difference(df.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if df.empty:
            raise ValueError("Input DataFrame cannot be empty")

        result = df.copy()

        if result[["high", "low", "close"]].isna().any().any():
            raise ValueError("OHLC data contains missing values")

        if (result["high"] < result["low"]).any():
            raise ValueError("High cannot be below low")

        if (
            (result["close"] > result["high"])
            | (result["close"] < result["low"])
        ).any():
            raise ValueError("Close must be between high and low")

        n = len(result)

        output_columns = {
            "accumulation_detected": [False] * n,
            "manipulation_detected": [False] * n,
            "bullish_manipulation": [False] * n,
            "bearish_manipulation": [False] * n,
            "distribution_detected": [False] * n,
            "bullish_distribution": [False] * n,
            "bearish_distribution": [False] * n,
            "amd_invalidated": [False] * n,
            "amd_expired": [False] * n,
            "accumulation_high": [float("nan")] * n,
            "accumulation_low": [float("nan")] * n,
            "manipulation_extreme": [float("nan")] * n,
            "manipulation_origin_index": [float("nan")] * n,
            "amd_direction": ["none"] * n,
            "amd_phase": ["unavailable"] * n,
        }

        pending = None
        lookback = self.config.accumulation_lookback

        for i in range(n):

            close = float(result["close"].iloc[i])
            high = float(result["high"].iloc[i])
            low = float(result["low"].iloc[i])

            # First process any previously confirmed manipulation.
            if pending is not None:

                age = i - pending["origin_index"]

                if age > self.config.max_age_bars:
                    output_columns["amd_expired"][i] = True
                    output_columns["amd_phase"][i] = "expired"
                    pending = None
                    continue

                else:
                    range_high = pending["range_high"]
                    range_low = pending["range_low"]
                    direction = pending["direction"]

                    output_columns["accumulation_high"][i] = range_high
                    output_columns["accumulation_low"][i] = range_low
                    output_columns["manipulation_extreme"][i] = (
                        pending["extreme"]
                    )
                    output_columns["manipulation_origin_index"][i] = (
                        pending["origin_index"]
                    )
                    output_columns["amd_direction"][i] = direction
                    output_columns["amd_phase"][i] = "manipulation"

                    if direction == "bullish":

                        if close > range_high:
                            output_columns["distribution_detected"][i] = True
                            output_columns["bullish_distribution"][i] = True
                            output_columns["amd_phase"][i] = "distribution"
                            pending = None

                        elif close < pending["extreme"]:
                            output_columns["amd_invalidated"][i] = True
                            output_columns["amd_phase"][i] = "invalidated"
                            pending = None

                    else:

                        if close < range_low:
                            output_columns["distribution_detected"][i] = True
                            output_columns["bearish_distribution"][i] = True
                            output_columns["amd_phase"][i] = "distribution"
                            pending = None

                        elif close > pending["extreme"]:
                            output_columns["amd_invalidated"][i] = True
                            output_columns["amd_phase"][i] = "invalidated"
                            pending = None

                    continue

            # Establish accumulation range using previous candles only.
            if i < lookback:
                continue

            window = result.iloc[i - lookback:i]

            range_high = float(window["high"].max())
            range_low = float(window["low"].min())

            median_candle_range = float(
                (window["high"] - window["low"]).median()
            )

            range_width = range_high - range_low

            if median_candle_range <= 0:
                continue

            is_accumulation = (
                range_width
                <= median_candle_range * self.config.max_range_multiple
            )

            if not is_accumulation:
                output_columns["amd_phase"][i] = "idle"
                continue

            output_columns["accumulation_detected"][i] = True
            output_columns["accumulation_high"][i] = range_high
            output_columns["accumulation_low"][i] = range_low
            output_columns["amd_phase"][i] = "accumulation"

            bullish_sweep = (
                low < range_low
                and close > range_low
                and close <= range_high
            )

            bearish_sweep = (
                high > range_high
                and close < range_high
                and close >= range_low
            )

            # Reject candles that sweep both sides.
            if bullish_sweep and not bearish_sweep:

                output_columns["manipulation_detected"][i] = True
                output_columns["bullish_manipulation"][i] = True
                output_columns["manipulation_extreme"][i] = low
                output_columns["manipulation_origin_index"][i] = i
                output_columns["amd_direction"][i] = "bullish"
                output_columns["amd_phase"][i] = "manipulation"

                pending = {
                    "direction": "bullish",
                    "range_high": range_high,
                    "range_low": range_low,
                    "extreme": low,
                    "origin_index": i,
                }

            elif bearish_sweep and not bullish_sweep:

                output_columns["manipulation_detected"][i] = True
                output_columns["bearish_manipulation"][i] = True
                output_columns["manipulation_extreme"][i] = high
                output_columns["manipulation_origin_index"][i] = i
                output_columns["amd_direction"][i] = "bearish"
                output_columns["amd_phase"][i] = "manipulation"

                pending = {
                    "direction": "bearish",
                    "range_high": range_high,
                    "range_low": range_low,
                    "extreme": high,
                    "origin_index": i,
                }

        for column, values in output_columns.items():
            result[column] = values

        return result