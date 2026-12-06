from dataclasses import dataclass

import pandas as pd


@dataclass
class FVGConfig:
    minimum_gap_size: float = 0.0
    displacement_multiplier: float = 1.0
    atr_period: int = 14


class FVGEngine:
    """
    Detects three-candle Fair Value Gaps.

    Bullish FVG:
        Current candle low > high two candles earlier.

    Bearish FVG:
        Current candle high < low two candles earlier.

    Signals are recorded on the candle that confirms the gap.
    """

    REQUIRED_COLUMNS = {"open", "high", "low", "close"}

    def __init__(self, config: FVGConfig | None = None):
        self.config = config or FVGConfig()

        if self.config.minimum_gap_size < 0:
            raise ValueError("minimum_gap_size cannot be negative")

        if self.config.displacement_multiplier < 0:
            raise ValueError("displacement_multiplier cannot be negative")

        if self.config.atr_period < 1:
            raise ValueError("atr_period must be at least 1")

    def validate_data(self, data: pd.DataFrame) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        missing = self.REQUIRED_COLUMNS - set(data.columns)

        if missing:
            raise ValueError(f"Missing OHLC columns: {sorted(missing)}")

        if len(data) < 3:
            raise ValueError("At least 3 candles are required")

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

    def _calculate_atr(self, data: pd.DataFrame) -> pd.Series:
        previous_close = data["close"].shift(1)

        true_range = pd.concat(
            [
                data["high"] - data["low"],
                (data["high"] - previous_close).abs(),
                (data["low"] - previous_close).abs(),
            ],
            axis=1,
        ).max(axis=1)

        return true_range.rolling(
            self.config.atr_period,
            min_periods=self.config.atr_period
        ).mean()

    def detect_fvg(self, data: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(data)

        result = data.copy()

        result["bullish_fvg"] = False
        result["bearish_fvg"] = False
        result["fvg_upper"] = float("nan")
        result["fvg_lower"] = float("nan")
        result["fvg_size"] = float("nan")
        result["fvg_displacement"] = False
        result["fvg_mitigated"] = False
        result["fvg_invalidated"] = False

        result["atr"] = self._calculate_atr(result)

        active_gaps = []

        for i in range(2, len(result)):
            first_high = float(result["high"].iloc[i - 2])
            first_low = float(result["low"].iloc[i - 2])

            current_high = float(result["high"].iloc[i])
            current_low = float(result["low"].iloc[i])

            middle_open = float(result["open"].iloc[i - 1])
            middle_close = float(result["close"].iloc[i - 1])

            middle_body = abs(middle_close - middle_open)
            atr = result["atr"].iloc[i - 1]

            displacement = (
                pd.notna(atr)
                and middle_body >= (
                    float(atr) * self.config.displacement_multiplier
                )
            )

            # Bullish gap
            if current_low > first_high:
                gap_size = current_low - first_high

                if gap_size >= self.config.minimum_gap_size:
                    result.iloc[
                        i, result.columns.get_loc("bullish_fvg")
                    ] = True

                    result.iloc[
                        i, result.columns.get_loc("fvg_upper")
                    ] = current_low

                    result.iloc[
                        i, result.columns.get_loc("fvg_lower")
                    ] = first_high

                    result.iloc[
                        i, result.columns.get_loc("fvg_size")
                    ] = gap_size

                    result.iloc[
                        i, result.columns.get_loc("fvg_displacement")
                    ] = displacement

                    active_gaps.append({
                        "index": i,
                        "direction": "bullish",
                        "upper": current_low,
                        "lower": first_high,
                    })

            # Bearish gap
            elif current_high < first_low:
                gap_size = first_low - current_high

                if gap_size >= self.config.minimum_gap_size:
                    result.iloc[
                        i, result.columns.get_loc("bearish_fvg")
                    ] = True

                    result.iloc[
                        i, result.columns.get_loc("fvg_upper")
                    ] = first_low

                    result.iloc[
                        i, result.columns.get_loc("fvg_lower")
                    ] = current_high

                    result.iloc[
                        i, result.columns.get_loc("fvg_size")
                    ] = gap_size

                    result.iloc[
                        i, result.columns.get_loc("fvg_displacement")
                    ] = displacement

                    active_gaps.append({
                        "index": i,
                        "direction": "bearish",
                        "upper": first_low,
                        "lower": current_high,
                    })

            # Update previously confirmed gaps using this candle.
            for gap in active_gaps:
                if i <= gap["index"]:
                    continue

                if gap["direction"] == "bullish":
                    if current_low <= gap["lower"]:
                        gap["invalidated"] = True
                    elif current_low <= gap["upper"]:
                        gap["mitigated"] = True

                else:
                    if current_high >= gap["upper"]:
                        gap["invalidated"] = True
                    elif current_high >= gap["lower"]:
                        gap["mitigated"] = True

                if gap.get("mitigated") or gap.get("invalidated"):
                    active_gaps.remove(gap)

                if gap.get("mitigated"):
                    result.iloc[
                        i, result.columns.get_loc("fvg_mitigated")
                    ] = True

                if gap.get("invalidated"):
                    result.iloc[
                        i, result.columns.get_loc("fvg_invalidated")
                    ] = True

        return result