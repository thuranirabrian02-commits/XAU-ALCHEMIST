from dataclasses import dataclass

import pandas as pd


@dataclass
class InverseFVGConfig:
    min_gap_size: float = 0.0
    max_age_bars: int = 100
    require_retest: bool = True


class InverseFVGEngine:
    """
    Detects Fair Value Gaps and their inversion.

    Bullish FVG:
        Current candle low > high from two candles earlier.

    Bearish FVG:
        Current candle high < low from two candles earlier.

    Bullish FVG becomes bearish IFVG:
        Price closes below the FVG lower boundary.

    Bearish FVG becomes bullish IFVG:
        Price closes above the FVG upper boundary.

    Confirmation:
        Price revisits the inverted gap and closes
        in the direction of the inversion.
    """

    REQUIRED_COLUMNS = {"open", "high", "low", "close"}

    def __init__(self, config: InverseFVGConfig | None = None):
        self.config = config or InverseFVGConfig()

    def validate_data(self, data: pd.DataFrame) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        missing = self.REQUIRED_COLUMNS - set(data.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if len(data) < 3:
            raise ValueError("At least three candles are required")

        if not data.index.is_monotonic_increasing:
            raise ValueError("Data must be chronological")

        ohlc = data[["open", "high", "low", "close"]]

        if ohlc.isnull().any().any():
            raise ValueError("OHLC data contains missing values")

        if (data["high"] < data[["open", "close"]].max(axis=1)).any():
            raise ValueError("Invalid candle high")

        if (data["low"] > data[["open", "close"]].min(axis=1)).any():
            raise ValueError("Invalid candle low")

        if (data["high"] < data["low"]).any():
            raise ValueError("Invalid candle range")

    def detect_inverse_fvg(self, data: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(data)

        if self.config.min_gap_size < 0:
            raise ValueError("min_gap_size cannot be negative")

        if self.config.max_age_bars < 1:
            raise ValueError("max_age_bars must be at least 1")

        result = data.copy()

        boolean_columns = [
            "bullish_fvg",
            "bearish_fvg",
            "bullish_ifvg",
            "bearish_ifvg",
            "ifvg_formed",
            "ifvg_retested",
            "ifvg_invalidated",
        ]

        for column in boolean_columns:
            result[column] = False

        result["fvg_upper"] = float("nan")
        result["fvg_lower"] = float("nan")
        result["ifvg_upper"] = float("nan")
        result["ifvg_lower"] = float("nan")
        result["ifvg_direction"] = None

        active_gaps = []

        for i in range(len(result)):
            candle = result.iloc[i]

            high = float(candle["high"])
            low = float(candle["low"])
            close = float(candle["close"])

            # Monitor gaps formed on earlier candles.
            for gap in active_gaps[:]:

                age = i - gap["formed_at"]

                if age > self.config.max_age_bars:
                    active_gaps.remove(gap)
                    continue

                upper = gap["upper"]
                lower = gap["lower"]

                # Original bullish FVG breaks downward.
                if gap["state"] == "bullish_fvg":
                    if close < lower:
                        gap["state"] = "bearish_ifvg"
                        gap["inverted_at"] = i

                        result.at[
                            result.index[i], "ifvg_formed"
                        ] = True

                        result.at[
                            result.index[i], "ifvg_upper"
                        ] = upper

                        result.at[
                            result.index[i], "ifvg_lower"
                        ] = lower

                        result.at[
                            result.index[i], "ifvg_direction"
                        ] = "bearish"

                    continue

                # Original bearish FVG breaks upward.
                if gap["state"] == "bearish_fvg":
                    if close > upper:
                        gap["state"] = "bullish_ifvg"
                        gap["inverted_at"] = i

                        result.at[
                            result.index[i], "ifvg_formed"
                        ] = True

                        result.at[
                            result.index[i], "ifvg_upper"
                        ] = upper

                        result.at[
                            result.index[i], "ifvg_lower"
                        ] = lower

                        result.at[
                            result.index[i], "ifvg_direction"
                        ] = "bullish"

                    continue

                # An IFVG must be retested after inversion.
                if i <= gap["inverted_at"]:
                    continue

                overlaps = low <= upper and high >= lower

                if not overlaps:
                    continue

                result.at[
                    result.index[i], "ifvg_retested"
                ] = True

                if gap["state"] == "bearish_ifvg":
                    if close > upper:
                        result.at[
                            result.index[i], "ifvg_invalidated"
                        ] = True
                        active_gaps.remove(gap)
                        continue

                    confirmed = close < lower

                    if confirmed:
                        result.at[
                            result.index[i], "bearish_ifvg"
                        ] = True

                else:
                    if close < lower:
                        result.at[
                            result.index[i], "ifvg_invalidated"
                        ] = True
                        active_gaps.remove(gap)
                        continue

                    confirmed = close > upper

                    if confirmed:
                        result.at[
                            result.index[i], "bullish_ifvg"
                        ] = True

                if confirmed:
                    active_gaps.remove(gap)

            # Detect new FVGs only after monitoring existing gaps.
            if i < 2:
                continue

            previous_two_high = float(result.iloc[i - 2]["high"])
            previous_two_low = float(result.iloc[i - 2]["low"])

            # Bullish FVG.
            if low > previous_two_high:
                gap_size = low - previous_two_high

                if gap_size >= self.config.min_gap_size:
                    result.at[
                        result.index[i], "bullish_fvg"
                    ] = True

                    result.at[
                        result.index[i], "fvg_upper"
                    ] = low

                    result.at[
                        result.index[i], "fvg_lower"
                    ] = previous_two_high

                    active_gaps.append({
                        "state": "bullish_fvg",
                        "upper": low,
                        "lower": previous_two_high,
                        "formed_at": i,
                    })

            # Bearish FVG.
            elif high < previous_two_low:
                gap_size = previous_two_low - high

                if gap_size >= self.config.min_gap_size:
                    result.at[
                        result.index[i], "bearish_fvg"
                    ] = True

                    result.at[
                        result.index[i], "fvg_upper"
                    ] = previous_two_low

                    result.at[
                        result.index[i], "fvg_lower"
                    ] = high

                    active_gaps.append({
                        "state": "bearish_fvg",
                        "upper": previous_two_low,
                        "lower": high,
                        "formed_at": i,
                    })

        return result