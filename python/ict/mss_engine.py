from dataclasses import dataclass

import pandas as pd


@dataclass
class MSSConfig:
    pivot_left: int = 3
    pivot_right: int = 3


class MSSEngine:
    """
    Market Structure Shift detector.

    Bullish structure:
        Two consecutive higher swing highs and higher swing lows.

    Bearish structure:
        Two consecutive lower swing highs and lower swing lows.

    Bullish MSS:
        In bearish structure, price closes above the protected
        swing high.

    Bearish MSS:
        In bullish structure, price closes below the protected
        swing low.

    Swing points are only registered after right-side confirmation.
    """

    REQUIRED_COLUMNS = {"high", "low", "close"}

    def __init__(self, config: MSSConfig | None = None):
        self.config = config or MSSConfig()

        if self.config.pivot_left < 1:
            raise ValueError("pivot_left must be at least 1")

        if self.config.pivot_right < 1:
            raise ValueError("pivot_right must be at least 1")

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

        result["swing_high_confirmed"] = False
        result["swing_low_confirmed"] = False
        result["swing_high_price"] = float("nan")
        result["swing_low_price"] = float("nan")

        result["structure_bias"] = "neutral"

        result["protected_swing_high"] = float("nan")
        result["protected_swing_low"] = float("nan")

        result["bullish_mss"] = False
        result["bearish_mss"] = False
        result["mss_detected"] = False
        result["mss_direction"] = "none"
        result["mss_broken_level"] = float("nan")

        swing_highs = []
        swing_lows = []

        bias = "neutral"
        protected_high = None
        protected_low = None

        left = self.config.pivot_left
        right = self.config.pivot_right

        for i in range(n):

            # Confirm a pivot only after right-side candles exist.
            candidate = i - right

            if candidate >= left:

                left_start = candidate - left
                left_end = candidate
                right_start = candidate + 1
                right_end = i + 1

                candidate_high = float(
                    result["high"].iloc[candidate]
                )

                candidate_low = float(
                    result["low"].iloc[candidate]
                )

                left_highs = result["high"].iloc[
                    left_start:left_end
                ]

                right_highs = result["high"].iloc[
                    right_start:right_end
                ]

                left_lows = result["low"].iloc[
                    left_start:left_end
                ]

                right_lows = result["low"].iloc[
                    right_start:right_end
                ]

                is_swing_high = (
                    candidate_high > float(left_highs.max())
                    and candidate_high >= float(right_highs.max())
                )

                is_swing_low = (
                    candidate_low < float(left_lows.min())
                    and candidate_low <= float(right_lows.min())
                )

                if is_swing_high:
                    swing_highs.append(
                        (candidate, candidate_high)
                    )

                    result.at[
                        result.index[i], "swing_high_confirmed"
                    ] = True

                    result.at[
                        result.index[i], "swing_high_price"
                    ] = candidate_high

                if is_swing_low:
                    swing_lows.append(
                        (candidate, candidate_low)
                    )

                    result.at[
                        result.index[i], "swing_low_confirmed"
                    ] = True

                    result.at[
                        result.index[i], "swing_low_price"
                    ] = candidate_low

            # Establish directional structure from confirmed swings.
            if len(swing_highs) >= 2 and len(swing_lows) >= 2:

                previous_high = swing_highs[-2][1]
                latest_high = swing_highs[-1][1]

                previous_low = swing_lows[-2][1]
                latest_low = swing_lows[-1][1]

                higher_highs = latest_high > previous_high
                higher_lows = latest_low > previous_low

                lower_highs = latest_high < previous_high
                lower_lows = latest_low < previous_low

                if higher_highs and higher_lows:
                    bias = "bullish"
                    protected_low = latest_low
                    protected_high = latest_high

                elif lower_highs and lower_lows:
                    bias = "bearish"
                    protected_high = latest_high
                    protected_low = latest_low

            current_close = float(result["close"].iloc[i])

            previous_close = (
                float(result["close"].iloc[i - 1])
                if i > 0 else None
            )

            bullish_mss = False
            bearish_mss = False
            broken_level = float("nan")

            # A close must cross the protected level.
            if bias == "bearish" and protected_high is not None:

                if (
                    previous_close is not None
                    and previous_close <= protected_high
                    and current_close > protected_high
                ):
                    bullish_mss = True
                    broken_level = protected_high

                    bias = "bullish"

            elif bias == "bullish" and protected_low is not None:

                if (
                    previous_close is not None
                    and previous_close >= protected_low
                    and current_close < protected_low
                ):
                    bearish_mss = True
                    broken_level = protected_low

                    bias = "bearish"

            if bullish_mss:
                result.at[
                    result.index[i], "bullish_mss"
                ] = True

                result.at[
                    result.index[i], "mss_detected"
                ] = True

                result.at[
                    result.index[i], "mss_direction"
                ] = "bullish"

                result.at[
                    result.index[i], "mss_broken_level"
                ] = broken_level

            if bearish_mss:
                result.at[
                    result.index[i], "bearish_mss"
                ] = True

                result.at[
                    result.index[i], "mss_detected"
                ] = True

                result.at[
                    result.index[i], "mss_direction"
                ] = "bearish"

                result.at[
                    result.index[i], "mss_broken_level"
                ] = broken_level

            result.at[
                result.index[i], "structure_bias"
            ] = bias

            if protected_high is not None:
                result.at[
                    result.index[i], "protected_swing_high"
                ] = protected_high

            if protected_low is not None:
                result.at[
                    result.index[i], "protected_swing_low"
                ] = protected_low

        return result