from dataclasses import dataclass

import pandas as pd


@dataclass
class LiquidityVoidConfig:
    min_candles: int = 3
    max_body_overlap_ratio: float = 0.20
    min_displacement_multiple: float = 1.50


class LiquidityVoidEngine:
    """
    Detects consecutive directional candles with limited body overlap.

    Bullish void:
        Consecutive bullish candles with limited body overlap.

    Bearish void:
        Consecutive bearish candles with limited body overlap.

    Fill tracking:
        Bullish voids fill from the upper boundary downward.
        Bearish voids fill from the lower boundary upward.

    A void is invalidated when price closes through its far boundary.
    """

    REQUIRED_COLUMNS = {"open", "high", "low", "close"}

    def __init__(self, config: LiquidityVoidConfig | None = None):
        self.config = config or LiquidityVoidConfig()

        if self.config.min_candles < 2:
            raise ValueError("min_candles must be at least 2")

        if not 0 <= self.config.max_body_overlap_ratio <= 1:
            raise ValueError(
                "max_body_overlap_ratio must be between 0 and 1"
            )

        if self.config.min_displacement_multiple <= 0:
            raise ValueError(
                "min_displacement_multiple must be greater than 0"
            )

    @staticmethod
    def _overlap_ratio(body_a, body_b):
        overlap = max(
            0.0,
            min(body_a[1], body_b[1])
            - max(body_a[0], body_b[0])
        )

        smaller_body = min(
            body_a[1] - body_a[0],
            body_b[1] - body_b[0],
        )

        if smaller_body <= 0:
            return 1.0

        return overlap / smaller_body

    def _detect_void(self, window):
        directions = []

        bodies = []

        for _, candle in window.iterrows():
            open_price = float(candle["open"])
            close_price = float(candle["close"])

            if close_price > open_price:
                directions.append("bullish")
            elif close_price < open_price:
                directions.append("bearish")
            else:
                return None

            bodies.append((
                min(open_price, close_price),
                max(open_price, close_price),
            ))

        if len(set(directions)) != 1:
            return None

        for i in range(1, len(bodies)):
            overlap_ratio = self._overlap_ratio(
                bodies[i - 1],
                bodies[i],
            )

            if overlap_ratio > self.config.max_body_overlap_ratio:
                return None

        direction = directions[0]

        zone_low = min(body[0] for body in bodies)
        zone_high = max(body[1] for body in bodies)

        if zone_high <= zone_low:
            return None

        first_open = float(window["open"].iloc[0])
        last_close = float(window["close"].iloc[-1])

        if direction == "bullish":
            displacement = last_close - first_open
        else:
            displacement = first_open - last_close

        median_range = float(
            (window["high"] - window["low"]).median()
        )

        if median_range <= 0:
            return None

        if (
            displacement
            < median_range * self.config.min_displacement_multiple
        ):
            return None

        return {
            "direction": direction,
            "upper": zone_high,
            "lower": zone_low,
            "midpoint": (zone_high + zone_low) / 2,
            "displacement": displacement,
        }

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = self.REQUIRED_COLUMNS.difference(df.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if df.empty:
            raise ValueError("Input DataFrame cannot be empty")

        result = df.copy()

        ohlc = ["open", "high", "low", "close"]

        if result[ohlc].isna().any().any():
            raise ValueError("OHLC data contains missing values")

        if (result["high"] < result["low"]).any():
            raise ValueError("High cannot be below low")

        if (
            (result["open"] > result["high"])
            | (result["open"] < result["low"])
            | (result["close"] > result["high"])
            | (result["close"] < result["low"])
        ).any():
            raise ValueError(
                "Open and close must be between high and low"
            )

        n = len(result)

        boolean_columns = [
            "bullish_void",
            "bearish_void",
            "void_detected",
            "void_active",
            "void_partially_filled",
            "void_fully_filled",
            "void_invalidated",
        ]

        for column in boolean_columns:
            result[column] = False

        numeric_columns = [
            "void_upper",
            "void_lower",
            "void_midpoint",
            "void_fill_percentage",
            "void_displacement",
            "void_origin_index",
        ]

        for column in numeric_columns:
            result[column] = float("nan")

        result["void_direction"] = "none"
        result["void_phase"] = "none"

        active_void = None
        lookback = self.config.min_candles

        for i in range(n):

            high = float(result["high"].iloc[i])
            low = float(result["low"].iloc[i])
            close = float(result["close"].iloc[i])

            # Process an already confirmed void first.
            if active_void is not None:

                upper = active_void["upper"]
                lower = active_void["lower"]
                direction = active_void["direction"]

                if direction == "bullish":

                    if low < upper:
                        fill = (
                            upper - max(low, lower)
                        ) / (upper - lower)

                    else:
                        fill = 0.0

                else:

                    if high > lower:
                        fill = (
                            min(high, upper) - lower
                        ) / (upper - lower)

                    else:
                        fill = 0.0

                fill = max(
                    0.0,
                    min(1.0, fill)
                )

                active_void["fill"] = max(
                    active_void["fill"],
                    fill,
                )

                result.at[
                    result.index[i], "void_upper"
                ] = upper

                result.at[
                    result.index[i], "void_lower"
                ] = lower

                result.at[
                    result.index[i], "void_midpoint"
                ] = active_void["midpoint"]

                result.at[
                    result.index[i], "void_fill_percentage"
                ] = active_void["fill"] * 100

                result.at[
                    result.index[i], "void_displacement"
                ] = active_void["displacement"]

                result.at[
                    result.index[i], "void_origin_index"
                ] = active_void["origin_index"]

                result.at[
                    result.index[i], "void_direction"
                ] = direction

                result.at[
                    result.index[i], "void_active"
                ] = True

                if active_void["fill"] > 0:
                    result.at[
                        result.index[i], "void_partially_filled"
                    ] = True

                if direction == "bullish":
                    invalidated = close < lower
                else:
                    invalidated = close > upper

                fully_filled = active_void["fill"] >= 1.0

                if invalidated:
                    result.at[
                        result.index[i], "void_invalidated"
                    ] = True

                    result.at[
                        result.index[i], "void_phase"
                    ] = "invalidated"

                    active_void = None

                elif fully_filled:
                    result.at[
                        result.index[i], "void_fully_filled"
                    ] = True

                    result.at[
                        result.index[i], "void_phase"
                    ] = "fully_filled"

                    active_void = None

                elif active_void["fill"] > 0:
                    result.at[
                        result.index[i], "void_phase"
                    ] = "partially_filled"

                else:
                    result.at[
                        result.index[i], "void_phase"
                    ] = "active"

                # Do not create a new void on the same candle.
                continue

            # Require enough previous candles to form a void.
            if i + 1 < lookback:
                continue

            window = result.iloc[i - lookback + 1:i + 1]

            detected = self._detect_void(window)

            if detected is None:
                continue

            active_void = {
                "direction": detected["direction"],
                "upper": detected["upper"],
                "lower": detected["lower"],
                "midpoint": detected["midpoint"],
                "displacement": detected["displacement"],
                "origin_index": i,
                "fill": 0.0,
            }

            result.at[
                result.index[i], "void_detected"
            ] = True

            result.at[
                result.index[i], "void_upper"
            ] = detected["upper"]

            result.at[
                result.index[i], "void_lower"
            ] = detected["lower"]

            result.at[
                result.index[i], "void_midpoint"
            ] = detected["midpoint"]

            result.at[
                result.index[i], "void_fill_percentage"
            ] = 0.0

            result.at[
                result.index[i], "void_displacement"
            ] = detected["displacement"]

            result.at[
                result.index[i], "void_origin_index"
            ] = i

            result.at[
                result.index[i], "void_direction"
            ] = detected["direction"]

            result.at[
                result.index[i], "void_active"
            ] = True

            result.at[
                result.index[i], "void_phase"
            ] = "formed"

            if detected["direction"] == "bullish":
                result.at[
                    result.index[i], "bullish_void"
                ] = True

            else:
                result.at[
                    result.index[i], "bearish_void"
                ] = True

        return result