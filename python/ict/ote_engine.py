from dataclasses import dataclass

import pandas as pd


@dataclass
class OTEConfig:
    pivot_left: int = 3
    pivot_right: int = 3
    ote_shallow: float = 0.62
    ote_midpoint: float = 0.705
    ote_deep: float = 0.79


class OTEEngine:
    """
    Calculates bullish and bearish Optimal Trade Entry zones.

    Bullish:
        Confirmed swing low followed by confirmed swing high.
        Retracement levels are measured downward from the high.

    Bearish:
        Confirmed swing high followed by confirmed swing low.
        Retracement levels are measured upward from the low.

    OTE zone:
        62% to 79% retracement.

    A zone becomes available only when its ending pivot
    has been confirmed using the configured right-side candles.
    """

    REQUIRED_COLUMNS = {"open", "high", "low", "close"}

    def __init__(self, config: OTEConfig | None = None):
        self.config = config or OTEConfig()

    def validate_data(self, data: pd.DataFrame) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        missing = self.REQUIRED_COLUMNS - set(data.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if len(data) < self.config.pivot_left + self.config.pivot_right + 1:
            raise ValueError("Not enough candles for pivot detection")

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

    def detect_ote(self, data: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(data)

        if self.config.pivot_left < 1 or self.config.pivot_right < 1:
            raise ValueError("Pivot settings must be at least 1")

        if not (
            0 < self.config.ote_shallow
            < self.config.ote_midpoint
            < self.config.ote_deep
            < 1
        ):
            raise ValueError("Invalid OTE Fibonacci levels")

        result = data.copy()

        boolean_columns = [
            "swing_high_confirmed",
            "swing_low_confirmed",
            "bullish_ote_active",
            "bearish_ote_active",
            "ote_zone_touched",
            "ote_invalidated",
        ]

        for column in boolean_columns:
            result[column] = False

        numeric_columns = [
            "swing_price",
            "ote_upper",
            "ote_lower",
            "ote_midpoint",
            "ote_swing_start",
            "ote_swing_end",
            "ote_origin_index",
        ]

        for column in numeric_columns:
            result[column] = float("nan")

        result["ote_direction"] = None

        pivots = []
        active_ote = None

        left = self.config.pivot_left
        right = self.config.pivot_right

        for i in range(len(result)):

            # Check whether a pivot can now be confirmed.
            candidate_index = i - right

            if candidate_index >= left:
                start = candidate_index - left
                end = candidate_index + right + 1

                window = result.iloc[start:end]

                candidate_high = float(
                    result.iloc[candidate_index]["high"]
                )

                candidate_low = float(
                    result.iloc[candidate_index]["low"]
                )

                is_swing_high = (
                    candidate_high == float(window["high"].max())
                    and (window["high"] == candidate_high).sum() == 1
                )

                is_swing_low = (
                    candidate_low == float(window["low"].min())
                    and (window["low"] == candidate_low).sum() == 1
                )

                new_pivot = None

                if is_swing_high and not is_swing_low:
                    new_pivot = {
                        "type": "high",
                        "price": candidate_high,
                        "index": candidate_index,
                        "confirmed_at": i,
                    }

                    result.iat[
                        i,
                        result.columns.get_loc("swing_high_confirmed")
                    ] = True

                elif is_swing_low and not is_swing_high:
                    new_pivot = {
                        "type": "low",
                        "price": candidate_low,
                        "index": candidate_index,
                        "confirmed_at": i,
                    }

                    result.iat[
                        i,
                        result.columns.get_loc("swing_low_confirmed")
                    ] = True

                if new_pivot is not None:
                    result.iat[
                        i,
                        result.columns.get_loc("swing_price")
                    ] = new_pivot["price"]

                    if not pivots or pivots[-1]["type"] != new_pivot["type"]:
                        pivots.append(new_pivot)

                        if len(pivots) >= 2:
                            first = pivots[-2]
                            second = pivots[-1]

                            direction = None

                            if (
                                first["type"] == "low"
                                and second["type"] == "high"
                            ):
                                direction = "bullish"

                            elif (
                                first["type"] == "high"
                                and second["type"] == "low"
                            ):
                                direction = "bearish"

                            if direction is not None:
                                if direction == "bullish":
                                    swing_start = first["price"]
                                    swing_end = second["price"]
                                    distance = swing_end - swing_start

                                    upper = (
                                        swing_end
                                        - distance * self.config.ote_shallow
                                    )

                                    lower = (
                                        swing_end
                                        - distance * self.config.ote_deep
                                    )

                                    midpoint = (
                                        swing_end
                                        - distance * self.config.ote_midpoint
                                    )

                                else:
                                    swing_start = first["price"]
                                    swing_end = second["price"]
                                    distance = swing_start - swing_end

                                    lower = (
                                        swing_end
                                        + distance * self.config.ote_shallow
                                    )

                                    upper = (
                                        swing_end
                                        + distance * self.config.ote_deep
                                    )

                                    midpoint = (
                                        swing_end
                                        + distance * self.config.ote_midpoint
                                    )

                                if distance > 0:
                                    active_ote = {
                                        "direction": direction,
                                        "upper": upper,
                                        "lower": lower,
                                        "midpoint": midpoint,
                                        "swing_start": swing_start,
                                        "swing_end": swing_end,
                                        "origin_index": second["index"],
                                        "confirmed_at": i,
                                    }

                                    result.iat[
                                        i,
                                        result.columns.get_loc("ote_upper")
                                    ] = upper

                                    result.iat[
                                        i,
                                        result.columns.get_loc("ote_lower")
                                    ] = lower

                                    result.iat[
                                        i,
                                        result.columns.get_loc("ote_midpoint")
                                    ] = midpoint

                                    result.iat[
                                        i,
                                        result.columns.get_loc("ote_swing_start")
                                    ] = swing_start

                                    result.iat[
                                        i,
                                        result.columns.get_loc("ote_swing_end")
                                    ] = swing_end

                                    result.iat[
                                        i,
                                        result.columns.get_loc("ote_origin_index")
                                    ] = second["index"]

                                    result.iat[
                                        i,
                                        result.columns.get_loc("ote_direction")
                                    ] = direction

            # Monitor an already confirmed OTE zone.
            if active_ote is None:
                continue

            if i <= active_ote["confirmed_at"]:
                continue

            high = float(result.iloc[i]["high"])
            low = float(result.iloc[i]["low"])
            close = float(result.iloc[i]["close"])

            if active_ote["direction"] == "bullish":
                invalidated = close < active_ote["swing_start"]
            else:
                invalidated = close > active_ote["swing_start"]

            if invalidated:
                result.iat[
                    i,
                    result.columns.get_loc("ote_invalidated")
                ] = True

                active_ote = None
                continue

            overlaps = (
                low <= active_ote["upper"]
                and high >= active_ote["lower"]
            )

            if overlaps:
                result.iat[
                    i,
                    result.columns.get_loc("ote_zone_touched")
                ] = True

                if active_ote["direction"] == "bullish":
                    result.iat[
                        i,
                        result.columns.get_loc("bullish_ote_active")
                    ] = True
                else:
                    result.iat[
                        i,
                        result.columns.get_loc("bearish_ote_active")
                    ] = True

        return result