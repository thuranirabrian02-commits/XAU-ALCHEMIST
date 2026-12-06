from dataclasses import dataclass

import pandas as pd


@dataclass
class BreakerConfig:
    require_close_confirmation: bool = True


class BreakerBlockEngine:
    """
    Detects breaker blocks from previously confirmed order blocks.

    Bullish OB broken below its lower boundary:
        Creates a bearish breaker.

    Bearish OB broken above its upper boundary:
        Creates a bullish breaker.

    Retests and invalidations are recorded using completed candles.
    """

    REQUIRED_COLUMNS = {
        "open",
        "high",
        "low",
        "close",
        "bullish_order_block",
        "bearish_order_block",
        "order_block_upper",
        "order_block_lower",
        "order_block_origin_index",
    }

    def __init__(self, config: BreakerConfig | None = None):
        self.config = config or BreakerConfig()

    def validate_data(self, data: pd.DataFrame) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        missing = self.REQUIRED_COLUMNS - set(data.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if len(data) < 2:
            raise ValueError("At least two candles are required")

        if not data.index.is_monotonic_increasing:
            raise ValueError("Data must be chronological")

        if data[["open", "high", "low", "close"]].isnull().any().any():
            raise ValueError("OHLC data contains missing values")

        if (data["high"] < data[["open", "close"]].max(axis=1)).any():
            raise ValueError("Invalid candle high")

        if (data["low"] > data[["open", "close"]].min(axis=1)).any():
            raise ValueError("Invalid candle low")

        if (data["high"] < data["low"]).any():
            raise ValueError("Invalid candle range")

    def detect_breaker_blocks(self, data: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(data)

        result = data.copy()

        event_columns = [
            "bullish_breaker_block",
            "bearish_breaker_block",
            "breaker_block_retested",
            "breaker_block_invalidated",
        ]

        for column in event_columns:
            result[column] = False

        result["breaker_upper"] = float("nan")
        result["breaker_lower"] = float("nan")
        result["breaker_origin_index"] = float("nan")
        result["breaker_direction"] = None

        active_order_blocks = []
        active_breakers = []

        for i in range(len(result)):
            candle = result.iloc[i]

            candle_high = float(candle["high"])
            candle_low = float(candle["low"])
            candle_close = float(candle["close"])

            # 1. Monitor previously confirmed breaker blocks.
            for breaker in active_breakers[:]:

                if i <= breaker["confirmed_at"]:
                    continue

                upper = breaker["upper"]
                lower = breaker["lower"]

                if breaker["direction"] == "bullish":

                    if candle_close < lower:
                        result.iat[
                            i,
                            result.columns.get_loc(
                                "breaker_block_invalidated"
                            )
                        ] = True

                        active_breakers.remove(breaker)
                        continue

                else:

                    if candle_close > upper:
                        result.iat[
                            i,
                            result.columns.get_loc(
                                "breaker_block_invalidated"
                            )
                        ] = True

                        active_breakers.remove(breaker)
                        continue

                overlaps_zone = (
                    candle_low <= upper
                    and candle_high >= lower
                )

                if (
                    overlaps_zone
                    and not breaker["retest_reported"]
                ):
                    result.iat[
                        i,
                        result.columns.get_loc(
                            "breaker_block_retested"
                        )
                    ] = True

                    breaker["retest_reported"] = True

            # 2. Monitor previously confirmed order blocks.
            for block in active_order_blocks[:]:

                if i <= block["confirmed_at"]:
                    continue

                direction = block["direction"]
                upper = block["upper"]
                lower = block["lower"]

                breaker_direction = None

                if direction == "bullish":
                    if candle_close < lower:
                        breaker_direction = "bearish"

                elif direction == "bearish":
                    if candle_close > upper:
                        breaker_direction = "bullish"

                if breaker_direction is None:
                    continue

                active_order_blocks.remove(block)

                # Record the newly confirmed breaker.
                if breaker_direction == "bullish":
                    result.iat[
                        i,
                        result.columns.get_loc(
                            "bullish_breaker_block"
                        )
                    ] = True
                else:
                    result.iat[
                        i,
                        result.columns.get_loc(
                            "bearish_breaker_block"
                        )
                    ] = True

                result.iat[
                    i,
                    result.columns.get_loc("breaker_upper")
                ] = upper

                result.iat[
                    i,
                    result.columns.get_loc("breaker_lower")
                ] = lower

                result.iat[
                    i,
                    result.columns.get_loc("breaker_origin_index")
                ] = block["origin"]

                result.iat[
                    i,
                    result.columns.get_loc("breaker_direction")
                ] = breaker_direction

                active_breakers.append({
                    "direction": breaker_direction,
                    "upper": upper,
                    "lower": lower,
                    "origin": block["origin"],
                    "confirmed_at": i,
                    "retest_reported": False,
                })

            # 3. Register new order blocks only after monitoring
            # existing blocks. This prevents same-candle conversion.
            for direction, signal_column in [
                ("bullish", "bullish_order_block"),
                ("bearish", "bearish_order_block"),
            ]:

                if not bool(candle[signal_column]):
                    continue

                upper_value = candle["order_block_upper"]
                lower_value = candle["order_block_lower"]
                origin_value = candle["order_block_origin_index"]

                if (
                    pd.isna(upper_value)
                    or pd.isna(lower_value)
                    or pd.isna(origin_value)
                ):
                    continue

                upper = float(upper_value)
                lower = float(lower_value)

                if upper <= lower:
                    continue

                active_order_blocks.append({
                    "direction": direction,
                    "upper": upper,
                    "lower": lower,
                    "origin": origin_value,
                    "confirmed_at": i,
                })

        return result