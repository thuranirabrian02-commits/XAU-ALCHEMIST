from dataclasses import dataclass

import pandas as pd


@dataclass
class MitigationConfig:
    require_close_confirmation: bool = True


class MitigationBlockEngine:
    """
    Detects confirmed mitigation reactions from existing order blocks.

    Bullish:
        A bullish order block is revisited and price closes
        above the zone midpoint.

    Bearish:
        A bearish order block is revisited and price closes
        below the zone midpoint.

    Invalidation:
        Bullish zone: close below its lower boundary.
        Bearish zone: close above its upper boundary.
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

    def __init__(self, config: MitigationConfig | None = None):
        self.config = config or MitigationConfig()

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

        ohlc = data[["open", "high", "low", "close"]]

        if ohlc.isnull().any().any():
            raise ValueError("OHLC data contains missing values")

        if (data["high"] < data[["open", "close"]].max(axis=1)).any():
            raise ValueError("Invalid candle high")

        if (data["low"] > data[["open", "close"]].min(axis=1)).any():
            raise ValueError("Invalid candle low")

        if (data["high"] < data["low"]).any():
            raise ValueError("Invalid candle range")

    def detect_mitigation_blocks(self, data: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(data)

        result = data.copy()

        event_columns = [
            "bullish_mitigation_block",
            "bearish_mitigation_block",
            "mitigation_block_retested",
            "mitigation_block_invalidated",
        ]

        for column in event_columns:
            result[column] = False

        result["mitigation_upper"] = float("nan")
        result["mitigation_lower"] = float("nan")
        result["mitigation_midpoint"] = float("nan")
        result["mitigation_origin_index"] = float("nan")
        result["mitigation_direction"] = None

        active_blocks = []

        for i in range(len(result)):
            candle = result.iloc[i]

            candle_high = float(candle["high"])
            candle_low = float(candle["low"])
            candle_close = float(candle["close"])

            # 1. Monitor previously confirmed order-block zones.
            for block in active_blocks[:]:

                if i <= block["confirmed_at"]:
                    continue

                upper = block["upper"]
                lower = block["lower"]
                midpoint = (upper + lower) / 2

                direction = block["direction"]

                # 2. Check invalidation first.
                if direction == "bullish" and candle_close < lower:
                    result.iat[
                        i,
                        result.columns.get_loc(
                            "mitigation_block_invalidated"
                        )
                    ] = True

                    active_blocks.remove(block)
                    continue

                if direction == "bearish" and candle_close > upper:
                    result.iat[
                        i,
                        result.columns.get_loc(
                            "mitigation_block_invalidated"
                        )
                    ] = True

                    active_blocks.remove(block)
                    continue

                # 3. Check whether price has returned to the zone.
                overlaps_zone = (
                    candle_low <= upper
                    and candle_high >= lower
                )

                if not overlaps_zone:
                    continue

                if not block["retest_reported"]:
                    result.iat[
                        i,
                        result.columns.get_loc(
                            "mitigation_block_retested"
                        )
                    ] = True

                    block["retest_reported"] = True

                # 4. Require a close on the correct side of midpoint.
                if direction == "bullish":
                    confirmed = candle_close > midpoint
                    signal_column = "bullish_mitigation_block"
                else:
                    confirmed = candle_close < midpoint
                    signal_column = "bearish_mitigation_block"

                if not confirmed:
                    continue

                result.iat[
                    i,
                    result.columns.get_loc(signal_column)
                ] = True

                result.iat[
                    i,
                    result.columns.get_loc("mitigation_upper")
                ] = upper

                result.iat[
                    i,
                    result.columns.get_loc("mitigation_lower")
                ] = lower

                result.iat[
                    i,
                    result.columns.get_loc("mitigation_midpoint")
                ] = midpoint

                result.iat[
                    i,
                    result.columns.get_loc("mitigation_origin_index")
                ] = block["origin"]

                result.iat[
                    i,
                    result.columns.get_loc("mitigation_direction")
                ] = direction

                # One confirmed mitigation signal per source block.
                active_blocks.remove(block)

            # 5. Register new order blocks after monitoring old ones.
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

                active_blocks.append({
                    "direction": direction,
                    "upper": upper,
                    "lower": lower,
                    "origin": origin_value,
                    "confirmed_at": i,
                    "retest_reported": False,
                })

        return result