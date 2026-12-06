from dataclasses import dataclass

import pandas as pd


@dataclass
class RejectionBlockConfig:
    wick_body_ratio: float = 2.0
    min_wick_range_ratio: float = 0.40
    max_opposite_wick_ratio: float = 0.50
    require_swing_level: bool = False
    level_lookback: int = 20
    level_tolerance: float = 0.10
    max_confirmation_bars: int = 5


class RejectionBlockEngine:
    REQUIRED_COLUMNS = {"open", "high", "low", "close"}

    def __init__(self, config: RejectionBlockConfig | None = None):
        self.config = config or RejectionBlockConfig()
        self._validate_config()

    def _validate_config(self):
        cfg = self.config

        if cfg.wick_body_ratio < 0:
            raise ValueError("wick_body_ratio must be non-negative")

        if not 0 <= cfg.min_wick_range_ratio <= 1:
            raise ValueError("min_wick_range_ratio must be between 0 and 1")

        if not 0 <= cfg.max_opposite_wick_ratio <= 1:
            raise ValueError("max_opposite_wick_ratio must be between 0 and 1")

        if cfg.level_lookback < 1:
            raise ValueError("level_lookback must be at least 1")

        if cfg.level_tolerance < 0:
            raise ValueError("level_tolerance must be non-negative")

        if cfg.max_confirmation_bars < 1:
            raise ValueError("max_confirmation_bars must be at least 1")

    def _validate_data(self, data: pd.DataFrame):
        missing = self.REQUIRED_COLUMNS.difference(data.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if data.empty:
            raise ValueError("Input DataFrame cannot be empty")

        ohlc = data[["open", "high", "low", "close"]]

        if ohlc.isna().any().any():
            raise ValueError("OHLC data cannot contain missing values")

        if (data["high"] < data["low"]).any():
            raise ValueError("Candle high cannot be below low")

        if (data["high"] < data[["open", "close"]].max(axis=1)).any():
            raise ValueError("Candle high cannot be below open or close")

        if (data["low"] > data[["open", "close"]].min(axis=1)).any():
            raise ValueError("Candle low cannot be above open or close")

    def _near_swing_level(
        self,
        data: pd.DataFrame,
        index: int,
        direction: str,
    ) -> bool:
        if not self.config.require_swing_level:
            return True

        start = max(0, index - self.config.level_lookback)
        previous = data.iloc[start:index]

        if previous.empty:
            return False

        prior_high = float(previous["high"].max())
        prior_low = float(previous["low"].min())
        prior_range = prior_high - prior_low

        if prior_range <= 0:
            return False

        tolerance = prior_range * self.config.level_tolerance
        candle = data.iloc[index]

        if direction == "bullish":
            distance = abs(float(candle["low"]) - prior_low)
        else:
            distance = abs(float(candle["high"]) - prior_high)

        return distance <= tolerance

    def _classify_rejection(
        self,
        data: pd.DataFrame,
        index: int,
    ):
        candle = data.iloc[index]

        open_price = float(candle["open"])
        high = float(candle["high"])
        low = float(candle["low"])
        close = float(candle["close"])

        candle_range = high - low
        body = abs(close - open_price)

        if candle_range <= 0 or body <= 0:
            return None

        upper_wick = high - max(open_price, close)
        lower_wick = min(open_price, close) - low

        cfg = self.config

        bullish = (
            close > open_price
            and lower_wick >= body * cfg.wick_body_ratio
            and lower_wick / candle_range >= cfg.min_wick_range_ratio
            and upper_wick / candle_range <= cfg.max_opposite_wick_ratio
            and self._near_swing_level(data, index, "bullish")
        )

        bearish = (
            close < open_price
            and upper_wick >= body * cfg.wick_body_ratio
            and upper_wick / candle_range >= cfg.min_wick_range_ratio
            and lower_wick / candle_range <= cfg.max_opposite_wick_ratio
            and self._near_swing_level(data, index, "bearish")
        )

        if bullish:
            return "bullish"

        if bearish:
            return "bearish"

        return None

    def analyze(self, data: pd.DataFrame) -> pd.DataFrame:
        self._validate_data(data)

        result = data.copy()

        result["bullish_rejection"] = False
        result["bearish_rejection"] = False
        result["rejection_direction"] = None
        result["rejection_upper"] = float("nan")
        result["rejection_lower"] = float("nan")
        result["rejection_origin_index"] = -1
        result["rejection_confirmed"] = False
        result["rejection_invalidated"] = False
        result["rejection_expired"] = False
        result["rejection_phase"] = "none"

        active_blocks = []

        for index in range(len(result)):
            close = float(result.iloc[index]["close"])
            remaining_blocks = []

            # Process previously formed rejection blocks.
            for block in active_blocks:
                age = index - block["origin_index"]

                if block["direction"] == "bullish":
                    invalidated = close < block["lower"]
                    confirmed = close > block["upper"]
                else:
                    invalidated = close > block["upper"]
                    confirmed = close < block["lower"]

                if invalidated:
                    result.at[
                        result.index[index], "rejection_invalidated"
                    ] = True
                    result.at[
                        result.index[index], "rejection_phase"
                    ] = "invalidated"

                elif confirmed:
                    result.at[
                        result.index[index], "rejection_confirmed"
                    ] = True
                    result.at[
                        result.index[index], "rejection_phase"
                    ] = "confirmed"

                elif age >= self.config.max_confirmation_bars:
                    result.at[
                        result.index[index], "rejection_expired"
                    ] = True
                    result.at[
                        result.index[index], "rejection_phase"
                    ] = "expired"

                else:
                    remaining_blocks.append(block)

            active_blocks = remaining_blocks

            # Detect a new rejection on the current candle.
            direction = self._classify_rejection(result, index)

            if direction is None:
                continue

            candle = result.iloc[index]
            upper = float(candle["high"])
            lower = float(candle["low"])

            if direction == "bullish":
                result.at[
                    result.index[index], "bullish_rejection"
                ] = True
            else:
                result.at[
                    result.index[index], "bearish_rejection"
                ] = True

            result.at[
                result.index[index], "rejection_direction"
            ] = direction

            result.at[
                result.index[index], "rejection_upper"
            ] = upper

            result.at[
                result.index[index], "rejection_lower"
            ] = lower

            result.at[
                result.index[index], "rejection_origin_index"
            ] = index

            result.at[
                result.index[index], "rejection_phase"
            ] = "formed"

            active_blocks.append({
                "direction": direction,
                "upper": upper,
                "lower": lower,
                "origin_index": index,
            })

        return result