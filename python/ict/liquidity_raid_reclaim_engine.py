from dataclasses import dataclass
import math

import pandas as pd


@dataclass
class LiquidityRaidReclaimConfig:
    min_raid_distance: float = 0.0
    max_confirmation_bars: int = 10
    require_confirmation: bool = True


class LiquidityRaidReclaimEngine:
    REQUIRED_COLUMNS = [
        "high",
        "low",
        "close",
        "bsl_level",
        "ssl_level",
    ]

    OUTPUT_COLUMNS = [
        "bullish_raid",
        "bearish_raid",
        "bullish_reclaim",
        "bearish_reclaim",
        "bullish_raid_confirmed",
        "bearish_raid_confirmed",
        "bullish_raid_invalidated",
        "bearish_raid_invalidated",
        "bullish_raid_expired",
        "bearish_raid_expired",
        "raid_conflict",
        "raid_direction",
        "raid_phase",
        "raid_level",
        "raid_extreme",
        "raid_midpoint",
        "raid_origin_index",
        "raid_age",
    ]

    def __init__(self, config=None):
        self.config = config or LiquidityRaidReclaimConfig()
        self._validate_config()

    def _validate_config(self):
        cfg = self.config

        if not isinstance(cfg.min_raid_distance, (int, float)):
            raise ValueError("min_raid_distance must be numeric")

        if not math.isfinite(float(cfg.min_raid_distance)):
            raise ValueError("min_raid_distance must be finite")

        if cfg.min_raid_distance < 0:
            raise ValueError("min_raid_distance cannot be negative")

        if (
            not isinstance(cfg.max_confirmation_bars, int)
            or isinstance(cfg.max_confirmation_bars, bool)
            or cfg.max_confirmation_bars < 1
        ):
            raise ValueError("max_confirmation_bars must be a positive integer")

        if not isinstance(cfg.require_confirmation, bool):
            raise ValueError("require_confirmation must be boolean")

    def _validate(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        missing = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in data.columns
        ]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        if not data.index.is_unique:
            raise ValueError("DataFrame index must be unique")

        if not data.index.is_monotonic_increasing:
            raise ValueError("DataFrame index must be increasing")

        if data.empty:
            return

        prices = data[self.REQUIRED_COLUMNS].apply(
            pd.to_numeric,
            errors="coerce",
        )

        if prices[["high", "low", "close"]].isna().any().any():
            raise ValueError("OHLC data contains invalid values")

        for column in self.REQUIRED_COLUMNS:
            values = prices[column].dropna()

            if not values.map(
                lambda value: math.isfinite(float(value))
            ).all():
                raise ValueError(
                    f"{column} contains non-finite values"
                )

        invalid = (
            (prices["high"] < prices["low"])
            | (prices["high"] < prices["close"])
            | (prices["low"] > prices["close"])
        )

        if invalid.any():
            raise ValueError("Invalid OHLC candle data")

    def run(self, data):
        self._validate(data)

        result = data.copy()

        bool_columns = [
            column
            for column in self.OUTPUT_COLUMNS
            if column in {
                "bullish_raid",
                "bearish_raid",
                "bullish_reclaim",
                "bearish_reclaim",
                "bullish_raid_confirmed",
                "bearish_raid_confirmed",
                "bullish_raid_invalidated",
                "bearish_raid_invalidated",
                "bullish_raid_expired",
                "bearish_raid_expired",
                "raid_conflict",
            }
        ]

        for column in bool_columns:
            result[column] = False

        object_columns = [
            "raid_direction",
            "raid_phase",
            "raid_level",
            "raid_extreme",
            "raid_midpoint",
            "raid_origin_index",
            "raid_age",
        ]

        for column in object_columns:
            result[column] = None

        if data.empty:
            return result

        pending = {
            "bullish": None,
            "bearish": None,
        }

        for i, index in enumerate(data.index):
            row = data.iloc[i]

            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])

            # First process setups created on earlier candles.
            for direction in ("bullish", "bearish"):
                setup = pending[direction]

                if setup is None:
                    continue

                age = i - setup["sweep_position"]

                if direction == "bullish":
                    invalidated = close < setup["extreme"]
                    confirmed = (
                        close > setup["midpoint"]
                        and age >= 1
                    )

                    invalid_col = "bullish_raid_invalidated"
                    confirmed_col = "bullish_raid_confirmed"
                    expired_col = "bullish_raid_expired"

                else:
                    invalidated = close > setup["extreme"]
                    confirmed = (
                        close < setup["midpoint"]
                        and age >= 1
                    )

                    invalid_col = "bearish_raid_invalidated"
                    confirmed_col = "bearish_raid_confirmed"
                    expired_col = "bearish_raid_expired"

                result.at[index, "raid_direction"] = direction
                result.at[index, "raid_level"] = setup["level"]
                result.at[index, "raid_extreme"] = setup["extreme"]
                result.at[index, "raid_midpoint"] = setup["midpoint"]
                result.at[index, "raid_origin_index"] = setup["origin_index"]
                result.at[index, "raid_age"] = age

                if invalidated:
                    result.at[index, invalid_col] = True
                    result.at[index, "raid_phase"] = "invalidated"
                    pending[direction] = None
                    continue

                if confirmed and self.config.require_confirmation:
                    result.at[index, confirmed_col] = True
                    result.at[index, "raid_phase"] = "confirmed"
                    pending[direction] = None
                    continue

                if age > self.config.max_confirmation_bars:
                    result.at[index, expired_col] = True
                    result.at[index, "raid_phase"] = "expired"
                    pending[direction] = None
                    continue

                result.at[index, "raid_phase"] = "awaiting_confirmation"

            # Read previously supplied liquidity levels.
            bsl = row["bsl_level"]
            ssl = row["ssl_level"]

            bearish_raid = False
            bullish_raid = False

            if pd.notna(bsl):
                bsl = float(bsl)
                bearish_raid = (
                    high > bsl + self.config.min_raid_distance
                    and close < bsl
                )

            if pd.notna(ssl):
                ssl = float(ssl)
                bullish_raid = (
                    low < ssl - self.config.min_raid_distance
                    and close > ssl
                )

            if bullish_raid:
                result.at[index, "bullish_raid"] = True
                result.at[index, "bullish_reclaim"] = True

            if bearish_raid:
                result.at[index, "bearish_raid"] = True
                result.at[index, "bearish_reclaim"] = True

            if bullish_raid and bearish_raid:
                result.at[index, "raid_conflict"] = True
                result.at[index, "raid_phase"] = "conflict"
                continue

            if bullish_raid:
                if pending["bullish"] is None:
                    midpoint = (high + low) / 2.0

                    pending["bullish"] = {
                        "level": ssl,
                        "extreme": low,
                        "midpoint": midpoint,
                        "origin_index": index,
                        "sweep_position": i,
                    }

                    result.at[index, "raid_direction"] = "bullish"
                    result.at[index, "raid_level"] = ssl
                    result.at[index, "raid_extreme"] = low
                    result.at[index, "raid_midpoint"] = midpoint
                    result.at[index, "raid_origin_index"] = index
                    result.at[index, "raid_age"] = 0

                    if not self.config.require_confirmation:
                        result.at[index, "bullish_raid_confirmed"] = True
                        result.at[index, "raid_phase"] = "confirmed"
                        pending["bullish"] = None
                    else:
                        result.at[index, "raid_phase"] = "awaiting_confirmation"

            elif bearish_raid:
                if pending["bearish"] is None:
                    midpoint = (high + low) / 2.0

                    pending["bearish"] = {
                        "level": bsl,
                        "extreme": high,
                        "midpoint": midpoint,
                        "origin_index": index,
                        "sweep_position": i,
                    }

                    result.at[index, "raid_direction"] = "bearish"
                    result.at[index, "raid_level"] = bsl
                    result.at[index, "raid_extreme"] = high
                    result.at[index, "raid_midpoint"] = midpoint
                    result.at[index, "raid_origin_index"] = index
                    result.at[index, "raid_age"] = 0

                    if not self.config.require_confirmation:
                        result.at[index, "bearish_raid_confirmed"] = True
                        result.at[index, "raid_phase"] = "confirmed"
                        pending["bearish"] = None
                    else:
                        result.at[index, "raid_phase"] = "awaiting_confirmation"

        return result