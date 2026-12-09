from dataclasses import dataclass
import math

import pandas as pd


@dataclass
class FVGConsequentEncroachmentConfig:
    max_age_bars: int = 100
    require_close_confirmation: bool = True


class FVGConsequentEncroachmentEngine:
    REQUIRED_COLUMNS = [
        "high",
        "low",
        "close",
        "bullish_fvg",
        "bearish_fvg",
        "fvg_upper",
        "fvg_lower",
    ]

    OUTPUT_COLUMNS = [
        "bullish_ce",
        "bearish_ce",
        "bullish_ce_touch",
        "bearish_ce_touch",
        "bullish_ce_rejection",
        "bearish_ce_rejection",
        "bullish_ce_acceptance",
        "bearish_ce_acceptance",
        "bullish_fvg_mitigated",
        "bearish_fvg_mitigated",
        "bullish_fvg_invalidated",
        "bearish_fvg_invalidated",
        "bullish_fvg_expired",
        "bearish_fvg_expired",
        "ce_conflict",
        "ce_last_direction",
        "ce_last_midpoint",
        "ce_last_upper",
        "ce_last_lower",
        "ce_last_origin_index",
        "ce_last_age",
        "active_fvg_count",
    ]

    BOOLEAN_COLUMNS = [
        "bullish_ce",
        "bearish_ce",
        "bullish_ce_touch",
        "bearish_ce_touch",
        "bullish_ce_rejection",
        "bearish_ce_rejection",
        "bullish_ce_acceptance",
        "bearish_ce_acceptance",
        "bullish_fvg_mitigated",
        "bearish_fvg_mitigated",
        "bullish_fvg_invalidated",
        "bearish_fvg_invalidated",
        "bullish_fvg_expired",
        "bearish_fvg_expired",
        "ce_conflict",
    ]

    def __init__(self, config=None):
        self.config = config or FVGConsequentEncroachmentConfig()
        self._validate_config()

    def _validate_config(self):
        cfg = self.config

        if (
            not isinstance(cfg.max_age_bars, int)
            or isinstance(cfg.max_age_bars, bool)
            or cfg.max_age_bars < 1
        ):
            raise ValueError("max_age_bars must be a positive integer")

        if not isinstance(cfg.require_close_confirmation, bool):
            raise ValueError(
                "require_close_confirmation must be boolean"
            )

    def _validate(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        missing = [
            column for column in self.REQUIRED_COLUMNS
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

        prices = data[
            ["high", "low", "close", "fvg_upper", "fvg_lower"]
        ].apply(pd.to_numeric, errors="coerce")

        if prices[["high", "low", "close"]].isna().any().any():
            raise ValueError("OHLC data contains invalid values")

        for column in prices.columns:
            values = prices[column].dropna()

            if not values.map(
                lambda value: math.isfinite(float(value))
            ).all():
                raise ValueError(f"{column} contains non-finite values")

        invalid_ohlc = (
            (prices["high"] < prices["low"])
            | (prices["high"] < prices["close"])
            | (prices["low"] > prices["close"])
        )

        if invalid_ohlc.any():
            raise ValueError("Invalid OHLC candle data")

        for column in ("bullish_fvg", "bearish_fvg"):
            if data[column].isna().any():
                raise ValueError(f"{column} cannot contain missing values")

            if not data[column].map(
                lambda value: isinstance(value, (bool,))
            ).all():
                raise ValueError(f"{column} must contain boolean values")

        for i in range(len(data)):
            row = data.iloc[i]
            bullish = bool(row["bullish_fvg"])
            bearish = bool(row["bearish_fvg"])

            if bullish and bearish:
                raise ValueError(
                    "A candle cannot create bullish and bearish FVGs together"
                )

            if bullish or bearish:
                upper = prices.iloc[i]["fvg_upper"]
                lower = prices.iloc[i]["fvg_lower"]

                if pd.isna(upper) or pd.isna(lower):
                    raise ValueError(
                        "FVG formation requires upper and lower boundaries"
                    )

                if upper <= lower:
                    raise ValueError(
                        "FVG upper boundary must exceed lower boundary"
                    )

    def run(self, data):
        self._validate(data)

        result = data.copy()

        for column in self.BOOLEAN_COLUMNS:
            result[column] = False

        for column in [
            "ce_last_direction",
            "ce_last_midpoint",
            "ce_last_upper",
            "ce_last_lower",
            "ce_last_origin_index",
            "ce_last_age",
        ]:
            result[column] = None

        result["active_fvg_count"] = 0

        if data.empty:
            return result

        active_zones = []

        for i, index in enumerate(data.index):
            row = data.iloc[i]

            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])

            # Process zones created on earlier candles.
            remaining_zones = []

            for zone in active_zones:
                age = i - zone["origin_position"]
                direction = zone["direction"]
                midpoint = zone["midpoint"]
                upper = zone["upper"]
                lower = zone["lower"]

                if direction == "bullish":
                    touch_col = "bullish_ce_touch"
                    rejection_col = "bullish_ce_rejection"
                    acceptance_col = "bullish_ce_acceptance"
                    mitigation_col = "bullish_fvg_mitigated"
                    invalidation_col = "bullish_fvg_invalidated"
                    expiry_col = "bullish_fvg_expired"

                    touched = low <= midpoint <= high
                    rejected = close > midpoint
                    accepted = close <= midpoint
                    invalidated = close < lower
                    mitigated = low <= lower

                else:
                    touch_col = "bearish_ce_touch"
                    rejection_col = "bearish_ce_rejection"
                    acceptance_col = "bearish_ce_acceptance"
                    mitigation_col = "bearish_fvg_mitigated"
                    invalidation_col = "bearish_fvg_invalidated"
                    expiry_col = "bearish_fvg_expired"

                    touched = low <= midpoint <= high
                    rejected = close < midpoint
                    accepted = close >= midpoint
                    invalidated = close > upper
                    mitigated = high >= upper

                if not zone["ce_touched"] and touched:
                    zone["ce_touched"] = True

                    result.at[index, touch_col] = True
                    result.at[index, "ce_last_direction"] = direction
                    result.at[index, "ce_last_midpoint"] = midpoint
                    result.at[index, "ce_last_upper"] = upper
                    result.at[index, "ce_last_lower"] = lower
                    result.at[index, "ce_last_origin_index"] = zone[
                        "origin_index"
                    ]
                    result.at[index, "ce_last_age"] = age

                    if self.config.require_close_confirmation:
                        if rejected:
                            result.at[index, rejection_col] = True
                            result.at[index, "bullish_ce" if direction == "bullish" else "bearish_ce"] = True
                        elif accepted:
                            result.at[index, acceptance_col] = True
                    else:
                        result.at[index, rejection_col] = rejected
                        result.at[index, acceptance_col] = accepted

                        if rejected:
                            result.at[index, "bullish_ce" if direction == "bullish" else "bearish_ce"] = True

                # Terminal events are evaluated after CE interaction.
                if invalidated:
                    result.at[index, invalidation_col] = True
                    continue

                if mitigated:
                    result.at[index, mitigation_col] = True
                    continue

                if age > self.config.max_age_bars:
                    result.at[index, expiry_col] = True
                    continue

                remaining_zones.append(zone)

            active_zones = remaining_zones

            # Register new FVGs only after processing older zones.
            # This prevents a newly formed FVG from being touched on
            # its own formation candle.
            bullish = bool(row["bullish_fvg"])
            bearish = bool(row["bearish_fvg"])

            if bullish or bearish:
                upper = float(row["fvg_upper"])
                lower = float(row["fvg_lower"])

                active_zones.append({
                    "direction": "bullish" if bullish else "bearish",
                    "upper": upper,
                    "lower": lower,
                    "midpoint": (upper + lower) / 2.0,
                    "origin_index": index,
                    "origin_position": i,
                    "ce_touched": False,
                })

            result.at[index, "active_fvg_count"] = len(active_zones)

            # Flag simultaneous opposing CE signals.
            if (
                result.at[index, "bullish_ce"]
                and result.at[index, "bearish_ce"]
            ):
                result.at[index, "ce_conflict"] = True

        return result