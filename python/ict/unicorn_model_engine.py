from dataclasses import dataclass
import math

import pandas as pd


@dataclass
class UnicornModelConfig:
    max_age_bars: int = 20
    require_retest: bool = True


class UnicornModelEngine:
    REQUIRED_COLUMNS = [
        "high",
        "low",
        "close",
        "bullish_breaker",
        "bearish_breaker",
        "breaker_upper",
        "breaker_lower",
        "bullish_fvg",
        "bearish_fvg",
        "fvg_upper",
        "fvg_lower",
    ]

    BOOLEAN_COLUMNS = [
        "bullish_unicorn_formed",
        "bearish_unicorn_formed",
        "bullish_unicorn_retest",
        "bearish_unicorn_retest",
        "bullish_unicorn_confirmed",
        "bearish_unicorn_confirmed",
        "bullish_unicorn_invalidated",
        "bearish_unicorn_invalidated",
        "bullish_unicorn_expired",
        "bearish_unicorn_expired",
        "unicorn_conflict",
    ]

    OUTPUT_COLUMNS = BOOLEAN_COLUMNS + [
        "unicorn_direction",
        "unicorn_upper",
        "unicorn_lower",
        "unicorn_midpoint",
        "unicorn_origin_index",
        "unicorn_age",
        "active_unicorn_count",
    ]

    def __init__(self, config=None):
        self.config = config or UnicornModelConfig()
        self._validate_config()

    def _validate_config(self):
        cfg = self.config

        if (
            not isinstance(cfg.max_age_bars, int)
            or isinstance(cfg.max_age_bars, bool)
            or cfg.max_age_bars < 1
        ):
            raise ValueError("max_age_bars must be a positive integer")

        if not isinstance(cfg.require_retest, bool):
            raise ValueError("require_retest must be boolean")

    def _validate(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        missing = [
            col for col in self.REQUIRED_COLUMNS
            if col not in data.columns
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
            [
                "high", "low", "close",
                "breaker_upper", "breaker_lower",
                "fvg_upper", "fvg_lower",
            ]
        ].apply(pd.to_numeric, errors="coerce")

        if prices[["high", "low", "close"]].isna().any().any():
            raise ValueError("OHLC data contains invalid values")

        for col in prices.columns:
            values = prices[col].dropna()
            if not values.map(
                lambda value: math.isfinite(float(value))
            ).all():
                raise ValueError(f"{col} contains non-finite values")

        invalid_ohlc = (
            (prices["high"] < prices["low"])
            | (prices["high"] < prices["close"])
            | (prices["low"] > prices["close"])
        )

        if invalid_ohlc.any():
            raise ValueError("Invalid OHLC candle data")

        for col in [
            "bullish_breaker",
            "bearish_breaker",
            "bullish_fvg",
            "bearish_fvg",
        ]:
            if data[col].isna().any():
                raise ValueError(f"{col} cannot contain missing values")

            if not data[col].map(
                lambda value: isinstance(value, bool)
            ).all():
                raise ValueError(f"{col} must contain boolean values")

        for i in range(len(data)):
            row = data.iloc[i]

            if row["bullish_breaker"] and row["bearish_breaker"]:
                raise ValueError("Conflicting breaker events on one candle")

            if row["bullish_fvg"] and row["bearish_fvg"]:
                raise ValueError("Conflicting FVG events on one candle")

            for flag, upper_col, lower_col in [
                ("bullish_breaker", "breaker_upper", "breaker_lower"),
                ("bearish_breaker", "breaker_upper", "breaker_lower"),
                ("bullish_fvg", "fvg_upper", "fvg_lower"),
                ("bearish_fvg", "fvg_upper", "fvg_lower"),
            ]:
                if row[flag]:
                    upper = prices.iloc[i][upper_col]
                    lower = prices.iloc[i][lower_col]

                    if pd.isna(upper) or pd.isna(lower):
                        raise ValueError(
                            f"{flag} requires valid zone boundaries"
                        )

                    if upper <= lower:
                        raise ValueError(
                            f"{flag} upper boundary must exceed lower"
                        )

    def run(self, data):
        self._validate(data)
        result = data.copy()

        for col in self.BOOLEAN_COLUMNS:
            result[col] = False

        for col in [
            "unicorn_direction",
            "unicorn_upper",
            "unicorn_lower",
            "unicorn_midpoint",
            "unicorn_origin_index",
            "unicorn_age",
        ]:
            result[col] = None

        result["active_unicorn_count"] = 0

        if data.empty:
            return result

        active_breakers = {"bullish": [], "bearish": []}
        active_fvgs = {"bullish": [], "bearish": []}
        setups = []
        paired_ids = set()

        for i, index in enumerate(data.index):
            row = data.iloc[i]
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])

            # Manage setups formed on earlier candles.
            remaining = []

            for setup in setups:
                age = i - setup["origin_position"]
                direction = setup["direction"]
                upper = setup["upper"]
                lower = setup["lower"]
                midpoint = setup["midpoint"]

                prefix = (
                    "bullish" if direction == "bullish" else "bearish"
                )

                invalidated = (
                    close < lower if direction == "bullish"
                    else close > upper
                )

                touched = low <= upper and high >= lower

                confirmed = (
                    close > midpoint if direction == "bullish"
                    else close < midpoint
                )

                result.at[index, "unicorn_direction"] = direction
                result.at[index, "unicorn_upper"] = upper
                result.at[index, "unicorn_lower"] = lower
                result.at[index, "unicorn_midpoint"] = midpoint
                result.at[index, "unicorn_origin_index"] = (
                    setup["origin_index"]
                )
                result.at[index, "unicorn_age"] = age

                if invalidated:
                    result.at[
                        index, f"{prefix}_unicorn_invalidated"
                    ] = True
                    continue

                if not setup["retested"] and touched:
                    setup["retested"] = True
                    result.at[
                        index, f"{prefix}_unicorn_retest"
                    ] = True

                    if confirmed:
                        result.at[
                            index, f"{prefix}_unicorn_confirmed"
                        ] = True
                        continue

                elif setup["retested"] and confirmed:
                    result.at[
                        index, f"{prefix}_unicorn_confirmed"
                    ] = True
                    continue

                if age > self.config.max_age_bars:
                    result.at[
                        index, f"{prefix}_unicorn_expired"
                    ] = True
                    continue

                if (
                    not self.config.require_retest
                    and age >= 1
                    and confirmed
                ):
                    result.at[
                        index, f"{prefix}_unicorn_confirmed"
                    ] = True
                    continue

                remaining.append(setup)

            setups = remaining

            # Register new breaker zones after existing setups are processed.
            for direction in ("bullish", "bearish"):
                breaker_flag = f"{direction}_breaker"

                if bool(row[breaker_flag]):
                    active_breakers[direction].append({
                        "upper": float(row["breaker_upper"]),
                        "lower": float(row["breaker_lower"]),
                        "origin_index": index,
                        "origin_position": i,
                    })

                fvg_flag = f"{direction}_fvg"

                if bool(row[fvg_flag]):
                    active_fvgs[direction].append({
                        "upper": float(row["fvg_upper"]),
                        "lower": float(row["fvg_lower"]),
                        "origin_index": index,
                        "origin_position": i,
                    })

            # Pair same-direction breaker and FVG zones.
            for direction in ("bullish", "bearish"):
                for breaker_id, breaker in enumerate(
                    active_breakers[direction]
                ):
                    for fvg_id, fvg in enumerate(
                        active_fvgs[direction]
                    ):
                        pair_id = (
                            direction,
                            breaker["origin_position"],
                            breaker_id,
                            fvg["origin_position"],
                            fvg_id,
                        )

                        if pair_id in paired_ids:
                            continue

                        overlap_upper = min(
                            breaker["upper"], fvg["upper"]
                        )
                        overlap_lower = max(
                            breaker["lower"], fvg["lower"]
                        )

                        if overlap_upper <= overlap_lower:
                            continue

                        paired_ids.add(pair_id)

                        setup = {
                            "direction": direction,
                            "upper": overlap_upper,
                            "lower": overlap_lower,
                            "midpoint": (
                                overlap_upper + overlap_lower
                            ) / 2.0,
                            "origin_index": index,
                            "origin_position": i,
                            "retested": False,
                        }

                        setups.append(setup)

                        prefix = (
                            "bullish" if direction == "bullish"
                            else "bearish"
                        )

                        result.at[
                            index, f"{prefix}_unicorn_formed"
                        ] = True

                        result.at[
                            index, "unicorn_direction"
                        ] = direction

                        result.at[
                            index, "unicorn_upper"
                        ] = overlap_upper

                        result.at[
                            index, "unicorn_lower"
                        ] = overlap_lower

                        result.at[
                            index, "unicorn_midpoint"
                        ] = setup["midpoint"]

                        result.at[
                            index, "unicorn_origin_index"
                        ] = index

                        result.at[index, "unicorn_age"] = 0

            bullish_formed = result.at[
                index, "bullish_unicorn_formed"
            ]
            bearish_formed = result.at[
                index, "bearish_unicorn_formed"
            ]

            if bullish_formed and bearish_formed:
                result.at[index, "unicorn_conflict"] = True

            result.at[index, "active_unicorn_count"] = len(setups)

        return result