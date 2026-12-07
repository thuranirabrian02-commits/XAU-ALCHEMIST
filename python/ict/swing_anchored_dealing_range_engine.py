from dataclasses import dataclass
import math

import pandas as pd


@dataclass
class SwingAnchoredDealingRangeConfig:
    pivot_left: int = 3
    pivot_right: int = 3
    equilibrium_tolerance: float = 0.02
    min_range_size: float = 0.0

    def __post_init__(self):
        for name in ("pivot_left", "pivot_right"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1")

        if (
            not math.isfinite(self.equilibrium_tolerance)
            or not 0 <= self.equilibrium_tolerance < 0.5
        ):
            raise ValueError("equilibrium_tolerance must be >= 0 and < 0.5")

        if not math.isfinite(self.min_range_size) or self.min_range_size < 0:
            raise ValueError("min_range_size must be finite and >= 0")


class SwingAnchoredDealingRangeEngine:
    REQUIRED_COLUMNS = ["high", "low", "close"]

    OUTPUT_COLUMNS = [
        "confirmed_swing_high",
        "confirmed_swing_low",
        "swing_high_price",
        "swing_low_price",
        "dealing_range_active",
        "dealing_range_high",
        "dealing_range_low",
        "dealing_range_equilibrium",
        "dealing_range_position",
        "dealing_range_high_index",
        "dealing_range_low_index",
        "dealing_range_origin_index",
        "is_premium",
        "is_discount",
        "is_equilibrium",
        "is_above_range",
        "is_below_range",
        "market_zone",
    ]

    def __init__(self, config=None):
        self.config = config or SwingAnchoredDealingRangeConfig()

    def _validate(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        missing = [c for c in self.REQUIRED_COLUMNS if c not in data.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        if not data.index.is_unique:
            raise ValueError("DataFrame index must be unique")

        if not data.index.is_monotonic_increasing:
            raise ValueError("DataFrame index must be increasing")

        if data.empty:
            return

        prices = data[self.REQUIRED_COLUMNS].apply(
            pd.to_numeric, errors="coerce"
        )

        if prices.isna().any().any():
            raise ValueError("OHLC data contains invalid values")

        if not prices.map(
            lambda value: math.isfinite(float(value))
        ).all().all():
            raise ValueError("OHLC data contains non-finite values")

        invalid = (
            (prices["high"] < prices["low"])
            | (prices["high"] < prices["close"])
            | (prices["low"] > prices["close"])
        )

        if invalid.any():
            raise ValueError("Invalid OHLC candle data")

    def _confirmed_pivot(self, data, current_position):
        left = self.config.pivot_left
        right = self.config.pivot_right

        candidate_position = current_position - right

        if candidate_position - left < 0:
            return None, None

        window_start = candidate_position - left
        window_end = current_position + 1

        window = data.iloc[window_start:window_end]
        candidate = data.iloc[candidate_position]

        candidate_high = float(candidate["high"])
        candidate_low = float(candidate["low"])

        other_highs = [
            float(v) for pos, v in enumerate(window["high"])
            if pos != left
        ]
        other_lows = [
            float(v) for pos, v in enumerate(window["low"])
            if pos != left
        ]

        pivot_high = (
            candidate_high > max(other_highs)
        )

        pivot_low = (
            candidate_low < min(other_lows)
        )

        return (
            candidate_high if pivot_high else None,
            candidate_low if pivot_low else None,
        )

    def run(self, data):
        self._validate(data)

        result = data.copy()

        for column in self.OUTPUT_COLUMNS:
            if column in ("market_zone",):
                result[column] = "unavailable"
            elif column in (
                "dealing_range_high_index",
                "dealing_range_low_index",
                "dealing_range_origin_index",
            ):
                result[column] = pd.Series(
                    [None] * len(result),
                    index=result.index,
                    dtype="object",
                )
            elif column in (
                "dealing_range_high",
                "dealing_range_low",
                "dealing_range_equilibrium",
                "dealing_range_position",
                "swing_high_price",
                "swing_low_price",
            ):
                result[column] = float("nan")
            else:
                result[column] = False

        if result.empty:
            return result

        pivots = []
        active_range = None

        for i in range(len(result)):
            index = result.index[i]

            pivot_high, pivot_low = self._confirmed_pivot(result, i)

            if pivot_high is not None:
                pivot = {
                    "type": "high",
                    "price": pivot_high,
                    "index": index,
                    "position": i - self.config.pivot_right,
                }
                pivots.append(pivot)

                result.at[index, "confirmed_swing_high"] = True
                result.at[index, "swing_high_price"] = pivot_high

            if pivot_low is not None:
                pivot = {
                    "type": "low",
                    "price": pivot_low,
                    "index": index,
                    "position": i - self.config.pivot_right,
                }
                pivots.append(pivot)

                result.at[index, "confirmed_swing_low"] = True
                result.at[index, "swing_low_price"] = pivot_low

            # Build a range from the latest confirmed pivot and
            # the most recent earlier pivot of the opposite type.
            if pivots:
                latest = pivots[-1]

                opposite = next(
                    (
                        p for p in reversed(pivots[:-1])
                        if p["type"] != latest["type"]
                    ),
                    None,
                )

                if opposite is not None:
                    high_pivot = (
                        latest if latest["type"] == "high" else opposite
                    )
                    low_pivot = (
                        latest if latest["type"] == "low" else opposite
                    )

                    range_high = high_pivot["price"]
                    range_low = low_pivot["price"]
                    range_size = range_high - range_low

                    if range_size >= self.config.min_range_size and range_size > 0:
                        active_range = {
                            "high": range_high,
                            "low": range_low,
                            "high_index": high_pivot["index"],
                            "low_index": low_pivot["index"],
                            "origin_index": latest["index"],
                        }

            if active_range is None:
                continue

            range_high = active_range["high"]
            range_low = active_range["low"]
            equilibrium = (range_high + range_low) / 2.0
            range_size = range_high - range_low

            close = float(result.at[index, "close"])
            position = (close - range_low) / range_size

            result.at[index, "dealing_range_active"] = True
            result.at[index, "dealing_range_high"] = range_high
            result.at[index, "dealing_range_low"] = range_low
            result.at[index, "dealing_range_equilibrium"] = equilibrium
            result.at[index, "dealing_range_position"] = position
            result.at[index, "dealing_range_high_index"] = active_range["high_index"]
            result.at[index, "dealing_range_low_index"] = active_range["low_index"]
            result.at[index, "dealing_range_origin_index"] = active_range["origin_index"]

            tolerance = self.config.equilibrium_tolerance

            above = close > range_high
            below = close < range_low
            equilibrium_zone = (
                abs(position - 0.5) <= tolerance
            )

            premium = position > 0.5 + tolerance
            discount = position < 0.5 - tolerance

            result.at[index, "is_above_range"] = above
            result.at[index, "is_below_range"] = below
            result.at[index, "is_equilibrium"] = equilibrium_zone
            result.at[index, "is_premium"] = premium and not above
            result.at[index, "is_discount"] = discount and not below

            if above:
                zone = "above_range"
            elif below:
                zone = "below_range"
            elif equilibrium_zone:
                zone = "equilibrium"
            elif premium:
                zone = "premium"
            elif discount:
                zone = "discount"
            else:
                zone = "equilibrium"

            result.at[index, "market_zone"] = zone

        return result