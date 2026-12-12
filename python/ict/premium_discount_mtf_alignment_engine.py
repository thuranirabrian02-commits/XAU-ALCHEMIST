
from dataclasses import dataclass, field
from math import isfinite
from typing import Dict, Mapping, Optional

import pandas as pd


@dataclass
class PremiumDiscountMTFAlignmentConfig:
    timeframe_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "D1": 4.0,
            "H4": 3.0,
            "H1": 2.0,
            "M15": 1.0,
        }
    )

    equilibrium_tolerance: float = 0.02
    minimum_alignment_score: float = 0.60
    required_timeframes: tuple = ("D1", "H4")
    price_precision: int = 8


class PremiumDiscountMTFAlignmentEngine:
    REQUIRED_TIMEFRAMES = ("D1", "H4", "H1", "M15")

    OUTPUT_COLUMNS = [
        "timeframe",
        "range_high",
        "range_low",
        "equilibrium",
        "range_position",
        "classification",
        "directional_score",
        "weight",
        "bullish_alignment_score",
        "bearish_alignment_score",
        "neutral_alignment_score",
        "overall_alignment",
        "timeframe_conflict",
        "preferred_bias",
        "preferred_bias_aligned",
    ]

    def __init__(
        self,
        config: Optional[PremiumDiscountMTFAlignmentConfig] = None,
    ):
        self.config = config or PremiumDiscountMTFAlignmentConfig()
        self._validate_config()

    def _validate_config(self):
        if not isinstance(self.config.timeframe_weights, Mapping):
            raise ValueError("timeframe_weights must be a mapping")

        for timeframe in self.REQUIRED_TIMEFRAMES:
            weight = self.config.timeframe_weights.get(timeframe)

            if (
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not isfinite(weight)
                or weight <= 0
            ):
                raise ValueError(
                    f"Weight for {timeframe} must be a positive finite number"
                )

        tolerance = self.config.equilibrium_tolerance

        if (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, (int, float))
            or not isfinite(tolerance)
            or not 0 <= tolerance < 0.5
        ):
            raise ValueError(
                "equilibrium_tolerance must be between 0 and 0.5"
            )

        minimum_score = self.config.minimum_alignment_score

        if (
            isinstance(minimum_score, bool)
            or not isinstance(minimum_score, (int, float))
            or not isfinite(minimum_score)
            or not 0 < minimum_score <= 1
        ):
            raise ValueError(
                "minimum_alignment_score must be greater than 0 and at most 1"
            )

        required = self.config.required_timeframes

        if not isinstance(required, tuple) or not required:
            raise ValueError(
                "required_timeframes must be a non-empty tuple"
            )

        if len(set(required)) != len(required):
            raise ValueError(
                "required_timeframes cannot contain duplicates"
            )

        if not set(required).issubset(self.REQUIRED_TIMEFRAMES):
            raise ValueError("Unknown required timeframe")

        precision = self.config.price_precision

        if (
            isinstance(precision, bool)
            or not isinstance(precision, int)
            or not 0 <= precision <= 12
        ):
            raise ValueError(
                "price_precision must be an integer from 0 to 12"
            )

    @staticmethod
    def _validate_number(value, name):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be numeric")

        value = float(value)

        if not isfinite(value):
            raise ValueError(f"{name} must be finite")

        return value

    def _classify(self, current_price, range_high, range_low):
        if range_high <= range_low:
            raise ValueError(
                "range_high must be greater than range_low"
            )

        range_size = range_high - range_low
        equilibrium = (range_high + range_low) / 2

        position = (
            current_price - range_low
        ) / range_size

        tolerance = self.config.equilibrium_tolerance

        if current_price > range_high:
            classification = "above_range"

        elif current_price < range_low:
            classification = "below_range"

        elif abs(position - 0.5) <= tolerance:
            classification = "equilibrium"

        elif position > 0.5:
            classification = "premium"

        else:
            classification = "discount"

        if classification == "discount":
            directional_score = 1.0

        elif classification == "premium":
            directional_score = -1.0

        else:
            directional_score = 0.0

        return {
            "range_high": round(
                range_high, self.config.price_precision
            ),
            "range_low": round(
                range_low, self.config.price_precision
            ),
            "equilibrium": round(
                equilibrium, self.config.price_precision
            ),
            "range_position": round(position, 6),
            "classification": classification,
            "directional_score": directional_score,
        }

    def analyze(
        self,
        current_price: float,
        ranges: Mapping[str, Mapping[str, float]],
        preferred_bias: Optional[str] = None,
    ) -> pd.DataFrame:

        current_price = self._validate_number(
            current_price,
            "current_price",
        )

        if current_price <= 0:
            raise ValueError("current_price must be positive")

        if not isinstance(ranges, Mapping):
            raise ValueError("ranges must be a timeframe mapping")

        if preferred_bias not in (None, "bullish", "bearish"):
            raise ValueError(
                "preferred_bias must be bullish, bearish, or None"
            )

        missing = [
            timeframe
            for timeframe in self.REQUIRED_TIMEFRAMES
            if timeframe not in ranges
        ]

        if missing:
            raise ValueError(
                f"Missing timeframe ranges: {missing}"
            )

        records = []

        for timeframe in self.REQUIRED_TIMEFRAMES:
            timeframe_range = ranges[timeframe]

            if not isinstance(timeframe_range, Mapping):
                raise ValueError(
                    f"{timeframe} range must be a mapping"
                )

            if "range_high" not in timeframe_range:
                raise ValueError(
                    f"{timeframe} is missing range_high"
                )

            if "range_low" not in timeframe_range:
                raise ValueError(
                    f"{timeframe} is missing range_low"
                )

            range_high = self._validate_number(
                timeframe_range["range_high"],
                f"{timeframe}.range_high",
            )

            range_low = self._validate_number(
                timeframe_range["range_low"],
                f"{timeframe}.range_low",
            )

            if range_high <= 0 or range_low <= 0:
                raise ValueError(
                    f"{timeframe} range prices must be positive"
                )

            classification = self._classify(
                current_price,
                range_high,
                range_low,
            )

            records.append({
                "timeframe": timeframe,
                **classification,
                "weight": float(
                    self.config.timeframe_weights[timeframe]
                ),
            })

        frame = pd.DataFrame(records)

        total_weight = float(frame["weight"].sum())

        bullish_weight = float(
            frame.loc[
                frame["classification"] == "discount",
                "weight",
            ].sum()
        )

        bearish_weight = float(
            frame.loc[
                frame["classification"] == "premium",
                "weight",
            ].sum()
        )

        neutral_weight = total_weight - (
            bullish_weight + bearish_weight
        )

        bullish_score = bullish_weight / total_weight
        bearish_score = bearish_weight / total_weight
        neutral_score = neutral_weight / total_weight

        bullish_timeframes = frame.loc[
            frame["classification"] == "discount",
            "timeframe",
        ].tolist()

        bearish_timeframes = frame.loc[
            frame["classification"] == "premium",
            "timeframe",
        ].tolist()

        required_rows = frame[
            frame["timeframe"].isin(
                self.config.required_timeframes
            )
        ]

        required_bullish = bool(
            (required_rows["classification"] == "discount").all()
        )

        required_bearish = bool(
            (required_rows["classification"] == "premium").all()
        )

        timeframe_conflict = bool(
            bullish_weight > 0 and bearish_weight > 0
        )

        if (
            bullish_score >= self.config.minimum_alignment_score
            and required_bullish
        ):
            overall_alignment = "bullish"

        elif (
            bearish_score >= self.config.minimum_alignment_score
            and required_bearish
        ):
            overall_alignment = "bearish"

        else:
            overall_alignment = "mixed"

        if preferred_bias is None:
            preferred_bias_aligned = None

        elif preferred_bias == "bullish":
            preferred_bias_aligned = (
                overall_alignment == "bullish"
            )

        else:
            preferred_bias_aligned = (
                overall_alignment == "bearish"
            )

        frame["bullish_alignment_score"] = round(
            bullish_score, 6
        )

        frame["bearish_alignment_score"] = round(
            bearish_score, 6
        )

        frame["neutral_alignment_score"] = round(
            neutral_score, 6
        )

        frame["overall_alignment"] = overall_alignment
        frame["timeframe_conflict"] = timeframe_conflict
        frame["preferred_bias"] = preferred_bias
        frame["preferred_bias_aligned"] = preferred_bias_aligned

        frame = frame[self.OUTPUT_COLUMNS]

        frame.attrs["summary"] = {
            "current_price": current_price,
            "overall_alignment": overall_alignment,
            "bullish_alignment_score": round(
                bullish_score, 6
            ),
            "bearish_alignment_score": round(
                bearish_score, 6
            ),
            "neutral_alignment_score": round(
                neutral_score, 6
            ),
            "timeframe_conflict": timeframe_conflict,
            "bullish_timeframes": bullish_timeframes,
            "bearish_timeframes": bearish_timeframes,
            "required_timeframes": list(
                self.config.required_timeframes
            ),
            "preferred_bias": preferred_bias,
            "preferred_bias_aligned": preferred_bias_aligned,
        }

        return frame

    def run(
        self,
        current_price: float,
        ranges: Mapping[str, Mapping[str, float]],
        preferred_bias: Optional[str] = None,
    ) -> pd.DataFrame:

        return self.analyze(
            current_price=current_price,
            ranges=ranges,
            preferred_bias=preferred_bias,
        )
