
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from numbers import Real

import pandas as pd


@dataclass
class LiquidityTargetPrioritizationConfig:
    timeframe_weights: dict[str, float] = field(
        default_factory=lambda: {
            "D1": 4.0,
            "H4": 3.0,
            "H1": 2.0,
            "M15": 1.0,
        }
    )
    liquidity_type_weights: dict[str, float] = field(
        default_factory=lambda: {
            "equal_highs": 1.0,
            "swing_highs": 0.9,
            "equal_lows": 1.0,
            "swing_lows": 0.9,
        }
    )
    max_distance_percent: float = 5.0
    distance_weight: float = 0.40
    timeframe_weight: float = 0.30
    liquidity_type_weight: float = 0.20
    strength_weight: float = 0.10


class LiquidityTargetPrioritizationEngine:
    REQUIRED_FIELDS = {
        "price",
        "direction",
        "timeframe",
        "liquidity_type",
        "strength",
    }

    VALID_DIRECTIONS = {"bullish", "bearish"}

    def __init__(
        self,
        config: LiquidityTargetPrioritizationConfig | None = None,
    ):
        self.config = config or LiquidityTargetPrioritizationConfig()
        self._validate_config()

    def _validate_config(self) -> None:
        config = self.config

        if not isinstance(config.timeframe_weights, dict):
            raise TypeError("timeframe_weights must be a dictionary.")

        if not config.timeframe_weights:
            raise ValueError("timeframe_weights cannot be empty.")

        for timeframe, weight in config.timeframe_weights.items():
            if not isinstance(timeframe, str) or not timeframe:
                raise ValueError("Timeframe names must be non-empty strings.")

            if (
                isinstance(weight, bool)
                or not isinstance(weight, Real)
                or not isfinite(float(weight))
                or weight <= 0
            ):
                raise ValueError(
                    f"Timeframe weight for {timeframe} must be positive and finite."
                )

        if not isinstance(config.liquidity_type_weights, dict):
            raise TypeError("liquidity_type_weights must be a dictionary.")

        if not config.liquidity_type_weights:
            raise ValueError("liquidity_type_weights cannot be empty.")

        for liquidity_type, weight in config.liquidity_type_weights.items():
            if not isinstance(liquidity_type, str) or not liquidity_type:
                raise ValueError("Liquidity type names must be non-empty strings.")

            if (
                isinstance(weight, bool)
                or not isinstance(weight, Real)
                or not isfinite(float(weight))
                or weight <= 0
            ):
                raise ValueError(
                    f"Liquidity type weight for {liquidity_type} "
                    "must be positive and finite."
                )

        if (
            isinstance(config.max_distance_percent, bool)
            or not isinstance(config.max_distance_percent, Real)
            or not isfinite(float(config.max_distance_percent))
            or config.max_distance_percent <= 0
        ):
            raise ValueError("max_distance_percent must be positive and finite.")

        component_weights = (
            config.distance_weight,
            config.timeframe_weight,
            config.liquidity_type_weight,
            config.strength_weight,
        )

        for weight in component_weights:
            if (
                isinstance(weight, bool)
                or not isinstance(weight, Real)
                or not isfinite(float(weight))
                or weight < 0
            ):
                raise ValueError(
                    "Scoring component weights must be finite and non-negative."
                )

        if not abs(sum(component_weights) - 1.0) <= 1e-9:
            raise ValueError("Scoring component weights must sum to 1.0.")

    @staticmethod
    def _validate_price(current_price: Real) -> float:
        if (
            isinstance(current_price, bool)
            or not isinstance(current_price, Real)
            or not isfinite(float(current_price))
            or current_price <= 0
        ):
            raise ValueError("current_price must be a positive finite number.")

        return float(current_price)

    def _validate_target(
        self,
        target: dict,
        current_price: float,
        index: int,
    ) -> dict:
        if not isinstance(target, dict):
            raise TypeError(f"Target at index {index} must be a dictionary.")

        missing = self.REQUIRED_FIELDS - set(target)

        if missing:
            raise ValueError(
                f"Target at index {index} is missing fields: {sorted(missing)}"
            )

        price = target["price"]
        strength = target["strength"]
        direction = target["direction"]
        timeframe = target["timeframe"]
        liquidity_type = target["liquidity_type"]

        for field_name, value in (
            ("price", price),
            ("strength", strength),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(float(value))
            ):
                raise ValueError(
                    f"Target {index} field {field_name} must be finite and numeric."
                )

        price = float(price)
        strength = float(strength)

        if price <= 0:
            raise ValueError(f"Target {index} price must be positive.")

        if not 0 <= strength <= 100:
            raise ValueError(
                f"Target {index} strength must be between 0 and 100."
            )

        if direction not in self.VALID_DIRECTIONS:
            raise ValueError(
                f"Target {index} direction must be bullish or bearish."
            )

        if timeframe not in self.config.timeframe_weights:
            raise ValueError(
                f"Target {index} has unconfigured timeframe: {timeframe}"
            )

        if liquidity_type not in self.config.liquidity_type_weights:
            raise ValueError(
                f"Target {index} has unconfigured liquidity type: "
                f"{liquidity_type}"
            )

        if direction == "bullish" and price <= current_price:
            raise ValueError(
                f"Bullish target {index} must be above current_price."
            )

        if direction == "bearish" and price >= current_price:
            raise ValueError(
                f"Bearish target {index} must be below current_price."
            )

        return {
            "price": price,
            "direction": direction,
            "timeframe": timeframe,
            "liquidity_type": liquidity_type,
            "strength": strength,
        }

    def _score_target(
        self,
        target: dict,
        current_price: float,
    ) -> dict:
        distance_percent = (
            abs(target["price"] - current_price) / current_price * 100
        )

        distance_score = max(
            0.0,
            100.0
            * (
                1.0
                - distance_percent / self.config.max_distance_percent
            ),
        )

        timeframe_values = list(self.config.timeframe_weights.values())
        max_timeframe_weight = max(timeframe_values)

        timeframe_score = (
            self.config.timeframe_weights[target["timeframe"]]
            / max_timeframe_weight
            * 100
        )

        type_values = list(self.config.liquidity_type_weights.values())
        max_type_weight = max(type_values)

        type_score = (
            self.config.liquidity_type_weights[target["liquidity_type"]]
            / max_type_weight
            * 100
        )

        strength_score = target["strength"]

        priority_score = (
            distance_score * self.config.distance_weight
            + timeframe_score * self.config.timeframe_weight
            + type_score * self.config.liquidity_type_weight
            + strength_score * self.config.strength_weight
        )

        return {
            **target,
            "distance_percent": distance_percent,
            "distance_score": distance_score,
            "timeframe_score": timeframe_score,
            "liquidity_type_score": type_score,
            "strength_score": strength_score,
            "priority_score": priority_score,
        }

    def analyze(
        self,
        current_price: Real,
        targets: list[dict],
    ) -> pd.DataFrame:
        current_price = self._validate_price(current_price)

        if not isinstance(targets, list):
            raise TypeError("targets must be a list of dictionaries.")

        if not targets:
            raise ValueError("targets cannot be empty.")

        scored_targets = []

        for index, target in enumerate(targets):
            validated = self._validate_target(
                target,
                current_price,
                index,
            )

            scored_targets.append(
                self._score_target(validated, current_price)
            )

        bullish_targets = sorted(
            (
                target
                for target in scored_targets
                if target["direction"] == "bullish"
            ),
            key=lambda target: (
                -target["priority_score"],
                target["distance_percent"],
                -target["strength"],
            ),
        )

        bearish_targets = sorted(
            (
                target
                for target in scored_targets
                if target["direction"] == "bearish"
            ),
            key=lambda target: (
                -target["priority_score"],
                target["distance_percent"],
                -target["strength"],
            ),
        )

        ranked_targets = sorted(
            scored_targets,
            key=lambda target: (
                -target["priority_score"],
                target["distance_percent"],
                -target["strength"],
            ),
        )

        top_bullish = bullish_targets[0] if bullish_targets else None
        top_bearish = bearish_targets[0] if bearish_targets else None

        bullish_score = (
            top_bullish["priority_score"] if top_bullish else 0.0
        )

        bearish_score = (
            top_bearish["priority_score"] if top_bearish else 0.0
        )

        if top_bullish is None and top_bearish is None:
            preferred_direction = "neutral"
        elif top_bearish is None:
            preferred_direction = "bullish"
        elif top_bullish is None:
            preferred_direction = "bearish"
        elif abs(bullish_score - bearish_score) <= 1e-9:
            preferred_direction = "conflicting"
        elif bullish_score > bearish_score:
            preferred_direction = "bullish"
        else:
            preferred_direction = "bearish"

        output = []

        for rank, target in enumerate(ranked_targets, start=1):
            output.append({
                **target,
                "rank": rank,
                "is_highest_priority": rank == 1,
            })

        result = pd.DataFrame(output)

        result.attrs["current_price"] = current_price
        result.attrs["bullish_target_count"] = len(bullish_targets)
        result.attrs["bearish_target_count"] = len(bearish_targets)
        result.attrs["top_bullish_target"] = top_bullish
        result.attrs["top_bearish_target"] = top_bearish
        result.attrs["bullish_priority_score"] = bullish_score
        result.attrs["bearish_priority_score"] = bearish_score
        result.attrs["preferred_direction"] = preferred_direction

        return result

    def run(
        self,
        current_price: Real,
        targets: list[dict],
    ) -> pd.DataFrame:
        return self.analyze(current_price, targets)
