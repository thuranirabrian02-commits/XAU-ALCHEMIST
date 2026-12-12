
from dataclasses import dataclass, field
from math import isclose, isfinite
from typing import Dict, Mapping, Optional

import pandas as pd


@dataclass
class SessionRangeLiquidityContextConfig:
    session_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "Asia": 1.0,
            "London": 2.0,
            "New_York": 3.0,
        }
    )

    required_sessions: tuple = ("Asia", "London", "New_York")
    proximity_threshold_pct: float = 0.15
    price_precision: int = 8


class SessionRangeLiquidityContextEngine:
    SESSION_ORDER = ("Asia", "London", "New_York")

    OUTPUT_COLUMNS = [
        "session",
        "range_high",
        "range_low",
        "range_midpoint",
        "range_position",
        "context",
        "distance_to_high_pct",
        "distance_to_low_pct",
        "near_session_high",
        "near_session_low",
        "nearest_boundary",
        "nearest_boundary_price",
        "nearest_boundary_side",
        "weight",
        "is_active_session",
    ]

    def __init__(
        self,
        config: Optional[SessionRangeLiquidityContextConfig] = None,
    ):
        self.config = config or SessionRangeLiquidityContextConfig()
        self._validate_config()

    def _validate_config(self):
        if not isinstance(self.config.session_weights, Mapping):
            raise ValueError("session_weights must be a mapping")

        for session in self.SESSION_ORDER:
            weight = self.config.session_weights.get(session)

            if (
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not isfinite(weight)
                or weight <= 0
            ):
                raise ValueError(
                    f"Weight for {session} must be a positive finite number"
                )

        required = self.config.required_sessions

        if not isinstance(required, tuple) or not required:
            raise ValueError(
                "required_sessions must be a non-empty tuple"
            )

        if len(set(required)) != len(required):
            raise ValueError(
                "required_sessions cannot contain duplicates"
            )

        if not set(required).issubset(self.SESSION_ORDER):
            raise ValueError("Unknown required session")

        threshold = self.config.proximity_threshold_pct

        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not isfinite(threshold)
            or not 0 <= threshold <= 100
        ):
            raise ValueError(
                "proximity_threshold_pct must be between 0 and 100"
            )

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

    def _analyze_session(
        self,
        current_price,
        session,
        session_range,
        active_session,
    ):
        if not isinstance(session_range, Mapping):
            raise ValueError(
                f"{session} range must be a mapping"
            )

        if "range_high" not in session_range:
            raise ValueError(
                f"{session} is missing range_high"
            )

        if "range_low" not in session_range:
            raise ValueError(
                f"{session} is missing range_low"
            )

        range_high = self._validate_number(
            session_range["range_high"],
            f"{session}.range_high",
        )

        range_low = self._validate_number(
            session_range["range_low"],
            f"{session}.range_low",
        )

        if range_high <= 0 or range_low <= 0:
            raise ValueError(
                f"{session} range prices must be positive"
            )

        if range_high <= range_low:
            raise ValueError(
                f"{session} range_high must be greater than range_low"
            )

        range_size = range_high - range_low
        midpoint = (range_high + range_low) / 2

        position = (
            current_price - range_low
        ) / range_size

        if current_price > range_high:
            context = "above_range"
        elif current_price < range_low:
            context = "below_range"
        else:
            context = "inside_range"

        distance_high = (
            abs(range_high - current_price) / current_price
        ) * 100

        distance_low = (
            abs(current_price - range_low) / current_price
        ) * 100

        threshold = self.config.proximity_threshold_pct

        near_high = distance_high <= threshold
        near_low = distance_low <= threshold

        if distance_high < distance_low:
            nearest_boundary = "high"
            nearest_boundary_price = range_high
            nearest_boundary_side = "buy_side"

        elif distance_low < distance_high:
            nearest_boundary = "low"
            nearest_boundary_price = range_low
            nearest_boundary_side = "sell_side"

        else:
            nearest_boundary = "equidistant"
            nearest_boundary_price = None
            nearest_boundary_side = "equidistant"

        precision = self.config.price_precision

        return {
            "session": session,
            "range_high": round(range_high, precision),
            "range_low": round(range_low, precision),
            "range_midpoint": round(midpoint, precision),
            "range_position": round(position, 6),
            "context": context,
            "distance_to_high_pct": round(distance_high, 6),
            "distance_to_low_pct": round(distance_low, 6),
            "near_session_high": near_high,
            "near_session_low": near_low,
            "nearest_boundary": nearest_boundary,
            "nearest_boundary_price": (
                round(nearest_boundary_price, precision)
                if nearest_boundary_price is not None
                else None
            ),
            "nearest_boundary_side": nearest_boundary_side,
            "weight": float(self.config.session_weights[session]),
            "is_active_session": session == active_session,
        }

    def analyze(
        self,
        current_price: float,
        session_ranges: Mapping[str, Mapping[str, float]],
        active_session: Optional[str] = None,
    ) -> pd.DataFrame:

        current_price = self._validate_number(
            current_price,
            "current_price",
        )

        if current_price <= 0:
            raise ValueError("current_price must be positive")

        if not isinstance(session_ranges, Mapping):
            raise ValueError(
                "session_ranges must be a session mapping"
            )

        if active_session not in (None, *self.SESSION_ORDER):
            raise ValueError(
                "active_session must be Asia, London, New_York, or None"
            )

        unknown_sessions = (
            set(session_ranges) - set(self.SESSION_ORDER)
        )

        if unknown_sessions:
            raise ValueError(
                f"Unknown sessions: {sorted(unknown_sessions)}"
            )

        missing = [
            session
            for session in self.config.required_sessions
            if session not in session_ranges
        ]

        if missing:
            raise ValueError(
                f"Missing session ranges: {missing}"
            )

        records = []

        for session in self.SESSION_ORDER:
            if session not in session_ranges:
                continue

            records.append(
                self._analyze_session(
                    current_price=current_price,
                    session=session,
                    session_range=session_ranges[session],
                    active_session=active_session,
                )
            )

        frame = pd.DataFrame(records)

        liquidity_levels = []

        for session in self.SESSION_ORDER:
            if session not in session_ranges:
                continue

            row = frame[frame["session"] == session].iloc[0]

            liquidity_levels.append({
                "pool": f"{session}_high",
                "side": "buy_side",
                "price": float(row["range_high"]),
                "distance_pct": (
                    abs(float(row["range_high"]) - current_price)
                    / current_price
                ) * 100,
            })

            liquidity_levels.append({
                "pool": f"{session}_low",
                "side": "sell_side",
                "price": float(row["range_low"]),
                "distance_pct": (
                    abs(current_price - float(row["range_low"]))
                    / current_price
                ) * 100,
            })

        nearest_distance = min(
            item["distance_pct"] for item in liquidity_levels
        )

        nearest_levels = [
            item
            for item in liquidity_levels
            if isclose(
                item["distance_pct"],
                nearest_distance,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        ]

        if len(nearest_levels) == 1:
            nearest = nearest_levels[0]
            nearest_pool = nearest["pool"]
            nearest_side = nearest["side"]
            nearest_price = round(
                nearest["price"],
                self.config.price_precision,
            )
        else:
            nearest_pool = "equidistant"
            nearest_side = "equidistant"
            nearest_price = None

        above_sessions = frame.loc[
            frame["context"] == "above_range",
            "session",
        ].tolist()

        below_sessions = frame.loc[
            frame["context"] == "below_range",
            "session",
        ].tolist()

        inside_sessions = frame.loc[
            frame["context"] == "inside_range",
            "session",
        ].tolist()

        buy_side_levels = [
            item["pool"]
            for item in liquidity_levels
            if item["side"] == "buy_side"
        ]

        sell_side_levels = [
            item["pool"]
            for item in liquidity_levels
            if item["side"] == "sell_side"
        ]

        frame = frame[self.OUTPUT_COLUMNS]

        frame.attrs["summary"] = {
            "current_price": current_price,
            "active_session": active_session,
            "session_count": len(frame),
            "above_range_sessions": above_sessions,
            "below_range_sessions": below_sessions,
            "inside_range_sessions": inside_sessions,
            "buy_side_liquidity_levels": buy_side_levels,
            "sell_side_liquidity_levels": sell_side_levels,
            "nearest_liquidity_pool": nearest_pool,
            "nearest_liquidity_side": nearest_side,
            "nearest_liquidity_price": nearest_price,
            "distance_to_nearest_liquidity_pct": round(
                nearest_distance, 6
            ),
            "near_liquidity": (
                nearest_distance
                <= self.config.proximity_threshold_pct
            ),
            "liquidity_level_count": len(liquidity_levels),
        }

        return frame

    def run(
        self,
        current_price: float,
        session_ranges: Mapping[str, Mapping[str, float]],
        active_session: Optional[str] = None,
    ) -> pd.DataFrame:

        return self.analyze(
            current_price=current_price,
            session_ranges=session_ranges,
            active_session=active_session,
        )
