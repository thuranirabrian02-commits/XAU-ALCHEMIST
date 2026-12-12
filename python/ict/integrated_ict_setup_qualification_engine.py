
from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import pandas as pd


@dataclass
class IntegratedICTSetupQualificationConfig:
    bullish_weights: Dict[str, int] = field(default_factory=lambda: {
        "bullish_structure": 15,
        "bullish_liquidity": 15,
        "bullish_displacement": 15,
        "bullish_fvg": 10,
        "bullish_mss": 15,
        "bullish_mtf_alignment": 15,
        "bullish_premium_discount": 15,
    })

    bearish_weights: Dict[str, int] = field(default_factory=lambda: {
        "bearish_structure": 15,
        "bearish_liquidity": 15,
        "bearish_displacement": 15,
        "bearish_fvg": 10,
        "bearish_mss": 15,
        "bearish_mtf_alignment": 15,
        "bearish_premium_discount": 15,
    })

    qualification_score: int = 70
    minimum_confirmations: int = 3
    directional_difference: int = 10
    conflict_score: int = 40

    require_volatility_acceptable: bool = True
    block_on_news: bool = True

    def __post_init__(self):
        for name in (
            "qualification_score",
            "minimum_confirmations",
            "directional_difference",
            "conflict_score",
        ):
            value = getattr(self, name)

            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer.")

            if value < 0:
                raise ValueError(f"{name} cannot be negative.")

        if self.qualification_score > 100:
            raise ValueError("qualification_score cannot exceed 100.")

        if self.minimum_confirmations < 1:
            raise ValueError("minimum_confirmations must be at least 1.")

        for mapping_name, mapping in (
            ("bullish_weights", self.bullish_weights),
            ("bearish_weights", self.bearish_weights),
        ):
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError(
                    f"{mapping_name} must be a non-empty dictionary."
                )

            for column, weight in mapping.items():
                if not isinstance(column, str) or not column.strip():
                    raise ValueError(
                        f"{mapping_name} contains an invalid column name."
                    )

                if (
                    not isinstance(weight, int)
                    or isinstance(weight, bool)
                    or weight < 0
                ):
                    raise ValueError(
                        f"Weights in {mapping_name} must be "
                        "non-negative integers."
                    )

            if sum(mapping.values()) <= 0:
                raise ValueError(
                    f"{mapping_name} must have a total weight greater than zero."
                )

        overlap = set(self.bullish_weights).intersection(
            self.bearish_weights
        )

        if overlap:
            raise ValueError(
                f"Bullish and bearish signal columns overlap: {sorted(overlap)}"
            )


class IntegratedICTSetupQualificationEngine:
    OUTPUT_COLUMNS = [
        "bullish_setup_score",
        "bearish_setup_score",
        "bullish_confirmation_count",
        "bearish_confirmation_count",
        "setup_direction",
        "setup_conflict",
        "news_filter_passed",
        "volatility_filter_passed",
        "setup_qualification",
        "setup_qualification_reasons",
    ]

    def __init__(
        self,
        config=None,
    ):
        self.config = (
            config or IntegratedICTSetupQualificationConfig()
        )

    @staticmethod
    def _validate_boolean_column(frame, column):
        values = frame[column]

        if values.isna().any():
            raise ValueError(
                f"Signal column '{column}' contains missing values."
            )

        valid = values.map(
            lambda value: isinstance(value, (bool, np.bool_))
            or (
                isinstance(value, (int, float, np.integer, np.floating))
                and not isinstance(value, (bool, np.bool_))
                and value in (0, 1)
            )
        )

        if not valid.all():
            raise ValueError(
                f"Signal column '{column}' must contain only "
                "boolean or 0/1 values."
            )

        return values.astype(bool)

    def _score_direction(self, frame, weights):
        total_weight = sum(weights.values())

        score = pd.Series(0.0, index=frame.index)
        count = pd.Series(0, index=frame.index, dtype="int64")

        for column, weight in weights.items():
            active = self._validate_boolean_column(frame, column)

            score += active.astype(float) * weight
            count += active.astype("int64")

        normalized = (score / total_weight * 100).round(2)

        return normalized, count

    def analyze(self, signals):
        if not isinstance(signals, pd.DataFrame):
            raise TypeError("signals must be a pandas DataFrame.")

        if signals.empty:
            raise ValueError("signals cannot be empty.")

        required = (
            set(self.config.bullish_weights)
            | set(self.config.bearish_weights)
            | {"news_blocked", "volatility_acceptable"}
        )

        missing = required.difference(signals.columns)

        if missing:
            raise ValueError(
                f"Missing required input columns: {sorted(missing)}"
            )

        frame = signals.copy()

        bullish_score, bullish_count = self._score_direction(
            frame,
            self.config.bullish_weights,
        )

        bearish_score, bearish_count = self._score_direction(
            frame,
            self.config.bearish_weights,
        )

        news_blocked = self._validate_boolean_column(
            frame,
            "news_blocked",
        )

        volatility_acceptable = self._validate_boolean_column(
            frame,
            "volatility_acceptable",
        )

        if self.config.block_on_news:
            news_passed = ~news_blocked
        else:
            news_passed = pd.Series(True, index=frame.index)

        if self.config.require_volatility_acceptable:
            volatility_passed = volatility_acceptable
        else:
            volatility_passed = pd.Series(True, index=frame.index)

        directions = []
        conflicts = []
        qualifications = []
        reasons_list = []

        for position in range(len(frame)):
            bull = float(bullish_score.iloc[position])
            bear = float(bearish_score.iloc[position])

            bull_count = int(bullish_count.iloc[position])
            bear_count = int(bearish_count.iloc[position])

            news_ok = bool(news_passed.iloc[position])
            volatility_ok = bool(volatility_passed.iloc[position])

            conflict = (
                bull >= self.config.conflict_score
                and bear >= self.config.conflict_score
            )

            if bull - bear >= self.config.directional_difference:
                direction = "BULLISH"
            elif bear - bull >= self.config.directional_difference:
                direction = "BEARISH"
            else:
                direction = "NEUTRAL"

            reasons = []

            if direction == "NEUTRAL":
                reasons.append(
                    "No sufficiently clear directional bias."
                )

            if conflict:
                reasons.append(
                    "Conflicting bullish and bearish confirmations."
                )

            if direction == "BULLISH":
                selected_score = bull
                selected_count = bull_count
            elif direction == "BEARISH":
                selected_score = bear
                selected_count = bear_count
            else:
                selected_score = max(bull, bear)
                selected_count = max(bull_count, bear_count)

            if selected_score < self.config.qualification_score:
                reasons.append(
                    "Confluence score below qualification threshold."
                )

            if selected_count < self.config.minimum_confirmations:
                reasons.append(
                    "Insufficient directional confirmations."
                )

            if not news_ok:
                reasons.append(
                    "High-impact news filter blocked the setup."
                )

            if not volatility_ok:
                reasons.append(
                    "Volatility filter did not pass."
                )

            qualified = (
                direction != "NEUTRAL"
                and not conflict
                and selected_score >= self.config.qualification_score
                and selected_count >= self.config.minimum_confirmations
                and news_ok
                and volatility_ok
            )

            if qualified:
                qualification = "QUALIFIED"
                reasons = [
                    "All configured qualification conditions passed."
                ]

            elif (
                direction != "NEUTRAL"
                and not conflict
                and news_ok
                and volatility_ok
                and selected_score > 0
            ):
                qualification = "WATCHLIST"

            else:
                qualification = "REJECTED"

            directions.append(direction)
            conflicts.append(bool(conflict))
            qualifications.append(qualification)
            reasons_list.append(" ".join(reasons))

        frame["bullish_setup_score"] = bullish_score
        frame["bearish_setup_score"] = bearish_score
        frame["bullish_confirmation_count"] = bullish_count
        frame["bearish_confirmation_count"] = bearish_count
        frame["setup_direction"] = directions
        frame["setup_conflict"] = conflicts
        frame["news_filter_passed"] = news_passed.astype(bool)
        frame["volatility_filter_passed"] = (
            volatility_passed.astype(bool)
        )
        frame["setup_qualification"] = qualifications
        frame["setup_qualification_reasons"] = reasons_list

        frame.attrs["summary"] = {
            "observations": len(frame),
            "qualified_setups": qualifications.count("QUALIFIED"),
            "watchlist_setups": qualifications.count("WATCHLIST"),
            "rejected_setups": qualifications.count("REJECTED"),
            "bullish_setups": directions.count("BULLISH"),
            "bearish_setups": directions.count("BEARISH"),
            "neutral_setups": directions.count("NEUTRAL"),
            "conflicting_setups": sum(conflicts),
            "qualification_score_threshold": (
                self.config.qualification_score
            ),
            "minimum_confirmations": (
                self.config.minimum_confirmations
            ),
        }

        return frame

    def run(self, signals):
        return self.analyze(signals)
