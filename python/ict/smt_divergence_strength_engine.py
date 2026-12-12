
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .smt_engine import SMTEngine
from .multi_symbol_smt_confluence_engine import (
    MultiSymbolSMTConfluenceEngine,
    MultiSymbolSMTConfluenceConfig,
)


@dataclass
class SMTStrengthConfig:
    max_signal_age: int = 10
    max_pivot_distance: int = 10
    magnitude_weight: float = 0.60
    alignment_weight: float = 0.25
    recency_weight: float = 0.15
    multi_symbol_weight: float = 0.30
    min_comparisons: int = 2
    min_confirmations: int = 2

    def __post_init__(self):
        for name in (
            "max_signal_age",
            "max_pivot_distance",
            "min_comparisons",
            "min_confirmations",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

        if self.max_signal_age < 0:
            raise ValueError("max_signal_age cannot be negative.")

        if self.max_pivot_distance < 0:
            raise ValueError("max_pivot_distance cannot be negative.")

        if self.min_comparisons < 1 or self.min_confirmations < 1:
            raise ValueError("Comparison and confirmation minimums must be positive.")

        weights = (
            self.magnitude_weight,
            self.alignment_weight,
            self.recency_weight,
        )

        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            for value in weights
        ):
            raise ValueError("Technical weights must be finite and non-negative.")

        if not math.isclose(sum(weights), 1.0, abs_tol=1e-9):
            raise ValueError("Technical weights must sum to 1.")

        if (
            isinstance(self.multi_symbol_weight, bool)
            or not isinstance(self.multi_symbol_weight, (int, float))
            or not math.isfinite(self.multi_symbol_weight)
            or not 0 <= self.multi_symbol_weight <= 1
        ):
            raise ValueError("multi_symbol_weight must be between 0 and 1.")


class SMTDivergenceStrengthEngine:
    OUTPUT_COLUMNS = (
        "bullish_smt_technical_score",
        "bearish_smt_technical_score",
        "bullish_smt_multi_symbol_score",
        "bearish_smt_multi_symbol_score",
        "bullish_smt_strength_score",
        "bearish_smt_strength_score",
        "smt_strength_direction",
        "smt_strength_classification",
        "smt_strength_age",
    )

    def __init__(
        self,
        config: SMTStrengthConfig | None = None,
        smt_engine: SMTEngine | None = None,
        confluence_engine: MultiSymbolSMTConfluenceEngine | None = None,
    ):
        self.config = config or SMTStrengthConfig()
        self.smt_engine = smt_engine or SMTEngine()
        self.confluence_engine = confluence_engine

    @staticmethod
    def _validate_comparisons(comparisons):
        if not isinstance(comparisons, dict):
            raise TypeError("comparisons must be a dictionary.")

        for symbol, data in comparisons.items():
            if not isinstance(symbol, str) or not symbol.strip():
                raise ValueError("Comparison symbols must be non-empty strings.")

            if not isinstance(data, pd.DataFrame):
                raise TypeError(f"{symbol} must be a DataFrame.")

    @staticmethod
    def _movement(previous, current):
        if previous == 0:
            return None
        return ((current - previous) / abs(previous)) * 100.0

    def _technical_score(self, primary, comparison, direction):
        if direction == "bullish":
            primary_pivots = self.smt_engine._find_confirmed_pivots(
                primary
            )[1]
            comparison_pivots = self.smt_engine._find_confirmed_pivots(
                comparison
            )[1]
        else:
            primary_pivots = self.smt_engine._find_confirmed_pivots(
                primary
            )[0]
            comparison_pivots = self.smt_engine._find_confirmed_pivots(
                comparison
            )[0]

        if len(primary_pivots) < 2 or len(comparison_pivots) < 2:
            return 0.0, 0.0

        p_previous, p_current = primary_pivots[-2:]
        c_previous, c_current = comparison_pivots[-2:]

        if (
            abs(p_previous["index"] - c_previous["index"])
            > self.config.max_pivot_distance
            or abs(p_current["index"] - c_current["index"])
            > self.config.max_pivot_distance
        ):
            return 0.0, 0.0

        p_move = self._movement(
            p_previous["price"], p_current["price"]
        )
        c_move = self._movement(
            c_previous["price"], c_current["price"]
        )

        if p_move is None or c_move is None:
            return 0.0, 0.0

        divergence = abs(p_move - c_move)
        denominator = abs(p_move) + abs(c_move)

        if denominator == 0:
            magnitude_score = 0.0
        else:
            magnitude_score = min(
                100.0,
                (divergence / denominator) * 100.0,
            )

        alignment_distance = (
            abs(p_previous["index"] - c_previous["index"])
            + abs(p_current["index"] - c_current["index"])
        ) / 2.0

        alignment_score = max(
            0.0,
            100.0 * (
                1.0 - alignment_distance /
                (self.config.max_pivot_distance + 1.0)
            ),
        )

        technical_score = (
            magnitude_score * self.config.magnitude_weight
            + alignment_score * self.config.alignment_weight
            + 100.0 * self.config.recency_weight
        )

        return min(100.0, technical_score), magnitude_score

    @staticmethod
    def _classify(score):
        if score >= 80:
            return "very_strong"
        if score >= 60:
            return "strong"
        if score >= 40:
            return "moderate"
        if score > 0:
            return "weak"
        return "none"

    def run(
        self,
        primary: pd.DataFrame,
        comparisons: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        self._validate_comparisons(comparisons)

        if not comparisons:
            raise ValueError("At least one comparison instrument is required.")

        results = {}
        for symbol, comparison in comparisons.items():
            results[symbol] = self.smt_engine.detect_smt(
                primary, comparison
            )

        bullish_multi = np.zeros(len(primary), dtype=float)
        bearish_multi = np.zeros(len(primary), dtype=float)

        if len(comparisons) >= self.config.min_comparisons:
            confluence_config = MultiSymbolSMTConfluenceConfig(
                min_comparisons=self.config.min_comparisons,
                min_confirmations=self.config.min_confirmations,
            )

            engine = self.confluence_engine or MultiSymbolSMTConfluenceEngine(
                config=confluence_config
            )

            confluence = engine.run(primary, comparisons)

            bullish_multi = (
                confluence["bullish_smt_confluence_ratio"]
                .to_numpy(dtype=float) * 100.0
            )
            bearish_multi = (
                confluence["bearish_smt_confluence_ratio"]
                .to_numpy(dtype=float) * 100.0
            )

        bullish_events = np.zeros(len(primary), dtype=bool)
        bearish_events = np.zeros(len(primary), dtype=bool)

        for result in results.values():
            bullish_events |= result["bullish_smt"].to_numpy(dtype=bool)
            bearish_events |= result["bearish_smt"].to_numpy(dtype=bool)

        output = primary.copy()

        columns = {
            name: np.zeros(len(primary), dtype=float)
            for name in (
                "bullish_smt_technical_score",
                "bearish_smt_technical_score",
                "bullish_smt_multi_symbol_score",
                "bearish_smt_multi_symbol_score",
                "bullish_smt_strength_score",
                "bearish_smt_strength_score",
            )
        }

        direction_values = np.full(len(primary), "neutral", dtype=object)
        classification_values = np.full(len(primary), "none", dtype=object)
        age_values = np.full(len(primary), -1, dtype=int)

        active = {
            "bullish": None,
            "bearish": None,
        }

        for i in range(len(primary)):
            for direction, events, multi_scores in (
                ("bullish", bullish_events, bullish_multi),
                ("bearish", bearish_events, bearish_multi),
            ):
                if events[i]:
                    technical_scores = []

                    for symbol, result in results.items():
                        signal_column = f"{direction}_smt"

                        if bool(result.iloc[i][signal_column]):
                            score, _ = self._technical_score(
                                primary, comparisons[symbol], direction
                            )
                            technical_scores.append(score)

                    technical = (
                        max(technical_scores) if technical_scores else 0.0
                    )

                    multi = float(multi_scores[i])

                    if len(comparisons) >= self.config.min_comparisons:
                        combined = (
                            technical * (1.0 - self.config.multi_symbol_weight)
                            + multi * self.config.multi_symbol_weight
                        )
                    else:
                        combined = technical

                    active[direction] = {
                        "technical": technical,
                        "multi": multi,
                        "combined": min(100.0, combined),
                        "age": 0,
                    }

                elif active[direction] is not None:
                    active[direction]["age"] += 1

                    if active[direction]["age"] > self.config.max_signal_age:
                        active[direction] = None

            bullish = active["bullish"]
            bearish = active["bearish"]

            if bullish is not None:
                decay = max(
                    0.0,
                    1.0 - bullish["age"] /
                    (self.config.max_signal_age + 1),
                )
                columns["bullish_smt_technical_score"][i] = (
                    bullish["technical"] * decay
                )
                columns["bullish_smt_multi_symbol_score"][i] = (
                    bullish["multi"]
                )
                columns["bullish_smt_strength_score"][i] = (
                    bullish["combined"] * decay
                )

            if bearish is not None:
                decay = max(
                    0.0,
                    1.0 - bearish["age"] /
                    (self.config.max_signal_age + 1),
                )
                columns["bearish_smt_technical_score"][i] = (
                    bearish["technical"] * decay
                )
                columns["bearish_smt_multi_symbol_score"][i] = (
                    bearish["multi"]
                )
                columns["bearish_smt_strength_score"][i] = (
                    bearish["combined"] * decay
                )

            bullish_score = columns["bullish_smt_strength_score"][i]
            bearish_score = columns["bearish_smt_strength_score"][i]

            if bullish_score > 0 and bearish_score > 0:
                direction_values[i] = "conflicting"
                classification_values[i] = "conflicting"
            elif bullish_score > bearish_score:
                direction_values[i] = "bullish"
                classification_values[i] = self._classify(bullish_score)
            elif bearish_score > bullish_score:
                direction_values[i] = "bearish"
                classification_values[i] = self._classify(bearish_score)

            ages = [
                item["age"]
                for item in active.values()
                if item is not None
            ]
            age_values[i] = min(ages) if ages else -1

        for name, values in columns.items():
            output[name] = values

        output["smt_strength_direction"] = direction_values
        output["smt_strength_classification"] = classification_values
        output["smt_strength_age"] = age_values

        return output
