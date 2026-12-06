from dataclasses import dataclass
from numbers import Real

import pandas as pd


@dataclass
class MultiTimeframeConfluenceConfig:
    htf_weight: int = 3
    mtf_weight: int = 2
    ltf_weight: int = 1
    minimum_score: int = 4
    require_htf_alignment: bool = True
    require_ltf_confirmation: bool = False


class MultiTimeframeConfluenceEngine:
    REQUIRED_COLUMNS = [
        "htf_bullish",
        "htf_bearish",
        "mtf_bullish",
        "mtf_bearish",
        "ltf_bullish",
        "ltf_bearish",
    ]

    def __init__(self, config=None):
        self.config = config or MultiTimeframeConfluenceConfig()
        self._validate_config()

    def _validate_config(self):
        weights = [
            self.config.htf_weight,
            self.config.mtf_weight,
            self.config.ltf_weight,
        ]

        for weight in weights:
            if (
                isinstance(weight, bool)
                or not isinstance(weight, Real)
                or weight < 0
            ):
                raise ValueError("Weights must be non-negative numbers")

        score = self.config.minimum_score
        maximum_score = sum(weights)

        if (
            isinstance(score, bool)
            or not isinstance(score, Real)
            or score <= 0
            or score > maximum_score
        ):
            raise ValueError(
                "minimum_score must be positive and no greater "
                "than the maximum possible score"
            )

        if not isinstance(self.config.require_htf_alignment, bool):
            raise ValueError("require_htf_alignment must be boolean")

        if not isinstance(self.config.require_ltf_confirmation, bool):
            raise ValueError("require_ltf_confirmation must be boolean")

    def _validate_data(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        if data.empty:
            raise ValueError("Input DataFrame cannot be empty")

        missing = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in data.columns
        ]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        for column in self.REQUIRED_COLUMNS:
            if data[column].isna().any():
                raise ValueError(
                    f"Column '{column}' cannot contain missing values"
                )

            for value in data[column]:
                if isinstance(value, bool):
                    continue

                if (
                    isinstance(value, Real)
                    and not isinstance(value, bool)
                    and value in (0, 1)
                ):
                    continue

                raise ValueError(
                    f"Column '{column}' must contain boolean or 0/1 values"
                )

    def analyze(self, data):
        self._validate_data(data)

        result = data.copy()

        htf_bullish = result["htf_bullish"].astype(bool)
        htf_bearish = result["htf_bearish"].astype(bool)

        mtf_bullish = result["mtf_bullish"].astype(bool)
        mtf_bearish = result["mtf_bearish"].astype(bool)

        ltf_bullish = result["ltf_bullish"].astype(bool)
        ltf_bearish = result["ltf_bearish"].astype(bool)

        result["htf_conflict"] = htf_bullish & htf_bearish
        result["mtf_conflict"] = mtf_bullish & mtf_bearish
        result["ltf_conflict"] = ltf_bullish & ltf_bearish

        result["bullish_htf_points"] = (
            htf_bullish.astype(int) * self.config.htf_weight
        )
        result["bearish_htf_points"] = (
            htf_bearish.astype(int) * self.config.htf_weight
        )

        result["bullish_mtf_points"] = (
            mtf_bullish.astype(int) * self.config.mtf_weight
        )
        result["bearish_mtf_points"] = (
            mtf_bearish.astype(int) * self.config.mtf_weight
        )

        result["bullish_ltf_points"] = (
            ltf_bullish.astype(int) * self.config.ltf_weight
        )
        result["bearish_ltf_points"] = (
            ltf_bearish.astype(int) * self.config.ltf_weight
        )

        result["bullish_mtf_score"] = (
            result["bullish_htf_points"]
            + result["bullish_mtf_points"]
            + result["bullish_ltf_points"]
        )

        result["bearish_mtf_score"] = (
            result["bearish_htf_points"]
            + result["bearish_mtf_points"]
            + result["bearish_ltf_points"]
        )

        bullish_qualifies = (
            result["bullish_mtf_score"] >= self.config.minimum_score
        )

        bearish_qualifies = (
            result["bearish_mtf_score"] >= self.config.minimum_score
        )

        result["timeframe_conflict"] = (
            result["htf_conflict"]
            | result["mtf_conflict"]
            | result["ltf_conflict"]
            | (bullish_qualifies & bearish_qualifies)
        )

        bullish_allowed = bullish_qualifies.copy()
        bearish_allowed = bearish_qualifies.copy()

        if self.config.require_htf_alignment:
            bullish_allowed &= htf_bullish & ~htf_bearish
            bearish_allowed &= htf_bearish & ~htf_bullish

        if self.config.require_ltf_confirmation:
            bullish_allowed &= ltf_bullish & ~ltf_bearish
            bearish_allowed &= ltf_bearish & ~ltf_bullish

        bullish_allowed &= ~result["timeframe_conflict"]
        bearish_allowed &= ~result["timeframe_conflict"]

        result["bullish_mtf_confluence"] = bullish_allowed
        result["bearish_mtf_confluence"] = bearish_allowed

        result["multi_timeframe_direction"] = "neutral"

        result.loc[
            bullish_allowed,
            "multi_timeframe_direction",
        ] = "bullish"

        result.loc[
            bearish_allowed,
            "multi_timeframe_direction",
        ] = "bearish"

        result["multi_timeframe_signal"] = (
            result["multi_timeframe_direction"] != "neutral"
        )

        return result