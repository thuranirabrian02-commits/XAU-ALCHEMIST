from dataclasses import dataclass
from numbers import Real

import pandas as pd


@dataclass
class MarketStructureConfluenceConfig:
    bos_weight: int = 2
    mss_weight: int = 3
    choch_weight: int = 2
    structure_weight: int = 2
    minimum_score: int = 4


class MarketStructureConfluenceEngine:
    REQUIRED_COLUMNS = [
        "bullish_bos",
        "bearish_bos",
        "bullish_mss",
        "bearish_mss",
        "bullish_choch",
        "bearish_choch",
        "bullish_structure",
        "bearish_structure",
    ]

    def __init__(self, config=None):
        self.config = config or MarketStructureConfluenceConfig()
        self._validate_config()

    def _validate_config(self):
        weights = [
            self.config.bos_weight,
            self.config.mss_weight,
            self.config.choch_weight,
            self.config.structure_weight,
        ]

        for weight in weights:
            if (
                isinstance(weight, bool)
                or not isinstance(weight, Real)
                or weight < 0
            ):
                raise ValueError("Weights must be non-negative numbers")

        score = self.config.minimum_score

        if (
            isinstance(score, bool)
            or not isinstance(score, Real)
            or score <= 0
        ):
            raise ValueError("minimum_score must be a positive number")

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
            raise ValueError(
                f"Missing required columns: {missing}"
            )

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

        bullish_bos = result["bullish_bos"].astype(bool)
        bearish_bos = result["bearish_bos"].astype(bool)

        bullish_mss = result["bullish_mss"].astype(bool)
        bearish_mss = result["bearish_mss"].astype(bool)

        bullish_choch = result["bullish_choch"].astype(bool)
        bearish_choch = result["bearish_choch"].astype(bool)

        bullish_structure = result["bullish_structure"].astype(bool)
        bearish_structure = result["bearish_structure"].astype(bool)

        result["bullish_bos_points"] = (
            bullish_bos.astype(int) * self.config.bos_weight
        )
        result["bearish_bos_points"] = (
            bearish_bos.astype(int) * self.config.bos_weight
        )

        result["bullish_mss_points"] = (
            bullish_mss.astype(int) * self.config.mss_weight
        )
        result["bearish_mss_points"] = (
            bearish_mss.astype(int) * self.config.mss_weight
        )

        result["bullish_choch_points"] = (
            bullish_choch.astype(int) * self.config.choch_weight
        )
        result["bearish_choch_points"] = (
            bearish_choch.astype(int) * self.config.choch_weight
        )

        result["bullish_structure_points"] = (
            bullish_structure.astype(int) * self.config.structure_weight
        )
        result["bearish_structure_points"] = (
            bearish_structure.astype(int) * self.config.structure_weight
        )

        bullish_components = [
            "bullish_bos_points",
            "bullish_mss_points",
            "bullish_choch_points",
            "bullish_structure_points",
        ]

        bearish_components = [
            "bearish_bos_points",
            "bearish_mss_points",
            "bearish_choch_points",
            "bearish_structure_points",
        ]

        result["bullish_structure_score"] = result[
            bullish_components
        ].sum(axis=1)

        result["bearish_structure_score"] = result[
            bearish_components
        ].sum(axis=1)

        bullish_qualifies = (
            result["bullish_structure_score"]
            >= self.config.minimum_score
        )

        bearish_qualifies = (
            result["bearish_structure_score"]
            >= self.config.minimum_score
        )

        result["structure_conflict"] = (
            bullish_qualifies & bearish_qualifies
        )

        result["bullish_structure_confluence"] = (
            bullish_qualifies & ~bearish_qualifies
        )

        result["bearish_structure_confluence"] = (
            bearish_qualifies & ~bullish_qualifies
        )

        result["market_structure_direction"] = "neutral"

        result.loc[
            result["bullish_structure_confluence"],
            "market_structure_direction",
        ] = "bullish"

        result.loc[
            result["bearish_structure_confluence"],
            "market_structure_direction",
        ] = "bearish"

        result["market_structure_signal"] = (
            result["market_structure_direction"] != "neutral"
        )

        return result