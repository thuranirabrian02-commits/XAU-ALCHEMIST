from dataclasses import dataclass

import pandas as pd


@dataclass
class OTEConfluenceConfig:
    ote_weight: int = 2
    liquidity_weight: int = 2
    mss_weight: int = 2
    fvg_weight: int = 1
    displacement_weight: int = 2
    location_weight: int = 1

    minimum_score: int = 6
    require_ote: bool = True


class OTEConfluenceEngine:
    """
    Combines directional ICT signals into bullish and bearish
    confluence scores.

    Required input columns:
        bullish_ote_active, bearish_ote_active
        bullish_sweep, bearish_sweep
        bullish_mss, bearish_mss
        bullish_fvg, bearish_fvg
        bullish_displacement, bearish_displacement
        is_discount, is_premium

    The engine does not place trades or predict outcomes.
    """

    REQUIRED_COLUMNS = {
        "bullish_ote_active",
        "bearish_ote_active",
        "bullish_sweep",
        "bearish_sweep",
        "bullish_mss",
        "bearish_mss",
        "bullish_fvg",
        "bearish_fvg",
        "bullish_displacement",
        "bearish_displacement",
        "is_discount",
        "is_premium",
    }

    def __init__(self, config: OTEConfluenceConfig | None = None):
        self.config = config or OTEConfluenceConfig()
        self._validate_config()

    def _validate_config(self):
        cfg = self.config

        weights = [
            cfg.ote_weight,
            cfg.liquidity_weight,
            cfg.mss_weight,
            cfg.fvg_weight,
            cfg.displacement_weight,
            cfg.location_weight,
        ]

        if any(not isinstance(weight, int) or isinstance(weight, bool)
               or weight < 0 for weight in weights):
            raise ValueError("All confluence weights must be non-negative integers")

        maximum_score = sum(weights)

        if maximum_score <= 0:
            raise ValueError("At least one confluence weight must be positive")

        if not isinstance(cfg.minimum_score, int) or isinstance(
            cfg.minimum_score, bool
        ):
            raise ValueError("minimum_score must be an integer")

        if not 1 <= cfg.minimum_score <= maximum_score:
            raise ValueError(
                f"minimum_score must be between 1 and {maximum_score}"
            )

        if not isinstance(cfg.require_ote, bool):
            raise ValueError("require_ote must be True or False")

    def _validate_data(self, data: pd.DataFrame):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        if data.empty:
            raise ValueError("Input DataFrame cannot be empty")

        missing = self.REQUIRED_COLUMNS.difference(data.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        for column in self.REQUIRED_COLUMNS:
            values = data[column]

            if values.isna().any():
                raise ValueError(
                    f"Column '{column}' cannot contain missing values"
                )

            valid_values = values.isin([True, False, 0, 1])

            if not valid_values.all():
                raise ValueError(
                    f"Column '{column}' must contain only boolean or 0/1 values"
                )

    def analyze(self, data: pd.DataFrame) -> pd.DataFrame:
        self._validate_data(data)

        result = data.copy()

        # Normalize all input signal columns to boolean values.
        for column in self.REQUIRED_COLUMNS:
            result[column] = result[column].astype(bool)

        cfg = self.config

        # Bullish component scores.
        result["bullish_ote_points"] = (
            result["bullish_ote_active"].astype(int) * cfg.ote_weight
        )

        result["bullish_liquidity_points"] = (
            result["bullish_sweep"].astype(int) * cfg.liquidity_weight
        )

        result["bullish_mss_points"] = (
            result["bullish_mss"].astype(int) * cfg.mss_weight
        )

        result["bullish_fvg_points"] = (
            result["bullish_fvg"].astype(int) * cfg.fvg_weight
        )

        result["bullish_displacement_points"] = (
            result["bullish_displacement"].astype(int)
            * cfg.displacement_weight
        )

        result["bullish_location_points"] = (
            result["is_discount"].astype(int) * cfg.location_weight
        )

        # Bearish component scores.
        result["bearish_ote_points"] = (
            result["bearish_ote_active"].astype(int) * cfg.ote_weight
        )

        result["bearish_liquidity_points"] = (
            result["bearish_sweep"].astype(int) * cfg.liquidity_weight
        )

        result["bearish_mss_points"] = (
            result["bearish_mss"].astype(int) * cfg.mss_weight
        )

        result["bearish_fvg_points"] = (
            result["bearish_fvg"].astype(int) * cfg.fvg_weight
        )

        result["bearish_displacement_points"] = (
            result["bearish_displacement"].astype(int)
            * cfg.displacement_weight
        )

        result["bearish_location_points"] = (
            result["is_premium"].astype(int) * cfg.location_weight
        )

        bullish_score_columns = [
            "bullish_ote_points",
            "bullish_liquidity_points",
            "bullish_mss_points",
            "bullish_fvg_points",
            "bullish_displacement_points",
            "bullish_location_points",
        ]

        bearish_score_columns = [
            "bearish_ote_points",
            "bearish_liquidity_points",
            "bearish_mss_points",
            "bearish_fvg_points",
            "bearish_displacement_points",
            "bearish_location_points",
        ]

        result["bullish_confluence_score"] = result[
            bullish_score_columns
        ].sum(axis=1)

        result["bearish_confluence_score"] = result[
            bearish_score_columns
        ].sum(axis=1)

        bullish_ote_ok = (
            result["bullish_ote_active"]
            if cfg.require_ote
            else True
        )

        bearish_ote_ok = (
            result["bearish_ote_active"]
            if cfg.require_ote
            else True
        )

        bullish_qualifies = (
            (result["bullish_confluence_score"] >= cfg.minimum_score)
            & bullish_ote_ok
        )

        bearish_qualifies = (
            (result["bearish_confluence_score"] >= cfg.minimum_score)
            & bearish_ote_ok
        )

        result["bullish_confluence"] = (
            bullish_qualifies & ~bearish_qualifies
        )

        result["bearish_confluence"] = (
            bearish_qualifies & ~bullish_qualifies
        )

        result["confluence_conflict"] = (
            bullish_qualifies & bearish_qualifies
        )

        result["confluence_signal"] = "none"
        result.loc[
            result["bullish_confluence"], "confluence_signal"
        ] = "bullish"

        result.loc[
            result["bearish_confluence"], "confluence_signal"
        ] = "bearish"

        result.loc[
            result["confluence_conflict"], "confluence_signal"
        ] = "conflict"

        return result