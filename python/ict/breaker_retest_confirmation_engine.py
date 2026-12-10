from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd


@dataclass
class BreakerRetestConfig:
    breaker_weight: int = 2
    liquidity_weight: int = 2
    mss_weight: int = 2
    displacement_weight: int = 2
    minimum_score: int = 5
    retest_tolerance: float = 0.0


class BreakerRetestConfirmationEngine:
    REQUIRED_COLUMNS = [
        "open",
        "high",
        "low",
        "close",
        "directional_bias",
        "breaker_zone_lower",
        "breaker_zone_upper",
        "liquidity_confirmed",
        "mss_confirmed",
        "displacement_confirmed",
    ]

    BOOLEAN_COLUMNS = [
        "liquidity_confirmed",
        "mss_confirmed",
        "displacement_confirmed",
    ]

    OUTPUT_COLUMNS = [
        "breaker_zone_touched",
        "bullish_breaker_rejection",
        "bearish_breaker_rejection",
        "bullish_breaker_confirmed",
        "bearish_breaker_confirmed",
        "bullish_breaker_invalidated",
        "bearish_breaker_invalidated",
        "breaker_confluence_score",
        "breaker_direction",
    ]

    def __init__(self, config=None):
        self.config = config or BreakerRetestConfig()
        self._validate_config()

    def _validate_config(self):
        weights = [
            self.config.breaker_weight,
            self.config.liquidity_weight,
            self.config.mss_weight,
            self.config.displacement_weight,
            self.config.minimum_score,
        ]

        for value in weights:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("Weights and minimum_score must be non-negative integers.")

        tolerance = self.config.retest_tolerance
        if (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, Real)
            or not np.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError("retest_tolerance must be a finite non-negative number.")

    def _validate_data(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        missing = [column for column in self.REQUIRED_COLUMNS if column not in data.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        for column in self.BOOLEAN_COLUMNS:
            if not pd.api.types.is_bool_dtype(data[column]):
                raise ValueError(f"{column} must contain boolean values.")

        for column in ["open", "high", "low", "close"]:
            if not pd.api.types.is_numeric_dtype(data[column]):
                raise ValueError(f"{column} must be numeric.")
            if not np.isfinite(data[column].to_numpy(dtype=float)).all():
                raise ValueError(f"{column} must contain only finite values.")

        invalid_ohlc = (
            (data["high"] < data["low"])
            | (data["high"] < data["open"])
            | (data["high"] < data["close"])
            | (data["low"] > data["open"])
            | (data["low"] > data["close"])
        )
        if invalid_ohlc.any():
            raise ValueError("Invalid OHLC candle values detected.")

        valid_biases = {"bullish", "bearish", "neutral"}
        normalized_bias = data["directional_bias"].astype(str).str.lower()
        if not normalized_bias.isin(valid_biases).all():
            raise ValueError("directional_bias must be bullish, bearish, or neutral.")

        lower = data["breaker_zone_lower"]
        upper = data["breaker_zone_upper"]

        lower_missing = lower.isna()
        upper_missing = upper.isna()

        if not lower_missing.equals(upper_missing):
            raise ValueError("Both breaker zone boundaries must be present or missing together.")

        valid_zones = ~lower_missing

        for column in ["breaker_zone_lower", "breaker_zone_upper"]:
            values = data.loc[valid_zones, column]
            if not pd.api.types.is_numeric_dtype(values):
                raise ValueError(f"{column} must be numeric.")
            if not np.isfinite(values.to_numpy(dtype=float)).all():
                raise ValueError(f"{column} must contain only finite values.")

        if (lower.loc[valid_zones] >= upper.loc[valid_zones]).any():
            raise ValueError("breaker_zone_lower must be less than breaker_zone_upper.")

    def analyze(self, data):
        self._validate_data(data)

        result = data.copy()

        for column in self.OUTPUT_COLUMNS:
            if column == "breaker_confluence_score":
                result[column] = 0
            elif column == "breaker_direction":
                result[column] = None
            else:
                result[column] = False

        if result.empty:
            return result

        tolerance = float(self.config.retest_tolerance)

        for index, row in result.iterrows():
            if pd.isna(row["breaker_zone_lower"]):
                continue

            bias = str(row["directional_bias"]).lower()
            if bias == "neutral":
                continue

            lower = float(row["breaker_zone_lower"])
            upper = float(row["breaker_zone_upper"])
            midpoint = (lower + upper) / 2.0

            touched = (
                float(row["low"]) <= upper + tolerance
                and float(row["high"]) >= lower - tolerance
            )

            if not touched:
                continue

            result.at[index, "breaker_zone_touched"] = True

            score = self.config.breaker_weight
            if row["liquidity_confirmed"]:
                score += self.config.liquidity_weight
            if row["mss_confirmed"]:
                score += self.config.mss_weight
            if row["displacement_confirmed"]:
                score += self.config.displacement_weight

            result.at[index, "breaker_confluence_score"] = score

            close = float(row["close"])

            if bias == "bullish":
                invalidated = close < lower - tolerance
                rejection = close > midpoint

                result.at[index, "bullish_breaker_invalidated"] = invalidated
                result.at[index, "bullish_breaker_rejection"] = (
                    rejection and not invalidated
                )

                if rejection and not invalidated:
                    result.at[index, "breaker_direction"] = "bullish"
                    result.at[index, "bullish_breaker_confirmed"] = (
                        score >= self.config.minimum_score
                    )

            elif bias == "bearish":
                invalidated = close > upper + tolerance
                rejection = close < midpoint

                result.at[index, "bearish_breaker_invalidated"] = invalidated
                result.at[index, "bearish_breaker_rejection"] = (
                    rejection and not invalidated
                )

                if rejection and not invalidated:
                    result.at[index, "breaker_direction"] = "bearish"
                    result.at[index, "bearish_breaker_confirmed"] = (
                        score >= self.config.minimum_score
                    )

        return result