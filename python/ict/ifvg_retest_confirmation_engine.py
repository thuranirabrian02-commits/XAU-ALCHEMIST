from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd


@dataclass
class IFVGRetestConfig:
    ifvg_weight: int = 2
    liquidity_weight: int = 2
    mss_weight: int = 2
    displacement_weight: int = 2
    minimum_score: int = 5
    retest_tolerance: float = 0.0


class IFVGRetestConfirmationEngine:
    REQUIRED_COLUMNS = [
        "open",
        "high",
        "low",
        "close",
        "directional_bias",
        "ifvg_zone_lower",
        "ifvg_zone_upper",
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
        "ifvg_zone_touched",
        "bullish_ifvg_rejection",
        "bearish_ifvg_rejection",
        "bullish_ifvg_confirmed",
        "bearish_ifvg_confirmed",
        "bullish_ifvg_invalidated",
        "bearish_ifvg_invalidated",
        "ifvg_confluence_score",
        "ifvg_direction",
    ]

    def __init__(self, config=None):
        self.config = config or IFVGRetestConfig()
        self._validate_config()

    def _validate_config(self):
        integer_fields = [
            "ifvg_weight",
            "liquidity_weight",
            "mss_weight",
            "displacement_weight",
            "minimum_score",
        ]

        for field in integer_fields:
            value = getattr(self.config, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"{field} must be a non-negative integer."
                )

        tolerance = self.config.retest_tolerance
        if (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, Real)
            or not np.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError(
                "retest_tolerance must be a finite non-negative number."
            )

    def _validate_data(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        missing = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in data.columns
        ]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        for column in self.BOOLEAN_COLUMNS:
            if not pd.api.types.is_bool_dtype(data[column]):
                raise ValueError(f"{column} must contain boolean values.")

        price_columns = ["open", "high", "low", "close"]

        for column in price_columns:
            if not pd.api.types.is_numeric_dtype(data[column]):
                raise ValueError(f"{column} must be numeric.")

            values = data[column].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(
                    f"{column} must contain only finite values."
                )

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
        normalized_bias = (
            data["directional_bias"].astype(str).str.lower()
        )

        if not normalized_bias.isin(valid_biases).all():
            raise ValueError(
                "directional_bias must be bullish, bearish, or neutral."
            )

        lower = data["ifvg_zone_lower"]
        upper = data["ifvg_zone_upper"]

        lower_missing = lower.isna()
        upper_missing = upper.isna()

        if not lower_missing.equals(upper_missing):
            raise ValueError(
                "Both IFVG zone boundaries must be present or missing together."
            )

        valid_zones = ~lower_missing

        for column in ["ifvg_zone_lower", "ifvg_zone_upper"]:
            values = data.loc[valid_zones, column]

            if not pd.api.types.is_numeric_dtype(values):
                raise ValueError(f"{column} must be numeric.")

            if not np.isfinite(values.to_numpy(dtype=float)).all():
                raise ValueError(
                    f"{column} must contain only finite values."
                )

        if (lower.loc[valid_zones] >= upper.loc[valid_zones]).any():
            raise ValueError(
                "ifvg_zone_lower must be less than ifvg_zone_upper."
            )

    def analyze(self, data):
        self._validate_data(data)

        result = data.copy()

        output_values = {}

        for column in self.OUTPUT_COLUMNS:
            if column == "ifvg_confluence_score":
                output_values[column] = [0] * len(result)
            elif column == "ifvg_direction":
                output_values[column] = [None] * len(result)
            else:
                output_values[column] = [False] * len(result)

        if result.empty:
            for column, values in output_values.items():
                result[column] = values
            return result

        tolerance = float(self.config.retest_tolerance)

        for position in range(len(result)):
            row = result.iloc[position]

            if pd.isna(row["ifvg_zone_lower"]):
                continue

            bias = str(row["directional_bias"]).lower()

            if bias == "neutral":
                continue

            lower = float(row["ifvg_zone_lower"])
            upper = float(row["ifvg_zone_upper"])
            midpoint = (lower + upper) / 2.0

            low = float(row["low"])
            high = float(row["high"])
            close = float(row["close"])

            touched = (
                low <= upper + tolerance
                and high >= lower - tolerance
            )

            if not touched:
                continue

            output_values["ifvg_zone_touched"][position] = True

            score = self.config.ifvg_weight

            if row["liquidity_confirmed"]:
                score += self.config.liquidity_weight

            if row["mss_confirmed"]:
                score += self.config.mss_weight

            if row["displacement_confirmed"]:
                score += self.config.displacement_weight

            output_values["ifvg_confluence_score"][position] = score

            if bias == "bullish":
                invalidated = close < lower - tolerance
                rejection = close > midpoint

                output_values["bullish_ifvg_invalidated"][position] = (
                    invalidated
                )

                if rejection and not invalidated:
                    output_values["bullish_ifvg_rejection"][position] = True
                    output_values["ifvg_direction"][position] = "bullish"

                    output_values["bullish_ifvg_confirmed"][position] = (
                        score >= self.config.minimum_score
                    )

            elif bias == "bearish":
                invalidated = close > upper + tolerance
                rejection = close < midpoint

                output_values["bearish_ifvg_invalidated"][position] = (
                    invalidated
                )

                if rejection and not invalidated:
                    output_values["bearish_ifvg_rejection"][position] = True
                    output_values["ifvg_direction"][position] = "bearish"

                    output_values["bearish_ifvg_confirmed"][position] = (
                        score >= self.config.minimum_score
                    )

        for column, values in output_values.items():
            result[column] = values

        return result