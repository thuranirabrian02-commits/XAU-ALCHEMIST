from dataclasses import dataclass
import math

import pandas as pd


@dataclass
class OTERetestConfig:
    ote_weight: int = 2
    liquidity_weight: int = 2
    mss_weight: int = 2
    fvg_weight: int = 1
    displacement_weight: int = 2
    minimum_score: int = 5


class OTERetestConfirmationEngine:
    REQUIRED_COLUMNS = [
        "open",
        "high",
        "low",
        "close",
        "directional_bias",
        "ote_zone_lower",
        "ote_zone_upper",
        "liquidity_confirmed",
        "mss_confirmed",
        "fvg_confirmed",
        "displacement_confirmed",
    ]

    BOOL_COLUMNS = [
        "liquidity_confirmed",
        "mss_confirmed",
        "fvg_confirmed",
        "displacement_confirmed",
    ]

    OUTPUT_COLUMNS = [
        "ote_zone_touched",
        "bullish_ote_rejection",
        "bearish_ote_rejection",
        "bullish_ote_confirmed",
        "bearish_ote_confirmed",
        "bullish_ote_invalidated",
        "bearish_ote_invalidated",
        "ote_confluence_score",
        "ote_direction",
    ]

    def __init__(self, config=None):
        self.config = config or OTERetestConfig()
        self._validate_config()

    def _validate_config(self):
        c = self.config

        weights = {
            "ote_weight": c.ote_weight,
            "liquidity_weight": c.liquidity_weight,
            "mss_weight": c.mss_weight,
            "fvg_weight": c.fvg_weight,
            "displacement_weight": c.displacement_weight,
            "minimum_score": c.minimum_score,
        }

        for name, value in weights.items():
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(
                    f"{name} must be a non-negative integer."
                )

        total_weight = (
            c.ote_weight
            + c.liquidity_weight
            + c.mss_weight
            + c.fvg_weight
            + c.displacement_weight
        )

        if total_weight <= 0:
            raise ValueError(
                "At least one confluence weight must be positive."
            )

        if c.minimum_score <= 0:
            raise ValueError(
                "minimum_score must be greater than zero."
            )

        if c.minimum_score > total_weight:
            raise ValueError(
                "minimum_score cannot exceed the total possible score."
            )

    def _validate(self, data):
        if not isinstance(data, pd.DataFrame):
            raise ValueError(
                "Input data must be a pandas DataFrame."
            )

        if not data.columns.is_unique:
            raise ValueError(
                "Input DataFrame must not contain duplicate columns."
            )

        missing = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in data.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

        if data.empty:
            return

        numeric_columns = [
            "open",
            "high",
            "low",
            "close",
        ]

        for column in numeric_columns:
            if not pd.api.types.is_numeric_dtype(data[column]):
                raise ValueError(
                    f"{column} must contain numeric values."
                )

            finite = data[column].map(
                lambda value: (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                )
            )

            if not finite.all():
                raise ValueError(
                    f"{column} contains missing or non-finite values."
                )

        for column in self.BOOL_COLUMNS:
            if not pd.api.types.is_bool_dtype(data[column].dtype):
                raise ValueError(
                    f"{column} must contain boolean values."
                )

        valid_biases = {"bullish", "bearish", "neutral"}

        for value in data["directional_bias"]:
            if (
                not isinstance(value, str)
                or value.strip().lower() not in valid_biases
            ):
                raise ValueError(
                    "directional_bias must contain bullish, "
                    "bearish or neutral."
                )

        invalid_ohlc = (
            (data["high"] < data["low"])
            | (data["open"] > data["high"])
            | (data["open"] < data["low"])
            | (data["close"] > data["high"])
            | (data["close"] < data["low"])
        )

        if invalid_ohlc.any():
            raise ValueError("Invalid OHLC values detected.")

        lower = data["ote_zone_lower"]
        upper = data["ote_zone_upper"]

        lower_missing = lower.isna()
        upper_missing = upper.isna()

        if not lower_missing.equals(upper_missing):
            raise ValueError(
                "OTE zone lower and upper must both be present "
                "or both be missing."
            )

        valid_zones = ~(lower_missing | upper_missing)

        if valid_zones.any():
            for column in ["ote_zone_lower", "ote_zone_upper"]:
                values = data.loc[valid_zones, column]

                if not pd.api.types.is_numeric_dtype(values):
                    raise ValueError(
                        f"{column} must contain numeric values."
                    )

                if not values.map(
                    lambda value: (
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(float(value))
                    )
                ).all():
                    raise ValueError(
                        f"{column} contains invalid zone values."
                    )

            invalid_zones = (
                lower.loc[valid_zones]
                >= upper.loc[valid_zones]
            )

            if invalid_zones.any():
                raise ValueError(
                    "OTE zone lower must be below OTE zone upper."
                )

    def analyze(self, data):
        self._validate(data)

        result = data.copy()

        for column in self.OUTPUT_COLUMNS:
            if column == "ote_confluence_score":
                result[column] = 0
            elif column == "ote_direction":
                result[column] = None
            else:
                result[column] = False

        if data.empty:
            return result

        c = self.config

        for position in range(len(data)):
            row = data.iloc[position]

            bias = row["directional_bias"].strip().lower()

            lower = row["ote_zone_lower"]
            upper = row["ote_zone_upper"]

            if pd.isna(lower) or pd.isna(upper):
                continue

            lower = float(lower)
            upper = float(upper)

            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])

            if bias == "neutral":
                continue

            # A candle touches the zone when its range overlaps it.
            touched = (
                high >= lower
                and low <= upper
            )

            result.iat[
                position,
                result.columns.get_loc("ote_zone_touched")
            ] = touched

            result.iat[
                position,
                result.columns.get_loc("ote_direction")
            ] = bias

            # Confluence score is calculated from signals
            # supplied on the current row only.
            score = c.ote_weight

            if bool(row["liquidity_confirmed"]):
                score += c.liquidity_weight

            if bool(row["mss_confirmed"]):
                score += c.mss_weight

            if bool(row["fvg_confirmed"]):
                score += c.fvg_weight

            if bool(row["displacement_confirmed"]):
                score += c.displacement_weight

            result.iat[
                position,
                result.columns.get_loc("ote_confluence_score")
            ] = score

            if not touched:
                continue

            midpoint = (lower + upper) / 2.0

            if bias == "bullish":
                # Closing below the lower boundary invalidates
                # a bullish OTE retest.
                invalidated = close < lower

                result.iat[
                    position,
                    result.columns.get_loc(
                        "bullish_ote_invalidated"
                    )
                ] = invalidated

                if invalidated:
                    continue

                rejection = close > midpoint

                result.iat[
                    position,
                    result.columns.get_loc(
                        "bullish_ote_rejection"
                    )
                ] = rejection

                confirmed = (
                    rejection
                    and score >= c.minimum_score
                )

                result.iat[
                    position,
                    result.columns.get_loc(
                        "bullish_ote_confirmed"
                    )
                ] = confirmed

            elif bias == "bearish":
                # Closing above the upper boundary invalidates
                # a bearish OTE retest.
                invalidated = close > upper

                result.iat[
                    position,
                    result.columns.get_loc(
                        "bearish_ote_invalidated"
                    )
                ] = invalidated

                if invalidated:
                    continue

                rejection = close < midpoint

                result.iat[
                    position,
                    result.columns.get_loc(
                        "bearish_ote_rejection"
                    )
                ] = rejection

                confirmed = (
                    rejection
                    and score >= c.minimum_score
                )

                result.iat[
                    position,
                    result.columns.get_loc(
                        "bearish_ote_confirmed"
                    )
                ] = confirmed

        return result