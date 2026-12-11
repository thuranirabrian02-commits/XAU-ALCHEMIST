
from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd


@dataclass
class OrderBlockRetestConfig:
    order_block_weight: int = 2
    liquidity_weight: int = 2
    mss_weight: int = 2
    displacement_weight: int = 2
    minimum_score: int = 5
    retest_tolerance: float = 0.0


class OrderBlockRetestConfirmationEngine:
    REQUIRED_COLUMNS = [
        "open",
        "high",
        "low",
        "close",
        "directional_bias",
        "order_block_zone_lower",
        "order_block_zone_upper",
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
        "order_block_zone_touched",
        "bullish_order_block_rejection",
        "bearish_order_block_rejection",
        "bullish_order_block_confirmed",
        "bearish_order_block_confirmed",
        "bullish_order_block_invalidated",
        "bearish_order_block_invalidated",
        "order_block_confluence_score",
        "order_block_direction",
    ]

    def __init__(self, config=None):
        self.config = config or OrderBlockRetestConfig()
        self._validate_config()

    def _validate_config(self):
        integer_fields = [
            "order_block_weight",
            "liquidity_weight",
            "mss_weight",
            "displacement_weight",
            "minimum_score",
        ]

        for field in integer_fields:
            value = getattr(self.config, field)

            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or int(value) != value
                or value < 0
            ):
                raise ValueError(
                    f"{field} must be a non-negative integer."
                )

        tolerance = self.config.retest_tolerance

        if (
            isinstance(tolerance, (bool, np.bool_))
            or not isinstance(tolerance, Real)
            or not np.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError(
                "retest_tolerance must be a finite non-negative number."
            )

    @staticmethod
    def _is_missing(value):
        try:
            return bool(pd.isna(value))
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _is_finite_number(value):
        return (
            isinstance(value, Real)
            and not isinstance(value, (bool, np.bool_))
            and np.isfinite(value)
        )

    def _validate_dataframe(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if data.columns.has_duplicates:
            raise ValueError(
                "Input DataFrame must not contain duplicate column names."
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

        for column in self.BOOLEAN_COLUMNS:
            if data[column].isna().any():
                raise ValueError(
                    f"{column} cannot contain missing values."
                )

            valid = data[column].map(
                lambda value: isinstance(value, (bool, np.bool_))
            )

            if not valid.all():
                raise ValueError(
                    f"{column} must contain only boolean values."
                )

        for position in range(len(data)):
            row = data.iloc[position]

            prices = {}

            for column in ("open", "high", "low", "close"):
                value = row[column]

                if not self._is_finite_number(value):
                    raise ValueError(
                        f"{column} must contain finite numeric values "
                        f"(row position {position})."
                    )

                prices[column] = float(value)

            open_price = prices["open"]
            high_price = prices["high"]
            low_price = prices["low"]
            close_price = prices["close"]

            if high_price < max(
                open_price,
                close_price,
                low_price,
            ):
                raise ValueError(
                    f"Invalid OHLC relationship at row position {position}."
                )

            if low_price > min(
                open_price,
                close_price,
                high_price,
            ):
                raise ValueError(
                    f"Invalid OHLC relationship at row position {position}."
                )

            bias = row["directional_bias"]

            if bias not in ("bullish", "bearish", "neutral"):
                raise ValueError(
                    "directional_bias must be 'bullish', 'bearish', "
                    f"or 'neutral' (row position {position})."
                )

            lower = row["order_block_zone_lower"]
            upper = row["order_block_zone_upper"]

            lower_missing = self._is_missing(lower)
            upper_missing = self._is_missing(upper)

            if lower_missing != upper_missing:
                raise ValueError(
                    "Both Order Block zone boundaries must be provided "
                    f"together (row position {position})."
                )

            if lower_missing:
                continue

            if (
                not self._is_finite_number(lower)
                or not self._is_finite_number(upper)
            ):
                raise ValueError(
                    "Order Block zone boundaries must be finite numeric "
                    f"values (row position {position})."
                )

            if float(lower) >= float(upper):
                raise ValueError(
                    "order_block_zone_lower must be less than "
                    f"order_block_zone_upper (row position {position})."
                )

    def generate_signals(self, data):
        self._validate_dataframe(data)

        result = data.copy()
        row_count = len(result)

        output = {
            "order_block_zone_touched": [False] * row_count,
            "bullish_order_block_rejection": [False] * row_count,
            "bearish_order_block_rejection": [False] * row_count,
            "bullish_order_block_confirmed": [False] * row_count,
            "bearish_order_block_confirmed": [False] * row_count,
            "bullish_order_block_invalidated": [False] * row_count,
            "bearish_order_block_invalidated": [False] * row_count,
            "order_block_confluence_score": [0] * row_count,
            "order_block_direction": ["neutral"] * row_count,
        }

        tolerance = float(self.config.retest_tolerance)

        for position in range(row_count):
            row = result.iloc[position]

            lower = row["order_block_zone_lower"]
            upper = row["order_block_zone_upper"]
            bias = row["directional_bias"]

            if self._is_missing(lower) or bias == "neutral":
                continue

            lower = float(lower)
            upper = float(upper)

            open_price = float(row["open"])
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])

            touched = (
                low <= upper + tolerance
                and high >= lower - tolerance
            )

            output["order_block_zone_touched"][position] = touched

            if not touched:
                continue

            score = self.config.order_block_weight

            if row["liquidity_confirmed"]:
                score += self.config.liquidity_weight

            if row["mss_confirmed"]:
                score += self.config.mss_weight

            if row["displacement_confirmed"]:
                score += self.config.displacement_weight

            output["order_block_confluence_score"][position] = score

            midpoint = (lower + upper) / 2.0

            if bias == "bullish":
                invalidated = close < lower - tolerance

                rejection = (
                    close > midpoint
                    and close > open_price
                )

                output["bullish_order_block_invalidated"][position] = (
                    invalidated
                )

                output["bullish_order_block_rejection"][position] = (
                    rejection and not invalidated
                )

                if (
                    rejection
                    and not invalidated
                    and score >= self.config.minimum_score
                ):
                    output["bullish_order_block_confirmed"][position] = True
                    output["order_block_direction"][position] = "bullish"

            elif bias == "bearish":
                invalidated = close > upper + tolerance

                rejection = (
                    close < midpoint
                    and close < open_price
                )

                output["bearish_order_block_invalidated"][position] = (
                    invalidated
                )

                output["bearish_order_block_rejection"][position] = (
                    rejection and not invalidated
                )

                if (
                    rejection
                    and not invalidated
                    and score >= self.config.minimum_score
                ):
                    output["bearish_order_block_confirmed"][position] = True
                    output["order_block_direction"][position] = "bearish"

        for column, values in output.items():
            result[column] = values

        return result

    def detect(self, data):
        return self.generate_signals(data)
