
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class LiquidityVoidRetestConfig:
    min_confirmation_score: int = 1
    liquidity_weight: int = 1
    mss_weight: int = 1
    displacement_weight: int = 1

    def __post_init__(self):
        if (
            isinstance(self.min_confirmation_score, bool)
            or not isinstance(self.min_confirmation_score, (int, np.integer))
            or self.min_confirmation_score < 1
        ):
            raise ValueError("min_confirmation_score must be an integer of at least 1")

        for name in (
            "liquidity_weight",
            "mss_weight",
            "displacement_weight",
        ):
            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer")


class LiquidityVoidRetestConfirmationEngine:

    REQUIRED_COLUMNS = [
        "open",
        "high",
        "low",
        "close",
        "void_upper",
        "void_lower",
        "void_direction",
        "void_origin_index",
        "void_active",
    ]

    CONTEXT_COLUMNS = [
        "liquidity_sweep_confirmed",
        "mss_confirmed",
        "displacement_confirmed",
    ]

    OUTPUT_COLUMNS = [
        "bullish_void_retest_touched",
        "bearish_void_retest_touched",
        "bullish_void_retest_rejected",
        "bearish_void_retest_rejected",
        "bullish_void_retest_invalidated",
        "bearish_void_retest_invalidated",
        "bullish_void_retest_score",
        "bearish_void_retest_score",
        "bullish_void_retest_confirmed",
        "bearish_void_retest_confirmed",
    ]

    def __init__(self, config=None):
        if config is None:
            config = LiquidityVoidRetestConfig()

        if not isinstance(config, LiquidityVoidRetestConfig):
            raise TypeError(
                "config must be a LiquidityVoidRetestConfig instance"
            )

        self.config = config

    @staticmethod
    def _to_bool(value, column_name, allow_missing=False):
        if pd.isna(value):
            if allow_missing:
                return False
            raise ValueError(f"{column_name} cannot contain missing values")

        if isinstance(value, (bool, np.bool_)):
            return bool(value)

        if isinstance(value, (int, np.integer, float, np.floating)):
            if value in (0, 1):
                return bool(value)

        raise ValueError(
            f"{column_name} must contain boolean values or 0/1"
        )

    @staticmethod
    def _context_value(row, column):
        if column not in row.index:
            return False

        return LiquidityVoidRetestConfirmationEngine._to_bool(
            row[column],
            column,
            allow_missing=True,
        )

    @staticmethod
    def _numeric_value(value, column_name, allow_missing=False):
        if pd.isna(value):
            if allow_missing:
                return np.nan
            raise ValueError(f"{column_name} cannot contain missing values")

        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{column_name} must contain numeric values")

        if not np.isfinite(number):
            raise ValueError(f"{column_name} must contain finite numeric values")

        return number

    def _validate_input(self, data):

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

        numeric_columns = ["open", "high", "low", "close"]

        for column in numeric_columns:
            values = pd.to_numeric(data[column], errors="coerce")

            if values.isna().any() or not np.isfinite(values).all():
                raise ValueError(
                    f"Invalid OHLC data: {column} must contain finite numbers"
                )

        open_prices = data["open"].astype(float)
        high_prices = data["high"].astype(float)
        low_prices = data["low"].astype(float)
        close_prices = data["close"].astype(float)

        invalid = (
            (high_prices < low_prices)
            | (high_prices < open_prices)
            | (high_prices < close_prices)
            | (low_prices > open_prices)
            | (low_prices > close_prices)
        )

        if invalid.any():
            raise ValueError("Invalid OHLC data: inconsistent candle prices")

        for column in ("void_upper", "void_lower"):
            for value in data[column]:
                if not pd.isna(value):
                    self._numeric_value(value, column)

        incomplete = data["void_upper"].isna() != data["void_lower"].isna()

        if incomplete.any():
            raise ValueError(
                "void_upper and void_lower must be supplied together"
            )

        for index, row in data.iterrows():
            upper = row["void_upper"]
            lower = row["void_lower"]

            if not pd.isna(upper) and not pd.isna(lower):
                if float(upper) <= float(lower):
                    raise ValueError(
                        f"Invalid liquidity void zone at index {index}: "
                        "void_upper must be greater than void_lower"
                    )

        valid_directions = {"bullish", "bearish", "none"}

        for direction in data["void_direction"]:
            if (
                not isinstance(direction, str)
                or direction.strip().lower() not in valid_directions
            ):
                raise ValueError(
                    "void_direction must be bullish, bearish, or none"
                )

        for value in data["void_active"]:
            self._to_bool(value, "void_active")

        for column in self.CONTEXT_COLUMNS:
            if column in data.columns:
                for value in data[column]:
                    self._to_bool(
                        value,
                        column,
                        allow_missing=True,
                    )

    def generate(self, data):

        self._validate_input(data)

        result = data.copy(deep=True)

        for column in self.OUTPUT_COLUMNS:
            if column.endswith("_score"):
                result[column] = 0
            else:
                result[column] = False

        for position in range(len(result)):

            row = result.iloc[position]

            active = self._to_bool(
                row["void_active"],
                "void_active",
            )

            if not active:
                continue

            direction = row["void_direction"].strip().lower()

            if direction == "none":
                continue

            origin = self._numeric_value(
                row["void_origin_index"],
                "void_origin_index",
            )

            if not origin.is_integer():
                raise ValueError(
                    "void_origin_index must be an integer row position"
                )

            origin = int(origin)

            if origin < 0 or origin >= len(result):
                raise ValueError(
                    "void_origin_index must refer to a valid row position"
                )

            # The formation candle cannot also be a retest candle.
            if origin >= position:
                continue

            upper = float(row["void_upper"])
            lower = float(row["void_lower"])

            open_price = float(row["open"])
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])

            # Touch is geometric and independent of direction.
            touched = low <= upper and high >= lower

            if not touched:
                continue

            result.iloc[
                position,
                result.columns.get_loc("bullish_void_retest_touched"),
            ] = True

            result.iloc[
                position,
                result.columns.get_loc("bearish_void_retest_touched"),
            ] = True

            bullish_candle = close > open_price
            bearish_candle = close < open_price

            liquidity = self._context_value(
                row,
                "liquidity_sweep_confirmed",
            )
            mss = self._context_value(row, "mss_confirmed")
            displacement = self._context_value(
                row,
                "displacement_confirmed",
            )

            if direction == "bullish":

                invalidated = close < lower

                rejected = (
                    not invalidated
                    and bullish_candle
                )

                score = 0

                if rejected:
                    score = (
                        1
                        + self.config.liquidity_weight * int(liquidity)
                        + self.config.mss_weight * int(mss)
                        + self.config.displacement_weight * int(displacement)
                    )

                result.iloc[
                    position,
                    result.columns.get_loc(
                        "bullish_void_retest_invalidated"
                    ),
                ] = invalidated

                result.iloc[
                    position,
                    result.columns.get_loc(
                        "bullish_void_retest_rejected"
                    ),
                ] = rejected

                result.iloc[
                    position,
                    result.columns.get_loc(
                        "bullish_void_retest_score"
                    ),
                ] = score

                result.iloc[
                    position,
                    result.columns.get_loc(
                        "bullish_void_retest_confirmed"
                    ),
                ] = (
                    rejected
                    and score >= self.config.min_confirmation_score
                )

            elif direction == "bearish":

                invalidated = close > upper

                rejected = (
                    not invalidated
                    and bearish_candle
                )

                score = 0

                if rejected:
                    score = (
                        1
                        + self.config.liquidity_weight * int(liquidity)
                        + self.config.mss_weight * int(mss)
                        + self.config.displacement_weight * int(displacement)
                    )

                result.iloc[
                    position,
                    result.columns.get_loc(
                        "bearish_void_retest_invalidated"
                    ),
                ] = invalidated

                result.iloc[
                    position,
                    result.columns.get_loc(
                        "bearish_void_retest_rejected"
                    ),
                ] = rejected

                result.iloc[
                    position,
                    result.columns.get_loc(
                        "bearish_void_retest_score"
                    ),
                ] = score

                result.iloc[
                    position,
                    result.columns.get_loc(
                        "bearish_void_retest_confirmed"
                    ),
                ] = (
                    rejected
                    and score >= self.config.min_confirmation_score
                )

        return result

    def detect(self, data):
        return self.generate(data)
