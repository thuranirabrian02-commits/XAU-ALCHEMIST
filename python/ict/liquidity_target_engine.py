from dataclasses import dataclass

import pandas as pd


@dataclass
class LiquidityTargetConfig:
    pivot_left: int = 3
    pivot_right: int = 3
    max_active_levels: int = 100
    level_tolerance: float = 0.0


class LiquidityTargetEngine:
    """
    Tracks confirmed swing highs and lows as potential liquidity targets.

    BSL targets are confirmed swing highs.
    SSL targets are confirmed swing lows.

    A target is removed when price trades through it.
    Pivot confirmation uses only candles available at confirmation time.
    """

    REQUIRED_COLUMNS = ["high", "low", "close"]

    def __init__(self, config=None):
        self.config = config or LiquidityTargetConfig()

        if self.config.pivot_left < 1:
            raise ValueError("pivot_left must be at least 1")

        if self.config.pivot_right < 1:
            raise ValueError("pivot_right must be at least 1")

        if self.config.max_active_levels < 1:
            raise ValueError("max_active_levels must be at least 1")

        if self.config.level_tolerance < 0:
            raise ValueError("level_tolerance cannot be negative")

    def _is_duplicate(self, levels, price):
        return any(
            abs(level["price"] - price)
            <= self.config.level_tolerance
            for level in levels
        )

    def _confirm_pivots(self, data, index):
        left = self.config.pivot_left
        right = self.config.pivot_right

        candidate_index = index - right
        start = candidate_index - left
        end = index + 1

        if start < 0:
            return None, None

        window = data.iloc[start:end]

        candidate_high = data.iloc[candidate_index]["high"]
        candidate_low = data.iloc[candidate_index]["low"]

        other_highs = window["high"].drop(
            index=data.index[candidate_index]
        )
        other_lows = window["low"].drop(
            index=data.index[candidate_index]
        )

        pivot_high = (
            candidate_high > other_highs.max()
        )

        pivot_low = (
            candidate_low < other_lows.min()
        )

        high_result = (
            {
                "price": float(candidate_high),
                "origin_index": candidate_index,
            }
            if pivot_high
            else None
        )

        low_result = (
            {
                "price": float(candidate_low),
                "origin_index": candidate_index,
            }
            if pivot_low
            else None
        )

        return high_result, low_result

    def run(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")

        missing = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in data.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

        if not data.index.is_unique:
            raise ValueError("DataFrame index must be unique")

        if not data.index.is_monotonic_increasing:
            raise ValueError("DataFrame index must be chronological")

        if data.empty:
            result = data.copy()
            return result

        for column in self.REQUIRED_COLUMNS:
            if not pd.api.types.is_numeric_dtype(data[column]):
                raise TypeError(f"{column} must be numeric")

            if data[column].isna().any():
                raise ValueError(f"{column} contains missing values")

        invalid_ohlc = (
            (data["high"] < data["low"])
            | (data["high"] < data["close"])
            | (data["low"] > data["close"])
        )

        if invalid_ohlc.any():
            raise ValueError("Invalid OHLC price relationships")

        result = data.copy()

        output_columns = {
            "bsl_target": float("nan"),
            "ssl_target": float("nan"),
            "bsl_distance": float("nan"),
            "ssl_distance": float("nan"),
            "nearest_liquidity_target": float("nan"),
            "nearest_liquidity_direction": None,
            "bsl_swept": False,
            "ssl_swept": False,
            "swept_liquidity_price": float("nan"),
            "bsl_target_origin_index": None,
            "ssl_target_origin_index": None,
        }

        for column, default in output_columns.items():
            result[column] = default

        active_bsl = []
        active_ssl = []

        for i in range(len(result)):
            current_index = result.index[i]
            row = result.iloc[i]

            # Confirm pivots using completed candles only.
            new_high, new_low = self._confirm_pivots(result, i)

            if new_high is not None:
                if not self._is_duplicate(
                    active_bsl, new_high["price"]
                ):
                    active_bsl.append(new_high)

            if new_low is not None:
                if not self._is_duplicate(
                    active_ssl, new_low["price"]
                ):
                    active_ssl.append(new_low)

            # Detect levels reached or swept by current price.
            swept_bsl = [
                level for level in active_bsl
                if row["high"] >= level["price"]
            ]

            swept_ssl = [
                level for level in active_ssl
                if row["low"] <= level["price"]
            ]

            if swept_bsl:
                result.at[current_index, "bsl_swept"] = True
                result.at[
                    current_index, "swept_liquidity_price"
                ] = swept_bsl[0]["price"]

            if swept_ssl:
                result.at[current_index, "ssl_swept"] = True

                if not swept_bsl:
                    result.at[
                        current_index, "swept_liquidity_price"
                    ] = swept_ssl[0]["price"]

            active_bsl = [
                level for level in active_bsl
                if row["high"] < level["price"]
            ]

            active_ssl = [
                level for level in active_ssl
                if row["low"] > level["price"]
            ]

            # Keep the most recently confirmed active levels.
            active_bsl = active_bsl[
                -self.config.max_active_levels:
            ]

            active_ssl = active_ssl[
                -self.config.max_active_levels:
            ]

            close = float(row["close"])

            eligible_bsl = [
                level for level in active_bsl
                if level["price"] > close
            ]

            eligible_ssl = [
                level for level in active_ssl
                if level["price"] < close
            ]

            if eligible_bsl:
                nearest_bsl = min(
                    eligible_bsl,
                    key=lambda level: level["price"]
                )

                result.at[current_index, "bsl_target"] = (
                    nearest_bsl["price"]
                )

                result.at[current_index, "bsl_distance"] = (
                    nearest_bsl["price"] - close
                )

                result.at[
                    current_index, "bsl_target_origin_index"
                ] = nearest_bsl["origin_index"]

            if eligible_ssl:
                nearest_ssl = max(
                    eligible_ssl,
                    key=lambda level: level["price"]
                )

                result.at[current_index, "ssl_target"] = (
                    nearest_ssl["price"]
                )

                result.at[current_index, "ssl_distance"] = (
                    close - nearest_ssl["price"]
                )

                result.at[
                    current_index, "ssl_target_origin_index"
                ] = nearest_ssl["origin_index"]

            bsl_distance = result.at[
                current_index, "bsl_distance"
            ]

            ssl_distance = result.at[
                current_index, "ssl_distance"
            ]

            if pd.notna(bsl_distance) and pd.notna(ssl_distance):
                if bsl_distance < ssl_distance:
                    result.at[
                        current_index, "nearest_liquidity_target"
                    ] = result.at[current_index, "bsl_target"]

                    result.at[
                        current_index, "nearest_liquidity_direction"
                    ] = "bullish"

                elif ssl_distance < bsl_distance:
                    result.at[
                        current_index, "nearest_liquidity_target"
                    ] = result.at[current_index, "ssl_target"]

                    result.at[
                        current_index, "nearest_liquidity_direction"
                    ] = "bearish"

                else:
                    result.at[
                        current_index, "nearest_liquidity_direction"
                    ] = "equidistant"

            elif pd.notna(bsl_distance):
                result.at[
                    current_index, "nearest_liquidity_target"
                ] = result.at[current_index, "bsl_target"]

                result.at[
                    current_index, "nearest_liquidity_direction"
                ] = "bullish"

            elif pd.notna(ssl_distance):
                result.at[
                    current_index, "nearest_liquidity_target"
                ] = result.at[current_index, "ssl_target"]

                result.at[
                    current_index, "nearest_liquidity_direction"
                ] = "bearish"

        return result