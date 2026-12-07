from dataclasses import dataclass

import pandas as pd


@dataclass
class LiquidityPoolConfig:
    pivot_left: int = 3
    pivot_right: int = 3
    tolerance: float = 0.20
    min_touches: int = 2
    max_age_bars: int = 100
    max_active_pools: int = 100


class LiquidityPoolEngine:
    """
    Groups confirmed swing highs and lows into liquidity pools.

    BSL pools are formed from repeated swing highs.
    SSL pools are formed from repeated swing lows.

    A pool is considered swept only when price trades beyond its
    tolerance boundary and closes back inside the pool level.
    """

    REQUIRED_COLUMNS = ["high", "low", "close"]

    def __init__(self, config=None):
        self.config = config or LiquidityPoolConfig()

        if self.config.pivot_left < 1:
            raise ValueError("pivot_left must be at least 1")

        if self.config.pivot_right < 1:
            raise ValueError("pivot_right must be at least 1")

        if self.config.tolerance < 0:
            raise ValueError("tolerance cannot be negative")

        if self.config.min_touches < 2:
            raise ValueError("min_touches must be at least 2")

        if self.config.max_age_bars < 1:
            raise ValueError("max_age_bars must be at least 1")

        if self.config.max_active_pools < 1:
            raise ValueError("max_active_pools must be at least 1")

    def _find_pivot(self, data, index):
        left = self.config.pivot_left
        right = self.config.pivot_right
        candidate = index - right

        if candidate - left < 0:
            return None, None

        start = candidate - left
        end = index + 1

        window = data.iloc[start:end]
        candidate_row = data.iloc[candidate]

        other_rows = pd.concat([
            data.iloc[start:candidate],
            data.iloc[candidate + 1:end],
        ])

        if other_rows.empty:
            return None, None

        pivot_high = (
            candidate_row["high"] > other_rows["high"].max()
        )

        pivot_low = (
            candidate_row["low"] < other_rows["low"].min()
        )

        high_result = (
            {
                "price": float(candidate_row["high"]),
                "origin_index": candidate,
            }
            if pivot_high
            else None
        )

        low_result = (
            {
                "price": float(candidate_row["low"]),
                "origin_index": candidate,
            }
            if pivot_low
            else None
        )

        return high_result, low_result

    def _add_pivot(self, pools, pivot, index):
        if pivot is None:
            return False

        for pool in pools:
            if abs(pool["price"] - pivot["price"]) <= self.config.tolerance:
                old_touches = pool["touches"]

                pool["price"] = (
                    (pool["price"] * old_touches + pivot["price"])
                    / (old_touches + 1)
                )

                pool["touches"] += 1
                pool["last_seen_index"] = index

                return pool["touches"] == self.config.min_touches

        pools.append({
            "price": pivot["price"],
            "touches": 1,
            "origin_index": pivot["origin_index"],
            "last_seen_index": index,
            "formed_index": None,
        })

        return False

    def run(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")

        missing = [
            column for column in self.REQUIRED_COLUMNS
            if column not in data.columns
        ]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        if not data.index.is_unique:
            raise ValueError("DataFrame index must be unique")

        if not data.index.is_monotonic_increasing:
            raise ValueError("DataFrame index must be chronological")

        result = data.copy()

        if result.empty:
            return result

        for column in self.REQUIRED_COLUMNS:
            if not pd.api.types.is_numeric_dtype(result[column]):
                raise TypeError(f"{column} must be numeric")

            if result[column].isna().any():
                raise ValueError(f"{column} contains missing values")

        invalid = (
            (result["high"] < result["low"])
            | (result["high"] < result["close"])
            | (result["low"] > result["close"])
        )

        if invalid.any():
            raise ValueError("Invalid OHLC price relationships")

        boolean_columns = [
            "bsl_pool_formed",
            "ssl_pool_formed",
            "bsl_pool_swept",
            "ssl_pool_swept",
            "liquidity_pool_conflict",
        ]

        numeric_columns = [
            "bsl_pool_level",
            "ssl_pool_level",
            "bsl_pool_distance",
            "ssl_pool_distance",
            "bsl_pool_touches",
            "ssl_pool_touches",
            "swept_pool_level",
        ]

        for column in boolean_columns:
            result[column] = False

        for column in numeric_columns:
            result[column] = float("nan")

        result["nearest_pool_direction"] = None
        result["bsl_pool_origin_index"] = None
        result["ssl_pool_origin_index"] = None

        bsl_pools = []
        ssl_pools = []

        for i in range(len(result)):
            current_index = result.index[i]
            row = result.iloc[i]

            # Expire pools whose last confirmed touch is too old.
            bsl_pools = [
                pool for pool in bsl_pools
                if i - pool["last_seen_index"]
                <= self.config.max_age_bars
            ]

            ssl_pools = [
                pool for pool in ssl_pools
                if i - pool["last_seen_index"]
                <= self.config.max_age_bars
            ]

            # Detect pivots only when their right-side candles are complete.
            high_pivot, low_pivot = self._find_pivot(result, i)

            bsl_formed = self._add_pivot(
                bsl_pools, high_pivot, i
            )

            ssl_formed = self._add_pivot(
                ssl_pools, low_pivot, i
            )

            result.at[current_index, "bsl_pool_formed"] = bsl_formed
            result.at[current_index, "ssl_pool_formed"] = ssl_formed

            # Enforce pool limits.
            bsl_pools = bsl_pools[-self.config.max_active_pools:]
            ssl_pools = ssl_pools[-self.config.max_active_pools:]

            # Only pools meeting the minimum touch count are actionable.
            eligible_bsl = [
                pool for pool in bsl_pools
                if pool["touches"] >= self.config.min_touches
            ]

            eligible_ssl = [
                pool for pool in ssl_pools
                if pool["touches"] >= self.config.min_touches
            ]

            close = float(row["close"])
            high = float(row["high"])
            low = float(row["low"])

            # A BSL sweep requires a trade above the tolerance boundary
            # followed by a close below the pool level.
            swept_bsl = [
                pool for pool in eligible_bsl
                if high > pool["price"] + self.config.tolerance
                and close < pool["price"]
            ]

            # An SSL sweep requires a trade below the tolerance boundary
            # followed by a close above the pool level.
            swept_ssl = [
                pool for pool in eligible_ssl
                if low < pool["price"] - self.config.tolerance
                and close > pool["price"]
            ]

            if swept_bsl:
                result.at[current_index, "bsl_pool_swept"] = True
                result.at[current_index, "swept_pool_level"] = (
                    swept_bsl[0]["price"]
                )

            if swept_ssl:
                result.at[current_index, "ssl_pool_swept"] = True

                if not swept_bsl:
                    result.at[current_index, "swept_pool_level"] = (
                        swept_ssl[0]["price"]
                    )

            # Swept pools are no longer active.
            swept_bsl_ids = {id(pool) for pool in swept_bsl}
            swept_ssl_ids = {id(pool) for pool in swept_ssl}

            bsl_pools = [
                pool for pool in bsl_pools
                if id(pool) not in swept_bsl_ids
            ]

            ssl_pools = [
                pool for pool in ssl_pools
                if id(pool) not in swept_ssl_ids
            ]

            # Map the nearest active BSL above price.
            eligible_bsl = [
                pool for pool in bsl_pools
                if pool["touches"] >= self.config.min_touches
                and pool["price"] > close
            ]

            if eligible_bsl:
                nearest = min(
                    eligible_bsl,
                    key=lambda pool: pool["price"]
                )

                result.at[current_index, "bsl_pool_level"] = nearest["price"]
                result.at[current_index, "bsl_pool_distance"] = (
                    nearest["price"] - close
                )
                result.at[current_index, "bsl_pool_touches"] = (
                    nearest["touches"]
                )
                result.at[current_index, "bsl_pool_origin_index"] = (
                    nearest["origin_index"]
                )

            # Map the nearest active SSL below price.
            eligible_ssl = [
                pool for pool in ssl_pools
                if pool["touches"] >= self.config.min_touches
                and pool["price"] < close
            ]

            if eligible_ssl:
                nearest = max(
                    eligible_ssl,
                    key=lambda pool: pool["price"]
                )

                result.at[current_index, "ssl_pool_level"] = nearest["price"]
                result.at[current_index, "ssl_pool_distance"] = (
                    close - nearest["price"]
                )
                result.at[current_index, "ssl_pool_touches"] = (
                    nearest["touches"]
                )
                result.at[current_index, "ssl_pool_origin_index"] = (
                    nearest["origin_index"]
                )

            bsl_distance = result.at[
                current_index, "bsl_pool_distance"
            ]

            ssl_distance = result.at[
                current_index, "ssl_pool_distance"
            ]

            if pd.notna(bsl_distance) and pd.notna(ssl_distance):
                if bsl_distance < ssl_distance:
                    result.at[
                        current_index, "nearest_pool_direction"
                    ] = "bullish"

                elif ssl_distance < bsl_distance:
                    result.at[
                        current_index, "nearest_pool_direction"
                    ] = "bearish"

                else:
                    result.at[
                        current_index, "nearest_pool_direction"
                    ] = "equidistant"

            elif pd.notna(bsl_distance):
                result.at[
                    current_index, "nearest_pool_direction"
                ] = "bullish"

            elif pd.notna(ssl_distance):
                result.at[
                    current_index, "nearest_pool_direction"
                ] = "bearish"

            result.at[
                current_index, "liquidity_pool_conflict"
            ] = (
                result.at[current_index, "bsl_pool_swept"]
                and result.at[current_index, "ssl_pool_swept"]
            )

        return result