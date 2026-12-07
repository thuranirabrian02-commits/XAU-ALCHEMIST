from dataclasses import dataclass

import pandas as pd


@dataclass
class LiquidityInducementConfig:
    pivot_left: int = 2
    pivot_right: int = 2
    major_lookback: int = 30
    minor_lookback: int = 10
    tolerance: float = 0.20
    min_target_distance: float = 0.50
    max_confirmation_bars: int = 10
    require_displacement: bool = True
    displacement_body_ratio: float = 0.60


class LiquidityInducementEngine:
    """
    Mechanical liquidity-inducement research engine.

    Bullish setup:
      1. A confirmed major low is available.
      2. A confirmed minor low forms above the major low.
      3. Price sweeps the minor low and closes back above it.
      4. Price confirms bullish displacement.
      5. The major low remains the opposing liquidity target.

    Bearish setup is the inverse.

    All pivots are confirmed using completed candles.
    """

    REQUIRED_COLUMNS = ["open", "high", "low", "close"]

    def __init__(self, config=None):
        self.config = config or LiquidityInducementConfig()

        if self.config.pivot_left < 1:
            raise ValueError("pivot_left must be at least 1")

        if self.config.pivot_right < 1:
            raise ValueError("pivot_right must be at least 1")

        if self.config.major_lookback < 2:
            raise ValueError("major_lookback must be at least 2")

        if self.config.minor_lookback < 2:
            raise ValueError("minor_lookback must be at least 2")

        if self.config.tolerance < 0:
            raise ValueError("tolerance cannot be negative")

        if self.config.min_target_distance <= 0:
            raise ValueError("min_target_distance must be positive")

        if self.config.max_confirmation_bars < 1:
            raise ValueError("max_confirmation_bars must be at least 1")

        if not 0 < self.config.displacement_body_ratio <= 1:
            raise ValueError(
                "displacement_body_ratio must be between 0 and 1"
            )

    def _confirmed_pivot(self, data, index):
        left = self.config.pivot_left
        right = self.config.pivot_right
        candidate = index - right

        if candidate - left < 0:
            return None, None

        start = candidate - left
        window = data.iloc[start:index + 1]
        candidate_row = data.iloc[candidate]

        other_rows = pd.concat([
            data.iloc[start:candidate],
            data.iloc[candidate + 1:index + 1],
        ])

        if other_rows.empty:
            return None, None

        is_high = (
            candidate_row["high"] > other_rows["high"].max()
        )

        is_low = (
            candidate_row["low"] < other_rows["low"].min()
        )

        high = (
            float(candidate_row["high"])
            if is_high else None
        )

        low = (
            float(candidate_row["low"])
            if is_low else None
        )

        return high, low

    def _is_displacement(self, row, direction):
        candle_range = float(row["high"] - row["low"])

        if candle_range <= 0:
            return False

        body = abs(float(row["close"] - row["open"]))
        body_ratio = body / candle_range

        if body_ratio < self.config.displacement_body_ratio:
            return False

        if direction == "bullish":
            return (
                row["close"] > row["open"]
                and row["close"] >= row["low"] + candle_range * 0.75
            )

        return (
            row["close"] < row["open"]
            and row["close"] <= row["high"] - candle_range * 0.75
        )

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
            | (result["high"] < result["open"])
            | (result["high"] < result["close"])
            | (result["low"] > result["open"])
            | (result["low"] > result["close"])
        )

        if invalid.any():
            raise ValueError("Invalid OHLC price relationships")

        bool_columns = [
            "bullish_inducement_detected",
            "bearish_inducement_detected",
            "bullish_inducement_swept",
            "bearish_inducement_swept",
            "bullish_inducement_confirmed",
            "bearish_inducement_confirmed",
            "bullish_inducement_invalidated",
            "bearish_inducement_invalidated",
            "bullish_inducement_expired",
            "bearish_inducement_expired",
            "inducement_conflict",
        ]

        numeric_columns = [
            "bullish_minor_level",
            "bearish_minor_level",
            "bullish_major_target",
            "bearish_major_target",
            "inducement_origin_index",
            "inducement_age",
        ]

        for column in bool_columns:
            result[column] = False

        for column in numeric_columns:
            result[column] = float("nan")

        result["inducement_direction"] = None
        result["inducement_phase"] = "inactive"

        major_highs = []
        major_lows = []
        minor_highs = []
        minor_lows = []

        pending = []

        for i in range(len(result)):
            index = result.index[i]
            row = result.iloc[i]

            # Expire old confirmed swing references.
            major_highs = [
                p for p in major_highs
                if i - p["index"] <= self.config.major_lookback
            ]

            major_lows = [
                p for p in major_lows
                if i - p["index"] <= self.config.major_lookback
            ]

            minor_highs = [
                p for p in minor_highs
                if i - p["index"] <= self.config.minor_lookback
            ]

            minor_lows = [
                p for p in minor_lows
                if i - p["index"] <= self.config.minor_lookback
            ]

            # Confirm pivots only after right-side candles have closed.
            pivot_high, pivot_low = self._confirmed_pivot(result, i)

            if pivot_high is not None:
                pivot = {"price": pivot_high, "index": i - self.config.pivot_right}
                major_highs.append(pivot)
                minor_highs.append(pivot)

            if pivot_low is not None:
                pivot = {"price": pivot_low, "index": i - self.config.pivot_right}
                major_lows.append(pivot)
                minor_lows.append(pivot)

            close = float(row["close"])
            high = float(row["high"])
            low = float(row["low"])

            # Existing setups are evaluated before new setups are created.
            for setup in pending[:]:
                age = i - setup["sweep_index"]

                direction = setup["direction"]
                minor_level = setup["minor_level"]
                major_target = setup["major_target"]

                if direction == "bullish":
                    invalidated = close <= major_target
                    swept = False
                else:
                    invalidated = close >= major_target
                    swept = False

                if invalidated:
                    column = (
                        "bullish_inducement_invalidated"
                        if direction == "bullish"
                        else "bearish_inducement_invalidated"
                    )

                    result.at[index, column] = True
                    result.at[index, "inducement_phase"] = "invalidated"
                    pending.remove(setup)
                    continue

                if age > self.config.max_confirmation_bars:
                    column = (
                        "bullish_inducement_expired"
                        if direction == "bullish"
                        else "bearish_inducement_expired"
                    )

                    result.at[index, column] = True
                    result.at[index, "inducement_phase"] = "expired"
                    pending.remove(setup)
                    continue

                displacement = (
                    self._is_displacement(row, direction)
                    if self.config.require_displacement
                    else (
                        close > float(row["open"])
                        if direction == "bullish"
                        else close < float(row["open"])
                    )
                )

                confirmed = (
                    displacement
                    and (
                        close > minor_level
                        if direction == "bullish"
                        else close < minor_level
                    )
                )

                if confirmed:
                    column = (
                        "bullish_inducement_confirmed"
                        if direction == "bullish"
                        else "bearish_inducement_confirmed"
                    )

                    result.at[index, column] = True
                    result.at[index, "inducement_phase"] = "confirmed"
                    pending.remove(setup)
                    continue

                result.at[index, "inducement_phase"] = "awaiting_confirmation"

                result.at[index, "inducement_origin_index"] = (
                    setup["origin_index"]
                )
                result.at[index, "inducement_age"] = age
# Create new bullish inducement candidates.
            bullish_pairs = []

            for minor in minor_lows:
                if minor["index"] >= i:
                    continue

                # The major liquidity level must form before
                # the minor liquidity level.
                prior_majors = [
                    p for p in major_lows
                    if p["index"] < minor["index"]
                    and minor["price"] - p["price"]
                    >= self.config.min_target_distance
                ]

                if prior_majors:
                    major = prior_majors[-1]
                    bullish_pairs.append((minor, major))

            if bullish_pairs:
                minor, major = max(
                    bullish_pairs,
                    key=lambda pair: pair[0]["index"]
                )

                already_pending = any(
                    p["direction"] == "bullish"
                    and p["origin_index"] == minor["index"]
                    for p in pending
                )

                swept_minor = (
                    low < minor["price"] - self.config.tolerance
                    and close > minor["price"]
                )

                if swept_minor and not already_pending:
                    setup = {
                        "direction": "bullish",
                        "minor_level": minor["price"],
                        "major_target": major["price"],
                        "origin_index": minor["index"],
                        "sweep_index": i,
                    }

                    pending.append(setup)

                    result.at[
                        index, "bullish_inducement_detected"
                    ] = True

                    result.at[
                        index, "bullish_inducement_swept"
                    ] = True

                    result.at[
                        index, "bullish_minor_level"
                    ] = minor["price"]

                    result.at[
                        index, "bullish_major_target"
                    ] = major["price"]

                    result.at[
                        index, "inducement_origin_index"
                    ] = minor["index"]

                    result.at[
                        index, "inducement_age"
                    ] = 0

                    result.at[
                        index, "inducement_direction"
                    ] = "bullish"

                    result.at[
                        index, "inducement_phase"
                    ] = "swept"

            # Create new bearish inducement candidates.
            bearish_pairs = []

            for minor in minor_highs:
                if minor["index"] >= i:
                    continue

                # Major liquidity must form before the minor high.
                prior_majors = [
                    p for p in major_highs
                    if p["index"] < minor["index"]
                    and p["price"] - minor["price"]
                    >= self.config.min_target_distance
                ]

                if prior_majors:
                    major = prior_majors[-1]
                    bearish_pairs.append((minor, major))

            if bearish_pairs:
                minor, major = max(
                    bearish_pairs,
                    key=lambda pair: pair[0]["index"]
                )

                already_pending = any(
                    p["direction"] == "bearish"
                    and p["origin_index"] == minor["index"]
                    for p in pending
                )

                swept_minor = (
                    high > minor["price"] + self.config.tolerance
                    and close < minor["price"]
                )

                if swept_minor and not already_pending:
                    setup = {
                        "direction": "bearish",
                        "minor_level": minor["price"],
                        "major_target": major["price"],
                        "origin_index": minor["index"],
                        "sweep_index": i,
                    }

                    pending.append(setup)

                    result.at[
                        index, "bearish_inducement_detected"
                    ] = True

                    result.at[
                        index, "bearish_inducement_swept"
                    ] = True

                    result.at[
                        index, "bearish_minor_level"
                    ] = minor["price"]

                    result.at[
                        index, "bearish_major_target"
                    ] = major["price"]

                    result.at[
                        index, "inducement_origin_index"
                    ] = minor["index"]

                    result.at[
                        index, "inducement_age"
                    ] = 0

                    result.at[
                        index, "inducement_direction"
                    ] = "bearish"

                    result.at[
                        index, "inducement_phase"
                    ] = "swept"
            bullish_pending = any(
                p["direction"] == "bullish" for p in pending
            )

            bearish_pending = any(
                p["direction"] == "bearish" for p in pending
            )

            result.at[index, "inducement_conflict"] = (
                bullish_pending and bearish_pending
            )

        return result