from dataclasses import dataclass

import pandas as pd


@dataclass
class SMTConfig:
    pivot_left: int = 3
    pivot_right: int = 3
    max_pivot_distance: int = 10


class SMTEngine:
    REQUIRED_COLUMNS = {"open", "high", "low", "close"}

    def __init__(self, config=None):
        self.config = config or SMTConfig()

    def validate_data(self, primary, comparison):
        if not isinstance(primary, pd.DataFrame):
            raise ValueError("Primary data must be a pandas DataFrame")

        if not isinstance(comparison, pd.DataFrame):
            raise ValueError("Comparison data must be a pandas DataFrame")

        missing_primary = self.REQUIRED_COLUMNS - set(primary.columns)
        missing_comparison = self.REQUIRED_COLUMNS - set(comparison.columns)

        if missing_primary:
            raise ValueError(
                f"Primary data missing required columns: {sorted(missing_primary)}"
            )

        if missing_comparison:
            raise ValueError(
                f"Comparison data missing required columns: {sorted(missing_comparison)}"
            )

        if len(primary) != len(comparison):
            raise ValueError("Primary and comparison data must have equal lengths")

        if not primary.index.equals(comparison.index):
            raise ValueError("Primary and comparison indexes must match")

        if len(primary) < self.config.pivot_left + self.config.pivot_right + 1:
            raise ValueError("Not enough data for the configured pivot settings")

        if self.config.pivot_left < 1 or self.config.pivot_right < 1:
            raise ValueError("Pivot settings must be at least 1")

        if self.config.max_pivot_distance < 0:
            raise ValueError("Maximum pivot distance cannot be negative")

        for name, data in (
            ("Primary", primary),
            ("Comparison", comparison)
        ):
            if data[list(self.REQUIRED_COLUMNS)].isna().any().any():
                raise ValueError(f"{name} data contains missing OHLC values")

            if (data["high"] < data["low"]).any():
                raise ValueError(f"{name} data contains invalid high/low values")

    def _find_confirmed_pivots(self, data):
        highs = []
        lows = []

        left = self.config.pivot_left
        right = self.config.pivot_right

        for confirmation_index in range(left + right, len(data)):
            pivot_index = confirmation_index - right

            left_start = pivot_index - left
            right_end = confirmation_index + 1

            high_value = data["high"].iloc[pivot_index]
            low_value = data["low"].iloc[pivot_index]

            other_highs = pd.concat([
                data["high"].iloc[left_start:pivot_index],
                data["high"].iloc[pivot_index + 1:right_end]
            ])

            other_lows = pd.concat([
                data["low"].iloc[left_start:pivot_index],
                data["low"].iloc[pivot_index + 1:right_end]
            ])

            if high_value > other_highs.max():
                highs.append({
                    "index": pivot_index,
                    "confirmation_index": confirmation_index,
                    "price": float(high_value)
                })

            if low_value < other_lows.min():
                lows.append({
                    "index": pivot_index,
                    "confirmation_index": confirmation_index,
                    "price": float(low_value)
                })

        return highs, lows

    def detect_smt(self, primary, comparison):
        self.validate_data(primary, comparison)

        primary_highs, primary_lows = self._find_confirmed_pivots(primary)
        comparison_highs, comparison_lows = self._find_confirmed_pivots(comparison)

        result = pd.DataFrame(index=primary.index)

        result["primary_swing_high_confirmed"] = False
        result["primary_swing_low_confirmed"] = False
        result["comparison_swing_high_confirmed"] = False
        result["comparison_swing_low_confirmed"] = False

        result["bullish_smt"] = False
        result["bearish_smt"] = False

        result["smt_type"] = None

        result["primary_swing_price"] = float("nan")
        result["comparison_swing_price"] = float("nan")

        primary_high_events = {
            item["confirmation_index"]: item for item in primary_highs
        }
        primary_low_events = {
            item["confirmation_index"]: item for item in primary_lows
        }
        comparison_high_events = {
            item["confirmation_index"]: item for item in comparison_highs
        }
        comparison_low_events = {
            item["confirmation_index"]: item for item in comparison_lows
        }

        active_primary_highs = []
        active_comparison_highs = []
        active_primary_lows = []
        active_comparison_lows = []

        seen_high_pairs = set()
        seen_low_pairs = set()

        for i in range(len(result)):
            new_primary_high = primary_high_events.get(i)
            new_comparison_high = comparison_high_events.get(i)
            new_primary_low = primary_low_events.get(i)
            new_comparison_low = comparison_low_events.get(i)

            if new_primary_high:
                active_primary_highs.append(new_primary_high)
                result.iloc[
                    i, result.columns.get_loc("primary_swing_high_confirmed")
                ] = True

            if new_comparison_high:
                active_comparison_highs.append(new_comparison_high)
                result.iloc[
                    i, result.columns.get_loc("comparison_swing_high_confirmed")
                ] = True

            if new_primary_low:
                active_primary_lows.append(new_primary_low)
                result.iloc[
                    i, result.columns.get_loc("primary_swing_low_confirmed")
                ] = True

            if new_comparison_low:
                active_comparison_lows.append(new_comparison_low)
                result.iloc[
                    i, result.columns.get_loc("comparison_swing_low_confirmed")
                ] = True

            if new_primary_high or new_comparison_high:
                if len(active_primary_highs) >= 2 and len(active_comparison_highs) >= 2:
                    p_previous, p_current = active_primary_highs[-2:]
                    c_previous, c_current = active_comparison_highs[-2:]

                    pair = (
                        p_previous["index"],
                        p_current["index"],
                        c_previous["index"],
                        c_current["index"]
                    )

                    distance_ok = (
                        abs(p_current["index"] - c_current["index"])
                        <= self.config.max_pivot_distance
                        and abs(p_previous["index"] - c_previous["index"])
                        <= self.config.max_pivot_distance
                    )

                    if pair not in seen_high_pairs and distance_ok:
                        primary_higher_high = (
                            p_current["price"] > p_previous["price"]
                        )
                        comparison_higher_high = (
                            c_current["price"] > c_previous["price"]
                        )

                        if primary_higher_high != comparison_higher_high:
                            result.iloc[
                                i, result.columns.get_loc("bearish_smt")
                            ] = True

                            result.iloc[
                                i, result.columns.get_loc("smt_type")
                            ] = "bearish"

                            result.iloc[
                                i, result.columns.get_loc("primary_swing_price")
                            ] = p_current["price"]

                            result.iloc[
                                i, result.columns.get_loc("comparison_swing_price")
                            ] = c_current["price"]

                        seen_high_pairs.add(pair)

            if new_primary_low or new_comparison_low:
                if len(active_primary_lows) >= 2 and len(active_comparison_lows) >= 2:
                    p_previous, p_current = active_primary_lows[-2:]
                    c_previous, c_current = active_comparison_lows[-2:]

                    pair = (
                        p_previous["index"],
                        p_current["index"],
                        c_previous["index"],
                        c_current["index"]
                    )

                    distance_ok = (
                        abs(p_current["index"] - c_current["index"])
                        <= self.config.max_pivot_distance
                        and abs(p_previous["index"] - c_previous["index"])
                        <= self.config.max_pivot_distance
                    )

                    if pair not in seen_low_pairs and distance_ok:
                        primary_lower_low = (
                            p_current["price"] < p_previous["price"]
                        )
                        comparison_lower_low = (
                            c_current["price"] < c_previous["price"]
                        )

                        if primary_lower_low != comparison_lower_low:
                            result.iloc[
                                i, result.columns.get_loc("bullish_smt")
                            ] = True

                            result.iloc[
                                i, result.columns.get_loc("smt_type")
                            ] = "bullish"

                            result.iloc[
                                i, result.columns.get_loc("primary_swing_price")
                            ] = p_current["price"]

                            result.iloc[
                                i, result.columns.get_loc("comparison_swing_price")
                            ] = c_current["price"]

                        seen_low_pairs.add(pair)

        return result