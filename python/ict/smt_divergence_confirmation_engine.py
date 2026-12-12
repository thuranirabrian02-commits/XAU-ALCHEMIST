
from dataclasses import dataclass
import math

import pandas as pd

from python.ict.smt_engine import SMTConfig, SMTEngine


@dataclass
class SMTRetestConfig:
    pivot_left: int = 3
    pivot_right: int = 3
    max_pivot_distance: int = 10
    max_age_bars: int = 6
    retest_tolerance: float = 0.0

    def __post_init__(self):
        for name in ("pivot_left", "pivot_right", "max_age_bars"):
            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise ValueError(
                    f"{name.replace('_', ' ').capitalize()} "
                    "must be a positive integer"
                )

        if (
            isinstance(self.max_pivot_distance, bool)
            or not isinstance(self.max_pivot_distance, int)
            or self.max_pivot_distance < 0
        ):
            raise ValueError(
                "Maximum pivot distance must be a non-negative integer"
            )

        if (
            isinstance(self.retest_tolerance, bool)
            or not isinstance(self.retest_tolerance, (int, float))
            or not math.isfinite(self.retest_tolerance)
            or self.retest_tolerance < 0
        ):
            raise ValueError(
                "Retest tolerance must be a finite, non-negative number"
            )


class SMTDivergenceConfirmationEngine:
    REQUIRED_COLUMNS = {"open", "high", "low", "close"}

    OUTPUT_COLUMNS = [
        "bullish_smt_retest_touched",
        "bearish_smt_retest_touched",
        "bullish_smt_retest_confirmed",
        "bearish_smt_retest_confirmed",
        "bullish_smt_retest_invalidated",
        "bearish_smt_retest_invalidated",
        "bullish_smt_retest_expired",
        "bearish_smt_retest_expired",
        "active_bullish_smt_retests",
        "active_bearish_smt_retests",
        "smt_retest_active_count",
    ]

    def __init__(self, config=None):
        self.config = config or SMTRetestConfig()

        if not isinstance(self.config, SMTRetestConfig):
            raise ValueError("Config must be an SMTRetestConfig instance")

        smt_config = SMTConfig(
            pivot_left=self.config.pivot_left,
            pivot_right=self.config.pivot_right,
            max_pivot_distance=self.config.max_pivot_distance,
        )

        self.smt_engine = SMTEngine(smt_config)

    def validate_data(self, primary, comparison):
        if not isinstance(primary, pd.DataFrame):
            raise ValueError("Primary data must be a pandas DataFrame")

        if not isinstance(comparison, pd.DataFrame):
            raise ValueError("Comparison data must be a pandas DataFrame")

        missing_primary = self.REQUIRED_COLUMNS - set(primary.columns)
        missing_comparison = self.REQUIRED_COLUMNS - set(comparison.columns)

        if missing_primary:
            raise ValueError(
                "Primary data missing required columns: "
                f"{sorted(missing_primary)}"
            )

        if missing_comparison:
            raise ValueError(
                "Comparison data missing required columns: "
                f"{sorted(missing_comparison)}"
            )

        if len(primary) != len(comparison):
            raise ValueError(
                "Primary and comparison data must have equal lengths"
            )

        if not primary.index.equals(comparison.index):
            raise ValueError(
                "Primary and comparison indexes must match"
            )

        for name, data in (
            ("Primary", primary),
            ("Comparison", comparison),
        ):
            if data[list(self.REQUIRED_COLUMNS)].isna().any().any():
                raise ValueError(
                    f"{name} data contains missing OHLC values"
                )

            for column in self.REQUIRED_COLUMNS:
                if not pd.api.types.is_numeric_dtype(data[column]):
                    raise ValueError(
                        f"{name} OHLC column '{column}' must be numeric"
                    )

            prices = data[["open", "high", "low", "close"]]

            if not prices.map(math.isfinite).all().all():
                raise ValueError(
                    f"{name} data contains non-finite OHLC values"
                )

            if (data["high"] < data["low"]).any():
                raise ValueError(
                    f"{name} data contains invalid high/low values"
                )

            if (
                (data["open"] > data["high"]).any()
                or (data["open"] < data["low"]).any()
            ):
                raise ValueError(
                    f"{name} data contains invalid open prices"
                )

            if (
                (data["close"] > data["high"]).any()
                or (data["close"] < data["low"]).any()
            ):
                raise ValueError(
                    f"{name} data contains invalid close prices"
                )

    def run(self, primary, comparison):
        self.validate_data(primary, comparison)

        result = self.smt_engine.detect_smt(
            primary,
            comparison,
        ).copy()

        for column in self.OUTPUT_COLUMNS:
            if column in {
                "active_bullish_smt_retests",
                "active_bearish_smt_retests",
                "smt_retest_active_count",
            }:
                result[column] = 0
            else:
                result[column] = False

        active_setups = []

        for i in range(len(primary)):
            candle = primary.iloc[i]

            bullish_touched = False
            bearish_touched = False
            bullish_confirmed = False
            bearish_confirmed = False
            bullish_invalidated = False
            bearish_invalidated = False
            bullish_expired = False
            bearish_expired = False

            remaining_setups = []

            # Existing setups are processed before new signals are added.
            for setup in active_setups:
                age = i - setup["signal_index"]
                reference = setup["reference_price"]
                direction = setup["direction"]
                tolerance = self.config.retest_tolerance

                if age > self.config.max_age_bars:
                    if direction == "bullish":
                        bullish_expired = True
                    else:
                        bearish_expired = True

                    continue

                # A close beyond the reference in the wrong direction
                # invalidates the divergence setup.
                if direction == "bullish":
                    if candle["close"] < reference - tolerance:
                        bullish_invalidated = True
                        continue
                else:
                    if candle["close"] > reference + tolerance:
                        bearish_invalidated = True
                        continue

                # Check whether the primary instrument revisited
                # the reference price zone.
                touched = (
                    candle["low"] <= reference + tolerance
                    and candle["high"] >= reference - tolerance
                )

                if touched:
                    if direction == "bullish":
                        bullish_touched = True

                        if candle["close"] > reference:
                            bullish_confirmed = True
                            continue

                    else:
                        bearish_touched = True

                        if candle["close"] < reference:
                            bearish_confirmed = True
                            continue

                remaining_setups.append(setup)

            active_setups = remaining_setups

            # Register new SMT signals only after processing older setups.
            # This prevents a signal candle from confirming itself.
            if bool(result.iloc[i]["bullish_smt"]):
                reference = result.iloc[i]["primary_swing_price"]

                if pd.notna(reference):
                    active_setups.append({
                        "direction": "bullish",
                        "reference_price": float(reference),
                        "signal_index": i,
                    })

            if bool(result.iloc[i]["bearish_smt"]):
                reference = result.iloc[i]["primary_swing_price"]

                if pd.notna(reference):
                    active_setups.append({
                        "direction": "bearish",
                        "reference_price": float(reference),
                        "signal_index": i,
                    })

            row_values = {
                "bullish_smt_retest_touched": bullish_touched,
                "bearish_smt_retest_touched": bearish_touched,
                "bullish_smt_retest_confirmed": bullish_confirmed,
                "bearish_smt_retest_confirmed": bearish_confirmed,
                "bullish_smt_retest_invalidated": bullish_invalidated,
                "bearish_smt_retest_invalidated": bearish_invalidated,
                "bullish_smt_retest_expired": bullish_expired,
                "bearish_smt_retest_expired": bearish_expired,
            }

            for column, value in row_values.items():
                result.iat[
                    i, result.columns.get_loc(column)
                ] = value

            bullish_count = sum(
                setup["direction"] == "bullish"
                for setup in active_setups
            )

            bearish_count = sum(
                setup["direction"] == "bearish"
                for setup in active_setups
            )

            result.iat[
                i,
                result.columns.get_loc("active_bullish_smt_retests"),
            ] = bullish_count

            result.iat[
                i,
                result.columns.get_loc("active_bearish_smt_retests"),
            ] = bearish_count

            result.iat[
                i,
                result.columns.get_loc("smt_retest_active_count"),
            ] = len(active_setups)

        return result
