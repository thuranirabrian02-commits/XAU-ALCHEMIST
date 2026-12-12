
from dataclasses import dataclass

import pandas as pd

from python.ict.displacement_engine import (
    DisplacementConfig,
    DisplacementEngine,
)


@dataclass
class DisplacementRetestConfig:
    atr_period: int = 14
    min_range_atr: float = 1.5
    min_body_ratio: float = 0.70
    close_position_threshold: float = 0.75
    max_age_bars: int = 20
    require_directional_close: bool = True

    def __post_init__(self):
        if (
            not isinstance(self.atr_period, int)
            or isinstance(self.atr_period, bool)
            or self.atr_period < 1
        ):
            raise ValueError("ATR period must be at least 1")

        if (
            not isinstance(self.max_age_bars, int)
            or isinstance(self.max_age_bars, bool)
            or self.max_age_bars < 1
        ):
            raise ValueError("Maximum age must be at least 1")

        if self.min_range_atr <= 0:
            raise ValueError(
                "Minimum range ATR must be greater than 0"
            )

        if not 0 < self.min_body_ratio <= 1:
            raise ValueError(
                "Minimum body ratio must be between 0 and 1"
            )

        if not 0.5 <= self.close_position_threshold <= 1:
            raise ValueError(
                "Close position threshold must be between 0.5 and 1"
            )

        if not isinstance(self.require_directional_close, bool):
            raise ValueError(
                "require_directional_close must be a boolean"
            )


class DisplacementRetestConfirmationEngine:

    REQUIRED_COLUMNS = {"open", "high", "low", "close"}

    OUTPUT_COLUMNS = [
        "bullish_displacement",
        "bearish_displacement",
        "displacement",
        "displacement_direction",
        "bullish_retest_touch",
        "bearish_retest_touch",
        "bullish_retest_confirmed",
        "bearish_retest_confirmed",
        "bullish_retest_invalidated",
        "bearish_retest_invalidated",
        "bullish_retest_expired",
        "bearish_retest_expired",
        "bullish_retest_midpoint",
        "bearish_retest_midpoint",
        "last_retest_midpoint",
        "active_retest_count",
    ]

    def __init__(self, config=None):
        self.config = config or DisplacementRetestConfig()

        if not isinstance(self.config, DisplacementRetestConfig):
            raise ValueError(
                "config must be a DisplacementRetestConfig instance"
            )

        displacement_config = DisplacementConfig(
            atr_period=self.config.atr_period,
            min_range_atr=self.config.min_range_atr,
            min_body_ratio=self.config.min_body_ratio,
            close_position_threshold=self.config.close_position_threshold,
        )

        self.displacement_engine = DisplacementEngine(
            displacement_config
        )

    def validate_data(self, data):
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Data must be a pandas DataFrame")

        missing = self.REQUIRED_COLUMNS - set(data.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if not data.index.is_unique:
            raise ValueError("Data index must contain unique values")

        if data[list(self.REQUIRED_COLUMNS)].isna().any().any():
            raise ValueError("OHLC data contains missing values")

        if (data["high"] < data["low"]).any():
            raise ValueError("Invalid high/low values")

        if (
            (data["open"] > data["high"]).any()
            or (data["open"] < data["low"]).any()
        ):
            raise ValueError("Invalid open prices")

        if (
            (data["close"] > data["high"]).any()
            or (data["close"] < data["low"]).any()
        ):
            raise ValueError("Invalid close prices")

    def _initialize_outputs(self, result):
        for column in self.OUTPUT_COLUMNS:
            if column == "displacement_direction":
                result[column] = pd.Series(
                    None, index=result.index, dtype="object"
                )
            elif column in {
                "bullish_retest_midpoint",
                "bearish_retest_midpoint",
                "last_retest_midpoint",
            }:
                result[column] = float("nan")
            elif column == "active_retest_count":
                result[column] = 0
            else:
                result[column] = False

        return result

    def run(self, data):
        self.validate_data(data)

        result = self._initialize_outputs(data.copy())

        if result.empty:
            return result

        if len(result) < self.config.atr_period + 1:
            raise ValueError(
                "Not enough data for the configured ATR period"
            )

        displacement = self.displacement_engine.detect_displacement(
            result
        )

        for column in [
            "bullish_displacement",
            "bearish_displacement",
            "displacement",
            "displacement_direction",
        ]:
            result[column] = displacement[column]

        active_setups = []

        for position in range(len(result)):
            row = result.iloc[position]
            remaining_setups = []

            # Process setups formed on earlier candles.
            for setup in active_setups:
                age = position - setup["formation_position"]
                direction = setup["direction"]
                midpoint = setup["midpoint"]

                if age > self.config.max_age_bars:
                    expired_column = (
                        "bullish_retest_expired"
                        if direction == "bullish"
                        else "bearish_retest_expired"
                    )

                    result.iat[
                        position,
                        result.columns.get_loc(expired_column),
                    ] = True
                    continue

                if direction == "bullish":
                    result.iat[
                        position,
                        result.columns.get_loc(
                            "bullish_retest_midpoint"
                        ),
                    ] = midpoint

                    if row["close"] < setup["low"]:
                        result.iat[
                            position,
                            result.columns.get_loc(
                                "bullish_retest_invalidated"
                            ),
                        ] = True
                        continue

                    touched = row["low"] <= midpoint <= row["high"]

                    if touched:
                        result.iat[
                            position,
                            result.columns.get_loc(
                                "bullish_retest_touch"
                            ),
                        ] = True

                        result.iat[
                            position,
                            result.columns.get_loc(
                                "last_retest_midpoint"
                            ),
                        ] = midpoint

                        confirmed = row["close"] > midpoint

                        if self.config.require_directional_close:
                            confirmed = (
                                confirmed and row["close"] > row["open"]
                            )

                        if confirmed:
                            result.iat[
                                position,
                                result.columns.get_loc(
                                    "bullish_retest_confirmed"
                                ),
                            ] = True
                            continue

                else:
                    result.iat[
                        position,
                        result.columns.get_loc(
                            "bearish_retest_midpoint"
                        ),
                    ] = midpoint

                    if row["close"] > setup["high"]:
                        result.iat[
                            position,
                            result.columns.get_loc(
                                "bearish_retest_invalidated"
                            ),
                        ] = True
                        continue

                    touched = row["low"] <= midpoint <= row["high"]

                    if touched:
                        result.iat[
                            position,
                            result.columns.get_loc(
                                "bearish_retest_touch"
                            ),
                        ] = True

                        result.iat[
                            position,
                            result.columns.get_loc(
                                "last_retest_midpoint"
                            ),
                        ] = midpoint

                        confirmed = row["close"] < midpoint

                        if self.config.require_directional_close:
                            confirmed = (
                                confirmed and row["close"] < row["open"]
                            )

                        if confirmed:
                            result.iat[
                                position,
                                result.columns.get_loc(
                                    "bearish_retest_confirmed"
                                ),
                            ] = True
                            continue

                remaining_setups.append(setup)

            active_setups = remaining_setups

            # Add new setups only after processing existing setups.
            if bool(
                displacement.iloc[position]["bullish_displacement"]
            ):
                high = float(row["high"])
                low = float(row["low"])

                active_setups.append({
                    "direction": "bullish",
                    "high": high,
                    "low": low,
                    "midpoint": (high + low) / 2.0,
                    "formation_position": position,
                })

            if bool(
                displacement.iloc[position]["bearish_displacement"]
            ):
                high = float(row["high"])
                low = float(row["low"])

                active_setups.append({
                    "direction": "bearish",
                    "high": high,
                    "low": low,
                    "midpoint": (high + low) / 2.0,
                    "formation_position": position,
                })

            result.iat[
                position,
                result.columns.get_loc("active_retest_count"),
            ] = len(active_setups)

        return result
