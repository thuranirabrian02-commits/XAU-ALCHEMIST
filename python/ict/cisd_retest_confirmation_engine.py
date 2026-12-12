
from dataclasses import dataclass
import math

import pandas as pd

from python.ict.cisd_engine import CISDConfig, CISDEngine


@dataclass
class CISDRetestConfig:
    lookback: int = 20
    max_age_bars: int = 6
    retest_tolerance: float = 0.0

    def __post_init__(self):
        if (
            isinstance(self.lookback, bool)
            or not isinstance(self.lookback, int)
            or self.lookback < 1
        ):
            raise ValueError("Lookback must be a positive integer")

        if (
            isinstance(self.max_age_bars, bool)
            or not isinstance(self.max_age_bars, int)
            or self.max_age_bars < 1
        ):
            raise ValueError("Maximum age must be a positive integer")

        if (
            isinstance(self.retest_tolerance, bool)
            or not isinstance(self.retest_tolerance, (int, float))
            or not math.isfinite(self.retest_tolerance)
            or self.retest_tolerance < 0
        ):
            raise ValueError(
                "Retest tolerance must be a finite, non-negative number"
            )


class CISDRetestConfirmationEngine:
    REQUIRED_COLUMNS = {"open", "high", "low", "close"}

    OUTPUT_COLUMNS = [
        "bullish_cisd_retest_touched",
        "bearish_cisd_retest_touched",
        "bullish_cisd_retest_confirmed",
        "bearish_cisd_retest_confirmed",
        "bullish_cisd_retest_invalidated",
        "bearish_cisd_retest_invalidated",
        "bullish_cisd_retest_expired",
        "bearish_cisd_retest_expired",
        "active_bullish_cisd_retests",
        "active_bearish_cisd_retests",
        "cisd_retest_active_count",
    ]

    def __init__(self, config=None):
        self.config = config or CISDRetestConfig()

        if not isinstance(self.config, CISDRetestConfig):
            raise ValueError("Config must be a CISDRetestConfig instance")

        self.cisd_engine = CISDEngine(
            CISDConfig(lookback=self.config.lookback)
        )

    def validate_data(self, data):
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Data must be a pandas DataFrame")

        missing = self.REQUIRED_COLUMNS - set(data.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if data[list(self.REQUIRED_COLUMNS)].isna().any().any():
            raise ValueError("OHLC data contains missing values")

        for column in self.REQUIRED_COLUMNS:
            if not pd.api.types.is_numeric_dtype(data[column]):
                raise ValueError(
                    f"OHLC column '{column}' must contain numeric values"
                )

        prices = data[["open", "high", "low", "close"]]

        if not prices.map(math.isfinite).all().all():
            raise ValueError("OHLC data contains non-finite values")

        if (data["high"] < data["low"]).any():
            raise ValueError("OHLC data contains invalid high/low values")

        if (
            (data["open"] > data["high"]).any()
            or (data["open"] < data["low"]).any()
        ):
            raise ValueError("OHLC data contains invalid open prices")

        if (
            (data["close"] > data["high"]).any()
            or (data["close"] < data["low"]).any()
        ):
            raise ValueError("OHLC data contains invalid close prices")

    def run(self, data):
        self.validate_data(data)

        result = self.cisd_engine.detect_cisd(data).copy()

        for column in self.OUTPUT_COLUMNS:
            if column in {
                "active_bullish_cisd_retests",
                "active_bearish_cisd_retests",
                "cisd_retest_active_count",
            }:
                result[column] = 0
            else:
                result[column] = False

        active_setups = []

        for i in range(len(data)):
            candle = data.iloc[i]
            bullish_touched = False
            bearish_touched = False
            bullish_confirmed = False
            bearish_confirmed = False
            bullish_invalidated = False
            bearish_invalidated = False
            bullish_expired = False
            bearish_expired = False

            remaining_setups = []

            # Process only setups created by earlier candles.
            for setup in active_setups:
                age = i - setup["signal_index"]
                reference = setup["reference_price"]
                direction = setup["direction"]
                tolerance = self.config.retest_tolerance

                # A setup expires after its allowed number of later bars.
                if age > self.config.max_age_bars:
                    if direction == "bullish":
                        bullish_expired = True
                    else:
                        bearish_expired = True
                    continue

                # A close beyond the reference in the wrong direction
                # invalidates the setup.
                if direction == "bullish":
                    if candle["close"] < reference - tolerance:
                        bullish_invalidated = True
                        continue
                else:
                    if candle["close"] > reference + tolerance:
                        bearish_invalidated = True
                        continue

                # The candle's range must intersect the reference zone.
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

            # Register new CISD signals after processing existing setups.
            # This prevents a signal candle from confirming itself.
            if bool(result.iloc[i]["bullish_cisd"]):
                reference = result.iloc[i]["cisd_reference_price"]

                if pd.notna(reference):
                    active_setups.append({
                        "direction": "bullish",
                        "reference_price": float(reference),
                        "signal_index": i,
                    })

            if bool(result.iloc[i]["bearish_cisd"]):
                reference = result.iloc[i]["cisd_reference_price"]

                if pd.notna(reference):
                    active_setups.append({
                        "direction": "bearish",
                        "reference_price": float(reference),
                        "signal_index": i,
                    })

            row_values = {
                "bullish_cisd_retest_touched": bullish_touched,
                "bearish_cisd_retest_touched": bearish_touched,
                "bullish_cisd_retest_confirmed": bullish_confirmed,
                "bearish_cisd_retest_confirmed": bearish_confirmed,
                "bullish_cisd_retest_invalidated": bullish_invalidated,
                "bearish_cisd_retest_invalidated": bearish_invalidated,
                "bullish_cisd_retest_expired": bullish_expired,
                "bearish_cisd_retest_expired": bearish_expired,
            }

            for column, value in row_values.items():
                result.iat[i, result.columns.get_loc(column)] = value

            bullish_count = sum(
                setup["direction"] == "bullish"
                for setup in active_setups
            )
            bearish_count = sum(
                setup["direction"] == "bearish"
                for setup in active_setups
            )

            result.iat[
                i, result.columns.get_loc("active_bullish_cisd_retests")
            ] = bullish_count

            result.iat[
                i, result.columns.get_loc("active_bearish_cisd_retests")
            ] = bearish_count

            result.iat[
                i, result.columns.get_loc("cisd_retest_active_count")
            ] = len(active_setups)

        return result
