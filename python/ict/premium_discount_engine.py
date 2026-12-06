from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PremiumDiscountConfig:
    lookback: int = 50
    equilibrium_tolerance: float = 0.02


class PremiumDiscountEngine:
    """
    Calculates Premium, Discount and Equilibrium using a
    rolling dealing range formed from previous candles only.

    range_position:
        0.00 = range low
        0.50 = equilibrium
        1.00 = range high

    Values below 0 or above 1 indicate price outside the range.
    """

    REQUIRED_COLUMNS = {"high", "low", "close"}

    def __init__(self, config: PremiumDiscountConfig | None = None):
        self.config = config or PremiumDiscountConfig()

        if self.config.lookback < 2:
            raise ValueError("lookback must be at least 2")

        if not 0 <= self.config.equilibrium_tolerance < 0.5:
            raise ValueError(
                "equilibrium_tolerance must be between 0 and 0.5"
            )

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = self.REQUIRED_COLUMNS.difference(df.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if df.empty:
            raise ValueError("Input DataFrame cannot be empty")

        result = df.copy()

        if result[["high", "low", "close"]].isna().any().any():
            raise ValueError("OHLC data contains missing values")

        if (result["high"] < result["low"]).any():
            raise ValueError("High cannot be below low")

        # Only previously completed candles define the range.
        result["range_high"] = (
            result["high"]
            .shift(1)
            .rolling(self.config.lookback, min_periods=self.config.lookback)
            .max()
        )

        result["range_low"] = (
            result["low"]
            .shift(1)
            .rolling(self.config.lookback, min_periods=self.config.lookback)
            .min()
        )

        result["equilibrium"] = (
            result["range_high"] + result["range_low"]
        ) / 2

        range_size = result["range_high"] - result["range_low"]

        valid_range = (
            result["range_high"].notna()
            & result["range_low"].notna()
            & (range_size > 0)
        )

        result["range_position"] = np.nan

        result.loc[valid_range, "range_position"] = (
            (
                result.loc[valid_range, "close"]
                - result.loc[valid_range, "range_low"]
            )
            / range_size[valid_range]
        )

        result["market_zone"] = "unavailable"

        below = (
            valid_range
            & (result["close"] < result["range_low"])
        )

        above = (
            valid_range
            & (result["close"] > result["range_high"])
        )

        inside = valid_range & ~below & ~above

        tolerance = self.config.equilibrium_tolerance

        discount = (
            inside
            & (result["range_position"] < 0.5 - tolerance)
        )

        premium = (
            inside
            & (result["range_position"] > 0.5 + tolerance)
        )

        equilibrium = (
            inside
            & ~discount
            & ~premium
        )

        result.loc[below, "market_zone"] = "below_range"
        result.loc[above, "market_zone"] = "above_range"
        result.loc[discount, "market_zone"] = "discount"
        result.loc[premium, "market_zone"] = "premium"
        result.loc[equilibrium, "market_zone"] = "equilibrium"

        result["is_premium"] = result["market_zone"] == "premium"
        result["is_discount"] = result["market_zone"] == "discount"
        result["is_equilibrium"] = (
            result["market_zone"] == "equilibrium"
        )

        result["is_above_range"] = (
            result["market_zone"] == "above_range"
        )

        result["is_below_range"] = (
            result["market_zone"] == "below_range"
        )

        return result