from dataclasses import dataclass

import pandas as pd


@dataclass
class BPRConfig:
    min_gap_size: float = 0.0
    min_overlap_size: float = 0.0
    max_age_bars: int = 100


class BPREngine:
    """
    Detects Balanced Price Ranges from overlapping opposing FVGs.

    Bullish FVG:
        Current low > high from two candles earlier.

    Bearish FVG:
        Current high < low from two candles earlier.

    BPR:
        The positive price overlap between an existing bullish
        FVG and a newly formed bearish FVG, or vice versa.

    Retest:
        A later candle overlaps the BPR range.

    Invalidation:
        A candle closes outside either BPR boundary.
    """

    REQUIRED_COLUMNS = {"open", "high", "low", "close"}

    def __init__(self, config: BPRConfig | None = None):
        self.config = config or BPRConfig()

    def validate_data(self, data: pd.DataFrame) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        missing = self.REQUIRED_COLUMNS - set(data.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if len(data) < 3:
            raise ValueError("At least three candles are required")

        if not data.index.is_monotonic_increasing:
            raise ValueError("Data must be chronological")

        ohlc = data[["open", "high", "low", "close"]]

        if ohlc.isnull().any().any():
            raise ValueError("OHLC data contains missing values")

        if (data["high"] < data[["open", "close"]].max(axis=1)).any():
            raise ValueError("Invalid candle high")

        if (data["low"] > data[["open", "close"]].min(axis=1)).any():
            raise ValueError("Invalid candle low")

        if (data["high"] < data["low"]).any():
            raise ValueError("Invalid candle range")

    def detect_bpr(self, data: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(data)

        if self.config.min_gap_size < 0:
            raise ValueError("min_gap_size cannot be negative")

        if self.config.min_overlap_size < 0:
            raise ValueError("min_overlap_size cannot be negative")

        if self.config.max_age_bars < 1:
            raise ValueError("max_age_bars must be at least 1")

        result = data.copy()

        boolean_columns = [
            "bullish_fvg",
            "bearish_fvg",
            "bpr_formed",
            "bpr_retested",
            "bpr_invalidated",
        ]

        for column in boolean_columns:
            result[column] = False

        result["fvg_upper"] = float("nan")
        result["fvg_lower"] = float("nan")
        result["bpr_upper"] = float("nan")
        result["bpr_lower"] = float("nan")
        result["bpr_midpoint"] = float("nan")
        result["bpr_origin_index"] = float("nan")

        active_gaps = []
        active_bprs = []

        for i in range(len(result)):
            candle = result.iloc[i]

            high = float(candle["high"])
            low = float(candle["low"])
            close = float(candle["close"])

            # 1. Monitor previously formed BPR zones.
            for bpr in active_bprs[:]:

                age = i - bpr["formed_at"]

                if age > self.config.max_age_bars:
                    active_bprs.remove(bpr)
                    continue

                upper = bpr["upper"]
                lower = bpr["lower"]

                # A close outside the range invalidates the BPR.
                if close > upper or close < lower:
                    result.at[
                        result.index[i], "bpr_invalidated"
                    ] = True

                    active_bprs.remove(bpr)
                    continue

                # Check for a revisit of the BPR.
                overlaps = low <= upper and high >= lower

                if overlaps:
                    result.at[
                        result.index[i], "bpr_retested"
                    ] = True

            # 2. Expire old FVGs.
            for gap in active_gaps[:]:
                if i - gap["formed_at"] > self.config.max_age_bars:
                    active_gaps.remove(gap)

            # 3. Detect new FVGs.
            if i < 2:
                continue

            previous_high = float(result.iloc[i - 2]["high"])
            previous_low = float(result.iloc[i - 2]["low"])

            new_gap = None

            if low > previous_high:
                gap_size = low - previous_high

                if gap_size >= self.config.min_gap_size:
                    new_gap = {
                        "direction": "bullish",
                        "upper": low,
                        "lower": previous_high,
                        "formed_at": i,
                    }

                    result.at[
                        result.index[i], "bullish_fvg"
                    ] = True

            elif high < previous_low:
                gap_size = previous_low - high

                if gap_size >= self.config.min_gap_size:
                    new_gap = {
                        "direction": "bearish",
                        "upper": previous_low,
                        "lower": high,
                        "formed_at": i,
                    }

                    result.at[
                        result.index[i], "bearish_fvg"
                    ] = True

            if new_gap is None:
                continue

            result.at[
                result.index[i], "fvg_upper"
            ] = new_gap["upper"]

            result.at[
                result.index[i], "fvg_lower"
            ] = new_gap["lower"]

            # 4. Compare the new FVG with previously formed
            # opposing FVGs to find a genuine overlap.
            for old_gap in active_gaps:

                if old_gap["direction"] == new_gap["direction"]:
                    continue

                overlap_upper = min(
                    old_gap["upper"],
                    new_gap["upper"]
                )

                overlap_lower = max(
                    old_gap["lower"],
                    new_gap["lower"]
                )

                overlap_size = overlap_upper - overlap_lower

                if overlap_size <= 0:
                    continue

                if overlap_size < self.config.min_overlap_size:
                    continue

                bpr = {
                    "upper": overlap_upper,
                    "lower": overlap_lower,
                    "formed_at": i,
                    "origin_index": i,
                }

                active_bprs.append(bpr)

                result.at[
                    result.index[i], "bpr_formed"
                ] = True

                result.at[
                    result.index[i], "bpr_upper"
                ] = overlap_upper

                result.at[
                    result.index[i], "bpr_lower"
                ] = overlap_lower

                result.at[
                    result.index[i], "bpr_midpoint"
                ] = (overlap_upper + overlap_lower) / 2

                result.at[
                    result.index[i], "bpr_origin_index"
                ] = i

            # 5. Register the new FVG after comparing it
            # with previously existing gaps.
            active_gaps.append(new_gap)

        return result