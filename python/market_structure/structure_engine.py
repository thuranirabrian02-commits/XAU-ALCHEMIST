from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass
class StructureConfig:
    # Number of candles required on either side of a swing.
    left_bars: int = 2
    right_bars: int = 2


class MarketStructureEngine:
    """
    AEGIS ALCHEMIST GOLD
    Market Structure Engine v1.0

    Detects:
    - Confirmed swing highs and lows
    - Bullish and bearish BOS
    - Bullish and bearish CHoCH
    - Current structural direction

    Only completed candles are used for confirmation.
    """

    def __init__(
        self,
        config: Optional[StructureConfig] = None
    ):
        self.config = config or StructureConfig()

        if self.config.left_bars < 1:
            raise ValueError("left_bars must be at least 1")

        if self.config.right_bars < 1:
            raise ValueError("right_bars must be at least 1")

    @staticmethod
    def validate_data(data: pd.DataFrame) -> pd.DataFrame:

        required = ["open", "high", "low", "close"]

        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        if len(data) == 0:
            raise ValueError("Market data is empty")

        data = data.copy()

        data.columns = [
            str(column).lower() for column in data.columns
        ]

        missing = [
            column for column in required
            if column not in data.columns
        ]

        if missing:
            raise ValueError(
                f"Missing OHLC columns: {missing}"
            )

        for column in required:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

        if data[required].isna().any().any():
            raise ValueError(
                "OHLC data contains missing or invalid values"
            )

        if (data["high"] < data["low"]).any():
            raise ValueError(
                "Invalid candle: high is below low"
            )

        if (
            (data["high"] < data["open"]) |
            (data["high"] < data["close"]) |
            (data["low"] > data["open"]) |
            (data["low"] > data["close"])
        ).any():
            raise ValueError("Invalid OHLC candle detected")

        if not data.index.is_monotonic_increasing:
            raise ValueError(
                "Candles must be sorted oldest to newest"
            )

        return data

    def detect_swings(
        self,
        data: pd.DataFrame
    ) -> pd.DataFrame:

        data = self.validate_data(data)

        result = data.copy()

        result["swing_high"] = float("nan")
        result["swing_low"] = float("nan")

        left = self.config.left_bars
        right = self.config.right_bars

        highs = result["high"].to_numpy()
        lows = result["low"].to_numpy()

        for current in range(left + right, len(result)):

            pivot = current - right

            left_highs = highs[pivot-left:pivot]
            right_highs = highs[pivot+1:current+1]

            left_lows = lows[pivot-left:pivot]
            right_lows = lows[pivot+1:current+1]

            # Confirmed swing high.
            if (
                highs[pivot] > left_highs.max()
                and highs[pivot] > right_highs.max()
            ):
                result.iloc[
                    current,
                    result.columns.get_loc("swing_high")
                ] = highs[pivot]

            # Confirmed swing low.
            if (
                lows[pivot] < left_lows.min()
                and lows[pivot] < right_lows.min()
            ):
                result.iloc[
                    current,
                    result.columns.get_loc("swing_low")
                ] = lows[pivot]

        return result

    def analyze(
        self,
        data: pd.DataFrame
    ) -> pd.DataFrame:

        result = self.detect_swings(data)

        result["structure_direction"] = 0
        result["structure_event"] = None
        result["broken_level"] = float("nan")

        latest_high = None
        latest_low = None

        broken_high = None
        broken_low = None

        direction = 0

        for i in range(len(result)):

            row = result.iloc[i]

            # Register only swings confirmed on this candle.
            if pd.notna(row["swing_high"]):
                latest_high = float(row["swing_high"])

            if pd.notna(row["swing_low"]):
                latest_low = float(row["swing_low"])

            event = None
            broken_level = float("nan")

            close = float(row["close"])

            previous_close = (
                float(result.iloc[i-1]["close"])
                if i > 0 else None
            )

            # Bullish structural break.
            if (
                latest_high is not None
                and latest_high != broken_high
                and close > latest_high
                and (
                    previous_close is None
                    or previous_close <= latest_high
                )
            ):

                event = (
                    "BOS_BULLISH"
                    if direction in (0, 1)
                    else "CHOCH_BULLISH"
                )

                broken_level = latest_high
                broken_high = latest_high
                direction = 1

            # Bearish structural break.
            elif (
                latest_low is not None
                and latest_low != broken_low
                and close < latest_low
                and (
                    previous_close is None
                    or previous_close >= latest_low
                )
            ):

                event = (
                    "BOS_BEARISH"
                    if direction in (0, -1)
                    else "CHOCH_BEARISH"
                )

                broken_level = latest_low
                broken_low = latest_low
                direction = -1

            result.iloc[
                i,
                result.columns.get_loc("structure_direction")
            ] = direction

            result.iloc[
                i,
                result.columns.get_loc("structure_event")
            ] = event

            result.iloc[
                i,
                result.columns.get_loc("broken_level")
            ] = broken_level

        return result

    def get_latest_structure(
        self,
        data: pd.DataFrame
    ) -> dict:

        result = self.analyze(data)

        latest = result.iloc[-1]

        direction = int(
            latest["structure_direction"]
        )

        direction_name = {
            1: "BULLISH",
            -1: "BEARISH",
            0: "UNCONFIRMED"
        }[direction]

        return {
            "direction": direction_name,
            "event": latest["structure_event"],
            "close": float(latest["close"]),
            "latest_swing_high": (
                float(result["swing_high"].dropna().iloc[-1])
                if result["swing_high"].notna().any()
                else None
            ),
            "latest_swing_low": (
                float(result["swing_low"].dropna().iloc[-1])
                if result["swing_low"].notna().any()
                else None
            )
        }