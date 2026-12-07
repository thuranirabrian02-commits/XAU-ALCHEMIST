from dataclasses import dataclass
import pandas as pd


@dataclass
class DisplacementLiquiditySequenceConfig:
    max_confirmation_bars: int = 10
    require_close_direction: bool = True

    def __post_init__(self):
        if (
            isinstance(self.max_confirmation_bars, bool)
            or not isinstance(self.max_confirmation_bars, int)
            or self.max_confirmation_bars < 1
        ):
            raise ValueError("max_confirmation_bars must be an integer >= 1")

        if not isinstance(self.require_close_direction, bool):
            raise ValueError("require_close_direction must be boolean")


class DisplacementLiquiditySequenceEngine:
    REQUIRED_COLUMNS = [
        "open",
        "high",
        "low",
        "close",
        "bullish_sweep",
        "bearish_sweep",
        "bullish_displacement",
        "bearish_displacement",
    ]

    OUTPUT_COLUMNS = [
        "bullish_sequence_swept",
        "bearish_sequence_swept",
        "bullish_sequence_confirmed",
        "bearish_sequence_confirmed",
        "bullish_sequence_invalidated",
        "bearish_sequence_invalidated",
        "bullish_sequence_expired",
        "bearish_sequence_expired",
        "sequence_conflict",
        "sequence_direction",
        "sequence_phase",
        "sequence_origin_index",
        "sequence_age",
        "sequence_sweep_high",
        "sequence_sweep_low",
        "sequence_displacement_index",
    ]

    def __init__(self, config=None):
        self.config = config or DisplacementLiquiditySequenceConfig()

    def _validate(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        missing = [
            column for column in self.REQUIRED_COLUMNS
            if column not in data.columns
        ]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        if not data.index.is_unique:
            raise ValueError("DataFrame index must be unique")

        if not data.index.is_monotonic_increasing:
            raise ValueError("DataFrame index must be increasing")

        if data.empty:
            return

        for column in ["open", "high", "low", "close"]:
            values = pd.to_numeric(data[column], errors="coerce")

            if values.isna().any():
                raise ValueError(f"{column} contains invalid values")

            if not values.map(lambda value: pd.notna(value) and abs(value) != float("inf")).all():
                raise ValueError(f"{column} contains non-finite values")

        prices = data[["open", "high", "low", "close"]].astype(float)

        invalid = (
            (prices["high"] < prices["low"])
            | (prices["high"] < prices["open"])
            | (prices["high"] < prices["close"])
            | (prices["low"] > prices["open"])
            | (prices["low"] > prices["close"])
        )

        if invalid.any():
            raise ValueError("Invalid OHLC candle data")

    def run(self, data):
        self._validate(data)

        result = data.copy()

        for column in self.OUTPUT_COLUMNS:
            if column in [
                "sequence_direction",
                "sequence_phase",
            ]:
                result[column] = None
            elif column in [
                "sequence_origin_index",
                "sequence_displacement_index",
            ]:
                result[column] = pd.Series(
                    [None] * len(result),
                    index=result.index,
                    dtype="object",
                )
            else:
                result[column] = False

        result["sequence_age"] = pd.Series(
            [None] * len(result),
            index=result.index,
            dtype="object",
        )

        result["sequence_sweep_high"] = float("nan")
        result["sequence_sweep_low"] = float("nan")

        if result.empty:
            return result

        pending = []

        for i in range(len(result)):
            index = result.index[i]
            row = result.iloc[i]

            open_price = float(row["open"])
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])

            bullish_sweep = bool(row["bullish_sweep"]) if pd.notna(row["bullish_sweep"]) else False
            bearish_sweep = bool(row["bearish_sweep"]) if pd.notna(row["bearish_sweep"]) else False
            bullish_displacement = bool(row["bullish_displacement"]) if pd.notna(row["bullish_displacement"]) else False
            bearish_displacement = bool(row["bearish_displacement"]) if pd.notna(row["bearish_displacement"]) else False

            confirmed_directions = set()
            active_directions = set()

            # Evaluate only setups created on earlier candles.
            for setup in pending[:]:
                age = i - setup["sweep_position"]
                direction = setup["direction"]

                if direction == "bullish":
                    invalidated = close < setup["sweep_low"]
                    displacement = bullish_displacement

                    if self.config.require_close_direction:
                        displacement = displacement and close > open_price

                else:
                    invalidated = close > setup["sweep_high"]
                    displacement = bearish_displacement

                    if self.config.require_close_direction:
                        displacement = displacement and close < open_price

                if invalidated:
                    result.at[
                        index,
                        f"{direction}_sequence_invalidated"
                    ] = True
                    result.at[index, "sequence_phase"] = "invalidated"
                    pending.remove(setup)
                    continue

                if age > self.config.max_confirmation_bars:
                    result.at[
                        index,
                        f"{direction}_sequence_expired"
                    ] = True
                    result.at[index, "sequence_phase"] = "expired"
                    pending.remove(setup)
                    continue

                if displacement:
                    result.at[
                        index,
                        f"{direction}_sequence_confirmed"
                    ] = True

                    result.at[index, "sequence_phase"] = "confirmed"
                    result.at[index, "sequence_direction"] = direction
                    result.at[index, "sequence_origin_index"] = setup["origin_index"]
                    result.at[index, "sequence_age"] = age
                    result.at[index, "sequence_sweep_high"] = setup["sweep_high"]
                    result.at[index, "sequence_sweep_low"] = setup["sweep_low"]
                    result.at[index, "sequence_displacement_index"] = index

                    confirmed_directions.add(direction)
                    pending.remove(setup)
                    continue

                active_directions.add(direction)

                result.at[index, "sequence_phase"] = "awaiting_displacement"
                result.at[index, "sequence_direction"] = direction
                result.at[index, "sequence_origin_index"] = setup["origin_index"]
                result.at[index, "sequence_age"] = age
                result.at[index, "sequence_sweep_high"] = setup["sweep_high"]
                result.at[index, "sequence_sweep_low"] = setup["sweep_low"]

            # Simultaneous opposing sweeps are ambiguous.
            if bullish_sweep and bearish_sweep:
                result.at[index, "sequence_conflict"] = True
                result.at[index, "sequence_phase"] = "conflict"
                continue

            # Register new bullish sweep after evaluating old setups.
            if bullish_sweep:
                setup = {
                    "direction": "bullish",
                    "sweep_position": i,
                    "origin_index": index,
                    "sweep_high": high,
                    "sweep_low": low,
                }

                pending.append(setup)
                result.at[index, "bullish_sequence_swept"] = True
                result.at[index, "sequence_phase"] = "swept"
                result.at[index, "sequence_direction"] = "bullish"
                result.at[index, "sequence_origin_index"] = index
                result.at[index, "sequence_age"] = 0
                result.at[index, "sequence_sweep_high"] = high
                result.at[index, "sequence_sweep_low"] = low

            # Register new bearish sweep after evaluating old setups.
            elif bearish_sweep:
                setup = {
                    "direction": "bearish",
                    "sweep_position": i,
                    "origin_index": index,
                    "sweep_high": high,
                    "sweep_low": low,
                }

                pending.append(setup)
                result.at[index, "bearish_sequence_swept"] = True
                result.at[index, "sequence_phase"] = "swept"
                result.at[index, "sequence_direction"] = "bearish"
                result.at[index, "sequence_origin_index"] = index
                result.at[index, "sequence_age"] = 0
                result.at[index, "sequence_sweep_high"] = high
                result.at[index, "sequence_sweep_low"] = low

            if (
                result.at[index, "bullish_sequence_confirmed"]
                and result.at[index, "bearish_sequence_confirmed"]
            ):
                result.at[index, "sequence_conflict"] = True
                result.at[index, "sequence_phase"] = "conflict"
                result.at[index, "sequence_direction"] = None

        return result