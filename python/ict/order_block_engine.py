from dataclasses import dataclass

import pandas as pd


@dataclass
class OrderBlockConfig:
    breakout_lookback: int = 10
    search_back_bars: int = 8
    atr_period: int = 14
    displacement_multiplier: float = 1.0


class OrderBlockEngine:
    """
    Detects displacement-linked order blocks.

    Bullish:
      1. A completed candle closes above the previous lookback highs.
      2. Its body meets the ATR displacement threshold.
      3. The last bearish candle in the search window becomes the OB.

    Bearish:
      1. A completed candle closes below the previous lookback lows.
      2. Its body meets the ATR displacement threshold.
      3. The last bullish candle in the search window becomes the OB.

    The block uses the full high-low range of its source candle.
    """

    REQUIRED_COLUMNS = {"open", "high", "low", "close"}

    def __init__(self, config: OrderBlockConfig | None = None):
        self.config = config or OrderBlockConfig()

        if self.config.breakout_lookback < 2:
            raise ValueError("breakout_lookback must be at least 2")

        if self.config.search_back_bars < 1:
            raise ValueError("search_back_bars must be at least 1")

        if self.config.atr_period < 1:
            raise ValueError("atr_period must be at least 1")

        if self.config.displacement_multiplier < 0:
            raise ValueError("displacement_multiplier cannot be negative")

    def validate_data(self, data: pd.DataFrame) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        missing = self.REQUIRED_COLUMNS - set(data.columns)
        if missing:
            raise ValueError(f"Missing OHLC columns: {sorted(missing)}")

        if len(data) < self.config.breakout_lookback + 1:
            raise ValueError("Not enough candles for breakout detection")

        if not data.index.is_monotonic_increasing:
            raise ValueError("Data must be chronological")

        if data[list(self.REQUIRED_COLUMNS)].isnull().any().any():
            raise ValueError("OHLC data contains missing values")

        if (data["high"] < data[["open", "close"]].max(axis=1)).any():
            raise ValueError("Invalid candle high")

        if (data["low"] > data[["open", "close"]].min(axis=1)).any():
            raise ValueError("Invalid candle low")

        if (data["high"] < data["low"]).any():
            raise ValueError("Invalid candle range")

    @staticmethod
    def _calculate_atr(data: pd.DataFrame, period: int) -> pd.Series:
        previous_close = data["close"].shift(1)

        true_range = pd.concat(
            [
                data["high"] - data["low"],
                (data["high"] - previous_close).abs(),
                (data["low"] - previous_close).abs(),
            ],
            axis=1,
        ).max(axis=1)

        return true_range.rolling(
            period,
            min_periods=period
        ).mean()

    def detect_order_blocks(self, data: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(data)

        result = data.copy()

        event_columns = [
            "bullish_order_block",
            "bearish_order_block",
            "order_block_mitigated",
            "order_block_invalidated",
        ]

        for column in event_columns:
            result[column] = False

        result["order_block_upper"] = float("nan")
        result["order_block_lower"] = float("nan")
        result["order_block_origin_index"] = float("nan")
        result["order_block_displacement"] = False
        result["order_block_direction"] = None
        result["atr"] = self._calculate_atr(
            result, self.config.atr_period
        )

        active_blocks = []
        used_origins = set()

        lookback = self.config.breakout_lookback
        search_bars = self.config.search_back_bars

        for i in range(len(result)):
            current = result.iloc[i]
            current_high = float(current["high"])
            current_low = float(current["low"])
            current_close = float(current["close"])

            # Update blocks confirmed on earlier candles.
            for block in active_blocks[:]:
                if i <= block["confirmed_at"]:
                    continue

                if block["direction"] == "bullish":
                    if current_close < block["lower"]:
                        result.iloc[
                            i, result.columns.get_loc(
                                "order_block_invalidated"
                            )
                        ] = True
                        active_blocks.remove(block)
                        continue

                    if (
                        not block["mitigation_reported"]
                        and current_low <= block["upper"]
                    ):
                        result.iloc[
                            i, result.columns.get_loc(
                                "order_block_mitigated"
                            )
                        ] = True
                        block["mitigation_reported"] = True

                else:
                    if current_close > block["upper"]:
                        result.iloc[
                            i, result.columns.get_loc(
                                "order_block_invalidated"
                            )
                        ] = True
                        active_blocks.remove(block)
                        continue

                    if (
                        not block["mitigation_reported"]
                        and current_high >= block["lower"]
                    ):
                        result.iloc[
                            i, result.columns.get_loc(
                                "order_block_mitigated"
                            )
                        ] = True
                        block["mitigation_reported"] = True

            if i < lookback:
                continue

            atr = result["atr"].iloc[i]
            if pd.isna(atr):
                continue

            body_size = abs(
                float(current["close"]) - float(current["open"])
            )

            if body_size < float(atr) * self.config.displacement_multiplier:
                continue

            previous = result.iloc[i - lookback:i]
            previous_high = float(previous["high"].max())
            previous_low = float(previous["low"].min())

            direction = None

            if current_close > previous_high:
                direction = "bullish"
            elif current_close < previous_low:
                direction = "bearish"

            if direction is None:
                continue

            # Find the last opposing candle before the breakout candle.
            search_start = max(0, i - search_bars)
            origin = None

            for j in range(i - 1, search_start - 1, -1):
                candle_open = float(result["open"].iloc[j])
                candle_close = float(result["close"].iloc[j])

                if direction == "bullish" and candle_close < candle_open:
                    origin = j
                    break

                if direction == "bearish" and candle_close > candle_open:
                    origin = j
                    break

            if origin is None:
                continue

            origin_key = (direction, origin)
            if origin_key in used_origins:
                continue

            used_origins.add(origin_key)

            upper = float(result["high"].iloc[origin])
            lower = float(result["low"].iloc[origin])

            if direction == "bullish":
                result.iloc[
                    i, result.columns.get_loc("bullish_order_block")
                ] = True
            else:
                result.iloc[
                    i, result.columns.get_loc("bearish_order_block")
                ] = True

            result.iloc[
                i, result.columns.get_loc("order_block_upper")
            ] = upper

            result.iloc[
                i, result.columns.get_loc("order_block_lower")
            ] = lower

            result.iloc[
                i, result.columns.get_loc("order_block_origin_index")
            ] = origin

            result.iloc[
                i, result.columns.get_loc("order_block_displacement")
            ] = True

            result.iloc[
                i, result.columns.get_loc("order_block_direction")
            ] = direction

            active_blocks.append({
                "direction": direction,
                "upper": upper,
                "lower": lower,
                "confirmed_at": i,
                "origin": origin,
                "mitigation_reported": False,
            })

        return result