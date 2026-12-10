from dataclasses import dataclass
import math

import pandas as pd


@dataclass
class JudasSwingConfig:
    sweep_lookback: int = 20
    min_sweep_distance: float = 0.0
    atr_period: int = 14
    min_displacement_atr: float = 1.5
    min_body_ratio: float = 0.70
    max_confirmation_bars: int = 10
    max_setup_age: int = 20


class JudasSwingEngine:
    REQUIRED_COLUMNS = [
        "open",
        "high",
        "low",
        "close",
        "directional_bias",
    ]

    OUTPUT_COLUMNS = [
        "bullish_judas_sweep",
        "bearish_judas_sweep",
        "bullish_judas_displacement",
        "bearish_judas_displacement",
        "bullish_judas_swing_confirmed",
        "bearish_judas_swing_confirmed",
        "bullish_judas_swing_invalidated",
        "bearish_judas_swing_invalidated",
        "bullish_judas_swing_expired",
        "bearish_judas_swing_expired",
        "active_judas_swing",
        "judas_swing_direction",
        "judas_swing_sweep_level",
        "judas_swing_sweep_extreme",
        "judas_swing_age",
        "judas_swing_atr",
    ]

    def __init__(self, config=None):
        self.config = config or JudasSwingConfig()
        self._validate_config()

    def _validate_config(self):
        c = self.config

        positive_integers = {
            "sweep_lookback": c.sweep_lookback,
            "atr_period": c.atr_period,
            "max_confirmation_bars": c.max_confirmation_bars,
            "max_setup_age": c.max_setup_age,
        }

        for name, value in positive_integers.items():
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive integer."
                )

        numeric_values = {
            "min_sweep_distance": c.min_sweep_distance,
            "min_displacement_atr": c.min_displacement_atr,
            "min_body_ratio": c.min_body_ratio,
        }

        for name, value in numeric_values.items():
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"{name} must be a finite number."
                )

        if c.min_sweep_distance < 0:
            raise ValueError(
                "min_sweep_distance cannot be negative."
            )

        if c.min_displacement_atr <= 0:
            raise ValueError(
                "min_displacement_atr must be greater than zero."
            )

        if not 0 < c.min_body_ratio <= 1:
            raise ValueError(
                "min_body_ratio must be greater than 0 and at most 1."
            )

    def _validate(self, data):
        if not isinstance(data, pd.DataFrame):
            raise ValueError(
                "Input data must be a pandas DataFrame."
            )

        missing = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in data.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

        if data.empty:
            return

        if not data.columns.is_unique:
            raise ValueError(
                "Input DataFrame must not contain duplicate columns."
            )

        for column in ["open", "high", "low", "close"]:
            if not pd.api.types.is_numeric_dtype(data[column]):
                raise ValueError(
                    f"{column} must contain numeric values."
                )

            finite = data[column].map(
                lambda value: (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                )
            )

            if not finite.all():
                raise ValueError(
                    f"{column} contains missing or non-finite values."
                )

        valid_biases = {"bullish", "bearish", "neutral"}

        for value in data["directional_bias"]:
            if not isinstance(value, str):
                raise ValueError(
                    "directional_bias must contain strings: "
                    "bullish, bearish or neutral."
                )

            if value.strip().lower() not in valid_biases:
                raise ValueError(
                    f"Invalid directional_bias value: {value}"
                )

        invalid_ohlc = (
            (data["high"] < data["low"])
            | (data["open"] > data["high"])
            | (data["open"] < data["low"])
            | (data["close"] > data["high"])
            | (data["close"] < data["low"])
        )

        if invalid_ohlc.any():
            raise ValueError(
                "Invalid OHLC values detected."
            )

    @staticmethod
    def _true_range(data):
        previous_close = data["close"].shift(1)

        ranges = pd.concat(
            [
                data["high"] - data["low"],
                (data["high"] - previous_close).abs(),
                (data["low"] - previous_close).abs(),
            ],
            axis=1,
        )

        return ranges.max(axis=1)

    def analyze(self, data):
        self._validate(data)

        result = data.copy()

        for column in self.OUTPUT_COLUMNS:
            if column in {
                "judas_swing_direction",
            }:
                result[column] = None
            elif column in {
                "judas_swing_sweep_level",
                "judas_swing_sweep_extreme",
                "judas_swing_age",
                "judas_swing_atr",
            }:
                result[column] = float("nan")
            else:
                result[column] = False

        if data.empty:
            return result

        c = self.config

        # All reference levels use preceding candles only.
        previous_high = (
            data["high"]
            .shift(1)
            .rolling(
                window=c.sweep_lookback,
                min_periods=c.sweep_lookback,
            )
            .max()
        )

        previous_low = (
            data["low"]
            .shift(1)
            .rolling(
                window=c.sweep_lookback,
                min_periods=c.sweep_lookback,
            )
            .min()
        )

        # ATR is shifted so the current candle cannot influence
        # its own displacement threshold.
        true_range = self._true_range(data)

        atr = (
            true_range
            .rolling(
                window=c.atr_period,
                min_periods=c.atr_period,
            )
            .mean()
            .shift(1)
        )

        biases = (
            data["directional_bias"]
            .str.strip()
            .str.lower()
        )

        tolerance = float(c.min_sweep_distance)

        pending = None

        for position in range(len(data)):
            row = data.iloc[position]

            open_price = float(row["open"])
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])

            bias = biases.iloc[position]

            prior_high = previous_high.iloc[position]
            prior_low = previous_low.iloc[position]
            current_atr = atr.iloc[position]

            # -------------------------------------------------
            # 1. Detect a liquidity sweep and reclaim.
            # -------------------------------------------------
            bullish_sweep = (
                bias == "bullish"
                and pd.notna(prior_low)
                and low < float(prior_low) - tolerance
                and close > float(prior_low)
            )

            bearish_sweep = (
                bias == "bearish"
                and pd.notna(prior_high)
                and high > float(prior_high) + tolerance
                and close < float(prior_high)
            )

            if bullish_sweep or bearish_sweep:
                if pending is not None:
                    old_direction = pending["direction"]

                    invalid_column = (
                        "bullish_judas_swing_invalidated"
                        if old_direction == "bullish"
                        else "bearish_judas_swing_invalidated"
                    )

                    result.iat[
                        position,
                        result.columns.get_loc(invalid_column)
                    ] = True

                if bullish_sweep:
                    pending = {
                        "direction": "bullish",
                        "level": float(prior_low),
                        "extreme": low,
                        "start": position,
                    }

                    result.iat[
                        position,
                        result.columns.get_loc("bullish_judas_sweep")
                    ] = True

                else:
                    pending = {
                        "direction": "bearish",
                        "level": float(prior_high),
                        "extreme": high,
                        "start": position,
                    }

                    result.iat[
                        position,
                        result.columns.get_loc("bearish_judas_sweep")
                    ] = True

            # -------------------------------------------------
            # 2. Process a pending sweep.
            # Displacement must happen after the sweep candle.
            # -------------------------------------------------
            elif pending is not None:
                direction = pending["direction"]
                age = position - pending["start"]

                if direction == "bullish":
                    invalidated_column = (
                        "bullish_judas_swing_invalidated"
                    )
                    expired_column = (
                        "bullish_judas_swing_expired"
                    )
                    displacement_column = (
                        "bullish_judas_displacement"
                    )
                    confirmed_column = (
                        "bullish_judas_swing_confirmed"
                    )

                    invalidated = (
                        close < pending["extreme"]
                    )

                    directional_candle = close > open_price

                else:
                    invalidated_column = (
                        "bearish_judas_swing_invalidated"
                    )
                    expired_column = (
                        "bearish_judas_swing_expired"
                    )
                    displacement_column = (
                        "bearish_judas_displacement"
                    )
                    confirmed_column = (
                        "bearish_judas_swing_confirmed"
                    )

                    invalidated = (
                        close > pending["extreme"]
                    )

                    directional_candle = close < open_price

                if invalidated:
                    result.iat[
                        position,
                        result.columns.get_loc(invalidated_column)
                    ] = True

                    pending = None

                elif (
                    age > c.max_confirmation_bars
                    or age > c.max_setup_age
                ):
                    result.iat[
                        position,
                        result.columns.get_loc(expired_column)
                    ] = True

                    pending = None

                elif (
                    bias == direction
                    and directional_candle
                    and pd.notna(current_atr)
                    and current_atr > 0
                ):
                    candle_range = high - low
                    candle_body = abs(close - open_price)

                    body_ratio = (
                        candle_body / candle_range
                        if candle_range > 0
                        else 0.0
                    )

                    displacement = (
                        candle_body
                        >= c.min_displacement_atr * float(current_atr)
                        and body_ratio >= c.min_body_ratio
                    )

                    if displacement:
                        result.iat[
                            position,
                            result.columns.get_loc(displacement_column)
                        ] = True

                        result.iat[
                            position,
                            result.columns.get_loc(confirmed_column)
                        ] = True

                        pending = None

            # -------------------------------------------------
            # 3. Publish pending setup information.
            # -------------------------------------------------
            if pending is not None:
                result.iat[
                    position,
                    result.columns.get_loc("active_judas_swing")
                ] = True

                result.iat[
                    position,
                    result.columns.get_loc("judas_swing_direction")
                ] = pending["direction"]

                result.iat[
                    position,
                    result.columns.get_loc("judas_swing_sweep_level")
                ] = pending["level"]

                result.iat[
                    position,
                    result.columns.get_loc("judas_swing_sweep_extreme")
                ] = pending["extreme"]

                result.iat[
                    position,
                    result.columns.get_loc("judas_swing_age")
                ] = position - pending["start"]

            if pd.notna(current_atr):
                result.iat[
                    position,
                    result.columns.get_loc("judas_swing_atr")
                ] = float(current_atr)

        return result