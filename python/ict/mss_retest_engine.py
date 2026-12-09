from dataclasses import dataclass
import math

import pandas as pd


@dataclass
class MSSRetestConfig:
    max_retest_bars: int = 10
    max_setup_age: int = 20
    retest_tolerance: float = 0.0
    require_directional_close: bool = True


class MSSRetestEngine:
    OUTPUT_COLUMNS = [
        "bullish_mss_retest",
        "bearish_mss_retest",
        "bullish_mss_rejection",
        "bearish_mss_rejection",
        "bullish_mss_retest_confirmed",
        "bearish_mss_retest_confirmed",
        "bullish_mss_retest_invalidated",
        "bearish_mss_retest_invalidated",
        "bullish_mss_retest_expired",
        "bearish_mss_retest_expired",
        "mss_retest_conflict",
        "active_mss_retest",
        "mss_retest_level",
        "mss_retest_age",
    ]

    BOOL_INPUTS = [
        "bullish_mss",
        "bearish_mss",
    ]

    REQUIRED_COLUMNS = [
        "high",
        "low",
        "close",
        "bullish_mss",
        "bearish_mss",
        "mss_level",
    ]

    def __init__(self, config=None):
        self.config = config or MSSRetestConfig()
        self._validate_config()

    def _validate_config(self):
        config = self.config

        if (
            not isinstance(config.max_retest_bars, int)
            or isinstance(config.max_retest_bars, bool)
            or config.max_retest_bars <= 0
        ):
            raise ValueError(
                "max_retest_bars must be a positive integer."
            )

        if (
            not isinstance(config.max_setup_age, int)
            or isinstance(config.max_setup_age, bool)
            or config.max_setup_age <= 0
        ):
            raise ValueError(
                "max_setup_age must be a positive integer."
            )

        if (
            not isinstance(config.retest_tolerance, (int, float))
            or isinstance(config.retest_tolerance, bool)
            or not math.isfinite(config.retest_tolerance)
            or config.retest_tolerance < 0
        ):
            raise ValueError(
                "retest_tolerance must be a finite, non-negative number."
            )

        if not isinstance(config.require_directional_close, bool):
            raise ValueError(
                "require_directional_close must be a boolean."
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

        for column in self.BOOL_INPUTS:
            if not pd.api.types.is_bool_dtype(data[column].dtype):
                raise ValueError(
                    f"{column} must contain boolean values."
                )

        for column in ["high", "low", "close"]:
            if not pd.api.types.is_numeric_dtype(data[column]):
                raise ValueError(
                    f"{column} must contain numeric values."
                )

            if not data[column].map(
                lambda value: math.isfinite(float(value))
            ).all():
                raise ValueError(
                    f"{column} contains non-finite values."
                )

        invalid_ohlc = (
            (data["high"] < data["low"])
            | (data["close"] > data["high"])
            | (data["close"] < data["low"])
        )

        if invalid_ohlc.any():
            raise ValueError("Invalid OHLC values detected.")

        mss_event = (
            data["bullish_mss"] | data["bearish_mss"]
        )

        invalid_level = (
            mss_event
            & (
                data["mss_level"].isna()
                | ~data["mss_level"].map(
                    lambda value: (
                        isinstance(value, (int, float))
                        and math.isfinite(float(value))
                    )
                )
            )
        )

        if invalid_level.any():
            raise ValueError(
                "Every MSS event must have a valid finite mss_level."
            )

    def analyze(self, data):
        self._validate(data)

        result = data.copy()

        for column in self.OUTPUT_COLUMNS:
            if column in {
                "mss_retest_level",
                "mss_retest_age",
            }:
                result[column] = float("nan")
            else:
                result[column] = False

        if data.empty:
            return result

        tolerance = float(self.config.retest_tolerance)
        pending = None

        for position in range(len(data)):
            row = data.iloc[position]

            bullish_mss = bool(row["bullish_mss"])
            bearish_mss = bool(row["bearish_mss"])

            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])

            # 1. Reject simultaneous MSS events.
            if bullish_mss and bearish_mss:
                result.iat[
                    position,
                    result.columns.get_loc("mss_retest_conflict")
                ] = True

                if pending is not None:
                    invalid_column = (
                        "bullish_mss_retest_invalidated"
                        if pending["direction"] == "bullish"
                        else "bearish_mss_retest_invalidated"
                    )

                    result.iat[
                        position,
                        result.columns.get_loc(invalid_column)
                    ] = True

                pending = None

            # 2. Opposing MSS cancels an existing setup.
            elif pending is not None and (
                (
                    pending["direction"] == "bullish"
                    and bearish_mss
                )
                or (
                    pending["direction"] == "bearish"
                    and bullish_mss
                )
            ):
                result.iat[
                    position,
                    result.columns.get_loc("mss_retest_conflict")
                ] = True

                invalid_column = (
                    "bullish_mss_retest_invalidated"
                    if pending["direction"] == "bullish"
                    else "bearish_mss_retest_invalidated"
                )

                result.iat[
                    position,
                    result.columns.get_loc(invalid_column)
                ] = True

                pending = None

            # 3. Register a new MSS.
            elif pending is None:
                if bullish_mss:
                    pending = {
                        "direction": "bullish",
                        "level": float(row["mss_level"]),
                        "start": position,
                    }

                elif bearish_mss:
                    pending = {
                        "direction": "bearish",
                        "level": float(row["mss_level"]),
                        "start": position,
                    }

            # 4. Process the pending retest.
            elif pending is not None:
                direction = pending["direction"]
                level = pending["level"]
                age = position - pending["start"]

                if direction == "bullish":
                    retest_column = "bullish_mss_retest"
                    rejection_column = "bullish_mss_rejection"
                    confirmed_column = (
                        "bullish_mss_retest_confirmed"
                    )
                    invalidated_column = (
                        "bullish_mss_retest_invalidated"
                    )
                    expired_column = (
                        "bullish_mss_retest_expired"
                    )

                    touched = (
                        low <= level + tolerance
                        and high >= level - tolerance
                    )

                    directional_close = close > level

                    # A touched level may confirm when directional
                    # close confirmation is disabled.
                    invalidated = (
                        close < level - tolerance
                        and (
                            not touched
                            or self.config.require_directional_close
                        )
                    )

                else:
                    retest_column = "bearish_mss_retest"
                    rejection_column = "bearish_mss_rejection"
                    confirmed_column = (
                        "bearish_mss_retest_confirmed"
                    )
                    invalidated_column = (
                        "bearish_mss_retest_invalidated"
                    )
                    expired_column = (
                        "bearish_mss_retest_expired"
                    )

                    touched = (
                        high >= level - tolerance
                        and low <= level + tolerance
                    )

                    directional_close = close < level

                    invalidated = (
                        close > level + tolerance
                        and (
                            not touched
                            or self.config.require_directional_close
                        )
                    )

                # 5. Expire setups exceeding either age limit.
                if (
                    age > self.config.max_retest_bars
                    or age > self.config.max_setup_age
                ):
                    result.iat[
                        position,
                        result.columns.get_loc(expired_column)
                    ] = True

                    pending = None

                # 6. Invalidate failed retests.
                elif invalidated:
                    result.iat[
                        position,
                        result.columns.get_loc(invalidated_column)
                    ] = True

                    pending = None

                # 7. Process a valid retest.
                elif touched:
                    result.iat[
                        position,
                        result.columns.get_loc(retest_column)
                    ] = True

                    if directional_close:
                        result.iat[
                            position,
                            result.columns.get_loc(rejection_column)
                        ] = True

                    if (
                        directional_close
                        or not self.config.require_directional_close
                    ):
                        result.iat[
                            position,
                            result.columns.get_loc(confirmed_column)
                        ] = True

                        pending = None

            # 8. Publish pending setup state.
            if pending is not None:
                result.iat[
                    position,
                    result.columns.get_loc("active_mss_retest")
                ] = True

                result.iat[
                    position,
                    result.columns.get_loc("mss_retest_level")
                ] = pending["level"]

                result.iat[
                    position,
                    result.columns.get_loc("mss_retest_age")
                ] = position - pending["start"]

        return result