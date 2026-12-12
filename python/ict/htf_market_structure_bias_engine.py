
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd


@dataclass
class HTFMarketStructureBiasConfig:
    timeframe_weights: dict[str, float] = field(
        default_factory=lambda: {
            "D1": 4.0,
            "H4": 3.0,
            "H1": 2.0,
            "M15": 1.0,
        }
    )
    required_timeframes: tuple[str, ...] = ("D1", "H4")
    minimum_score: float = 4.0
    minimum_timeframes: int = 2
    require_required_timeframe_alignment: bool = True


class HTFMarketStructureBiasEngine:
    REQUIRED_COLUMNS = {
        "bullish_structure",
        "bearish_structure",
    }

    VALID_TIMEFRAMES = {"D1", "H4", "H1", "M15", "M5"}

    def __init__(
        self,
        config: HTFMarketStructureBiasConfig | None = None,
    ):
        self.config = config or HTFMarketStructureBiasConfig()
        self._validate_config()

    def _validate_config(self) -> None:
        config = self.config

        if not isinstance(config.timeframe_weights, dict):
            raise TypeError("timeframe_weights must be a dictionary.")

        if not config.timeframe_weights:
            raise ValueError("timeframe_weights cannot be empty.")

        for timeframe, weight in config.timeframe_weights.items():
            if timeframe not in self.VALID_TIMEFRAMES:
                raise ValueError(f"Unsupported timeframe: {timeframe}")

            if (
                isinstance(weight, bool)
                or not isinstance(weight, Real)
                or not isfinite(float(weight))
                or weight <= 0
            ):
                raise ValueError(
                    f"Weight for {timeframe} must be a positive finite number."
                )

        if not isinstance(config.required_timeframes, tuple):
            raise TypeError("required_timeframes must be a tuple.")

        if len(set(config.required_timeframes)) != len(
            config.required_timeframes
        ):
            raise ValueError("required_timeframes cannot contain duplicates.")

        for timeframe in config.required_timeframes:
            if timeframe not in config.timeframe_weights:
                raise ValueError(
                    f"Required timeframe {timeframe} must have a configured weight."
                )

        if (
            isinstance(config.minimum_score, bool)
            or not isinstance(config.minimum_score, Real)
            or not isfinite(float(config.minimum_score))
            or not 0 < config.minimum_score <= 100
        ):
            raise ValueError(
                "minimum_score must be greater than 0 and at most 100."
            )

        if (
            isinstance(config.minimum_timeframes, bool)
            or not isinstance(config.minimum_timeframes, int)
            or config.minimum_timeframes < 1
        ):
            raise ValueError("minimum_timeframes must be a positive integer.")

        if not isinstance(
            config.require_required_timeframe_alignment, bool
        ):
            raise TypeError(
                "require_required_timeframe_alignment must be boolean."
            )

    @staticmethod
    def _validate_data(data: pd.DataFrame, timeframe: str) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError(
                f"{timeframe} data must be a pandas DataFrame."
            )

        if data.empty:
            raise ValueError(f"{timeframe} data cannot be empty.")

        missing = (
            HTFMarketStructureBiasEngine.REQUIRED_COLUMNS
            - set(data.columns)
        )

        if missing:
            raise ValueError(
                f"{timeframe} data is missing required columns: "
                f"{sorted(missing)}"
            )

        for column in HTFMarketStructureBiasEngine.REQUIRED_COLUMNS:
            values = data[column]

            if values.isna().any():
                raise ValueError(
                    f"{timeframe} column {column} cannot contain missing values."
                )

            valid = values.map(
                lambda value: (
                    isinstance(value, (bool, np.bool_, Real))
                    and value in (0, 1, False, True)
                )
            )

            if not valid.all():
                raise ValueError(
                    f"{timeframe} column {column} must contain "
                    "boolean or 0/1 values."
                )

    @staticmethod
    def _latest_structure(
        data: pd.DataFrame,
    ) -> tuple[bool, bool]:
        latest = data.iloc[-1]

        return (
            bool(latest["bullish_structure"]),
            bool(latest["bearish_structure"]),
        )

    def analyze(
        self,
        timeframe_data: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:

        if not isinstance(timeframe_data, dict):
            raise TypeError("timeframe_data must be a dictionary.")

        if not timeframe_data:
            raise ValueError("timeframe_data cannot be empty.")

        unknown = (
            set(timeframe_data) - set(self.config.timeframe_weights)
        )

        if unknown:
            raise ValueError(
                f"Unconfigured timeframes supplied: {sorted(unknown)}"
            )

        available = []
        bullish = []
        bearish = []
        conflicts = []
        neutral = []

        for timeframe, data in timeframe_data.items():
            self._validate_data(data, timeframe)

            bullish_flag, bearish_flag = self._latest_structure(data)
            available.append(timeframe)

            if bullish_flag and bearish_flag:
                conflicts.append(timeframe)
            elif bullish_flag:
                bullish.append(timeframe)
            elif bearish_flag:
                bearish.append(timeframe)
            else:
                neutral.append(timeframe)

        available_weight = sum(
            self.config.timeframe_weights[tf]
            for tf in available
        )

        bullish_weight = sum(
            self.config.timeframe_weights[tf]
            for tf in bullish
        )

        bearish_weight = sum(
            self.config.timeframe_weights[tf]
            for tf in bearish
        )

        bullish_score = (
            bullish_weight / available_weight * 100
            if available_weight
            else 0.0
        )

        bearish_score = (
            bearish_weight / available_weight * 100
            if available_weight
            else 0.0
        )

        bullish_required = all(
            tf in bullish
            for tf in self.config.required_timeframes
        )

        bearish_required = all(
            tf in bearish
            for tf in self.config.required_timeframes
        )

        global_conflict = bool(conflicts) or (
            bool(bullish) and bool(bearish)
        )

        if global_conflict:
            direction = "conflicting"
        elif bullish and not bearish:
            direction = "bullish"
        elif bearish and not bullish:
            direction = "bearish"
        else:
            direction = "neutral"

        bullish_confirmed = (
            direction == "bullish"
            and len(bullish) >= self.config.minimum_timeframes
            and bullish_score >= self.config.minimum_score
            and (
                not self.config.require_required_timeframe_alignment
                or bullish_required
            )
        )

        bearish_confirmed = (
            direction == "bearish"
            and len(bearish) >= self.config.minimum_timeframes
            and bearish_score >= self.config.minimum_score
            and (
                not self.config.require_required_timeframe_alignment
                or bearish_required
            )
        )

        signal = bullish_confirmed or bearish_confirmed

        result = {
            "available_timeframes": (tuple(available),),
            "bullish_timeframes": (tuple(bullish),),
            "bearish_timeframes": (tuple(bearish),),
            "neutral_timeframes": (tuple(neutral),),
            "conflicting_timeframes": (tuple(conflicts),),
            "available_timeframe_count": (len(available),),
            "bullish_timeframe_count": (len(bullish),),
            "bearish_timeframe_count": (len(bearish),),
            "neutral_timeframe_count": (len(neutral),),
            "available_weight": (available_weight,),
            "bullish_weight": (bullish_weight,),
            "bearish_weight": (bearish_weight,),
            "bullish_bias_score": (bullish_score,),
            "bearish_bias_score": (bearish_score,),
            "bullish_required_timeframes_aligned": (
                bullish_required,
            ),
            "bearish_required_timeframes_aligned": (
                bearish_required,
            ),
            "market_structure_conflict": (global_conflict,),
            "market_structure_bias": (direction,),
            "bullish_market_structure_confirmed": (
                bullish_confirmed,
            ),
            "bearish_market_structure_confirmed": (
                bearish_confirmed,
            ),
            "market_structure_bias_signal": (signal,),
        }

        return pd.DataFrame(result)

    def run(
        self,
        timeframe_data: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        return self.analyze(timeframe_data)
