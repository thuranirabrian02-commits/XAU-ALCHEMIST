
from dataclasses import dataclass
from math import isclose

import numpy as np
import pandas as pd


@dataclass
class VolatilityRegimeDetectionConfig:
    atr_period: int = 14
    baseline_period: int = 50
    low_volatility_quantile: float = 0.25
    high_volatility_quantile: float = 0.75
    price_precision: int = 8


class VolatilityRegimeDetectionEngine:

    REQUIRED_COLUMNS = {
        "high",
        "low",
        "close",
    }

    OUTPUT_COLUMNS = [
        "true_range",
        "atr",
        "atr_percent",
        "low_volatility_threshold",
        "high_volatility_threshold",
        "volatility_regime",
        "volatility_expanding",
        "volatility_contracting",
    ]

    def __init__(
        self,
        config: VolatilityRegimeDetectionConfig | None = None,
    ):
        self.config = config or VolatilityRegimeDetectionConfig()
        self._validate_config()

    def _validate_config(self):

        if (
            not isinstance(self.config.atr_period, int)
            or isinstance(self.config.atr_period, bool)
            or self.config.atr_period < 1
        ):
            raise ValueError(
                "atr_period must be an integer of at least 1"
            )

        if (
            not isinstance(self.config.baseline_period, int)
            or isinstance(self.config.baseline_period, bool)
            or self.config.baseline_period < 2
        ):
            raise ValueError(
                "baseline_period must be an integer of at least 2"
            )

        low_q = self.config.low_volatility_quantile
        high_q = self.config.high_volatility_quantile

        if not 0 < low_q < 1:
            raise ValueError(
                "low_volatility_quantile must be between 0 and 1"
            )

        if not 0 < high_q < 1:
            raise ValueError(
                "high_volatility_quantile must be between 0 and 1"
            )

        if low_q >= high_q:
            raise ValueError(
                "low_volatility_quantile must be less than "
                "high_volatility_quantile"
            )

        precision = self.config.price_precision

        if (
            not isinstance(precision, int)
            or isinstance(precision, bool)
            or not 0 <= precision <= 12
        ):
            raise ValueError(
                "price_precision must be an integer between 0 and 12"
            )

    def _validate_data(self, data: pd.DataFrame) -> pd.DataFrame:

        if not isinstance(data, pd.DataFrame):
            raise TypeError(
                "Input data must be a pandas DataFrame"
            )

        missing_columns = self.REQUIRED_COLUMNS.difference(
            data.columns
        )

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {sorted(missing_columns)}"
            )

        if data.empty:
            raise ValueError(
                "Input data cannot be empty"
            )

        if not data.index.is_monotonic_increasing:
            raise ValueError(
                "Data index must be chronological"
            )

        frame = data.copy()

        for column in self.REQUIRED_COLUMNS:
            frame[column] = pd.to_numeric(
                frame[column],
                errors="coerce",
            )

        prices = frame[
            ["high", "low", "close"]
        ]

        if prices.isna().any().any():
            raise ValueError(
                "Price columns cannot contain missing values"
            )

        if not np.isfinite(prices.to_numpy(dtype=float)).all():
            raise ValueError(
                "Price columns must contain only finite values"
            )

        if (prices <= 0).any().any():
            raise ValueError(
                "Prices must be positive"
            )

        if (frame["high"] < frame["low"]).any():
            raise ValueError(
                "high cannot be lower than low"
            )

        close_outside_range = (
            (frame["close"] < frame["low"])
            | (frame["close"] > frame["high"])
        )

        if close_outside_range.any():
            raise ValueError(
                "close must be between high and low"
            )

        return frame

    def _calculate_true_range(
        self,
        frame: pd.DataFrame,
    ) -> pd.Series:

        previous_close = frame["close"].shift(1)

        high_low = (
            frame["high"] - frame["low"]
        )

        high_previous_close = (
            frame["high"] - previous_close
        ).abs()

        low_previous_close = (
            frame["low"] - previous_close
        ).abs()

        true_range = pd.concat(
            [
                high_low,
                high_previous_close,
                low_previous_close,
            ],
            axis=1,
        ).max(axis=1)

        # The first candle has no previous close.
        # Its true range is therefore high minus low.
        true_range.iloc[0] = (
            frame["high"].iloc[0]
            - frame["low"].iloc[0]
        )

        return true_range

    def _calculate_atr(
        self,
        true_range: pd.Series,
    ) -> pd.Series:

        return true_range.rolling(
            window=self.config.atr_period,
            min_periods=self.config.atr_period,
        ).mean()

    def _classify_regimes(
        self,
        frame: pd.DataFrame,
    ) -> list:

        regimes = []

        for i in range(len(frame)):

            current = frame["atr_percent"].iloc[i]

            low = frame[
                "low_volatility_threshold"
            ].iloc[i]

            high = frame[
                "high_volatility_threshold"
            ].iloc[i]

            if (
                pd.isna(current)
                or pd.isna(low)
                or pd.isna(high)
            ):
                regimes.append("insufficient_data")
                continue

            # When both historical thresholds are equal,
            # compare current volatility directly to them.
            if (
                isclose(
                    float(low),
                    float(high),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            ):

                if isclose(
                    float(current),
                    float(low),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                ):
                    regimes.append("normal_volatility")

                elif current < low:
                    regimes.append("low_volatility")

                else:
                    regimes.append("high_volatility")

            elif current <= low:
                regimes.append("low_volatility")

            elif current >= high:
                regimes.append("high_volatility")

            else:
                regimes.append("normal_volatility")

        return regimes

    def _calculate_volatility_direction(
        self,
        frame: pd.DataFrame,
    ):

        expanding = []
        contracting = []

        for i in range(len(frame)):

            if i == 0:
                expanding.append(False)
                contracting.append(False)
                continue

            current = frame["atr_percent"].iloc[i]
            previous = frame["atr_percent"].iloc[i - 1]

            if pd.isna(current) or pd.isna(previous):
                expanding.append(False)
                contracting.append(False)
                continue

            expanding.append(
                bool(current > previous)
            )

            contracting.append(
                bool(current < previous)
            )

        return expanding, contracting

    def _build_summary(
        self,
        frame: pd.DataFrame,
    ) -> dict:

        latest = frame.iloc[-1]

        valid_observations = int(
            frame["volatility_regime"]
            .isin(
                [
                    "low_volatility",
                    "normal_volatility",
                    "high_volatility",
                ]
            )
            .sum()
        )

        insufficient_observations = int(
            (
                frame["volatility_regime"]
                == "insufficient_data"
            ).sum()
        )

        def safe_float(value):
            if pd.isna(value):
                return None
            return float(value)

        return {
            "latest_volatility_regime": (
                latest["volatility_regime"]
            ),
            "latest_atr": safe_float(
                latest["atr"]
            ),
            "latest_atr_percent": safe_float(
                latest["atr_percent"]
            ),
            "latest_low_threshold": safe_float(
                latest["low_volatility_threshold"]
            ),
            "latest_high_threshold": safe_float(
                latest["high_volatility_threshold"]
            ),
            "volatility_expanding": bool(
                latest["volatility_expanding"]
            ),
            "volatility_contracting": bool(
                latest["volatility_contracting"]
            ),
            "valid_regime_observations": (
                valid_observations
            ),
            "insufficient_data_observations": (
                insufficient_observations
            ),
        }

    def analyze(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:

        frame = self._validate_data(data)

        # True Range
        frame["true_range"] = (
            self._calculate_true_range(frame)
        )

        # Average True Range
        frame["atr"] = (
            self._calculate_atr(
                frame["true_range"]
            )
        )

        # ATR as a percentage of closing price
        frame["atr_percent"] = (
            frame["atr"] / frame["close"]
        ) * 100.0

        # Historical volatility baseline.
        # Shift ensures the current candle is excluded.
        historical_volatility = (
            frame["atr_percent"].shift(1)
        )

        frame["low_volatility_threshold"] = (
            historical_volatility
            .rolling(
                window=self.config.baseline_period,
                min_periods=self.config.baseline_period,
            )
            .quantile(
                self.config.low_volatility_quantile
            )
        )

        frame["high_volatility_threshold"] = (
            historical_volatility
            .rolling(
                window=self.config.baseline_period,
                min_periods=self.config.baseline_period,
            )
            .quantile(
                self.config.high_volatility_quantile
            )
        )

        # Regime classification
        frame["volatility_regime"] = (
            self._classify_regimes(frame)
        )

        # Volatility expansion and contraction
        expanding, contracting = (
            self._calculate_volatility_direction(frame)
        )

        frame["volatility_expanding"] = expanding
        frame["volatility_contracting"] = contracting

        # Numerical precision
        numeric_columns = [
            "true_range",
            "atr",
            "atr_percent",
            "low_volatility_threshold",
            "high_volatility_threshold",
        ]

        for column in numeric_columns:
            frame[column] = frame[column].round(
                self.config.price_precision
            )

        # Summary
        frame.attrs["summary"] = (
            self._build_summary(frame)
        )

        result = frame[self.OUTPUT_COLUMNS].copy()
        result.attrs["summary"] = frame.attrs["summary"]
        return result

    def run(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:

        return self.analyze(data)
