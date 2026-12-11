
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RejectionBlockRetestConfig:
    """Configuration for rejection-block retest confirmation."""

    min_confirmation_score: int = 1

    liquidity_weight: int = 1
    mss_weight: int = 1
    displacement_weight: int = 1

    def __post_init__(self):
        values = (
            self.min_confirmation_score,
            self.liquidity_weight,
            self.mss_weight,
            self.displacement_weight,
        )

        if any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in values
        ):
            raise ValueError(
                "Confirmation scores and weights must be integers."
            )

        if self.min_confirmation_score < 1:
            raise ValueError(
                "min_confirmation_score must be at least 1."
            )

        if any(weight < 0 for weight in values[1:]):
            raise ValueError(
                "Confluence weights cannot be negative."
            )


class RejectionBlockRetestConfirmationEngine:
    """Detect rejection-block retests and score their confirmation."""

    REQUIRED_COLUMNS = (
        "open",
        "high",
        "low",
        "close",
        "bullish_rejection_block_lower",
        "bullish_rejection_block_upper",
        "bearish_rejection_block_lower",
        "bearish_rejection_block_upper",
    )

    CONTEXT_COLUMNS = (
        "liquidity_sweep_confirmed",
        "mss_confirmed",
        "displacement_confirmed",
    )

    OUTPUT_COLUMNS = (
        "bullish_rejection_block_retest_touched",
        "bearish_rejection_block_retest_touched",
        "bullish_rejection_block_retest_rejected",
        "bearish_rejection_block_retest_rejected",
        "bullish_rejection_block_retest_invalidated",
        "bearish_rejection_block_retest_invalidated",
        "bullish_rejection_block_retest_score",
        "bearish_rejection_block_retest_score",
        "bullish_rejection_block_retest_confirmed",
        "bearish_rejection_block_retest_confirmed",
    )

    def __init__(self, config=None):
        if config is None:
            config = RejectionBlockRetestConfig()

        if not isinstance(config, RejectionBlockRetestConfig):
            raise TypeError(
                "config must be a RejectionBlockRetestConfig instance."
            )

        self.config = config

    @staticmethod
    def _validate_ohlc(data):
        columns = ("open", "high", "low", "close")

        try:
            values = {
                column: pd.to_numeric(
                    data[column], errors="raise"
                ).to_numpy(dtype=float)
                for column in columns
            }
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Invalid OHLC values. OHLC columns must be numeric."
            ) from exc

        open_values = values["open"]
        high_values = values["high"]
        low_values = values["low"]
        close_values = values["close"]

        valid = (
            np.isfinite(open_values)
            & np.isfinite(high_values)
            & np.isfinite(low_values)
            & np.isfinite(close_values)
            & (high_values >= low_values)
            & (high_values >= open_values)
            & (high_values >= close_values)
            & (low_values <= open_values)
            & (low_values <= close_values)
        )

        if not valid.all():
            raise ValueError(
                "Invalid OHLC data: candle prices are inconsistent."
            )

        return values

    @staticmethod
    def _validate_zone(data, lower_column, upper_column):
        try:
            lower = pd.to_numeric(
                data[lower_column], errors="raise"
            ).to_numpy(dtype=float)

            upper = pd.to_numeric(
                data[upper_column], errors="raise"
            ).to_numpy(dtype=float)

        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid zone values in {lower_column} "
                f"and {upper_column}."
            ) from exc

        lower_missing = np.isnan(lower)
        upper_missing = np.isnan(upper)

        incomplete = lower_missing != upper_missing

        if incomplete.any():
            raise ValueError(
                f"{lower_column} and {upper_column} "
                "must be supplied together."
            )

        supplied = ~lower_missing

        if (
            (~np.isfinite(lower[supplied])).any()
            or (~np.isfinite(upper[supplied])).any()
        ):
            raise ValueError("Invalid zone: zone boundaries must be finite.")

        if (lower[supplied] > upper[supplied]).any():
            raise ValueError(
                f"Invalid zone: {lower_column} cannot exceed "
                f"{upper_column}."
            )

        return lower, upper, supplied

    @staticmethod
    def _validate_context(data, column):
        if column not in data.columns:
            return np.zeros(len(data), dtype=bool)

        raw = data[column].to_numpy(dtype=object)
        result = np.zeros(len(data), dtype=bool)

        for position, value in enumerate(raw):
            if pd.isna(value):
                continue

            if isinstance(value, (bool, np.bool_)):
                result[position] = bool(value)
                continue

            if isinstance(value, (int, float, np.integer, np.floating)):
                if value in (0, 1):
                    result[position] = bool(value)
                    continue

            raise ValueError(
                f"{column} must contain boolean or 0/1 values."
            )

        return result

    def generate(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if data.empty:
            raise ValueError(
                "Input DataFrame cannot be empty."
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

        result = data.copy(deep=True)

        ohlc = self._validate_ohlc(data)

        open_values = ohlc["open"]
        high_values = ohlc["high"]
        low_values = ohlc["low"]
        close_values = ohlc["close"]

        bullish_lower, bullish_upper, bullish_supplied = (
            self._validate_zone(
                data,
                "bullish_rejection_block_lower",
                "bullish_rejection_block_upper",
            )
        )

        bearish_lower, bearish_upper, bearish_supplied = (
            self._validate_zone(
                data,
                "bearish_rejection_block_lower",
                "bearish_rejection_block_upper",
            )
        )

        liquidity = self._validate_context(
            data, "liquidity_sweep_confirmed"
        )
        mss = self._validate_context(
            data, "mss_confirmed"
        )
        displacement = self._validate_context(
            data, "displacement_confirmed"
        )

        # Zone interaction: candle range overlaps the supplied zone.
        bullish_touched = (
            bullish_supplied
            & (low_values <= bullish_upper)
            & (high_values >= bullish_lower)
        )

        bearish_touched = (
            bearish_supplied
            & (low_values <= bearish_upper)
            & (high_values >= bearish_lower)
        )

        # Invalidation occurs when price closes beyond the
        # opposite boundary of the rejection block.
        bullish_invalidated = (
            bullish_supplied
            & (close_values < bullish_lower)
        )

        bearish_invalidated = (
            bearish_supplied
            & (close_values > bearish_upper)
        )

        # A bullish rejection requires a bullish candle that
        # closes above the upper boundary of its zone.
        bullish_rejected = (
            bullish_touched
            & ~bullish_invalidated
            & (close_values > open_values)
            & (close_values > bullish_upper)
        )

        # A bearish rejection requires a bearish candle that
        # closes below the lower boundary of its zone.
        bearish_rejected = (
            bearish_touched
            & ~bearish_invalidated
            & (close_values < open_values)
            & (close_values < bearish_lower)
        )

        # Confirmation score is only assigned to a valid rejection.
        bullish_score = bullish_rejected.astype(int)
        bearish_score = bearish_rejected.astype(int)

        bullish_score += (
            bullish_rejected
            & liquidity
        ).astype(int) * self.config.liquidity_weight

        bearish_score += (
            bearish_rejected
            & liquidity
        ).astype(int) * self.config.liquidity_weight

        bullish_score += (
            bullish_rejected
            & mss
        ).astype(int) * self.config.mss_weight

        bearish_score += (
            bearish_rejected
            & mss
        ).astype(int) * self.config.mss_weight

        bullish_score += (
            bullish_rejected
            & displacement
        ).astype(int) * self.config.displacement_weight

        bearish_score += (
            bearish_rejected
            & displacement
        ).astype(int) * self.config.displacement_weight

        bullish_confirmed = (
            bullish_rejected
            & (
                bullish_score
                >= self.config.min_confirmation_score
            )
        )

        bearish_confirmed = (
            bearish_rejected
            & (
                bearish_score
                >= self.config.min_confirmation_score
            )
        )

        outputs = {
            "bullish_rejection_block_retest_touched": bullish_touched,
            "bearish_rejection_block_retest_touched": bearish_touched,
            "bullish_rejection_block_retest_rejected": bullish_rejected,
            "bearish_rejection_block_retest_rejected": bearish_rejected,
            "bullish_rejection_block_retest_invalidated": bullish_invalidated,
            "bearish_rejection_block_retest_invalidated": bearish_invalidated,
            "bullish_rejection_block_retest_score": bullish_score,
            "bearish_rejection_block_retest_score": bearish_score,
            "bullish_rejection_block_retest_confirmed": bullish_confirmed,
            "bearish_rejection_block_retest_confirmed": bearish_confirmed,
        }

        for column, values in outputs.items():
            result[column] = values

        return result

    def detect(self, data):
        """Alias for generate()."""
        return self.generate(data)
