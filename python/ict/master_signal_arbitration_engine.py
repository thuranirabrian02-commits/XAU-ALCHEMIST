
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


@dataclass
class MasterSignalArbitrationConfig:
    minimum_score: float = 70.0
    minimum_confirmations: int = 3
    minimum_directional_difference: float = 10.0
    block_on_conflict: bool = True
    require_news_filter_passed: bool = True
    require_volatility_filter_passed: bool = True

    def __post_init__(self):
        numeric_values = {
            "minimum_score": self.minimum_score,
            "minimum_directional_difference": (
                self.minimum_directional_difference
            ),
        }

        for name, value in numeric_values.items():
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{name} must be a finite number")

        if not 0 <= self.minimum_score <= 100:
            raise ValueError("minimum_score must be between 0 and 100")

        if not 0 <= self.minimum_directional_difference <= 100:
            raise ValueError(
                "minimum_directional_difference must be between 0 and 100"
            )

        if (
            isinstance(self.minimum_confirmations, (bool, np.bool_))
            or not isinstance(
                self.minimum_confirmations,
                (int, np.integer),
            )
            or self.minimum_confirmations < 0
        ):
            raise ValueError(
                "minimum_confirmations must be a non-negative integer"
            )

        boolean_options = (
            "block_on_conflict",
            "require_news_filter_passed",
            "require_volatility_filter_passed",
        )

        for name in boolean_options:
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be a boolean")


class MasterSignalArbitrationEngine:
    """
    Final decision gate for qualified ICT setup candidates.

    Expected input is the output of the Integrated ICT Setup
    Qualification Engine.

    This engine does not place orders. It approves or rejects
    BUY and SELL candidates for downstream risk and execution systems.
    """

    REQUIRED_COLUMNS = {
        "setup_direction",
        "setup_qualification",
        "bullish_setup_score",
        "bearish_setup_score",
        "bullish_confirmation_count",
        "bearish_confirmation_count",
        "setup_conflict",
        "news_filter_passed",
        "volatility_filter_passed",
    }

    OUTPUT_COLUMNS = [
        "final_signal",
        "final_signal_direction",
        "final_signal_score",
        "opposing_signal_score",
        "directional_score_difference",
        "final_confirmation_count",
        "arbitration_status",
        "arbitration_reason",
    ]

    VALID_DIRECTIONS = {"BULLISH", "BEARISH", "NEUTRAL"}
    VALID_QUALIFICATIONS = {"QUALIFIED", "WATCHLIST", "REJECTED"}

    def __init__(self, config=None):
        if config is None:
            config = MasterSignalArbitrationConfig()

        if not isinstance(config, MasterSignalArbitrationConfig):
            raise TypeError(
                "config must be a MasterSignalArbitrationConfig instance"
            )

        self.config = config

    @staticmethod
    def _validate_boolean_column(data, column):
        values = []

        for index, value in data[column].items():
            if isinstance(value, (bool, np.bool_)):
                values.append(bool(value))
            elif (
                isinstance(value, (int, float, np.integer, np.floating))
                and not isinstance(value, (bool, np.bool_))
                and np.isfinite(value)
                and value in (0, 1)
            ):
                values.append(bool(value))
            else:
                raise ValueError(
                    f"Column '{column}' contains invalid boolean values "
                    f"at index {index}; only boolean or 0/1 values are allowed"
                )

        return pd.Series(values, index=data.index, dtype=bool)

    @staticmethod
    def _validate_numeric_column(data, column, minimum, maximum=None):
        converted = pd.to_numeric(data[column], errors="coerce")

        if converted.isna().any():
            raise ValueError(
                f"Column '{column}' must contain valid numeric values"
            )

        values = converted.to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Column '{column}' must contain finite numeric values"
            )

        if (values < minimum).any():
            raise ValueError(
                f"Column '{column}' contains values below {minimum}"
            )

        if maximum is not None and (values > maximum).any():
            raise ValueError(
                f"Column '{column}' contains values above {maximum}"
            )

        return pd.Series(values, index=data.index, dtype=float)

    def _validate_input(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        if data.empty:
            raise ValueError("Input DataFrame cannot be empty")

        if not data.columns.is_unique:
            raise ValueError("Input DataFrame cannot contain duplicate columns")

        missing = self.REQUIRED_COLUMNS.difference(data.columns)

        if missing:
            raise ValueError(
                "Missing required input columns: "
                + ", ".join(sorted(missing))
            )

        result = data.copy()

        for column in self.REQUIRED_COLUMNS:
            if result[column].isna().any():
                raise ValueError(
                    f"Column '{column}' contains missing values"
                )

        result["setup_direction"] = (
            result["setup_direction"].astype(str).str.strip().str.upper()
        )

        invalid_directions = (
            set(result["setup_direction"].unique())
            - self.VALID_DIRECTIONS
        )

        if invalid_directions:
            raise ValueError(
                "setup_direction contains invalid values: "
                + ", ".join(sorted(invalid_directions))
            )

        result["setup_qualification"] = (
            result["setup_qualification"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        invalid_qualifications = (
            set(result["setup_qualification"].unique())
            - self.VALID_QUALIFICATIONS
        )

        if invalid_qualifications:
            raise ValueError(
                "setup_qualification contains invalid values: "
                + ", ".join(sorted(invalid_qualifications))
            )

        result["bullish_setup_score"] = self._validate_numeric_column(
            result,
            "bullish_setup_score",
            minimum=0,
            maximum=100,
        )

        result["bearish_setup_score"] = self._validate_numeric_column(
            result,
            "bearish_setup_score",
            minimum=0,
            maximum=100,
        )

        result["bullish_confirmation_count"] = (
            self._validate_numeric_column(
                result,
                "bullish_confirmation_count",
                minimum=0,
            )
        )

        result["bearish_confirmation_count"] = (
            self._validate_numeric_column(
                result,
                "bearish_confirmation_count",
                minimum=0,
            )
        )

        for column in (
            "bullish_confirmation_count",
            "bearish_confirmation_count",
        ):
            values = result[column].to_numpy(dtype=float)

            if not np.equal(values, np.floor(values)).all():
                raise ValueError(
                    f"Column '{column}' must contain whole numbers"
                )

            result[column] = result[column].astype(int)

        for column in (
            "setup_conflict",
            "news_filter_passed",
            "volatility_filter_passed",
        ):
            result[column] = self._validate_boolean_column(
                result,
                column,
            )

        return result

    def _arbitrate_row(self, row):
        direction = row["setup_direction"]
        qualification = row["setup_qualification"]

        bullish_score = float(row["bullish_setup_score"])
        bearish_score = float(row["bearish_setup_score"])

        bullish_count = int(row["bullish_confirmation_count"])
        bearish_count = int(row["bearish_confirmation_count"])

        reasons = []

        if qualification != "QUALIFIED":
            reasons.append("setup is not qualified")

        if direction == "NEUTRAL":
            reasons.append("neutral direction")

            selected_score = max(bullish_score, bearish_score)
            opposing_score = min(bullish_score, bearish_score)
            score_difference = selected_score - opposing_score
            confirmation_count = max(bullish_count, bearish_count)

        elif direction == "BULLISH":
            selected_score = bullish_score
            opposing_score = bearish_score
            score_difference = bullish_score - bearish_score
            confirmation_count = bullish_count

        else:
            selected_score = bearish_score
            opposing_score = bullish_score
            score_difference = bearish_score - bullish_score
            confirmation_count = bearish_count

        if direction != "NEUTRAL":
            if selected_score < self.config.minimum_score:
                reasons.append("directional score below minimum")

            if confirmation_count < self.config.minimum_confirmations:
                reasons.append("insufficient confirmations")

            if (
                score_difference
                < self.config.minimum_directional_difference
            ):
                reasons.append(
                    "directional score advantage below minimum"
                )

        if self.config.block_on_conflict and row["setup_conflict"]:
            reasons.append("conflicting directions")

        if (
            self.config.require_news_filter_passed
            and not row["news_filter_passed"]
        ):
            reasons.append("news filter blocked")

        if (
            self.config.require_volatility_filter_passed
            and not row["volatility_filter_passed"]
        ):
            reasons.append("volatility filter blocked")

        approved = len(reasons) == 0

        if approved:
            final_signal = "BUY" if direction == "BULLISH" else "SELL"
            final_direction = direction
            status = "APPROVED"
            reason = "All arbitration checks passed"
        else:
            final_signal = "NONE"
            final_direction = "NEUTRAL"
            status = "REJECTED"
            reason = "; ".join(reasons)

        return {
            "final_signal": final_signal,
            "final_signal_direction": final_direction,
            "final_signal_score": selected_score,
            "opposing_signal_score": opposing_score,
            "directional_score_difference": score_difference,
            "final_confirmation_count": confirmation_count,
            "arbitration_status": status,
            "arbitration_reason": reason,
        }

    def analyze(self, data):
        validated = self._validate_input(data)

        result = validated.copy()

        decisions = [
            self._arbitrate_row(row)
            for _, row in validated.iterrows()
        ]

        decision_frame = pd.DataFrame(
            decisions,
            index=validated.index,
        )

        for column in self.OUTPUT_COLUMNS:
            result[column] = decision_frame[column]

        approved = result["arbitration_status"] == "APPROVED"

        result.attrs["summary"] = {
            "observations": int(len(result)),
            "approved_signals": int(approved.sum()),
            "rejected_signals": int((~approved).sum()),
            "buy_signals": int((result["final_signal"] == "BUY").sum()),
            "sell_signals": int((result["final_signal"] == "SELL").sum()),
            "no_signal": int((result["final_signal"] == "NONE").sum()),
        }

        return result

    def run(self, data):
        return self.analyze(data)
