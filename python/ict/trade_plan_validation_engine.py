
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


@dataclass
class TradePlanValidationConfig:
    minimum_reward_risk_ratio: float = 2.0
    maximum_risk_percent: float = 1.0

    def __post_init__(self):
        numeric_values = {
            "minimum_reward_risk_ratio": self.minimum_reward_risk_ratio,
            "maximum_risk_percent": self.maximum_risk_percent,
        }

        for name, value in numeric_values.items():
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(
                    value,
                    (int, float, np.integer, np.floating),
                )
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{name} must be a finite number")

        if self.minimum_reward_risk_ratio <= 0:
            raise ValueError(
                "minimum_reward_risk_ratio must be greater than zero"
            )

        if not 0 < self.maximum_risk_percent <= 100:
            raise ValueError(
                "maximum_risk_percent must be greater than zero "
                "and cannot exceed 100"
            )


class TradePlanValidationEngine:
    """
    Validates an approved signal's proposed entry, stop-loss,
    take-profit and risk percentage.

    BUY:
        stop_loss < entry_price < take_profit

    SELL:
        take_profit < entry_price < stop_loss

    This engine validates plans only. It does not place orders,
    calculate lot sizes or guarantee execution prices.
    """

    REQUIRED_COLUMNS = {
        "final_signal",
        "arbitration_status",
        "entry_price",
        "stop_loss",
        "take_profit",
        "risk_percent",
    }

    OUTPUT_COLUMNS = [
        "trade_direction",
        "risk_distance",
        "reward_distance",
        "reward_risk_ratio",
        "trade_plan_status",
        "execution_ready",
        "trade_plan_reason",
    ]

    VALID_SIGNALS = {"BUY", "SELL", "NONE"}
    VALID_ARBITRATION_STATUSES = {"APPROVED", "REJECTED"}

    def __init__(self, config=None):
        if config is None:
            config = TradePlanValidationConfig()

        if not isinstance(config, TradePlanValidationConfig):
            raise TypeError(
                "config must be a TradePlanValidationConfig instance"
            )

        self.config = config

    def _validate_input(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        if data.empty:
            raise ValueError("Input DataFrame cannot be empty")

        if not data.columns.is_unique:
            raise ValueError(
                "Input DataFrame cannot contain duplicate columns"
            )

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

        result["final_signal"] = (
            result["final_signal"].astype(str).str.strip().str.upper()
        )

        invalid_signals = (
            set(result["final_signal"].unique()) - self.VALID_SIGNALS
        )

        if invalid_signals:
            raise ValueError(
                "final_signal contains invalid values: "
                + ", ".join(sorted(invalid_signals))
            )

        result["arbitration_status"] = (
            result["arbitration_status"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        invalid_statuses = (
            set(result["arbitration_status"].unique())
            - self.VALID_ARBITRATION_STATUSES
        )

        if invalid_statuses:
            raise ValueError(
                "arbitration_status contains invalid values: "
                + ", ".join(sorted(invalid_statuses))
            )

        for column in (
            "entry_price",
            "stop_loss",
            "take_profit",
            "risk_percent",
        ):
            converted = pd.to_numeric(
                result[column],
                errors="coerce",
            )

            if converted.isna().any():
                raise ValueError(
                    f"Column '{column}' must contain valid numeric values"
                )

            values = converted.to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Column '{column}' must contain finite numeric values"
                )

            if (values <= 0).any():
                raise ValueError(
                    f"Column '{column}' must contain values greater than zero"
                )

            result[column] = converted.astype(float)

        return result

    def _validate_row(self, row):
        signal = row["final_signal"]
        arbitration = row["arbitration_status"]

        entry = float(row["entry_price"])
        stop = float(row["stop_loss"])
        target = float(row["take_profit"])
        risk_percent = float(row["risk_percent"])

        reasons = []

        if arbitration != "APPROVED":
            reasons.append("signal was not approved by arbitration")

        if signal == "NONE":
            reasons.append("no tradable signal")

        risk_distance = abs(entry - stop)
        reward_distance = abs(target - entry)

        if risk_distance == 0:
            reward_risk_ratio = 0.0
            reasons.append("entry and stop-loss cannot be equal")
        else:
            reward_risk_ratio = reward_distance / risk_distance

        if reward_distance == 0:
            reasons.append("entry and take-profit cannot be equal")

        if signal == "BUY":
            if not stop < entry:
                reasons.append(
                    "BUY stop-loss must be below entry price"
                )

            if not target > entry:
                reasons.append(
                    "BUY take-profit must be above entry price"
                )

        elif signal == "SELL":
            if not stop > entry:
                reasons.append(
                    "SELL stop-loss must be above entry price"
                )

            if not target < entry:
                reasons.append(
                    "SELL take-profit must be below entry price"
                )

        if risk_percent > self.config.maximum_risk_percent:
            reasons.append("risk percentage exceeds configured maximum")

        if (
            risk_distance > 0
            and reward_distance > 0
            and reward_risk_ratio
            < self.config.minimum_reward_risk_ratio
        ):
            reasons.append(
                "reward-to-risk ratio is below configured minimum"
            )

        approved = len(reasons) == 0

        if approved:
            status = "VALID"
            direction = signal
            reason = "All trade plan validation checks passed"
        else:
            status = "REJECTED"
            direction = "NONE"
            reason = "; ".join(reasons)

        return {
            "trade_direction": direction,
            "risk_distance": risk_distance,
            "reward_distance": reward_distance,
            "reward_risk_ratio": reward_risk_ratio,
            "trade_plan_status": status,
            "execution_ready": approved,
            "trade_plan_reason": reason,
        }

    def analyze(self, data):
        validated = self._validate_input(data)

        result = validated.copy()

        decisions = [
            self._validate_row(row)
            for _, row in validated.iterrows()
        ]

        decision_frame = pd.DataFrame(
            decisions,
            index=validated.index,
        )

        for column in self.OUTPUT_COLUMNS:
            result[column] = decision_frame[column]

        ready = result["execution_ready"]

        result.attrs["summary"] = {
            "observations": int(len(result)),
            "valid_trade_plans": int(ready.sum()),
            "rejected_trade_plans": int((~ready).sum()),
            "buy_plans": int(
                (result["trade_direction"] == "BUY").sum()
            ),
            "sell_plans": int(
                (result["trade_direction"] == "SELL").sum()
            ),
        }

        return result

    def run(self, data):
        return self.analyze(data)
