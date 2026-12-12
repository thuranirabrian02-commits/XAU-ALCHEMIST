
from dataclasses import dataclass

import pandas as pd

from .integrated_ict_setup_qualification_engine import (
    IntegratedICTSetupQualificationEngine,
    IntegratedICTSetupQualificationConfig,
)
from .master_signal_arbitration_engine import (
    MasterSignalArbitrationEngine,
    MasterSignalArbitrationConfig,
)
from .trade_plan_validation_engine import (
    TradePlanValidationEngine,
    TradePlanValidationConfig,
)


@dataclass
class ICTPipelineIntegrationConfig:
    qualification_config: object = None
    arbitration_config: object = None
    trade_plan_config: object = None

    def __post_init__(self):
        if self.qualification_config is not None and not isinstance(
            self.qualification_config,
            IntegratedICTSetupQualificationConfig,
        ):
            raise TypeError(
                "qualification_config must be an "
                "IntegratedICTSetupQualificationConfig instance"
            )

        if self.arbitration_config is not None and not isinstance(
            self.arbitration_config,
            MasterSignalArbitrationConfig,
        ):
            raise TypeError(
                "arbitration_config must be a "
                "MasterSignalArbitrationConfig instance"
            )

        if self.trade_plan_config is not None and not isinstance(
            self.trade_plan_config,
            TradePlanValidationConfig,
        ):
            raise TypeError(
                "trade_plan_config must be a "
                "TradePlanValidationConfig instance"
            )


class ICTPipelineIntegrationEngine:
    """
    Orchestrates the ICT qualification, arbitration and trade-plan
    validation engines.

    Processing sequence:
        1. Integrated ICT Setup Qualification.
        2. Master Signal Arbitration.
        3. Trade Plan Validation.

    The pipeline never places orders.

    A pipeline is READY only when:
        - The setup is QUALIFIED.
        - Arbitration status is APPROVED.
        - Trade-plan validation status is VALID.
        - execution_ready is True.
    """

    OUTPUT_COLUMNS = [
        "pipeline_signal",
        "pipeline_status",
        "pipeline_ready",
        "pipeline_reason",
    ]

    def __init__(self, config=None):
        if config is None:
            config = ICTPipelineIntegrationConfig()

        if not isinstance(config, ICTPipelineIntegrationConfig):
            raise TypeError(
                "config must be an ICTPipelineIntegrationConfig instance"
            )

        self.config = config

        qualification_config = (
            config.qualification_config
            or IntegratedICTSetupQualificationConfig()
        )

        arbitration_config = (
            config.arbitration_config
            or MasterSignalArbitrationConfig()
        )

        trade_plan_config = (
            config.trade_plan_config
            or TradePlanValidationConfig()
        )

        self.qualification_engine = (
            IntegratedICTSetupQualificationEngine(
                qualification_config
            )
        )

        self.arbitration_engine = MasterSignalArbitrationEngine(
            arbitration_config
        )

        self.trade_plan_engine = TradePlanValidationEngine(
            trade_plan_config
        )

    @staticmethod
    def _validate_input(data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        if data.empty:
            raise ValueError("Input DataFrame cannot be empty")

        if not data.columns.is_unique:
            raise ValueError(
                "Input DataFrame cannot contain duplicate columns"
            )

        return data.copy()

    def analyze(self, data):
        """
        Run all three engines sequentially.

        Input must contain:
            - All signal columns required by the qualification config.
            - news_blocked
            - volatility_acceptable
            - entry_price
            - stop_loss
            - take_profit
            - risk_percent
        """

        frame = self._validate_input(data)

        # Stage 1: ICT setup qualification.
        qualified = self.qualification_engine.analyze(frame)

        # Stage 2: Final signal arbitration.
        arbitrated = self.arbitration_engine.analyze(qualified)

        # Stage 3: Validate the proposed trade plan.
        validated = self.trade_plan_engine.analyze(arbitrated)

        result = validated.copy()

        pipeline_signals = []
        pipeline_statuses = []
        pipeline_ready_values = []
        pipeline_reasons = []

        for _, row in result.iterrows():
            setup_qualified = (
                row["setup_qualification"] == "QUALIFIED"
            )

            arbitration_approved = (
                row["arbitration_status"] == "APPROVED"
            )

            plan_valid = (
                row["trade_plan_status"] == "VALID"
                and bool(row["execution_ready"])
            )

            ready = (
                setup_qualified
                and arbitration_approved
                and plan_valid
            )

            if ready:
                signal = row["trade_direction"]
                status = "READY"
                reason = (
                    "Setup qualified, arbitration approved, "
                    "and trade plan validated."
                )
            else:
                signal = "NONE"
                status = "BLOCKED"

                reasons = []

                if not setup_qualified:
                    reasons.append(
                        "ICT setup did not qualify"
                    )

                if not arbitration_approved:
                    reasons.append(
                        "Master signal arbitration did not approve"
                    )

                if not plan_valid:
                    reasons.append(
                        "Trade plan validation did not pass"
                    )

                reason = "; ".join(reasons)

            pipeline_signals.append(signal)
            pipeline_statuses.append(status)
            pipeline_ready_values.append(bool(ready))
            pipeline_reasons.append(reason)

        result["pipeline_signal"] = pipeline_signals
        result["pipeline_status"] = pipeline_statuses
        result["pipeline_ready"] = pipeline_ready_values
        result["pipeline_reason"] = pipeline_reasons

        ready_series = result["pipeline_ready"]

        result.attrs["summary"] = {
            "observations": int(len(result)),
            "pipeline_ready": int(ready_series.sum()),
            "pipeline_blocked": int((~ready_series).sum()),
            "buy_signals": int(
                (result["pipeline_signal"] == "BUY").sum()
            ),
            "sell_signals": int(
                (result["pipeline_signal"] == "SELL").sum()
            ),
            "no_signals": int(
                (result["pipeline_signal"] == "NONE").sum()
            ),
        }

        return result

    def run(self, data):
        return self.analyze(data)
