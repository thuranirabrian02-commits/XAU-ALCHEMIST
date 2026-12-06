from dataclasses import dataclass

import pandas as pd


@dataclass
class LiquidityReversalConfig:
    max_confirmation_bars: int = 10
    require_displacement: bool = True
    require_mss: bool = True
    require_fvg: bool = False


class LiquidityReversalEngine:
    """
    Tracks a liquidity-sweep reversal setup.

    A setup begins with a sweep. Confirmation events must occur
    on later candles. A completed setup is consumed once.
    """

    REQUIRED_COLUMNS = [
        "bullish_sweep",
        "bearish_sweep",
        "bullish_displacement",
        "bearish_displacement",
        "bullish_mss",
        "bearish_mss",
        "bullish_fvg",
        "bearish_fvg",
    ]

    def __init__(self, config=None):
        self.config = config or LiquidityReversalConfig()

        if self.config.max_confirmation_bars < 1:
            raise ValueError("max_confirmation_bars must be at least 1")

    @staticmethod
    def _is_true(value):
        return pd.notna(value) and bool(value)

    def _new_setup(self, index):
        return {
            "sweep_index": index,
            "displacement_confirmed": False,
            "mss_confirmed": False,
            "fvg_confirmed": False,
        }

    def _is_complete(self, setup):
        checks = []

        if self.config.require_displacement:
            checks.append(setup["displacement_confirmed"])

        if self.config.require_mss:
            checks.append(setup["mss_confirmed"])

        if self.config.require_fvg:
            checks.append(setup["fvg_confirmed"])

        return all(checks)

    def run(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")

        missing = [
            column for column in self.REQUIRED_COLUMNS
            if column not in data.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

        result = data.copy()

        output_columns = [
            "bullish_reversal_setup",
            "bearish_reversal_setup",
            "bullish_setup_displacement",
            "bearish_setup_displacement",
            "bullish_setup_mss",
            "bearish_setup_mss",
            "bullish_setup_fvg",
            "bearish_setup_fvg",
            "bullish_setup_expired",
            "bearish_setup_expired",
            "reversal_setup_conflict",
            "reversal_setup_direction",
            "reversal_setup_origin_index",
            "reversal_setup_age",
        ]

        for column in output_columns:
            result[column] = False if column not in (
                "reversal_setup_direction",
                "reversal_setup_origin_index",
                "reversal_setup_age",
            ) else None

        active = {
            "bullish": None,
            "bearish": None,
        }

        for i in range(len(result)):
            row = result.iloc[i]

            for direction in ("bullish", "bearish"):
                setup = active[direction]

                if setup is None:
                    continue

                age = i - setup["sweep_index"]
                result.at[result.index[i], "reversal_setup_age"] = age

                if age > self.config.max_confirmation_bars:
                    result.at[
                        result.index[i],
                        f"{direction}_setup_expired"
                    ] = True
                    active[direction] = None
                    continue

                displacement_col = f"{direction}_displacement"
                mss_col = f"{direction}_mss"
                fvg_col = f"{direction}_fvg"

                if self._is_true(row[displacement_col]):
                    setup["displacement_confirmed"] = True

                if self._is_true(row[mss_col]):
                    setup["mss_confirmed"] = True

                if self._is_true(row[fvg_col]):
                    setup["fvg_confirmed"] = True

                result.at[
                    result.index[i],
                    f"{direction}_setup_displacement"
                ] = setup["displacement_confirmed"]

                result.at[
                    result.index[i],
                    f"{direction}_setup_mss"
                ] = setup["mss_confirmed"]

                result.at[
                    result.index[i],
                    f"{direction}_setup_fvg"
                ] = setup["fvg_confirmed"]

                if self._is_complete(setup):
                    result.at[
                        result.index[i],
                        f"{direction}_reversal_setup"
                    ] = True

                    result.at[
                        result.index[i],
                        "reversal_setup_direction"
                    ] = direction

                    result.at[
                        result.index[i],
                        "reversal_setup_origin_index"
                    ] = setup["sweep_index"]

                    active[direction] = None

            # Register new sweeps only after processing existing setups.
            # This prevents same-candle confirmation of a new sweep.
            for direction in ("bullish", "bearish"):
                sweep_col = f"{direction}_sweep"

                if self._is_true(row[sweep_col]):
                    active[direction] = self._new_setup(i)

        result["reversal_setup_conflict"] = (
            result["bullish_reversal_setup"]
            & result["bearish_reversal_setup"]
        )

        return result