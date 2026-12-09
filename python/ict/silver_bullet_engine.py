from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class SilverBulletConfig:
    max_confirmation_bars: int = 10
    max_setup_age: int = 30


class SilverBulletEngine:
    REQUIRED_COLUMNS = [
        "high",
        "low",
        "close",
        "bullish_sweep",
        "bearish_sweep",
        "bullish_displacement",
        "bearish_displacement",
        "bullish_mss",
        "bearish_mss",
        "bullish_fvg",
        "bearish_fvg",
        "fvg_upper",
        "fvg_lower",
    ]

    BOOLEAN_COLUMNS = [
        "bullish_sweep",
        "bearish_sweep",
        "bullish_displacement",
        "bearish_displacement",
        "bullish_mss",
        "bearish_mss",
        "bullish_fvg",
        "bearish_fvg",
    ]

    OUTPUT_BOOLEAN_COLUMNS = [
        "bullish_silver_bullet",
        "bearish_silver_bullet",
        "bullish_sb_sweep",
        "bearish_sb_sweep",
        "bullish_sb_displacement",
        "bearish_sb_displacement",
        "bullish_sb_mss",
        "bearish_sb_mss",
        "bullish_sb_fvg",
        "bearish_sb_fvg",
        "bullish_sb_retest",
        "bearish_sb_retest",
        "bullish_sb_confirmed",
        "bearish_sb_confirmed",
        "bullish_sb_invalidated",
        "bearish_sb_invalidated",
        "bullish_sb_expired",
        "bearish_sb_expired",
        "sb_conflict",
    ]

    def __init__(
        self,
        config: Optional[SilverBulletConfig] = None,
    ):
        self.config = config or SilverBulletConfig()

        if self.config.max_confirmation_bars < 1:
            raise ValueError("max_confirmation_bars must be at least 1.")

        if self.config.max_setup_age < 1:
            raise ValueError("max_setup_age must be at least 1.")

    def _validate(self, data: pd.DataFrame) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        missing = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in data.columns
        ]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        if data.empty:
            return

        for column in self.BOOLEAN_COLUMNS:
            if not pd.api.types.is_bool_dtype(data[column]):
                raise TypeError(
                    f"{column} must contain boolean values."
                )

            if data[column].isna().any():
                raise ValueError(
                    f"{column} cannot contain missing values."
                )

        numeric_columns = [
            "high",
            "low",
            "close",
        ]

        for column in numeric_columns:
            values = pd.to_numeric(
                data[column],
                errors="coerce",
            )

            if values.isna().any() or not np.isfinite(values).all():
                raise ValueError(
                    f"{column} must contain finite numeric values."
                )

        if (data["high"] < data["low"]).any():
            raise ValueError("high cannot be below low.")

        if (
            (data["close"] > data["high"])
            | (data["close"] < data["low"])
        ).any():
            raise ValueError(
                "close must be between low and high."
            )

        fvg_events = (
            data["bullish_fvg"] | data["bearish_fvg"]
        )

        for index in data.index[fvg_events]:
            upper = data.at[index, "fvg_upper"]
            lower = data.at[index, "fvg_lower"]

            if pd.isna(upper) or pd.isna(lower):
                raise ValueError(
                    "FVG boundaries cannot be missing on an FVG event."
                )

            if not np.isfinite(float(upper)) or not np.isfinite(float(lower)):
                raise ValueError(
                    "FVG boundaries must be finite."
                )

            if float(upper) <= float(lower):
                raise ValueError(
                    "fvg_upper must be greater than fvg_lower."
                )

    def analyze(self, data: pd.DataFrame) -> pd.DataFrame:
        self._validate(data)

        result = data.copy()

        for column in self.OUTPUT_BOOLEAN_COLUMNS:
            result[column] = False

        result["sb_direction"] = ""
        result["sb_phase"] = ""
        result["sb_fvg_upper"] = np.nan
        result["sb_fvg_lower"] = np.nan
        result["sb_fvg_midpoint"] = np.nan
        result["sb_sweep_extreme"] = np.nan
        result["sb_origin_index"] = np.nan
        result["sb_age"] = np.nan

        if result.empty:
            return result

        setup = None

        for position in range(len(result)):
            index = result.index[position]
            row = result.iloc[position]

            bullish_sweep = bool(row["bullish_sweep"])
            bearish_sweep = bool(row["bearish_sweep"])

            # Opposing sweeps on the same candle are ambiguous.
            if bullish_sweep and bearish_sweep:
                result.at[index, "sb_conflict"] = True

                if setup is not None:
                    direction = setup["direction"]

                    result.at[
                        index,
                        f"{direction}_sb_invalidated",
                    ] = True

                    setup = None

                continue

            # Cancel an existing setup if the opposite sweep appears.
            if setup is not None:
                opposing_sweep = (
                    setup["direction"] == "bullish"
                    and bearish_sweep
                ) or (
                    setup["direction"] == "bearish"
                    and bullish_sweep
                )

                if opposing_sweep:
                    result.at[index, "sb_conflict"] = True
                    result.at[
                        index,
                        f'{setup["direction"]}_sb_invalidated',
                    ] = True

                    setup = None
                    continue

            # Start a new setup only when no setup is active.
            if setup is None:
                if bullish_sweep:
                    direction = "bullish"
                    sweep_extreme = float(row["low"])

                elif bearish_sweep:
                    direction = "bearish"
                    sweep_extreme = float(row["high"])

                else:
                    continue

                setup = {
                    "direction": direction,
                    "phase": "awaiting_displacement",
                    "origin": position,
                    "phase_start": position,
                    "sweep_extreme": sweep_extreme,
                    "fvg_upper": np.nan,
                    "fvg_lower": np.nan,
                }

                result.at[
                    index,
                    f"{direction}_sb_sweep",
                ] = True

                result.at[index, "sb_direction"] = direction
                result.at[
                    index,
                    "sb_phase",
                ] = "awaiting_displacement"

                result.at[
                    index,
                    "sb_sweep_extreme",
                ] = sweep_extreme

                result.at[
                    index,
                    "sb_origin_index",
                ] = position

                result.at[index, "sb_age"] = 0

                continue

            direction = setup["direction"]
            phase = setup["phase"]

            total_age = position - setup["origin"]
            phase_age = position - setup["phase_start"]

            # Maximum total setup lifetime.
            if total_age > self.config.max_setup_age:
                result.at[
                    index,
                    f"{direction}_sb_expired",
                ] = True

                setup = None
                continue

            # Maximum time allowed for each sequence stage.
            if phase_age > self.config.max_confirmation_bars:
                result.at[
                    index,
                    f"{direction}_sb_expired",
                ] = True

                setup = None
                continue

            close = float(row["close"])
            high = float(row["high"])
            low = float(row["low"])

            # Sweep extreme invalidation before FVG formation.
            if phase in (
                "awaiting_displacement",
                "awaiting_mss",
                "awaiting_fvg",
            ):
                if (
                    direction == "bullish"
                    and close < setup["sweep_extreme"]
                ) or (
                    direction == "bearish"
                    and close > setup["sweep_extreme"]
                ):
                    result.at[
                        index,
                        f"{direction}_sb_invalidated",
                    ] = True

                    setup = None
                    continue

            # Stage 1: displacement must occur after the sweep.
            if phase == "awaiting_displacement":
                event = (
                    row["bullish_displacement"]
                    if direction == "bullish"
                    else row["bearish_displacement"]
                )

                if bool(event):
                    result.at[
                        index,
                        f"{direction}_sb_displacement",
                    ] = True

                    setup["phase"] = "awaiting_mss"
                    setup["phase_start"] = position

            # Stage 2: MSS must occur after displacement.
            elif phase == "awaiting_mss":
                event = (
                    row["bullish_mss"]
                    if direction == "bullish"
                    else row["bearish_mss"]
                )

                if bool(event):
                    result.at[
                        index,
                        f"{direction}_sb_mss",
                    ] = True

                    setup["phase"] = "awaiting_fvg"
                    setup["phase_start"] = position

            # Stage 3: directional FVG must form after MSS.
            elif phase == "awaiting_fvg":
                event = (
                    row["bullish_fvg"]
                    if direction == "bullish"
                    else row["bearish_fvg"]
                )

                if bool(event):
                    setup["fvg_upper"] = float(row["fvg_upper"])
                    setup["fvg_lower"] = float(row["fvg_lower"])

                    result.at[
                        index,
                        f"{direction}_sb_fvg",
                    ] = True

                    setup["phase"] = "awaiting_retest"
                    setup["phase_start"] = position

            # Stage 4: price must return to the FVG.
            elif phase == "awaiting_retest":
                upper = setup["fvg_upper"]
                lower = setup["fvg_lower"]

                # Invalidate if price closes through the far FVG boundary.
                if (
                    direction == "bullish" and close < lower
                ) or (
                    direction == "bearish" and close > upper
                ):
                    result.at[
                        index,
                        f"{direction}_sb_invalidated",
                    ] = True

                    setup = None
                    continue

                touched = low <= upper and high >= lower

                if touched:
                    result.at[
                        index,
                        f"{direction}_sb_retest",
                    ] = True

                    midpoint = (upper + lower) / 2.0

                    confirmed = (
                        close > midpoint
                        if direction == "bullish"
                        else close < midpoint
                    )

                    if confirmed:
                        result.at[
                            index,
                            f"{direction}_sb_confirmed",
                        ] = True

                        result.at[
                            index,
                            f"{direction}_silver_bullet",
                        ] = True

                        setup = None

                    else:
                        setup["phase"] = "awaiting_entry_confirmation"
                        setup["phase_start"] = position

            # Stage 5: after retest, wait for directional close confirmation.
            elif phase == "awaiting_entry_confirmation":
                upper = setup["fvg_upper"]
                lower = setup["fvg_lower"]
                midpoint = (upper + lower) / 2.0

                if (
                    direction == "bullish" and close < lower
                ) or (
                    direction == "bearish" and close > upper
                ):
                    result.at[
                        index,
                        f"{direction}_sb_invalidated",
                    ] = True

                    setup = None
                    continue

                confirmed = (
                    close > midpoint
                    if direction == "bullish"
                    else close < midpoint
                )

                if confirmed:
                    result.at[
                        index,
                        f"{direction}_sb_confirmed",
                    ] = True

                    result.at[
                        index,
                        f"{direction}_silver_bullet",
                    ] = True

                    setup = None

            # Publish current setup state.
            if setup is not None:
                result.at[index, "sb_direction"] = direction
                result.at[index, "sb_phase"] = setup["phase"]

                result.at[
                    index,
                    "sb_fvg_upper",
                ] = setup["fvg_upper"]

                result.at[
                    index,
                    "sb_fvg_lower",
                ] = setup["fvg_lower"]

                if np.isfinite(setup["fvg_upper"]) and np.isfinite(
                    setup["fvg_lower"]
                ):
                    result.at[
                        index,
                        "sb_fvg_midpoint",
                    ] = (
                        setup["fvg_upper"] + setup["fvg_lower"]
                    ) / 2.0

                result.at[
                    index,
                    "sb_sweep_extreme",
                ] = setup["sweep_extreme"]

                result.at[
                    index,
                    "sb_origin_index",
                ] = setup["origin"]

                result.at[
                    index,
                    "sb_age",
                ] = position - setup["origin"]

        return result