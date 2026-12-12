from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from .smt_engine import SMTConfig, SMTEngine


@dataclass
class MultiSymbolSMTConfluenceConfig:
    min_comparisons: int = 2
    min_confirmations: int = 2

    def __post_init__(self) -> None:
        for name in ("min_comparisons", "min_confirmations"):
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

            if value < 1:
                raise ValueError(f"{name} must be at least 1.")


class MultiSymbolSMTConfluenceEngine:
    """
    Aggregates SMT divergence signals from multiple comparison instruments.

    The primary instrument is compared independently against each instrument
    in the comparisons mapping.
    """

    REQUIRED_SMT_COLUMNS = ("bullish_smt", "bearish_smt")

    OUTPUT_COLUMNS = (
        "bullish_smt_confirmation_count",
        "bearish_smt_confirmation_count",
        "bullish_smt_confluence_ratio",
        "bearish_smt_confluence_ratio",
        "bullish_smt_confluence",
        "bearish_smt_confluence",
        "bullish_smt_symbols",
        "bearish_smt_symbols",
        "smt_confluence_direction",
        "smt_confluence_strength",
    )

    def __init__(
        self,
        config: MultiSymbolSMTConfluenceConfig | None = None,
        smt_engine: SMTEngine | None = None,
    ) -> None:
        self.config = config or MultiSymbolSMTConfluenceConfig()
        self.smt_engine = smt_engine or SMTEngine(SMTConfig())

    @staticmethod
    def _validate_market_data(
        data: pd.DataFrame,
        name: str,
    ) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame.")

        required = {"open", "high", "low", "close"}
        missing = required.difference(data.columns)

        if missing:
            raise ValueError(
                f"{name} is missing required OHLC columns: "
                f"{sorted(missing)}"
            )

        if data.empty:
            raise ValueError(f"{name} cannot be empty.")

        if not data.index.is_unique:
            raise ValueError(f"{name} index must be unique.")

        if data.index.hasnans:
            raise ValueError(f"{name} index cannot contain missing values.")

        prices = data.loc[:, ["open", "high", "low", "close"]]

        if not all(pd.api.types.is_numeric_dtype(prices[c]) for c in prices):
            raise TypeError(f"{name} OHLC columns must be numeric.")

        values = prices.to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(f"{name} OHLC values must be finite.")

        if (prices["high"] < prices["low"]).any():
            raise ValueError(f"{name} contains high values below low values.")

        if (
            (prices["high"] < prices[["open", "close"]].max(axis=1)).any()
            or
            (prices["low"] > prices[["open", "close"]].min(axis=1)).any()
        ):
            raise ValueError(f"{name} contains inconsistent OHLC candles.")

    def validate_data(
        self,
        primary: pd.DataFrame,
        comparisons: Mapping[str, pd.DataFrame],
    ) -> None:
        self._validate_market_data(primary, "primary")

        if not isinstance(comparisons, Mapping):
            raise TypeError("comparisons must be a mapping of symbol to DataFrame.")

        if len(comparisons) < self.config.min_comparisons:
            raise ValueError(
                f"At least {self.config.min_comparisons} comparison "
                "instruments are required."
            )

        if self.config.min_confirmations > len(comparisons):
            raise ValueError(
                "min_confirmations cannot exceed the number of "
                "comparison instruments."
            )

        for symbol, comparison in comparisons.items():
            if not isinstance(symbol, str) or not symbol.strip():
                raise ValueError("Every comparison symbol must be a non-empty string.")

            self._validate_market_data(comparison, f"comparison '{symbol}'")

            if len(comparison) != len(primary):
                raise ValueError(
                    f"Comparison '{symbol}' must have the same number "
                    "of rows as the primary instrument."
                )

            if not comparison.index.equals(primary.index):
                raise ValueError(
                    f"Comparison '{symbol}' must have an index aligned "
                    "exactly with the primary instrument."
                )

    @staticmethod
    def _signal_values(
        result: pd.DataFrame,
        column: str,
        symbol: str,
    ) -> np.ndarray:
        if not isinstance(result, pd.DataFrame):
            raise TypeError(
                f"SMT engine result for '{symbol}' must be a DataFrame."
            )

        if column not in result.columns:
            raise ValueError(
                f"SMT engine result for '{symbol}' is missing '{column}'."
            )

        if result[column].isna().any():
            raise ValueError(
                f"SMT engine result for '{symbol}' contains missing "
                f"values in '{column}'."
            )

        values = result[column]

        if not values.isin([True, False, 0, 1]).all():
            raise ValueError(
                f"SMT engine result column '{column}' for '{symbol}' "
                "must contain boolean values."
            )

        return values.astype(bool).to_numpy()

    def run(
        self,
        primary: pd.DataFrame,
        comparisons: Mapping[str, pd.DataFrame],
    ) -> pd.DataFrame:
        self.validate_data(primary, comparisons)

        bullish_signals: dict[str, np.ndarray] = {}
        bearish_signals: dict[str, np.ndarray] = {}

        for symbol, comparison in comparisons.items():
            result = self.smt_engine.detect_smt(primary, comparison)

            if len(result) != len(primary):
                raise ValueError(
                    f"SMT engine returned an unexpected number of rows "
                    f"for '{symbol}'."
                )

            if not result.index.equals(primary.index):
                raise ValueError(
                    f"SMT engine returned an unaligned index for '{symbol}'."
                )

            bullish_signals[symbol] = self._signal_values(
                result, "bullish_smt", symbol
            )
            bearish_signals[symbol] = self._signal_values(
                result, "bearish_smt", symbol
            )

        bullish_matrix = np.column_stack(list(bullish_signals.values()))
        bearish_matrix = np.column_stack(list(bearish_signals.values()))

        bullish_count = bullish_matrix.sum(axis=1)
        bearish_count = bearish_matrix.sum(axis=1)

        total_comparisons = len(comparisons)

        bullish_ratio = bullish_count / total_comparisons
        bearish_ratio = bearish_count / total_comparisons

        bullish_confirmed = (
            bullish_count >= self.config.min_confirmations
        )
        bearish_confirmed = (
            bearish_count >= self.config.min_confirmations
        )

        bullish_symbols = []
        bearish_symbols = []

        symbols = list(comparisons.keys())

        for row in range(len(primary)):
            bullish_symbols.append(
                "|".join(
                    symbol
                    for symbol in symbols
                    if bullish_signals[symbol][row]
                )
            )

            bearish_symbols.append(
                "|".join(
                    symbol
                    for symbol in symbols
                    if bearish_signals[symbol][row]
                )
            )

        direction = np.full(len(primary), "neutral", dtype=object)

        direction[bullish_confirmed & ~bearish_confirmed] = "bullish"
        direction[bearish_confirmed & ~bullish_confirmed] = "bearish"
        direction[bullish_confirmed & bearish_confirmed] = "conflicting"

        strength = np.maximum(bullish_ratio, bearish_ratio)

        output = primary.copy()

        output["bullish_smt_confirmation_count"] = bullish_count
        output["bearish_smt_confirmation_count"] = bearish_count

        output["bullish_smt_confluence_ratio"] = bullish_ratio
        output["bearish_smt_confluence_ratio"] = bearish_ratio

        output["bullish_smt_confluence"] = bullish_confirmed
        output["bearish_smt_confluence"] = bearish_confirmed

        output["bullish_smt_symbols"] = bullish_symbols
        output["bearish_smt_symbols"] = bearish_symbols

        output["smt_confluence_direction"] = direction
        output["smt_confluence_strength"] = strength

        return output