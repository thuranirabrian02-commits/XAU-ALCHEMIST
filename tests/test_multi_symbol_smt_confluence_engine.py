import numpy as np
import pandas as pd
import pytest

from python.ict.multi_symbol_smt_confluence_engine import (
    MultiSymbolSMTConfluenceConfig,
    MultiSymbolSMTConfluenceEngine,
)


def make_market_data(rows=8):
    return pd.DataFrame(
        {
            "open": [100.0] * rows,
            "high": [102.0] * rows,
            "low": [98.0] * rows,
            "close": [100.0] * rows,
        },
        index=pd.RangeIndex(rows),
    )


def make_comparison(bullish=None, bearish=None):
    data = make_market_data()

    data["bull_signal"] = (
        bullish if bullish is not None else [False] * len(data)
    )
    data["bear_signal"] = (
        bearish if bearish is not None else [False] * len(data)
    )

    return data


class FakeSMTEngine:
    def detect_smt(self, primary, comparison):
        return pd.DataFrame(
            {
                "bullish_smt": comparison["bull_signal"].to_numpy(),
                "bearish_smt": comparison["bear_signal"].to_numpy(),
            },
            index=primary.index,
        )


def make_engine(config=None):
    return MultiSymbolSMTConfluenceEngine(
        config=config,
        smt_engine=FakeSMTEngine(),
    )


def test_engine_initializes_with_default_config():
    engine = make_engine()

    assert engine.config.min_comparisons == 2
    assert engine.config.min_confirmations == 2


def test_config_rejects_zero_minimum_comparisons():
    with pytest.raises(ValueError):
        MultiSymbolSMTConfluenceConfig(min_comparisons=0)


def test_config_rejects_zero_minimum_confirmations():
    with pytest.raises(ValueError):
        MultiSymbolSMTConfluenceConfig(min_confirmations=0)


def test_config_rejects_boolean_values():
    with pytest.raises(TypeError):
        MultiSymbolSMTConfluenceConfig(min_confirmations=True)


def test_config_rejects_non_integer_values():
    with pytest.raises(TypeError):
        MultiSymbolSMTConfluenceConfig(min_confirmations=2.5)


def test_engine_requires_at_least_two_comparisons():
    primary = make_market_data()
    comparisons = {"DXY": make_comparison()}

    with pytest.raises(ValueError):
        make_engine().run(primary, comparisons)


def test_engine_requires_enough_confirmations():
    primary = make_market_data()
    comparisons = {
        "DXY": make_comparison(),
        "EURUSD": make_comparison(),
    }

    config = MultiSymbolSMTConfluenceConfig(
        min_comparisons=2,
        min_confirmations=3,
    )

    with pytest.raises(ValueError):
        make_engine(config).run(primary, comparisons)


def test_bullish_confluence_requires_minimum_confirmations():
    primary = make_market_data()

    comparisons = {
        "DXY": make_comparison(
            bullish=[False, True, False, False, False, False, False, False]
        ),
        "EURUSD": make_comparison(
            bullish=[False, True, False, False, False, False, False, False]
        ),
        "GBPUSD": make_comparison(),
    }

    result = make_engine().run(primary, comparisons)

    assert result.iloc[1]["bullish_smt_confirmation_count"] == 2
    assert result.iloc[1]["bearish_smt_confirmation_count"] == 0
    assert result.iloc[1]["bullish_smt_confluence"]
    assert result.iloc[1]["smt_confluence_direction"] == "bullish"
    assert result.iloc[1]["bullish_smt_symbols"] == "DXY|EURUSD"


def test_bearish_confluence_requires_minimum_confirmations():
    primary = make_market_data()

    comparisons = {
        "DXY": make_comparison(
            bearish=[False, False, True, False, False, False, False, False]
        ),
        "EURUSD": make_comparison(
            bearish=[False, False, True, False, False, False, False, False]
        ),
    }

    result = make_engine().run(primary, comparisons)

    assert result.iloc[2]["bearish_smt_confirmation_count"] == 2
    assert result.iloc[2]["bearish_smt_confluence"]
    assert result.iloc[2]["smt_confluence_direction"] == "bearish"
    assert result.iloc[2]["bearish_smt_symbols"] == "DXY|EURUSD"


def test_single_confirmation_does_not_create_confluence():
    primary = make_market_data()

    comparisons = {
        "DXY": make_comparison(
            bullish=[True, False, False, False, False, False, False, False]
        ),
        "EURUSD": make_comparison(),
    }

    result = make_engine().run(primary, comparisons)

    assert result.iloc[0]["bullish_smt_confirmation_count"] == 1
    assert not result.iloc[0]["bullish_smt_confluence"]
    assert result.iloc[0]["smt_confluence_direction"] == "neutral"


def test_conflicting_bullish_and_bearish_confluence_is_reported():
    primary = make_market_data()

    comparisons = {
        "DXY": make_comparison(
            bullish=[True] + [False] * 7,
            bearish=[False] * 8,
        ),
        "EURUSD": make_comparison(
            bullish=[True] + [False] * 7,
            bearish=[False] * 8,
        ),
        "GBPUSD": make_comparison(
            bullish=[False] * 8,
            bearish=[True] + [False] * 7,
        ),
        "USDJPY": make_comparison(
            bullish=[False] * 8,
            bearish=[True] + [False] * 7,
        ),
    }

    result = make_engine().run(primary, comparisons)

    assert result.iloc[0]["bullish_smt_confluence"]
    assert result.iloc[0]["bearish_smt_confluence"]
    assert result.iloc[0]["smt_confluence_direction"] == "conflicting"


def test_confluence_ratios_are_calculated_correctly():
    primary = make_market_data()

    comparisons = {
        "DXY": make_comparison(
            bullish=[True] + [False] * 7
        ),
        "EURUSD": make_comparison(
            bullish=[True] + [False] * 7
        ),
        "GBPUSD": make_comparison(),
        "USDJPY": make_comparison(),
    }

    result = make_engine().run(primary, comparisons)

    assert result.iloc[0]["bullish_smt_confluence_ratio"] == 0.5
    assert result.iloc[0]["bearish_smt_confluence_ratio"] == 0.0
    assert result.iloc[0]["smt_confluence_strength"] == 0.5


def test_engine_rejects_misaligned_comparison_index():
    primary = make_market_data()
    comparison = make_comparison()
    comparison.index = pd.RangeIndex(1, 9)

    with pytest.raises(ValueError, match="index aligned"):
        make_engine().run(
            primary,
            {
                "DXY": comparison,
                "EURUSD": make_comparison(),
            },
        )


def test_engine_rejects_missing_ohlc_columns():
    primary = make_market_data()
    comparison = make_comparison().drop(columns=["close"])

    with pytest.raises(ValueError, match="OHLC columns"):
        make_engine().run(
            primary,
            {
                "DXY": comparison,
                "EURUSD": make_comparison(),
            },
        )


def test_engine_rejects_non_finite_market_data():
    primary = make_market_data()
    primary.loc[3, "close"] = np.inf

    with pytest.raises(ValueError, match="finite"):
        make_engine().run(
            primary,
            {
                "DXY": make_comparison(),
                "EURUSD": make_comparison(),
            },
        )


def test_engine_rejects_empty_comparison_symbol():
    primary = make_market_data()

    with pytest.raises(ValueError, match="non-empty"):
        make_engine().run(
            primary,
            {
                "": make_comparison(),
                "EURUSD": make_comparison(),
            },
        )


def test_output_preserves_original_market_data():
    primary = make_market_data()

    comparisons = {
        "DXY": make_comparison(),
        "EURUSD": make_comparison(),
    }

    result = make_engine().run(primary, comparisons)

    for column in ("open", "high", "low", "close"):
        pd.testing.assert_series_equal(
            result[column],
            primary[column],
        )

    assert len(result) == len(primary)
    assert result.index.equals(primary.index)