import pandas as pd

from python.ict import FVGEngine, FVGConfig


def test_fvg_detection():

    data = pd.DataFrame({
        "open":  [100, 102, 105, 108, 107, 104],
        "high":  [102, 104, 108, 110, 108, 105],
        "low":   [99, 101, 104, 107, 103, 100],
        "close": [101, 103, 107, 109, 104, 101],
    })

    engine = FVGEngine(
        FVGConfig(
            minimum_gap_size=0.0,
            displacement_multiplier=0.0,
            atr_period=2
        )
    )

    result = engine.detect_fvg(data)

    assert "bullish_fvg" in result.columns
    assert "bearish_fvg" in result.columns
    assert "fvg_upper" in result.columns
    assert "fvg_lower" in result.columns
    assert "fvg_mitigated" in result.columns
    assert "fvg_invalidated" in result.columns

    assert result["bullish_fvg"].any()
    assert result["bearish_fvg"].any()

    print("\nAEGIS FVG ENGINE TEST")
    print(result[[
        "close",
        "bullish_fvg",
        "bearish_fvg",
        "fvg_upper",
        "fvg_lower",
        "fvg_displacement",
        "fvg_mitigated",
        "fvg_invalidated"
    ]].to_string())


if __name__ == "__main__":
    test_fvg_detection()