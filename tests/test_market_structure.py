import pandas as pd

from python.market_structure import (
    MarketStructureEngine,
    StructureConfig
)


def test_market_structure_engine():

    data = pd.DataFrame({
        "open": [
            100, 101, 102, 101, 100,
            101, 103, 105, 104, 103,
            104, 106, 108, 107, 105
        ],
        "high": [
            102, 103, 104, 102, 101,
            104, 106, 107, 105, 104,
            107, 109, 110, 108, 107
        ],
        "low": [
            99, 100, 101, 99, 98,
            100, 102, 103, 101, 100,
            102, 104, 106, 103, 102
        ],
        "close": [
            101, 102, 103, 100, 99,
            103, 105, 106, 102, 101,
            106, 108, 109, 105, 106
        ]
    })

    engine = MarketStructureEngine(
        StructureConfig(
            left_bars=2,
            right_bars=2
        )
    )

    result = engine.analyze(data)

    assert "swing_high" in result.columns
    assert "swing_low" in result.columns
    assert "structure_direction" in result.columns
    assert "structure_event" in result.columns

    assert len(result) == len(data)

    print("\nAEGIS MARKET STRUCTURE TEST")
    print(result[[
        "close",
        "swing_high",
        "swing_low",
        "structure_direction",
        "structure_event"
    ]].to_string())


if __name__ == "__main__":
    test_market_structure_engine()