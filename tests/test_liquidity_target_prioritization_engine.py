
import pandas as pd
import pytest

from python.ict.liquidity_target_prioritization_engine import (
    LiquidityTargetPrioritizationEngine,
    LiquidityTargetPrioritizationConfig,
)


def make_target(
    price=105.0,
    direction="bullish",
    timeframe="D1",
    liquidity_type="equal_highs",
    strength=80.0,
):
    return {
        "price": price,
        "direction": direction,
        "timeframe": timeframe,
        "liquidity_type": liquidity_type,
        "strength": strength,
    }


def make_engine(**kwargs):
    return LiquidityTargetPrioritizationEngine(
        LiquidityTargetPrioritizationConfig(**kwargs)
    )


def test_bullish_target_is_ranked():
    engine = make_engine()

    result = engine.analyze(
        100.0,
        [make_target(price=105.0)],
    )

    assert isinstance(result, pd.DataFrame)
    assert result.iloc[0]["direction"] == "bullish"
    assert result.iloc[0]["rank"] == 1
    assert result.iloc[0]["is_highest_priority"]


def test_bearish_target_is_ranked():
    engine = make_engine()

    result = engine.analyze(
        100.0,
        [
            make_target(
                price=95.0,
                direction="bearish",
                liquidity_type="equal_lows",
            )
        ],
    )

    assert result.iloc[0]["direction"] == "bearish"
    assert result.iloc[0]["rank"] == 1


def test_targets_are_sorted_by_priority_score():
    engine = make_engine()

    targets = [
        make_target(
            price=115.0,
            timeframe="M15",
            strength=40,
        ),
        make_target(
            price=102.0,
            timeframe="D1",
            strength=95,
        ),
        make_target(
            price=108.0,
            timeframe="H4",
            strength=75,
        ),
    ]

    result = engine.analyze(100.0, targets)

    scores = result["priority_score"].tolist()

    assert scores == sorted(scores, reverse=True)


def test_ranking_is_deterministic_for_equal_scores():
    engine = make_engine()

    targets = [
        make_target(price=105.0, strength=80),
        make_target(price=105.0, strength=80),
    ]

    first = engine.analyze(100.0, targets)
    second = engine.analyze(100.0, targets)

    pd.testing.assert_frame_equal(first, second)


def test_closer_target_receives_higher_distance_score():
    engine = make_engine()

    targets = [
        make_target(price=110.0),
        make_target(price=102.0),
    ]

    result = engine.analyze(100.0, targets)

    close = result[result["price"] == 102.0].iloc[0]
    far = result[result["price"] == 110.0].iloc[0]

    assert close["distance_score"] > far["distance_score"]


def test_higher_timeframe_receives_higher_timeframe_score():
    engine = make_engine()

    targets = [
        make_target(price=105.0, timeframe="D1"),
        make_target(price=105.0, timeframe="H1"),
    ]

    result = engine.analyze(100.0, targets)

    daily = result[result["timeframe"] == "D1"].iloc[0]
    hourly = result[result["timeframe"] == "H1"].iloc[0]

    assert daily["timeframe_score"] > hourly["timeframe_score"]


def test_equal_highs_receive_configured_type_score():
    engine = make_engine()

    targets = [
        make_target(
            price=105.0,
            liquidity_type="equal_highs",
        ),
        make_target(
            price=105.0,
            liquidity_type="swing_highs",
        ),
    ]

    result = engine.analyze(100.0, targets)

    equal_highs = result[
        result["liquidity_type"] == "equal_highs"
    ].iloc[0]

    swing_highs = result[
        result["liquidity_type"] == "swing_highs"
    ].iloc[0]

    assert equal_highs["liquidity_type_score"] > swing_highs[
        "liquidity_type_score"
    ]


def test_strength_is_included_in_priority_score():
    engine = make_engine()

    targets = [
        make_target(price=105.0, strength=90),
        make_target(price=105.0, strength=30),
    ]

    result = engine.analyze(100.0, targets)

    strong = result[result["strength"] == 90].iloc[0]
    weak = result[result["strength"] == 30].iloc[0]

    assert strong["priority_score"] > weak["priority_score"]


def test_distance_score_is_capped_at_zero():
    engine = make_engine(max_distance_percent=5.0)

    result = engine.analyze(
        100.0,
        [make_target(price=120.0)],
    )

    assert result.iloc[0]["distance_score"] == 0.0


def test_priority_score_stays_between_zero_and_100():
    engine = make_engine()

    result = engine.analyze(
        100.0,
        [
            make_target(
                price=100.1,
                timeframe="D1",
                strength=100,
            )
        ],
    )

    score = result.iloc[0]["priority_score"]

    assert 0 <= score <= 100


def test_bullish_and_bearish_targets_are_ranked_separately():
    engine = make_engine()

    result = engine.analyze(
        100.0,
        [
            make_target(price=105.0, direction="bullish"),
            make_target(
                price=95.0,
                direction="bearish",
                liquidity_type="equal_lows",
            ),
        ],
    )

    assert result.attrs["bullish_target_count"] == 1
    assert result.attrs["bearish_target_count"] == 1


def test_preferred_direction_is_bullish_when_bullish_score_is_higher():
    engine = make_engine()

    result = engine.analyze(
        100.0,
        [
            make_target(
                price=101.0,
                direction="bullish",
                timeframe="D1",
                strength=100,
            ),
            make_target(
                price=90.0,
                direction="bearish",
                timeframe="M15",
                liquidity_type="equal_lows",
                strength=10,
            ),
        ],
    )

    assert result.attrs["preferred_direction"] == "bullish"


def test_preferred_direction_is_bearish_when_bearish_score_is_higher():
    engine = make_engine()

    result = engine.analyze(
        100.0,
        [
            make_target(
                price=110.0,
                direction="bullish",
                timeframe="M15",
                strength=10,
            ),
            make_target(
                price=99.0,
                direction="bearish",
                timeframe="D1",
                liquidity_type="equal_lows",
                strength=100,
            ),
        ],
    )

    assert result.attrs["preferred_direction"] == "bearish"


def test_equal_best_scores_produce_conflicting_direction():
    config = LiquidityTargetPrioritizationConfig(
        timeframe_weights={"D1": 1.0},
        liquidity_type_weights={
            "equal_highs": 1.0,
            "equal_lows": 1.0,
        },
    )
    engine = LiquidityTargetPrioritizationEngine(config)

    result = engine.analyze(
        100.0,
        [
            make_target(
                price=105.0,
                direction="bullish",
                timeframe="D1",
                strength=80,
            ),
            make_target(
                price=95.0,
                direction="bearish",
                timeframe="D1",
                liquidity_type="equal_lows",
                strength=80,
            ),
        ],
    )

    assert result.attrs["preferred_direction"] == "conflicting"


def test_no_bullish_targets_returns_zero_bullish_score():
    engine = make_engine()

    result = engine.analyze(
        100.0,
        [
            make_target(
                price=95.0,
                direction="bearish",
                liquidity_type="equal_lows",
            )
        ],
    )

    assert result.attrs["bullish_target_count"] == 0
    assert result.attrs["bullish_priority_score"] == 0.0


def test_no_bearish_targets_returns_zero_bearish_score():
    engine = make_engine()

    result = engine.analyze(
        100.0,
        [make_target(price=105.0)],
    )

    assert result.attrs["bearish_target_count"] == 0
    assert result.attrs["bearish_priority_score"] == 0.0


def test_run_matches_analyze():
    engine = make_engine()

    targets = [
        make_target(price=105.0),
        make_target(
            price=95.0,
            direction="bearish",
            liquidity_type="equal_lows",
        ),
    ]

    pd.testing.assert_frame_equal(
        engine.analyze(100.0, targets),
        engine.run(100.0, targets),
    )


def test_invalid_current_price_is_rejected():
    engine = make_engine()

    for price in (0, -1, float("inf"), float("nan"), True):
        with pytest.raises(ValueError):
            engine.analyze(price, [make_target()])


def test_non_list_targets_are_rejected():
    engine = make_engine()

    with pytest.raises(TypeError):
        engine.analyze(100.0, {"target": make_target()})


def test_empty_targets_are_rejected():
    engine = make_engine()

    with pytest.raises(ValueError):
        engine.analyze(100.0, [])


def test_non_dictionary_target_is_rejected():
    engine = make_engine()

    with pytest.raises(TypeError):
        engine.analyze(100.0, ["invalid"])


def test_missing_target_field_is_rejected():
    engine = make_engine()

    invalid = {"price": 105.0, "direction": "bullish"}

    with pytest.raises(ValueError):
        engine.analyze(100.0, [invalid])


def test_invalid_direction_is_rejected():
    engine = make_engine()

    with pytest.raises(ValueError):
        engine.analyze(
            100.0,
            [make_target(direction="sideways")],
        )


def test_bullish_target_below_current_price_is_rejected():
    engine = make_engine()

    with pytest.raises(ValueError):
        engine.analyze(
            100.0,
            [make_target(price=95.0, direction="bullish")],
        )


def test_bearish_target_above_current_price_is_rejected():
    engine = make_engine()

    with pytest.raises(ValueError):
        engine.analyze(
            100.0,
            [
                make_target(
                    price=105.0,
                    direction="bearish",
                    liquidity_type="equal_lows",
                )
            ],
        )


def test_target_at_current_price_is_rejected():
    engine = make_engine()

    with pytest.raises(ValueError):
        engine.analyze(
            100.0,
            [make_target(price=100.0)],
        )


def test_invalid_strength_is_rejected():
    engine = make_engine()

    for strength in (-1, 101, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            engine.analyze(
                100.0,
                [make_target(strength=strength)],
            )


def test_unconfigured_timeframe_is_rejected():
    engine = make_engine()

    with pytest.raises(ValueError):
        engine.analyze(
            100.0,
            [make_target(timeframe="W1")],
        )


def test_unconfigured_liquidity_type_is_rejected():
    engine = make_engine()

    with pytest.raises(ValueError):
        engine.analyze(
            100.0,
            [make_target(liquidity_type="unknown")],
        )


def test_invalid_timeframe_weight_is_rejected():
    config = LiquidityTargetPrioritizationConfig(
        timeframe_weights={"D1": -1.0}
    )

    with pytest.raises(ValueError):
        LiquidityTargetPrioritizationEngine(config)


def test_invalid_liquidity_type_weight_is_rejected():
    config = LiquidityTargetPrioritizationConfig(
        liquidity_type_weights={"equal_highs": 0}
    )

    with pytest.raises(ValueError):
        LiquidityTargetPrioritizationEngine(config)


def test_scoring_weights_must_sum_to_one():
    config = LiquidityTargetPrioritizationConfig(
        distance_weight=0.5,
        timeframe_weight=0.5,
        liquidity_type_weight=0.5,
        strength_weight=0.5,
    )

    with pytest.raises(ValueError):
        LiquidityTargetPrioritizationEngine(config)


def test_negative_scoring_weight_is_rejected():
    config = LiquidityTargetPrioritizationConfig(
        distance_weight=-0.1,
        timeframe_weight=0.5,
        liquidity_type_weight=0.5,
        strength_weight=0.1,
    )

    with pytest.raises(ValueError):
        LiquidityTargetPrioritizationEngine(config)


def test_invalid_max_distance_is_rejected():
    config = LiquidityTargetPrioritizationConfig(
        max_distance_percent=0
    )

    with pytest.raises(ValueError):
        LiquidityTargetPrioritizationEngine(config)


def test_result_contains_expected_columns():
    engine = make_engine()

    result = engine.analyze(
        100.0,
        [make_target()],
    )

    expected = {
        "price",
        "direction",
        "timeframe",
        "liquidity_type",
        "strength",
        "distance_percent",
        "distance_score",
        "timeframe_score",
        "liquidity_type_score",
        "strength_score",
        "priority_score",
        "rank",
        "is_highest_priority",
    }

    assert expected.issubset(set(result.columns))


def test_result_attributes_include_top_targets():
    engine = make_engine()

    result = engine.analyze(
        100.0,
        [
            make_target(price=105.0),
            make_target(
                price=95.0,
                direction="bearish",
                liquidity_type="equal_lows",
            ),
        ],
    )

    assert result.attrs["current_price"] == 100.0
    assert result.attrs["top_bullish_target"]["price"] == 105.0
    assert result.attrs["top_bearish_target"]["price"] == 95.0


def test_multiple_targets_receive_unique_ranks():
    engine = make_engine()

    result = engine.analyze(
        100.0,
        [
            make_target(price=102.0),
            make_target(price=104.0),
            make_target(
                price=96.0,
                direction="bearish",
                liquidity_type="equal_lows",
            ),
        ],
    )

    assert sorted(result["rank"].tolist()) == [1, 2, 3]
    assert result["rank"].is_unique
