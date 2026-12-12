
import pandas as pd
import pytest

from python.ict.news_risk_filter_engine import (
    NewsRiskFilterConfig,
    NewsRiskFilterEngine,
)


def make_candles(times=None):
    if times is None:
        times = [
            "2026-12-12 11:00:00+00:00",
            "2026-12-12 11:30:00+00:00",
            "2026-12-12 12:00:00+00:00",
            "2026-12-12 12:30:00+00:00",
            "2026-12-12 13:00:00+00:00",
        ]

    index = pd.DatetimeIndex(pd.to_datetime(times, utc=True))

    return pd.DataFrame(
        {
            "open": [4200.0] * len(index),
            "high": [4210.0] * len(index),
            "low": [4190.0] * len(index),
            "close": [4205.0] * len(index),
        },
        index=index,
    )


def make_events(
    timestamp="2026-12-12 12:00:00+00:00",
    currency="USD",
    impact="HIGH",
    event="US CPI",
):
    return pd.DataFrame(
        {
            "timestamp": [timestamp],
            "currency": [currency],
            "impact": [impact],
            "event": [event],
        }
    )


def test_returns_dataframe():
    result = NewsRiskFilterEngine().analyze(
        make_candles(),
        make_events(),
    )

    assert isinstance(result, pd.DataFrame)


def test_preserves_original_candle_columns():
    candles = make_candles()

    result = NewsRiskFilterEngine().analyze(
        candles,
        make_events(),
    )

    for column in candles.columns:
        assert column in result.columns


def test_preserves_candle_index():
    candles = make_candles()

    result = NewsRiskFilterEngine().analyze(
        candles,
        make_events(),
    )

    assert result.index.equals(candles.index)


def test_does_not_modify_original_candles():
    candles = make_candles()
    original = candles.copy()

    NewsRiskFilterEngine().analyze(
        candles,
        make_events(),
    )

    pd.testing.assert_frame_equal(candles, original)


def test_creates_all_output_columns():
    result = NewsRiskFilterEngine().analyze(
        make_candles(),
        make_events(),
    )

    for column in NewsRiskFilterEngine.OUTPUT_COLUMNS:
        assert column in result.columns


def test_high_impact_news_blocks_trading():
    result = NewsRiskFilterEngine().analyze(
        make_candles(),
        make_events(),
    )

    assert result.loc[
        pd.Timestamp("2026-12-12 12:00:00+00:00"),
        "news_risk_status",
    ] == "BLOCKED"


def test_high_impact_news_sets_blocked_flag():
    result = NewsRiskFilterEngine().analyze(
        make_candles(),
        make_events(),
    )

    assert result["news_blocked"].any()


def test_high_impact_news_has_score_100():
    result = NewsRiskFilterEngine().analyze(
        make_candles(),
        make_events(),
    )

    assert (
        result.loc[
            pd.Timestamp("2026-12-12 12:00:00+00:00"),
            "news_risk_score",
        ]
        == 100
    )


def test_before_event_blackout_boundary_is_inclusive():
    result = NewsRiskFilterEngine().analyze(
        make_candles(),
        make_events(),
    )

    boundary = pd.Timestamp("2026-12-12 11:30:00+00:00")

    assert result.loc[boundary, "news_risk_status"] == "BLOCKED"


def test_after_event_blackout_boundary_is_inclusive():
    result = NewsRiskFilterEngine().analyze(
        make_candles(),
        make_events(),
    )

    boundary = pd.Timestamp("2026-12-12 12:30:00+00:00")

    assert result.loc[boundary, "news_risk_status"] == "BLOCKED"


def test_outside_news_window_is_clear():
    result = NewsRiskFilterEngine().analyze(
        make_candles(),
        make_events(),
    )

    outside = pd.Timestamp("2026-12-12 11:00:00+00:00")

    assert result.loc[outside, "news_risk_status"] == "CLEAR"


def test_medium_impact_news_triggers_caution():
    result = NewsRiskFilterEngine().analyze(
        make_candles(),
        make_events(impact="MEDIUM"),
    )

    candle_time = pd.Timestamp("2026-12-12 12:00:00+00:00")

    assert result.loc[candle_time, "news_risk_status"] == "CAUTION"
    assert bool(result.loc[candle_time, "news_caution"]) is True
    assert bool(result.loc[candle_time, "news_blocked"]) is False


def test_low_impact_news_does_not_trigger_caution():
    result = NewsRiskFilterEngine().analyze(
        make_candles(),
        make_events(impact="LOW"),
    )

    candle_time = pd.Timestamp("2026-12-12 12:00:00+00:00")

    assert result.loc[candle_time, "news_risk_status"] == "CLEAR"


def test_irrelevant_currency_is_ignored():
    result = NewsRiskFilterEngine().analyze(
        make_candles(),
        make_events(currency="EUR"),
    )

    assert (result["news_risk_status"] == "CLEAR").all()
    assert result.attrs["summary"]["relevant_event_count"] == 0


def test_missing_event_data_returns_no_data():
    result = NewsRiskFilterEngine().analyze(make_candles())

    assert (result["news_risk_status"] == "NO_DATA").all()
    assert not result["news_blocked"].any()


def test_empty_event_dataframe_returns_clear():
    events = pd.DataFrame(
        columns=["timestamp", "currency", "impact", "event"]
    )

    result = NewsRiskFilterEngine().analyze(
        make_candles(),
        events,
    )

    assert (result["news_risk_status"] == "CLEAR").all()


def test_event_details_are_recorded():
    result = NewsRiskFilterEngine().analyze(
        make_candles(),
        make_events(event="US CPI Release"),
    )

    candle_time = pd.Timestamp("2026-12-12 12:00:00+00:00")

    assert (
        result.loc[candle_time, "active_news_events"]
        == "US CPI Release"
    )

    assert result.loc[
        candle_time, "active_news_currencies"
    ] == "USD"


def test_nearest_news_minutes_are_calculated():
    result = NewsRiskFilterEngine().analyze(
        make_candles(),
        make_events(),
    )

    candle_time = pd.Timestamp("2026-12-12 11:00:00+00:00")

    assert result.loc[
        candle_time, "minutes_to_nearest_news"
    ] == 60.0


def test_multiple_events_are_detected():
    candles = make_candles()

    events = pd.DataFrame(
        {
            "timestamp": [
                "2026-12-12 12:00:00+00:00",
                "2026-12-12 12:10:00+00:00",
            ],
            "currency": ["USD", "USD"],
            "impact": ["HIGH", "MEDIUM"],
            "event": ["US CPI", "Fed Speaker"],
        }
    )

    result = NewsRiskFilterEngine().analyze(candles, events)

    candle_time = pd.Timestamp("2026-12-12 12:00:00+00:00")

    assert result.loc[candle_time, "news_risk_status"] == "BLOCKED"
    assert "US CPI" in result.loc[candle_time, "active_news_events"]
    assert "Fed Speaker" in result.loc[
        candle_time, "active_news_events"
    ]


def test_timezone_naive_candle_index_is_rejected():
    candles = make_candles()
    candles.index = candles.index.tz_localize(None)

    with pytest.raises(ValueError, match="timezone-aware"):
        NewsRiskFilterEngine().analyze(
            candles,
            make_events(),
        )


def test_non_datetime_index_is_rejected():
    candles = make_candles()
    candles.index = range(len(candles))

    with pytest.raises(TypeError, match="DatetimeIndex"):
        NewsRiskFilterEngine().analyze(
            candles,
            make_events(),
        )


def test_unsorted_candle_index_is_rejected():
    candles = make_candles()
    candles = candles.iloc[::-1]

    with pytest.raises(ValueError, match="chronological"):
        NewsRiskFilterEngine().analyze(
            candles,
            make_events(),
        )


def test_duplicate_candle_timestamps_are_rejected():
    candles = make_candles(
        [
            "2026-12-12 11:00:00+00:00",
            "2026-12-12 11:00:00+00:00",
        ]
    )

    with pytest.raises(ValueError, match="duplicate"):
        NewsRiskFilterEngine().analyze(
            candles,
            make_events(),
        )


def test_empty_candles_are_rejected():
    candles = make_candles().iloc[0:0]

    with pytest.raises(ValueError, match="empty"):
        NewsRiskFilterEngine().analyze(
            candles,
            make_events(),
        )


def test_missing_event_columns_are_rejected():
    events = pd.DataFrame(
        {
            "timestamp": ["2026-12-12 12:00:00+00:00"],
            "currency": ["USD"],
        }
    )

    with pytest.raises(ValueError, match="Missing required event columns"):
        NewsRiskFilterEngine().analyze(
            make_candles(),
            events,
        )


def test_invalid_event_timestamp_is_rejected():
    events = make_events(timestamp="not-a-date")

    with pytest.raises(ValueError, match="invalid timestamps"):
        NewsRiskFilterEngine().analyze(
            make_candles(),
            events,
        )


def test_missing_event_currency_is_rejected():
    events = make_events()
    events.loc[0, "currency"] = None

    with pytest.raises(ValueError, match="currencies cannot be missing"):
        NewsRiskFilterEngine().analyze(
            make_candles(),
            events,
        )


def test_missing_event_impact_is_rejected():
    events = make_events()
    events.loc[0, "impact"] = None

    with pytest.raises(ValueError, match="impact labels cannot be missing"):
        NewsRiskFilterEngine().analyze(
            make_candles(),
            events,
        )


def test_custom_blackout_windows_are_respected():
    config = NewsRiskFilterConfig(
        before_event_minutes=10,
        after_event_minutes=5,
    )

    result = NewsRiskFilterEngine(config).analyze(
        make_candles(),
        make_events(),
    )

    before_boundary = pd.Timestamp(
        "2026-12-12 11:30:00+00:00"
    )
    inside_window = pd.Timestamp(
        "2026-12-12 12:00:00+00:00"
    )

    assert result.loc[
        before_boundary, "news_risk_status"
    ] == "CLEAR"

    assert result.loc[
        inside_window, "news_risk_status"
    ] == "BLOCKED"


def test_disabled_high_impact_blocking_does_not_block():
    config = NewsRiskFilterConfig(block_high_impact=False)

    result = NewsRiskFilterEngine(config).analyze(
        make_candles(),
        make_events(),
    )

    candle_time = pd.Timestamp("2026-12-12 12:00:00+00:00")

    assert result.loc[candle_time, "news_risk_status"] == "CLEAR"


def test_summary_is_attached():
    result = NewsRiskFilterEngine().analyze(
        make_candles(),
        make_events(),
    )

    assert "summary" in result.attrs
    assert result.attrs["summary"]["relevant_event_count"] == 1
    assert result.attrs["summary"]["blocked_observations"] > 0


def test_run_alias_returns_dataframe():
    result = NewsRiskFilterEngine().run(
        make_candles(),
        make_events(),
    )

    assert isinstance(result, pd.DataFrame)


def test_invalid_blackout_configuration_is_rejected():
    with pytest.raises(ValueError, match="cannot be negative"):
        NewsRiskFilterConfig(before_event_minutes=-1)
