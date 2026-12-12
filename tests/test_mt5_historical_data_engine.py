
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from python.data.mt5_historical_data_engine import (
    MT5ConnectionError,
    MT5DataValidationError,
    MT5HistoricalDataConfig,
    MT5HistoricalDataEngine,
    MT5HistoricalDataUnavailableError,
)


class FakeMT5:
    TIMEFRAME_M1 = 1
    TIMEFRAME_M5 = 5
    TIMEFRAME_M15 = 15
    TIMEFRAME_M30 = 30
    TIMEFRAME_H1 = 60
    TIMEFRAME_H4 = 240
    TIMEFRAME_D1 = 1440

    def __init__(
        self,
        rates=None,
        already_connected=False,
        initialize_result=True,
    ):
        self.rates = rates
        self.connected = already_connected
        self.initialize_result = initialize_result
        self.initialize_calls = 0
        self.shutdown_calls = 0
        self.symbol_select_calls = []
        self.copy_rates_calls = []

    def terminal_info(self):
        return object() if self.connected else None

    def initialize(self):
        self.initialize_calls += 1

        if self.initialize_result:
            self.connected = True

        return self.initialize_result

    def shutdown(self):
        self.shutdown_calls += 1
        self.connected = False

    def last_error(self):
        return (1, "Success")

    def symbol_select(self, symbol, enable):
        self.symbol_select_calls.append((symbol, enable))
        return True

    def copy_rates_range(self, symbol, timeframe, start, end):
        self.copy_rates_calls.append((symbol, timeframe, start, end))
        return self.rates


def sample_rates(count=5):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    rows = []

    for index in range(count):
        timestamp = int((start + timedelta(minutes=15 * index)).timestamp())

        rows.append(
            (
                timestamp,
                4500.0,
                4510.0,
                4490.0,
                4505.0,
                1000 + index,
                20,
                0,
            )
        )

    return np.array(
        rows,
        dtype=[
            ("time", "i8"),
            ("open", "f8"),
            ("high", "f8"),
            ("low", "f8"),
            ("close", "f8"),
            ("tick_volume", "i8"),
            ("spread", "i4"),
            ("real_volume", "i8"),
        ],
    )


def date_range():
    return (
        datetime(2026, 1, 1, tzinfo=timezone.utc),
        datetime(2026, 1, 2, tzinfo=timezone.utc),
    )


def test_returns_dataframe_with_expected_columns():
    fake = FakeMT5(rates=sample_rates())
    engine = MT5HistoricalDataEngine(mt5_module=fake)

    start, end = date_range()
    result = engine.fetch(start, end)

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == engine.OUTPUT_COLUMNS
    assert len(result) == 5


def test_converts_timestamps_to_utc():
    fake = FakeMT5(rates=sample_rates())
    engine = MT5HistoricalDataEngine(mt5_module=fake)

    start, end = date_range()
    result = engine.fetch(start, end)

    assert str(result["time"].dt.tz) == "UTC"


def test_fetches_default_xauusd_m15():
    fake = FakeMT5(rates=sample_rates())
    engine = MT5HistoricalDataEngine(mt5_module=fake)

    start, end = date_range()
    engine.fetch(start, end)

    assert fake.copy_rates_calls[0][0] == "XAUUSD"
    assert fake.copy_rates_calls[0][1] == FakeMT5.TIMEFRAME_M15


def test_supports_configured_symbol_and_timeframe():
    fake = FakeMT5(rates=sample_rates())

    config = MT5HistoricalDataConfig(
        symbol="EURUSD",
        timeframe="H1",
    )

    engine = MT5HistoricalDataEngine(config, mt5_module=fake)

    start, end = date_range()
    engine.fetch(start, end)

    assert fake.copy_rates_calls[0][0] == "EURUSD"
    assert fake.copy_rates_calls[0][1] == FakeMT5.TIMEFRAME_H1


def test_rejects_unsupported_timeframe():
    config = MT5HistoricalDataConfig(timeframe="W1")

    with pytest.raises(ValueError, match="Unsupported timeframe"):
        MT5HistoricalDataEngine(config, mt5_module=FakeMT5())


def test_rejects_naive_datetime():
    fake = FakeMT5(rates=sample_rates())
    engine = MT5HistoricalDataEngine(mt5_module=fake)

    with pytest.raises(ValueError, match="timezone"):
        engine.fetch(
            datetime(2026, 1, 1),
            datetime(2026, 1, 2, tzinfo=timezone.utc),
        )


def test_rejects_invalid_date_range():
    fake = FakeMT5(rates=sample_rates())
    engine = MT5HistoricalDataEngine(mt5_module=fake)

    with pytest.raises(ValueError, match="earlier"):
        engine.fetch(
            datetime(2026, 1, 2, tzinfo=timezone.utc),
            datetime(2026, 1, 1, tzinfo=timezone.utc),
        )


def test_raises_when_mt5_initialization_fails():
    fake = FakeMT5(
        rates=sample_rates(),
        initialize_result=False,
    )

    engine = MT5HistoricalDataEngine(mt5_module=fake)

    start, end = date_range()

    with pytest.raises(MT5ConnectionError):
        engine.fetch(start, end)


def test_does_not_shutdown_existing_terminal_connection():
    fake = FakeMT5(
        rates=sample_rates(),
        already_connected=True,
    )

    engine = MT5HistoricalDataEngine(mt5_module=fake)

    start, end = date_range()
    engine.fetch(start, end)

    assert fake.initialize_calls == 0
    assert fake.shutdown_calls == 0


def test_shuts_down_connection_initialized_by_engine():
    fake = FakeMT5(rates=sample_rates())
    engine = MT5HistoricalDataEngine(mt5_module=fake)

    start, end = date_range()
    engine.fetch(start, end)

    assert fake.initialize_calls == 1
    assert fake.shutdown_calls == 1


def test_raises_when_no_candles_are_returned():
    fake = FakeMT5(rates=np.array([]))
    engine = MT5HistoricalDataEngine(mt5_module=fake)

    start, end = date_range()

    with pytest.raises(MT5HistoricalDataUnavailableError):
        engine.fetch(start, end)


def test_raises_when_mt5_returns_none():
    fake = FakeMT5(rates=None)
    engine = MT5HistoricalDataEngine(mt5_module=fake)

    start, end = date_range()

    with pytest.raises(Exception, match="failed to retrieve"):
        engine.fetch(start, end)


def test_rejects_duplicate_timestamps():
    rates = sample_rates()
    rates = np.concatenate([rates, rates[:1]])

    fake = FakeMT5(rates=rates)
    engine = MT5HistoricalDataEngine(mt5_module=fake)

    start, end = date_range()

    with pytest.raises(MT5DataValidationError, match="duplicate"):
        engine.fetch(start, end)


def test_rejects_invalid_ohlc_structure():
    rates = sample_rates()
    rates["high"][0] = 4480.0

    fake = FakeMT5(rates=rates)
    engine = MT5HistoricalDataEngine(mt5_module=fake)

    start, end = date_range()

    with pytest.raises(MT5DataValidationError, match="high is below low"):
        engine.fetch(start, end)


def test_sorts_candles_chronologically():
    rates = sample_rates()
    rates = rates[::-1].copy()

    fake = FakeMT5(rates=rates)
    engine = MT5HistoricalDataEngine(mt5_module=fake)

    start, end = date_range()
    result = engine.fetch(start, end)

    assert result["time"].is_monotonic_increasing


def test_exports_csv(tmp_path):
    fake = FakeMT5(rates=sample_rates())
    engine = MT5HistoricalDataEngine(mt5_module=fake)

    start, end = date_range()
    output_path = tmp_path / "historical" / "xauusd_m15.csv"

    result = engine.fetch(start, end, export_csv=output_path)

    assert output_path.exists()

    exported = pd.read_csv(output_path)

    assert len(exported) == len(result)
    assert "open" in exported.columns
    assert "close" in exported.columns


def test_rejects_negative_volume():
    rates = sample_rates()
    rates["tick_volume"][0] = -1

    fake = FakeMT5(rates=rates)
    engine = MT5HistoricalDataEngine(mt5_module=fake)

    start, end = date_range()

    with pytest.raises(MT5DataValidationError, match="negative"):
        engine.fetch(start, end)


def test_validation_returns_required_columns():
    dataframe = pd.DataFrame(
        sample_rates()
    )

    result = MT5HistoricalDataEngine.validate_dataframe(dataframe)

    assert list(result.columns) == (
        MT5HistoricalDataEngine.OUTPUT_COLUMNS
    )
    assert len(result) == 5
