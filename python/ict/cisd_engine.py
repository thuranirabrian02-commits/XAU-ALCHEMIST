from dataclasses import dataclass

import pandas as pd


@dataclass
class CISDConfig:
    lookback: int = 20


class CISDEngine:
    REQUIRED_COLUMNS = {"open", "high", "low", "close"}

    def __init__(self, config=None):
        self.config = config or CISDConfig()

    def validate_data(self, data):
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Data must be a pandas DataFrame")

        missing = self.REQUIRED_COLUMNS - set(data.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if self.config.lookback < 1:
            raise ValueError("Lookback must be at least 1")

        if data[list(self.REQUIRED_COLUMNS)].isna().any().any():
            raise ValueError("OHLC data contains missing values")

        if (data["high"] < data["low"]).any():
            raise ValueError("OHLC data contains invalid high/low values")

        if (
            (data["open"] > data["high"]).any()
            or (data["open"] < data["low"]).any()
        ):
            raise ValueError("OHLC data contains invalid open prices")

        if (
            (data["close"] > data["high"]).any()
            or (data["close"] < data["low"]).any()
        ):
            raise ValueError("OHLC data contains invalid close prices")

    def detect_cisd(self, data):
        self.validate_data(data)

        result = pd.DataFrame(index=data.index)

        result["bullish_cisd"] = False
        result["bearish_cisd"] = False
        result["cisd_direction"] = None
        result["cisd_reference_price"] = float("nan")
        result["cisd_reference_index"] = None

        latest_bearish_reference = None
        latest_bullish_reference = None

        for i in range(1, len(data)):
            current = data.iloc[i]
            previous = data.iloc[i - 1]

            bullish_signal = False
            bearish_signal = False

            # Check references formed before the current candle.
            if latest_bearish_reference is not None:
                age = i - latest_bearish_reference["index"]

                if age <= self.config.lookback:
                    reference_price = latest_bearish_reference["price"]

                    bullish_signal = (
                        previous["close"] <= reference_price
                        and current["close"] > reference_price
                    )

                    if bullish_signal:
                        result.iloc[
                            i, result.columns.get_loc("cisd_reference_price")
                        ] = reference_price

                        result.iloc[
                            i, result.columns.get_loc("cisd_reference_index")
                        ] = latest_bearish_reference["index"]

                else:
                    latest_bearish_reference = None

            if latest_bullish_reference is not None:
                age = i - latest_bullish_reference["index"]

                if age <= self.config.lookback:
                    reference_price = latest_bullish_reference["price"]

                    bearish_signal = (
                        previous["close"] >= reference_price
                        and current["close"] < reference_price
                    )

                    if bearish_signal:
                        result.iloc[
                            i, result.columns.get_loc("cisd_reference_price")
                        ] = reference_price

                        result.iloc[
                            i, result.columns.get_loc("cisd_reference_index")
                        ] = latest_bullish_reference["index"]

                else:
                    latest_bullish_reference = None

            if bullish_signal:
                result.iloc[
                    i, result.columns.get_loc("bullish_cisd")
                ] = True

                result.iloc[
                    i, result.columns.get_loc("cisd_direction")
                ] = "bullish"

            elif bearish_signal:
                result.iloc[
                    i, result.columns.get_loc("bearish_cisd")
                ] = True

                result.iloc[
                    i, result.columns.get_loc("cisd_direction")
                ] = "bearish"

            # Register the current candle only after checking prior references.
            # This prevents the current candle from becoming its own reference.
            if current["close"] < current["open"]:
                latest_bearish_reference = {
                    "price": float(current["open"]),
                    "index": i
                }

            elif current["close"] > current["open"]:
                latest_bullish_reference = {
                    "price": float(current["open"]),
                    "index": i
                }

        return result