
from dataclasses import dataclass
from typing import Optional, Sequence

import pandas as pd


@dataclass
class NewsRiskFilterConfig:
    before_event_minutes: int = 30
    after_event_minutes: int = 30
    relevant_currencies: Sequence[str] = ("USD",)
    high_impact_labels: Sequence[str] = ("HIGH", "RED", "3")
    medium_impact_labels: Sequence[str] = ("MEDIUM", "ORANGE", "2")
    block_high_impact: bool = True
    caution_medium_impact: bool = True
    timestamp_column: str = "timestamp"
    currency_column: str = "currency"
    impact_column: str = "impact"
    event_name_column: str = "event"

    def __post_init__(self):
        if self.before_event_minutes < 0:
            raise ValueError("before_event_minutes cannot be negative.")

        if self.after_event_minutes < 0:
            raise ValueError("after_event_minutes cannot be negative.")

        if not self.relevant_currencies:
            raise ValueError("At least one relevant currency is required.")

        if not self.high_impact_labels:
            raise ValueError("At least one high-impact label is required.")

        if not self.medium_impact_labels:
            raise ValueError("At least one medium-impact label is required.")

        for name in (
            "timestamp_column",
            "currency_column",
            "impact_column",
            "event_name_column",
        ):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a non-empty string.")


class NewsRiskFilterEngine:
    OUTPUT_COLUMNS = [
        "news_risk_status",
        "news_risk_score",
        "news_blocked",
        "news_caution",
        "active_news_events",
        "active_news_currencies",
        "active_news_impacts",
        "minutes_to_nearest_news",
    ]

    VALID_STATUSES = {"NO_DATA", "CLEAR", "CAUTION", "BLOCKED"}

    def __init__(
        self,
        config: Optional[NewsRiskFilterConfig] = None,
    ):
        self.config = config or NewsRiskFilterConfig()

    @staticmethod
    def _normalize_labels(values):
        return {
            str(value).strip().upper()
            for value in values
        }

    def _validate_candles(self, candles):
        if not isinstance(candles, pd.DataFrame):
            raise TypeError("candles must be a pandas DataFrame.")

        if candles.empty:
            raise ValueError("candles cannot be empty.")

        if not isinstance(candles.index, pd.DatetimeIndex):
            raise TypeError("candles must use a DatetimeIndex.")

        if candles.index.hasnans:
            raise ValueError("Candle index cannot contain NaT values.")

        if not candles.index.is_monotonic_increasing:
            raise ValueError("Candle index must be chronological.")

        if candles.index.has_duplicates:
            raise ValueError("Candle index cannot contain duplicate timestamps.")

        if candles.index.tz is None:
            raise ValueError(
                "Candle timestamps must be timezone-aware. Use UTC timestamps."
            )

        return candles.copy()

    def _validate_events(self, events):
        if not isinstance(events, pd.DataFrame):
            raise TypeError("events must be a pandas DataFrame.")

        required = {
            self.config.timestamp_column,
            self.config.currency_column,
            self.config.impact_column,
        }

        missing = required.difference(events.columns)

        if missing:
            raise ValueError(
                f"Missing required event columns: {sorted(missing)}"
            )

        if events.empty:
            return pd.DataFrame(
                columns=["timestamp", "currency", "impact", "event"]
            )

        frame = events.copy()

        frame["timestamp"] = pd.to_datetime(
            frame[self.config.timestamp_column],
            errors="coerce",
            utc=True,
        )

        if frame["timestamp"].isna().any():
            raise ValueError("News events contain invalid timestamps.")

        if frame[self.config.currency_column].isna().any():
            raise ValueError("News event currencies cannot be missing.")

        if frame[self.config.impact_column].isna().any():
            raise ValueError("News event impact labels cannot be missing.")

        frame["currency"] = (
            frame[self.config.currency_column]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        frame["impact"] = (
            frame[self.config.impact_column]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        if self.config.event_name_column in frame.columns:
            frame["event"] = (
                frame[self.config.event_name_column]
                .fillna("Unnamed event")
                .astype(str)
                .str.strip()
            )
        else:
            frame["event"] = "Unnamed event"

        if (frame["currency"] == "").any():
            raise ValueError("News event currencies cannot be empty.")

        if (frame["impact"] == "").any():
            raise ValueError("News event impact labels cannot be empty.")

        relevant = {
            str(currency).strip().upper()
            for currency in self.config.relevant_currencies
        }

        frame = frame[frame["currency"].isin(relevant)]

        return (
            frame[["timestamp", "currency", "impact", "event"]]
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

    def analyze(self, candles, events=None):
        frame = self._validate_candles(candles)

        if events is None:
            for column in self.OUTPUT_COLUMNS:
                if column in frame.columns:
                    frame = frame.drop(columns=[column])

            frame["news_risk_status"] = "NO_DATA"
            frame["news_risk_score"] = 0
            frame["news_blocked"] = False
            frame["news_caution"] = False
            frame["active_news_events"] = ""
            frame["active_news_currencies"] = ""
            frame["active_news_impacts"] = ""
            frame["minutes_to_nearest_news"] = float("nan")

            frame.attrs["summary"] = {
                "status": "NO_DATA",
                "event_count": 0,
                "relevant_event_count": 0,
                "blocked_observations": 0,
                "caution_observations": 0,
                "clear_observations": 0,
                "message": "No news-event data was supplied.",
            }

            return frame

        event_frame = self._validate_events(events)

        for column in self.OUTPUT_COLUMNS:
            if column in frame.columns:
                frame = frame.drop(columns=[column])

        high_labels = self._normalize_labels(
            self.config.high_impact_labels
        )
        medium_labels = self._normalize_labels(
            self.config.medium_impact_labels
        )

        if high_labels.intersection(medium_labels):
            raise ValueError(
                "High-impact and medium-impact labels must not overlap."
            )

        statuses = []
        scores = []
        blocked_values = []
        caution_values = []
        active_events_values = []
        active_currencies_values = []
        active_impacts_values = []
        nearest_minutes_values = []

        before = self.config.before_event_minutes
        after = self.config.after_event_minutes

        for candle_time in frame.index:
            if event_frame.empty:
                active = event_frame
                nearest_minutes = float("nan")
            else:
                differences = (
                    event_frame["timestamp"] - candle_time
                ).dt.total_seconds() / 60.0

                nearest_minutes = float(
                    differences.iloc[differences.abs().argmin()]
                )

                active_mask = (
                    (differences >= -after)
                    & (differences <= before)
                )

                active = event_frame.loc[active_mask].copy()

            active_high = active[
                active["impact"].isin(high_labels)
            ]

            active_medium = active[
                active["impact"].isin(medium_labels)
            ]

            blocked = (
                self.config.block_high_impact
                and not active_high.empty
            )

            caution = (
                not blocked
                and self.config.caution_medium_impact
                and not active_medium.empty
            )

            if blocked:
                status = "BLOCKED"
                score = 100
            elif caution:
                status = "CAUTION"
                score = 50
            else:
                status = "CLEAR"
                score = 0

            statuses.append(status)
            scores.append(score)
            blocked_values.append(bool(blocked))
            caution_values.append(bool(caution))

            active_events_values.append(
                " | ".join(active["event"].tolist())
            )

            active_currencies_values.append(
                " | ".join(active["currency"].tolist())
            )

            active_impacts_values.append(
                " | ".join(active["impact"].tolist())
            )

            nearest_minutes_values.append(nearest_minutes)

        frame["news_risk_status"] = statuses
        frame["news_risk_score"] = scores
        frame["news_blocked"] = blocked_values
        frame["news_caution"] = caution_values
        frame["active_news_events"] = active_events_values
        frame["active_news_currencies"] = active_currencies_values
        frame["active_news_impacts"] = active_impacts_values
        frame["minutes_to_nearest_news"] = nearest_minutes_values

        frame.attrs["summary"] = {
            "status": (
                "BLOCKED"
                if any(blocked_values)
                else "CAUTION"
                if any(caution_values)
                else "CLEAR"
            ),
            "event_count": len(events),
            "relevant_event_count": len(event_frame),
            "blocked_observations": sum(blocked_values),
            "caution_observations": sum(caution_values),
            "clear_observations": statuses.count("CLEAR"),
            "no_data_observations": 0,
            "before_event_minutes": before,
            "after_event_minutes": after,
            "relevant_currencies": list(
                self.config.relevant_currencies
            ),
        }

        return frame

    def run(self, candles, events=None):
        return self.analyze(candles, events)
