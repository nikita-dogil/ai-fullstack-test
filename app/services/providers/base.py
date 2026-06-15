"""Provider protocols for pluggable sentiment / extraction backends."""

from __future__ import annotations

from typing import Protocol

from app.schemas.news import Attributes, SentimentResult


class SentimentProvider(Protocol):
    def analyze(self, text: str) -> SentimentResult: ...


class ExtractionProvider(Protocol):
    def extract(self, text: str) -> Attributes: ...
