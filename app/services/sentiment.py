"""Sentiment ranking (Part 2b).

Lexicon-based sentiment for Russian business news with linguistic rules:
negation ("не вырос" flips polarity), intensifiers ("резко упал") and
diminishers ("слегка снизился") scale magnitude. Per-term contributions are
squashed with ``tanh`` into [-1, 1] and mapped to a 5-level label;
``matched_terms`` keeps the decision explainable. The same ``SentimentProvider``
interface is implemented by the LLM backend.
"""

from __future__ import annotations

import math

from app.data.lexicon import (
    DIMINISHERS,
    INTENSIFIERS,
    NEGATIONS,
    NEGATIVE,
    POSITIVE,
    score_to_label,
)
from app.schemas.news import SentimentResult
from app.services.text import lemma, tokenize

_MODIFIER_WINDOW = 3  # how many tokens back a negation/modifier can reach
_SATURATION = 0.6     # how quickly accumulated polarity saturates toward ±1


def _polarity(token_lemma: str) -> float:
    if token_lemma in POSITIVE:
        return POSITIVE[token_lemma]
    if token_lemma in NEGATIVE:
        return NEGATIVE[token_lemma]
    return 0.0


class LexiconSentiment:
    """Offline rule-based sentiment provider."""

    def analyze(self, text: str) -> SentimentResult:
        tokens = tokenize(text)
        lemmatized = [lemma(t) for t in tokens]

        total = 0.0
        hits = 0
        matched: list[str] = []

        for i, lem in enumerate(lemmatized):
            polarity = _polarity(lem)
            if polarity == 0.0:
                continue

            modifier = 1.0
            negated = False
            for j in range(max(0, i - _MODIFIER_WINDOW), i):
                prev = lemmatized[j]
                if prev in NEGATIONS:
                    negated = True
                if prev in INTENSIFIERS:
                    modifier *= INTENSIFIERS[prev]
                if prev in DIMINISHERS:
                    modifier *= DIMINISHERS[prev]

            contribution = polarity * modifier
            if negated:
                contribution = -contribution

            total += contribution
            hits += 1
            sign = "+" if contribution > 0 else "−"
            matched.append(f"{tokens[i]}({sign}{abs(contribution):.2f})")

        if hits == 0:
            return SentimentResult(score=0.0, label="neutral", confidence=0.3, matched_terms=[])

        score = math.tanh(_SATURATION * total)
        confidence = min(0.95, 0.4 + 0.12 * hits)

        return SentimentResult(
            score=round(score, 4),
            label=score_to_label(score),
            confidence=round(confidence, 3),
            matched_terms=matched[:12],
        )


def build_sentiment_provider(settings) -> LexiconSentiment:
    """Factory selecting the configured sentiment backend."""
    if settings.sentiment_backend == "llm":
        from app.services.providers.llm import LLMSentiment

        return LLMSentiment(settings)  # type: ignore[return-value]
    return LexiconSentiment()
