"""Sentiment ranking (Part 2b).

Lexicon-based sentiment analysis tuned for Russian business news, with explicit
linguistic rules that a naive bag-of-words approach misses:

  * negation    — "не вырос" flips polarity of the following sentiment term;
  * intensifiers — "резко упал" amplifies magnitude;
  * diminishers  — "слегка снизился" dampens magnitude.

The per-term contributions are summed and squashed with ``tanh`` into a bounded
[-1, 1] ranking score, then mapped to a 5-level label. ``matched_terms`` makes
every decision explainable — important for an analytical product.

Design choice: a transparent, deterministic baseline that runs offline with no
model downloads. The identical interface (``SentimentProvider``) is implemented
by the LLM backend, so swapping to a transformer/LLM is a one-line config change
with no callers affected.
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

# How many tokens back a negation / modifier can reach.
_MODIFIER_WINDOW = 3
# Controls how quickly accumulated polarity saturates toward ±1.
_SATURATION = 0.6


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
            # Look back over a small window for modifiers / negations.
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

        # Squash unbounded sum into [-1, 1]; tanh keeps single strong cues from
        # being diluted while still bounding long articles.
        score = math.tanh(_SATURATION * total)

        # Confidence grows with the number of polarity cues found, capped.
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
