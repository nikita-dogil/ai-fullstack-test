"""Sentiment ranking (Part 2b).

Lexicon-based sentiment for Russian business news with linguistic rules:

* **Negation** flips polarity both pre- ("не вырос") and post-position
  ("роста нет").
* **Intensifiers / diminishers** ("резко упал", "слегка снизился") scale
  magnitude.
* **Compositional metrics**: a change verb next to a metric noun is scored as
  quality(metric) × direction(change), so "убыток сократился" reads positive and
  "прибыль упала" negative — cases a flat per-word sum gets backwards.

Per-term contributions are squashed with ``tanh`` into [-1, 1] and mapped to a
5-level label; ``matched_terms`` keeps the decision explainable. The same
``SentimentProvider`` interface is implemented by the LLM backend.

Known limitation: aspect/target is not modelled, so "рост цен ударил по
потребителям" still scores on the word "рост" rather than on who it hurts — that
needs the LLM backend or a parser, not a flat lexicon.
"""

from __future__ import annotations

import math

from app.data.lexicon import (
    CHANGE_METRIC_BEFORE,
    DECREASE,
    DIMINISHERS,
    INCREASE,
    INTENSIFIERS,
    NEGATIVE,
    NEGATIVE_METRICS,
    POSITIVE,
    POSITIVE_METRICS,
    POST_NEGATIONS,
    PRE_NEGATIONS,
    score_to_label,
)
from app.schemas.news import SentimentResult
from app.services.text import STOPWORDS, lemma, tokenize

_MODIFIER_WINDOW = 3  # how many tokens a negation/modifier/partner can reach
_POST_NEG_WINDOW = 2  # how far after a term a post-negation ("нет") can sit
_SATURATION = 0.6     # how quickly accumulated polarity saturates toward ±1


def _polarity(token_lemma: str) -> float:
    if token_lemma in POSITIVE:
        return POSITIVE[token_lemma]
    if token_lemma in NEGATIVE:
        return NEGATIVE[token_lemma]
    return 0.0


def _change_sign(token_lemma: str) -> int | None:
    """+1 for a growth word, -1 for a decline word, None otherwise."""
    if token_lemma in INCREASE:
        return 1
    if token_lemma in DECREASE:
        return -1
    return None


def _metric_quality(token_lemma: str) -> int | None:
    """+1 if the metric is 'good' (прибыль), -1 if 'bad' (убыток), None otherwise."""
    if token_lemma in POSITIVE_METRICS:
        return 1
    if token_lemma in NEGATIVE_METRICS:
        return -1
    return None


def _pair_metrics(lemmas: list[str]) -> dict[int, int]:
    """Match metric nouns to change words, closest pair first (greedy).

    Global nearest-first matching avoids a far metric stealing a change verb from
    a nearer one ("...убытки, выручка выросла" → выручка↔выросла, not убытки)."""
    metrics = [k for k, lem in enumerate(lemmas) if _metric_quality(lem) is not None]
    changes = [k for k, lem in enumerate(lemmas) if _change_sign(lem) is not None]

    # Rank candidate pairs by (grammatical alignment, then distance): a change
    # word prefers the metric on its expected side, falling back to the other.
    candidates = []
    for c in changes:
        metric_before = lemmas[c] in CHANGE_METRIC_BEFORE
        for m in metrics:
            dist = abs(m - c)
            if not 1 <= dist <= _MODIFIER_WINDOW:
                continue
            aligned = (m < c) if metric_before else (m > c)
            candidates.append(((0 if aligned else 1, dist), m, c))
    candidates.sort()

    partner: dict[int, int] = {}
    for _, m, c in candidates:
        if m not in partner and c not in partner:
            partner[m] = c
            partner[c] = m
    return partner


class LexiconSentiment:
    """Offline rule-based sentiment provider."""

    def analyze(self, text: str) -> SentimentResult:
        tokens = tokenize(text)
        lemmatized = [lemma(t) for t in tokens]
        n = len(lemmatized)
        consumed = [False] * n
        partner = _pair_metrics(lemmatized)

        total = 0.0
        hits = 0
        matched: list[str] = []

        for i in range(n):
            if consumed[i]:
                continue
            lem = lemmatized[i]
            polarity = _polarity(lem)
            if polarity == 0.0:
                continue

            base, lo, hi, surface = self._resolve(tokens, lemmatized, consumed, partner, i, lem, polarity)
            consumed[i] = True

            modifier, negated = self._modifiers(lemmatized, lo, hi)
            contribution = base * modifier
            if negated:
                contribution = -contribution

            total += contribution
            hits += 1
            sign = "+" if contribution > 0 else "−"
            matched.append(f"{'+'.join(surface)}({sign}{abs(contribution):.2f})")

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

    def _resolve(self, tokens, lemmas, consumed, partner, i, lem, polarity):
        """Resolve the polarity of token ``i``, composing metric+change pairs.

        Returns ``(base_polarity, span_lo, span_hi, surface_tokens)``. When a
        metric noun and a change word are paired they are merged into one signed
        contribution (quality × direction) and both indices are marked consumed.
        """
        j = partner.get(i)
        if j is None or consumed[j]:
            return polarity, i, i, [tokens[i]]

        my_sign = _metric_quality(lem) or _change_sign(lem)
        other_sign = _metric_quality(lemmas[j]) or _change_sign(lemmas[j])
        magnitude = (abs(polarity) + abs(_polarity(lemmas[j]))) / 2
        base = my_sign * other_sign * magnitude
        consumed[j] = True
        lo, hi = min(i, j), max(i, j)
        return base, lo, hi, [tokens[lo], tokens[hi]]

    def _modifiers(self, lemmas: list[str], lo: int, hi: int) -> tuple[float, bool]:
        """Collect intensifier/diminisher multiplier and negation around a span."""
        modifier = 1.0
        negated = False

        # Inside the span: "прибыль не упала" puts "не" between metric & change.
        for k in range(lo + 1, hi):
            w = lemmas[k]
            if w in PRE_NEGATIONS:
                negated = not negated
            modifier *= INTENSIFIERS.get(w, 1.0)
            modifier *= DIMINISHERS.get(w, 1.0)

        # Leftward from the span: a negation/modifier only reaches the term across
        # "transparent" tokens (other modifiers, stopwords). A contentful word in
        # between absorbs the negation — "не [исключены] проблемы" negates
        # "исключены", not "проблемы" — so stop the scan at the first such token.
        for k in range(lo - 1, max(-1, lo - 1 - _MODIFIER_WINDOW), -1):
            w = lemmas[k]
            if w in PRE_NEGATIONS:
                negated = not negated
            elif w in INTENSIFIERS:
                modifier *= INTENSIFIERS[w]
            elif w in DIMINISHERS:
                modifier *= DIMINISHERS[w]
            elif w not in STOPWORDS:
                break  # opaque content token shields the term from the negation

        # Post-position negation: "роста нет".
        for k in range(hi + 1, min(len(lemmas), hi + 1 + _POST_NEG_WINDOW)):
            if lemmas[k] in POST_NEGATIONS:
                negated = not negated
                break
        return modifier, negated


def build_sentiment_provider(settings) -> LexiconSentiment:
    """Factory selecting the configured sentiment backend."""
    if settings.sentiment_backend == "llm":
        from app.services.providers.llm import LLMSentiment

        return LLMSentiment(settings)  # type: ignore[return-value]
    return LexiconSentiment()
