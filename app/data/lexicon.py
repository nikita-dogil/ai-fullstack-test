"""Sentiment lexicon and linguistic modifiers for Russian business/news text.

All entries are stored as *lemmas* (normal forms) so they match the lemmatized
tokens produced by ``app.services.text``. The lexicon is deliberately compact
but covers the financial / corporate vocabulary typical of company news.

In production this small hand-curated seed would be replaced/augmented by a
full resource such as RuSentiLex or Kartaslov (loaded from disk), but keeping a
self-contained seed makes the PoC runnable offline with no downloads.
"""

from __future__ import annotations

# Polarity weights in roughly [-1, 1]. Lemmatized keys.
POSITIVE: dict[str, float] = {
    "рост": 0.6, "вырасти": 0.7, "расти": 0.6, "прибыль": 0.7, "прибыльный": 0.7,
    "рекорд": 0.8, "рекордный": 0.8, "успех": 0.8, "успешный": 0.8, "выручка": 0.3,
    "увеличить": 0.5, "увеличение": 0.5, "повысить": 0.5, "повышение": 0.5,
    "запуск": 0.4, "запустить": 0.4, "инвестиция": 0.4, "инвестировать": 0.4,
    "контракт": 0.4, "сделка": 0.3, "партнерство": 0.5, "партнёрство": 0.5,
    "развитие": 0.5, "развивать": 0.5, "лидер": 0.6, "лидерство": 0.6,
    "награда": 0.7, "премия": 0.5, "одобрить": 0.5, "одобрение": 0.5,
    "дивиденд": 0.5, "модернизация": 0.4, "эффективность": 0.4, "выгода": 0.5,
    "спрос": 0.3, "восстановление": 0.5, "восстановиться": 0.5, "прорыв": 0.8,
    "достижение": 0.6, "достичь": 0.5, "перспективный": 0.5, "стабильный": 0.4,
    "положительный": 0.6, "позитивный": 0.6, "поддержка": 0.4, "выиграть": 0.7,
    "победа": 0.7, "укрепить": 0.5, "укрепление": 0.5, "оптимизм": 0.6,
}

NEGATIVE: dict[str, float] = {
    "падение": -0.7, "упасть": -0.7, "снизить": -0.5, "снизиться": -0.5, "снижение": -0.5,
    "убыток": -0.8, "убыточный": -0.8, "кризис": -0.8, "долг": -0.4,
    "банкротство": -0.9, "банкрот": -0.9, "штраф": -0.6, "санкция": -0.6,
    "иск": -0.5, "суд": -0.4, "расследование": -0.5, "обыск": -0.7,
    "увольнение": -0.6, "уволить": -0.6, "сокращение": -0.5, "сократить": -0.5, "сократиться": -0.5,
    "проблема": -0.5, "риск": -0.4, "угроза": -0.6, "авария": -0.8,
    "утечка": -0.6, "взлом": -0.7, "мошенничество": -0.8, "коррупция": -0.8,
    "скандал": -0.7, "провал": -0.8, "провалить": -0.8, "потеря": -0.6,
    "потерять": -0.6, "дефолт": -0.9, "обвал": -0.8, "обвалиться": -0.8,
    "рухнуть": -0.8, "обрушиться": -0.8, "обрушение": -0.8, "спад": -0.6,
    "задержка": -0.4, "приостановить": -0.5, "приостановка": -0.5, "отзыв": -0.4,
    "нарушение": -0.6, "претензия": -0.5, "негативный": -0.6, "отрицательный": -0.6,
    "сбой": -0.6, "дефицит": -0.5, "просрочка": -0.5, "блокировка": -0.5,
    "забастовка": -0.6, "пожар": -0.7, "жалоба": -0.4, "критика": -0.5,
}

# Negation handling is position-aware:
#   * PRE_NEGATIONS precede the term and flip it:  "не вырос", "без убытков".
#   * POST_NEGATIONS follow the term and flip it:  "роста нет", "прибыли нет".
# "нет" works both ways ("нет роста" / "роста нет"), so it appears in both sets.
PRE_NEGATIONS: frozenset[str] = frozenset({"не", "нет", "без", "ни", "никакой", "отсутствие", "отнюдь"})
POST_NEGATIONS: frozenset[str] = frozenset({"нет", "отсутствовать", "отсутствие"})

# Directional-change words and "metric" nouns power compositional sentiment:
# the polarity of "<metric> <change>" is quality(metric) × direction(change).
# So reducing a bad metric is positive ("убыток сократился") while a good metric
# falling is negative ("прибыль упала") — cases a flat sum gets backwards.
# Standalone (no metric nearby) these words keep their own polarity above.
INCREASE: frozenset[str] = frozenset({
    "рост", "расти", "вырасти", "увеличение", "увеличить", "увеличиться",
    "повышение", "повысить", "повыситься",
})
DECREASE: frozenset[str] = frozenset({
    "падение", "упасть", "снижение", "снизить", "снизиться",
    "сокращение", "сократить", "сократиться", "спад", "обвал", "обвалиться", "рухнуть",
})
POSITIVE_METRICS: frozenset[str] = frozenset({"прибыль", "выручка", "спрос", "дивиденд"})
NEGATIVE_METRICS: frozenset[str] = frozenset({"убыток", "долг", "штраф", "потеря", "дефицит", "просрочка"})

# Change words whose metric is the grammatical SUBJECT and sits *before* them
# (reflexive/intransitive verbs: "прибыль выросла", "долг снизился"). All other
# change words take the metric *after* them — change nouns and transitive verbs
# ("рост прибыли", "увеличил прибыль"). Used to disambiguate which metric a verb
# binds to when several are nearby.
CHANGE_METRIC_BEFORE: frozenset[str] = frozenset({
    "вырасти", "расти", "упасть", "снизиться", "сократиться",
    "увеличиться", "повыситься", "обвалиться", "рухнуть",
})

# Multiplicative modifiers applied to the magnitude of the next sentiment term.
INTENSIFIERS: dict[str, float] = {
    "очень": 1.5, "крайне": 1.7, "резко": 1.6, "значительно": 1.5, "сильно": 1.5,
    "существенно": 1.4, "рекордно": 1.7, "максимально": 1.5, "серьезно": 1.4,
    "серьёзно": 1.4, "стремительно": 1.5, "катастрофически": 1.8,
}
DIMINISHERS: dict[str, float] = {
    "немного": 0.5, "слегка": 0.4, "незначительно": 0.4, "чуть": 0.5,
    "относительно": 0.7, "местами": 0.6,
}

# Label thresholds over the final score in [-1, 1].
LABELS = (
    (-1.01, -0.5, "very_negative"),
    (-0.5, -0.1, "negative"),
    (-0.1, 0.1, "neutral"),
    (0.1, 0.5, "positive"),
    (0.5, 1.01, "very_positive"),
)


def score_to_label(score: float) -> str:
    for low, high, label in LABELS:
        if low <= score < high:
            return label
    return "neutral"
