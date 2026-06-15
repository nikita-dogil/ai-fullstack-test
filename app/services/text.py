"""Text normalization utilities for Russian news.

Tokenization + lemmatization. Lemmatization uses pymorphy3 when available and
degrades gracefully to a light suffix-stripping normalizer otherwise, so the
algorithms stay functional even without the optional dependency.
"""

from __future__ import annotations

import re
from functools import lru_cache

_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)

# Common Russian function words that carry no topical signal.
STOPWORDS: frozenset[str] = frozenset(
    """
    и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
    только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если
    уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей
    может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз
    тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом
    один почти мой тем чтобы нее сейчас были куда зачем всех никогда можно при наконец
    два об другой хоть после над больше тот через эти нас про всего них какая много
    разве сказал три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя
    такой им более всегда конечно всю между это год года рублей компания компании также
    """.split()
)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _light_normalize(token: str) -> str:
    """Cheap stemmer fallback: strip a few frequent Russian inflectional endings."""
    for suffix in ("ами", "ями", "ого", "его", "ыми", "ими", "ах", "ях", "ою",
                   "ей", "ам", "ям", "ом", "ем", "ыи", "ой", "ий", "ый", "ая",
                   "яя", "ое", "ее", "ы", "и", "а", "я", "о", "е", "у", "ю", "ь"):
        if len(token) - len(suffix) >= 4 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


@lru_cache(maxsize=1)
def _morph():  # pragma: no cover - depends on optional dependency
    try:
        import pymorphy3

        return pymorphy3.MorphAnalyzer()
    except Exception:
        return None


@lru_cache(maxsize=100_000)
def lemma(token: str) -> str:
    morph = _morph()
    if morph is None:
        return _light_normalize(token)
    try:  # pragma: no cover - exercised only when pymorphy3 is installed
        return morph.parse(token)[0].normal_form
    except Exception:
        return _light_normalize(token)


def lemmas(text: str, *, drop_stopwords: bool = True) -> list[str]:
    out = []
    for tok in tokenize(text):
        if drop_stopwords and tok in STOPWORDS:
            continue
        out.append(lemma(tok))
    return out
