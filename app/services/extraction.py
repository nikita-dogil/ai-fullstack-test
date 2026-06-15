"""Attribute extraction: company, location, industry.

Rule-based extractor over the seed dictionaries in ``app.data.taxonomy``:
match company/location aliases (raw text + lemmas, so multi-word aliases like
"норильский никель" also match) and classify industry by keyword argmax.
Returns the same ``Attributes`` contract as the LLM extractor.
"""

from __future__ import annotations

from app.data.taxonomy import COMPANY_ALIASES, INDUSTRY_KEYWORDS, LOCATION_ALIASES
from app.schemas.news import Attributes
from app.services.text import lemmas, tokenize


def _match_alias(raw: str, lemma_set: set[str], aliases: dict[str, list[str]]) -> str | None:
    best: tuple[int, str] | None = None  # prefer the longest (most specific) alias
    for canonical, variants in aliases.items():
        for variant in variants:
            hit = variant in raw if " " in variant or "-" in variant else variant in lemma_set
            if hit and (best is None or len(variant) > best[0]):
                best = (len(variant), canonical)
    return best[1] if best else None


def _classify_industry(lemma_set: set[str]) -> str | None:
    best_industry, best_score = None, 0
    for industry, keywords in INDUSTRY_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in lemma_set)
        if score > best_score:
            best_industry, best_score = industry, score
    return best_industry


class RuleExtractor:
    def extract(self, text: str) -> Attributes:
        raw = text.lower()
        tokens_lemmas = set(lemmas(text, drop_stopwords=False))
        tokens_lemmas |= set(tokenize(text))  # raw tokens for non-dictionary forms

        return Attributes(
            company=_match_alias(raw, tokens_lemmas, COMPANY_ALIASES),
            location=_match_alias(raw, tokens_lemmas, LOCATION_ALIASES),
            industry=_classify_industry(tokens_lemmas),
        )


def build_extractor(settings):
    if settings.extraction_backend == "llm":
        from app.services.providers.llm import LLMExtraction

        return LLMExtraction(settings)
    return RuleExtractor()
