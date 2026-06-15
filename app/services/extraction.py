"""Attribute extraction: company, location, industry.

Rule-based extractor backed by the seed dictionaries in ``app.data.taxonomy``.
Steps:
  1. lemmatize the text once;
  2. match company / location aliases against both the raw lowercase text
     (to catch multi-word aliases like "норильский никель") and the lemma set;
  3. classify industry by counting topical keyword hits and taking the argmax.

Returns ``Attributes`` — the same contract the LLM extractor implements, so the
clustering stage is agnostic to which backend produced the attributes.
"""

from __future__ import annotations

from app.data.taxonomy import COMPANY_ALIASES, INDUSTRY_KEYWORDS, LOCATION_ALIASES
from app.schemas.news import Attributes
from app.services.text import lemmas, tokenize


def _match_alias(raw: str, lemma_set: set[str], aliases: dict[str, list[str]]) -> str | None:
    best: tuple[int, str] | None = None  # (alias length, canonical) — prefer specific aliases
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
        # Also include raw tokens so non-dictionary alias forms still match.
        tokens_lemmas |= set(tokenize(text))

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
