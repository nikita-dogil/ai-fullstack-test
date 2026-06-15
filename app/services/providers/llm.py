"""LLM-backed providers using an OpenAI-compatible Chat Completions API.

Works against:
  * OpenRouter            (LLM_BASE_URL=https://openrouter.ai/api/v1)
  * a local model server  (Ollama: http://localhost:11434/v1, LM Studio, vLLM…)

The same wire format covers all of them, so the only difference is base URL,
API key and model name — all configured via environment variables.

These providers are optional: the service defaults to the offline lexicon/rules
backends and only instantiates these when *_BACKEND=llm.
"""

from __future__ import annotations

import json

import httpx

from app.core.config import Settings
from app.data.lexicon import score_to_label
from app.schemas.news import Attributes, SentimentResult

_SENTIMENT_PROMPT = (
    "Ты — анализатор тональности деловых новостей на русском языке. "
    "Верни СТРОГО JSON вида "
    '{{"score": <float -1..1>, "confidence": <float 0..1>, "terms": [<строки>]}} '
    "без пояснений. score: -1 крайне негативная новость для компании, "
    "0 нейтральная, 1 крайне позитивная.\n\nНовость:\n{text}"
)

_EXTRACTION_PROMPT = (
    "Извлеки из новости атрибуты. Верни СТРОГО JSON вида "
    '{{"company": <строка|null>, "location": <строка|null>, "industry": <строка|null>}} '
    "без пояснений. company — основная компания, о которой новость; "
    "location — главная локация (город/регион РФ); industry — отрасль.\n\nНовость:\n{text}"
)


class _LLMClient:
    def __init__(self, settings: Settings) -> None:
        self._url = settings.llm_base_url.rstrip("/") + "/chat/completions"
        self._model = settings.llm_model
        self._timeout = settings.llm_timeout_seconds
        headers = {"Content-Type": "application/json"}
        if settings.llm_api_key:
            headers["Authorization"] = f"Bearer {settings.llm_api_key}"
        self._headers = headers

    def complete_json(self, prompt: str) -> dict:
        payload = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        resp = httpx.post(self._url, json=payload, headers=self._headers, timeout=self._timeout)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return _loads_lenient(content)


def _loads_lenient(content: str) -> dict:
    """Parse JSON, tolerating models that wrap it in prose or code fences."""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start != -1 and end != -1:
            return json.loads(content[start : end + 1])
        raise


class LLMSentiment:
    def __init__(self, settings: Settings) -> None:
        self._client = _LLMClient(settings)

    def analyze(self, text: str) -> SentimentResult:
        data = self._client.complete_json(_SENTIMENT_PROMPT.format(text=text[:4000]))
        score = max(-1.0, min(1.0, float(data.get("score", 0.0))))
        return SentimentResult(
            score=score,
            label=score_to_label(score),
            confidence=float(data.get("confidence", 0.6)),
            matched_terms=[str(t) for t in data.get("terms", [])][:10],
        )


class LLMExtraction:
    def __init__(self, settings: Settings) -> None:
        self._client = _LLMClient(settings)

    def extract(self, text: str) -> Attributes:
        data = self._client.complete_json(_EXTRACTION_PROMPT.format(text=text[:4000]))
        return Attributes(
            company=data.get("company") or None,
            location=data.get("location") or None,
            industry=data.get("industry") or None,
        )
