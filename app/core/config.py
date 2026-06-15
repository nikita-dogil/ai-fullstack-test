"""Application configuration loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "local"
    log_level: str = "INFO"

    # Empty -> local SQLite fallback (see app.db.session). PostgreSQL in docker.
    database_url: str = ""

    # Algorithm backends.
    sentiment_backend: Literal["lexicon", "llm"] = "lexicon"
    extraction_backend: Literal["rules", "llm"] = "rules"

    # LLM backend (OpenRouter or any OpenAI-compatible local server).
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: str = ""
    llm_model: str = "anthropic/claude-3.5-haiku"
    llm_timeout_seconds: float = 30.0

    @property
    def effective_database_url(self) -> str:
        return self.database_url or "sqlite:///./news.sqlite3"


@lru_cache
def get_settings() -> Settings:
    return Settings()
