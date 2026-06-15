# Архитектура и обоснование решений

## 1. Назначение

Сервис анализирует **новостной фон компаний** по данным из домена `.ru`:
принимает поток новостей, извлекает ключевые атрибуты (компания, локация,
отрасль), определяет **тональность** каждой новости и **группирует** новости в
кластеры (сюжеты/события), после чего агрегирует тональность по компаниям.

## 2. Обоснование стека

| Слой | Выбор | Почему |
|------|-------|--------|
| Язык | **Python 3.12** | Требование вакансии; богатая экосистема NLP/ML (pymorphy3, scikit-learn, transformers), быстрый PoC. |
| API | **FastAPI + Uvicorn** | Требование; async ASGI, валидация через Pydantic v2, авто-OpenAPI/Swagger, высокая производительность. |
| Валидация/схемы | **Pydantic v2** | Единый контракт API ↔ пайплайн ↔ БД, быстрый core на Rust. |
| Хранилище | **PostgreSQL 16** | Надёжная реляционная СУБД; индексы по company/industry, JSONB при необходимости, полнотекст и pgvector для будущих эмбеддингов. Локально — SQLite-фолбэк (zero-config). |
| ORM | **SQLAlchemy 2.0** | Зрелый ORM, типизированные модели, лёгкая миграция SQLite→Postgres. |
| Контейнеризация | **Docker + docker-compose** | Требование; воспроизводимость, единый запуск api+db. |
| NLP (offline) | **pymorphy3 + лексикон + TF-IDF** | Детерминированный, объяснимый baseline без GPU и загрузок моделей — ревьюер запускает сразу. |
| NLP (опционально) | **LLM через OpenAI-совместимый API** | Подключаемый бэкенд: OpenRouter или локальная модель (Ollama/vLLM/LM Studio). Включается одной переменной окружения. |
| Очередь (для масштаба) | **Redis + RQ/Celery** (план) | Асинхронная обработка ingest при росте нагрузки. |

**Принцип pluggable-бэкендов.** Алгоритмы скрыты за протоколами
`SentimentProvider` / `ExtractionProvider` (см. `app/services/providers/base.py`).
Дефолт — offline lexicon/rules; переключение на LLM/трансформер — это смена
переменной окружения `SENTIMENT_BACKEND`/`EXTRACTION_BACKEND`, без правок
вызывающего кода. Так PoC остаётся запускаемым без ключей, но готов к апгрейду
качества.

## 3. Компоненты (MVP)

```
                 ┌──────────────┐
   POST /analyze │   FastAPI    │  /sentiment /analyze /analyze/persist /companies
 ───────────────►│   (routes)   │
                 └──────┬───────┘
                        │
                ┌───────▼─────────┐
                │ AnalysisPipeline│  оркестрация
                └───┬─────┬───────┘
            extract │     │ sentiment
          ┌─────────▼─┐ ┌─▼───────────┐
          │ Extractor │ │  Sentiment  │   ← rules/LLM   ← lexicon/LLM
          └─────────┬─┘ └─┬───────────┘
                    │     │
                ┌───▼─────▼────┐
                │  Clustering  │  blocking → TF-IDF → cosine → union-find
                └──────┬───────┘
                       │
                 ┌─────▼──────┐
                 │ PostgreSQL │  articles, clusters
                 └────────────┘
```

## 4. Потоки данных

1. **Ingest** — новости приходят пачкой в `/analyze` (или из коллектора-краулера
   в проде).
2. **Extract** — для каждой новости извлекаются `company / location / industry`.
3. **Score** — тональность в диапазоне `[-1, 1]` + метка из 5 классов.
4. **Cluster** — блокирование по атрибуту → TF-IDF + косинус → union-find
   (см. `docs`-комментарии в `app/services/clustering.py`).
5. **Aggregate/Persist** — кластеры и статьи сохраняются; `/companies` отдаёт
   агрегированный фон по компаниям.

## 5. Алгоритмы (Часть 2)

### 5.1 Кластеризация (`app/services/clustering.py`)
- **Blocking** по `company → industry → location` — снижает сложность с O(n²) по
  всему корпусу до O(n²) внутри небольших блоков (это стандартный приём
  entity-resolution/record-linkage).
- **TF-IDF** (реализован с нуля на numpy) + **косинусная близость**.
- **Union-Find** с path compression — транзитивно объединяет цепочки похожих
  статей (A~B~C → один кластер).
- Порог `threshold` настраивается; дефолт 0.35.

### 5.2 Ранжирование тональности (`app/services/sentiment.py`)
- Лексикон деловой лексики (лемматизированные ключи) с весами в `[-1, 1]`.
- Лингвистические правила: **отрицание** (инверсия), **усилители/ослабители**
  (множители) в окне из 3 токенов.
- Сумма вкладов → `tanh` (ограничение в `[-1, 1]`) → 5 классов.
- `matched_terms` — объяснимость каждого решения.

## 6. От MVP к production-ready

| Аспект | MVP (сейчас) | Production |
|--------|--------------|------------|
| Приём данных | пачкой через API/демо-скрипт | краулеры `.ru` + RSS + очередь (Redis/Celery) |
| Тональность | lexicon + правила | дообученный ruBERT / LLM, ансамбль, активное обучение |
| Кластеризация | TF-IDF + union-find | эмбеддинги (sentence-transformers) + pgvector/FAISS, инкрементальная онлайн-кластеризация |
| Дедупликация | внутри блока | MinHash/LSH на больших объёмах |
| Схема БД | create_all на старте | **Alembic-миграции**, партиционирование по дате |
| Масштаб | один процесс | horizontal scaling воркеров, автоскейлинг (см. `capacity-planning.md`) |
| Наблюдаемость | health + логи | Prometheus/Grafana, OpenTelemetry, Sentry |
| Качество | unit-тесты | golden-датасет, оффлайн-метрики (F1 тональности, ARI кластеризации), A/B |
| Безопасность | — | аутентификация (API keys/JWT), rate limiting, секреты в Vault |
| CI/CD | ruff + pytest | GitHub Actions → build → tests → деплой (k8s/compose) |

## 7. Схема БД (MVP)

- `clusters(id, company, location, industry, size, avg_sentiment, created_at)`
- `articles(id, external_id, url, source, title, body, published_at,
  company, location, industry, sentiment_score, sentiment_label, cluster_id, created_at)`

Индексы: `articles.company`, `articles.industry`, составной
`(company, industry)`, `clusters.company`. В проде добавляются партиционирование
по `published_at` и индекс pgvector для эмбеддингов.

## 8. Тестирование

`pytest`: юнит-тесты на тональность (правила отрицания/усиления, границы),
извлечение атрибутов, кластеризацию (склейка дублей, разделение разных событий)
и API (`TestClient`). Запуск: `make test`.
