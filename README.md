# News Sentiment & Clustering PoC

Прототип сервиса для **анализа новостного фона компаний** по данным из домена
`.ru`. Сервис извлекает из новостей ключевые атрибуты (компания, локация,
отрасль), определяет **тональность** (шкала негатив → позитив) и **группирует**
новости в кластеры-сюжеты, после чего агрегирует фон по каждой компании.

Выполнено по тестовому заданию ([spec.md](spec.md)). Покрыты все три части:

| Часть | Где |
|-------|-----|
| **1. Архитектура и обоснование** (стек, расчёт мощностей, план MVP→prod) | [docs/architecture.md](docs/architecture.md), [docs/capacity-planning.md](docs/capacity-planning.md), этот README |
| **2. Алгоритмы** — кластеризация + ранжирование тональности | [app/services/clustering.py](app/services/clustering.py), [app/services/sentiment.py](app/services/sentiment.py) |
| **3. Промпт для LLM-агента** (авто-починка транзакций PostgreSQL) | [docs/db-agent-prompt.md](docs/db-agent-prompt.md) |

## Стек

Python 3.12 · FastAPI · Pydantic v2 · SQLAlchemy 2.0 · PostgreSQL (SQLite-фолбэк
для локального запуска) · Docker / docker-compose · numpy · pymorphy3.
Обоснование выбора — в [docs/architecture.md](docs/architecture.md).

**Pluggable-бэкенды.** Алгоритмы спрятаны за интерфейсами провайдеров. По
умолчанию работает **offline-режим** (лексикон + правила + TF-IDF) — запускается
без ключей и загрузки моделей. Одной переменной окружения переключается на
**LLM** через OpenAI-совместимый API (**OpenRouter** или **локальная модель**:
Ollama / vLLM / LM Studio).

## Быстрый старт

### Вариант A — локально (offline, без БД и ключей)

```bash
python -m venv .venv && . .venv/Scripts/activate   # Windows
# source .venv/bin/activate                          # Linux/macOS
pip install -r requirements.txt

# Прогнать обе модели на демо-наборе новостей:
python -m app.scripts.demo
```

### Вариант B — API-сервер

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
# Swagger UI: http://localhost:8000/docs
```

### Вариант C — Docker (api + PostgreSQL)

```bash
docker compose up --build -d
docker compose run --rm seed         # загрузить демо-данные в БД
curl http://localhost:8000/companies # агрегированный фон по компаниям
```

## API

| Метод | Путь | Назначение |
|-------|------|-----------|
| GET | `/health` | liveness |
| POST | `/sentiment` | тональность одного текста (Часть 2b) |
| POST | `/analyze` | полный пайплайн: атрибуты + тональность + кластеры |
| POST | `/analyze/persist` | то же + сохранение в БД |
| GET | `/companies` | агрегированный новостной фон по компаниям |

Пример:

```bash
curl -X POST http://localhost:8000/sentiment \
  -H "Content-Type: application/json" \
  -d '{"text":"Газпром резко увеличил прибыль и установил рекорд"}'
# {"score":0.83,"label":"very_positive","confidence":0.76,"matched_terms":[...]}
```

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"items":[
        {"title":"Газпром увеличил прибыль","body":"рекорд по экспорту газа"},
        {"title":"Прибыль Газпрома достигла рекорда","body":"экспорт газа вырос"},
        {"title":"Авария на комбинате Норникеля","body":"утечка в Норильске"}
     ]}'
```

## Алгоритмы (Часть 2)

### Кластеризация — [app/services/clustering.py](app/services/clustering.py)
1. **Blocking** по атрибуту (компания → отрасль → локация) — кандидаты на
   склейку ищутся только внутри блока, что делает шаг сравнения масштабируемым.
2. **TF-IDF + косинусная близость** (реализованы с нуля на numpy).
3. **Union-Find** транзитивно объединяет похожие статьи в один сюжет.

### Ранжирование тональности — [app/services/sentiment.py](app/services/sentiment.py)
Лексикон деловой лексики + лингвистические правила (**отрицание**,
**усилители/ослабители**) → `tanh`-нормализация в `[-1, 1]` → 5 классов
(`very_negative … very_positive`). Поле `matched_terms` обеспечивает
объяснимость. Тот же интерфейс реализует LLM-бэкенд.

## Переключение на LLM / локальную модель

```bash
cp .env.example .env
# в .env:
SENTIMENT_BACKEND=llm
EXTRACTION_BACKEND=llm
LLM_BASE_URL=https://openrouter.ai/api/v1   # или http://localhost:11434/v1 (Ollama)
LLM_API_KEY=...                              # пусто для локальной модели
LLM_MODEL=anthropic/claude-haiku-4.5         # или локальная модель
```

## Тесты

```bash
pip install -r requirements-dev.txt
pytest            # или: make test
ruff check app tests
```

Покрытие: правила тональности (отрицание/усиление/границы), извлечение
атрибутов, кластеризация (склейка дублей и разделение разных событий), API.

## Структура

```
app/
  api/routes.py            HTTP-эндпоинты
  core/config.py           конфигурация (env)
  db/                      модели SQLAlchemy + сессия
  schemas/news.py          контракты Pydantic
  services/
    sentiment.py           Часть 2b — тональность
    clustering.py          Часть 2a — кластеризация (TF-IDF + union-find)
    extraction.py          извлечение атрибутов (rules/LLM)
    pipeline.py            оркестрация
    providers/             LLM-бэкенд (OpenRouter / локальная модель)
    text.py                токенизация + лемматизация (pymorphy3 + fallback)
  data/                    лексикон тональности, таксономии
  scripts/demo.py          демо end-to-end
docs/                      архитектура, capacity-planning, промпт для БД-агента
data/sample_news.json      демо-набор новостей
tests/                     pytest
```

## Запуск и БД (частые вопросы)

- **Локально / `docker run`** без БД — ничего настраивать не нужно: при пустом
  `DATABASE_URL` используется файловый SQLite. Эндпоинты `/sentiment` и
  `/analyze` (ядро — Часть 2) работают вообще без БД.
- **`docker compose up`** сам поднимает PostgreSQL и задаёт `DATABASE_URL` с
  хостом `db`. Этот хост резолвится **только внутри** compose-сети — не
  прописывайте его в своём `.env` для локального запуска (иначе
  `could not translate host name "db"`).
- Если БД недоступна, приложение не падает: стартует с предупреждением, а
  DB-эндпоинты (`/analyze/persist`, `/companies`) отвечают `503`.

## Замечания по реализации

- **Offline-дефолт сознателен**: ревьюер запускает обе модели без ключей и GPU.
  Качество апгрейдится сменой бэкенда без правок вызывающего кода.
- Лексикон и таксономии — компактный seed для PoC; в проде заменяются на
  RuSentiLex/Kartaslov, реестр компаний (ЕГРЮЛ/MOEX), геосправочник, ОКВЭД.
- План доведения до production-ready — в [docs/architecture.md](docs/architecture.md)
  и [docs/capacity-planning.md](docs/capacity-planning.md).
