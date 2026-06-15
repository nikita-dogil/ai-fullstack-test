"""Live smoke-test for the Part 3 DB-agent prompt (docs/db-agent-prompt.md).

Loads the system prompt straight from the markdown, feeds a few PostgreSQL
failure scenarios (with mocked diagnostic outputs, since there are no real tools
in a single-shot call) and prints the model's answer. Uses the LLM backend
configured via .env (LLM_BASE_URL / LLM_API_KEY / LLM_MODEL).

    python scripts/check_db_prompt.py            # all scenarios
    python scripts/check_db_prompt.py deadlock   # one by name
"""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

from app.core.config import get_settings  # noqa: E402

PROMPT_DOC = Path(__file__).resolve().parents[1] / "docs" / "db-agent-prompt.md"


def load_system_prompt() -> str:
    """Extract the text inside the first ```` ```text … ``` ```` fence."""
    text = PROMPT_DOC.read_text(encoding="utf-8")
    marker = "````text"
    start = text.index(marker) + len(marker)
    end = text.index("````", start)
    return text[start:end].strip()


SCENARIOS: dict[str, str] = {
    "deadlock": """\
Ошибка приложения:
psycopg2.errors.DeadlockDetected: deadlock detected
DETAIL: Process 8123 waits for ShareLock on transaction 90551; blocked by process 8190.
        Process 8190 waits for ShareLock on transaction 90550; blocked by process 8123.
CONTEXT: while updating tuple (12,34) in relation "orders"
Контекст: два воркера в транзакции делают UPDATE orders и UPDATE order_items в разном порядке.

Инструментов в этом тесте нет — считай, что run_readonly_sql уже выполнен и вернул:
pg_stat_activity: pid=8123 state='active' query='UPDATE order_items ...' blocked_by={8190};
                  pid=8190 state='active' query='UPDATE orders ...'      blocked_by={8123}.
pg_locks (NOT granted): relation=orders mode=RowExclusiveLock pid=8123;
                        relation=order_items mode=RowExclusiveLock pid=8190.
Индексы: order_items.order_id (FK) — индекса НЕТ.
На основе этих фактов пройди свой алгоритм и верни ответ в требуемом формате.""",
    "unique": """\
Ошибка приложения:
psycopg2.errors.UniqueViolation: duplicate key value violates unique constraint "users_email_key"
DETAIL: Key (email)=(ivan@example.com) already exists.
Контекст: INSERT нового пользователя при повторной отправке формы (ретрай запроса).

Инструментов нет — считай, что собрана инфа:
pg_constraint: users_email_key UNIQUE (email);
строка с email='ivan@example.com' уже существует (id=42).
Пройди алгоритм и верни ответ в требуемом формате.""",
    "serialization": """\
Ошибка приложения:
psycopg2.errors.SerializationFailure: could not serialize access due to concurrent update
Контекст: транзакции на уровне изоляции SERIALIZABLE, два параллельных перевода средств
обновляют один и тот же счёт.
Пройди алгоритм и верни ответ в требуемом формате.""",
}


def run(name: str, scenario: str, system_prompt: str, s) -> None:
    url = s.llm_base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {s.llm_api_key}"}
    payload = {
        "model": s.llm_model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": scenario},
        ],
    }
    print(f"\n{'=' * 80}\nСЦЕНАРИЙ: {name}\n{'=' * 80}")
    resp = httpx.post(url, json=payload, headers=headers, timeout=120)
    resp.raise_for_status()
    print(resp.json()["choices"][0]["message"]["content"])


def main() -> None:
    s = get_settings()
    if not s.llm_api_key:
        sys.exit("LLM_API_KEY не задан в .env — живой прогон невозможен.")

    system_prompt = load_system_prompt()
    print(f"Модель: {s.llm_model} @ {s.llm_base_url}")
    print(f"Системный промпт загружен из {PROMPT_DOC.name}: {len(system_prompt)} символов")

    wanted = sys.argv[1:] or list(SCENARIOS)
    for name in wanted:
        if name not in SCENARIOS:
            print(f"[пропуск] неизвестный сценарий: {name}")
            continue
        run(name, SCENARIOS[name], system_prompt, s)


if __name__ == "__main__":
    main()
