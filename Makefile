.PHONY: install dev run demo test lint up down seed

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements-dev.txt

run:
	uvicorn app.main:app --reload --port 8000

demo:
	python -m app.scripts.demo

test:
	pytest

lint:
	ruff check app tests

up:
	docker compose up --build -d

down:
	docker compose down

seed:
	docker compose run --rm seed
