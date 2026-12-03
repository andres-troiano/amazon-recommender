.PHONY: install run test check

install:
	uv sync

run:
	docker compose up -d --build

test:
	uv run pytest

check:
	uv run python -m compileall -q src
