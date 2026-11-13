# Convenience targets (Linux/macOS/CI). On Windows without make, run the commands directly.
BACKEND := uv run --directory backend

.PHONY: install lint format typecheck test check up down hooks

install:          ## Install backend deps + git hooks
	uv sync --directory backend
	$(BACKEND) pre-commit install

lint:             ## Ruff lint + format check
	$(BACKEND) ruff check .
	$(BACKEND) ruff format --check .

format:           ## Auto-fix lint and format
	$(BACKEND) ruff check --fix .
	$(BACKEND) ruff format .

typecheck:        ## mypy strict
	$(BACKEND) mypy

test:             ## Unit tests with coverage gate (live tests skipped)
	$(BACKEND) pytest

check: lint typecheck test   ## Everything CI runs on the backend

hooks:            ## Run all pre-commit hooks on the repo
	$(BACKEND) pre-commit run --all-files

up:               ## Start local Qdrant
	docker compose up -d qdrant

down:
	docker compose down
