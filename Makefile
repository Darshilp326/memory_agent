PY      ?= python3
VENV    ?= .venv
BIN     := $(VENV)/bin
DB      ?= ./memory.db
USER    ?= default

.PHONY: help setup venv install env test test-fast clean ui inspect wipe

help:
	@echo "Targets:"
	@echo "  make setup       one-shot: venv + install deps + create .env from template"
	@echo "  make test        run full test suite (offline; uses FakeLLM/FakeEmbedder)"
	@echo "  make test-fast   run tests with -x and quiet"
	@echo "  make ui          launch the Streamlit web UI"
	@echo "  make inspect     dump all memories for USER from DB"
	@echo "  make wipe        delete the local memory database"
	@echo "  make clean       remove venv, caches, *.db"
	@echo ""
	@echo "Variables: DB=$(DB)  USER=$(USER)  VENV=$(VENV)"

setup: venv install env
	@echo ""
	@echo "✓ setup complete. next: edit .env to set your LITELLM_MODEL + matching API key, then 'make ui'."

venv:
	@test -d $(VENV) || uv venv --python 3.12 $(VENV) || $(PY) -m venv $(VENV)

install: venv
	@if command -v uv >/dev/null 2>&1; then \
		uv pip install -e ".[dev,ui]"; \
	else \
		$(BIN)/pip install -e ".[dev,ui]"; \
	fi

env:
	@test -f .env || cp .env.example .env && echo "created .env (edit it to set your API key)" || true

test:
	$(BIN)/pytest tests/

test-fast:
	$(BIN)/pytest tests/ -x -q

ui:
	MEMORY_AGENT_USER=$(USER) MEMORY_AGENT_DB=$(DB) $(BIN)/streamlit run ui.py \
		--server.fileWatcherType=none \
		--server.runOnSave=false \
		--client.toolbarMode=minimal \
		--browser.gatherUsageStats=false

inspect:
	@$(BIN)/python -c "from memory_agent.store.sqlite import SQLiteStore; \
s = SQLiteStore('$(DB)'); rows = s.list('$(USER)'); \
print(f'{len(rows)} memories for user=$(USER):'); \
[print(f'  [{m.kind.value}] {m.content}') for m in rows]; s.close()"

wipe:
	@rm -f $(DB) $(DB)-journal && echo "removed $(DB)"

clean:
	rm -rf $(VENV) .pytest_cache __pycache__ src/*.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -f *.db *.db-journal
