# Developer entry points. `make verify` is the gate: it is what CI runs and what
# must pass before a commit that touches code or results.

PYTHON ?= python
UNSET_KEYS := env -u GROQ_API_KEY -u GOOGLE_API_KEY -u OPENAI_API_KEY -u TOGETHER_API_KEY

.PHONY: help install test types lint format reproduce verify paper clean

help:
	@echo "install    install the project and dev tools from uv.lock"
	@echo "test       unit tests (no network)"
	@echo "types      mypy --strict"
	@echo "lint       ruff check and ruff format --check"
	@echo "reproduce  regenerate every artefact and the README offline, then"
	@echo "           fail if anything committed differs from what was produced"
	@echo "verify     test + types + lint + reproduce  (what CI runs)"
	@echo "paper      build paper/main.pdf from the generated macros"

install:
	uv sync --frozen --extra dev

test:
	$(PYTHON) -m pytest tests/unit -m "not integration"

types:
	$(PYTHON) -m mypy

lint:
	$(PYTHON) -m ruff check src scripts tests
	$(PYTHON) -m ruff format --check src scripts tests

# The reproduction check. API keys are stripped from the environment, not merely
# left unset, so a key present in the developer's shell cannot let a run reach
# the network and pass a check that would fail in CI. Everything is regenerated
# from the committed panels and response cache, and then compared against what is
# committed. A non-empty diff means a published number does not follow from the
# code and data in the repository.
reproduce:
	$(UNSET_KEYS) $(PYTHON) scripts/analyse.py
	$(PYTHON) scripts/update_readme.py
	$(PYTHON) scripts/make_tables.py --out paper/generated
	@git diff --exit-code -- README.md results/v2 paper/generated \
		|| (echo ""; \
		    echo "REPRODUCTION FAILED: regenerating changed committed files."; \
		    echo "Either commit the regenerated output or fix the drift."; \
		    exit 1)

verify: test types lint reproduce

paper:
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex

clean:
	cd paper && latexmk -C
