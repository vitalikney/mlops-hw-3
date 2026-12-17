COMPOSE = docker compose
CONFIG ?= baseline
CONCURRENCY ?= 4
REPEATS ?= 1
CASES ?= eval

.PHONY: up health seed test smoke rebuild-memory eval load release-check down clean

up:
	$(COMPOSE) up --build --wait

health:
	$(COMPOSE) ps
	$(COMPOSE) exec -T app python -c "import httpx; response = httpx.get('http://localhost:8000/health'); print(response.text); raise SystemExit(0 if response.is_success else 1)"

seed:
	$(COMPOSE) exec -T domain python -m nimbusdesk.seed
	$(COMPOSE) exec -T app python -m nimbusdesk.knowledge index

test:
	$(COMPOSE) run --build --rm --no-deps app python tools/validate_data.py
	$(COMPOSE) run --rm --no-deps app python -m unittest discover -s tests -v

smoke:
	$(COMPOSE) exec -T domain python -m tests.domain_smoke
	$(COMPOSE) exec -T domain python -m tests.dialogue_smoke
	$(COMPOSE) exec -T app python -m tests.memory_smoke
	$(COMPOSE) exec -T app python -m tests.ticket_smoke
	$(COMPOSE) exec -T app python -m tests.knowledge_smoke

rebuild-memory:
	$(COMPOSE) exec -T app python -m nimbusdesk.memory

eval:
	$(COMPOSE) --profile experiments up -d --wait eval-db
	$(COMPOSE) exec -T -e NIMBUS_CONFIG=$(CONFIG) app python -m tools.experiment eval --cases $(CASES) --repeats $(REPEATS)

load:
	$(COMPOSE) --profile experiments up -d --wait eval-db
	$(COMPOSE) exec -T -e NIMBUS_CONFIG=$(CONFIG) app python -m tools.experiment load --concurrency $(CONCURRENCY)

release-check:
	$(MAKE) test
	$(MAKE) smoke

down:
	$(COMPOSE) --profile local-model --profile experiments down

clean:
	$(COMPOSE) --profile local-model --profile experiments down --volumes
