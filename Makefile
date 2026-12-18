
CONFIG ?= baseline
CONCURRENCY ?= 4

COMPOSE = docker compose
RUN = $(COMPOSE) run --rm --no-deps -T --user "$(shell id -u):$(shell id -g)" agent

.PHONY: init weights up health seed test eval load down clean cli \
	dev-search switch regression-real traces score compare metrics \
	local-up judge review-pack eval-traces apply-review audit-streams

init:
	python3 scripts/setup.py init
	mkdir -p results

weights:
	python3 scripts/setup.py weights

up: init weights
	$(COMPOSE) up -d --build

health:
	$(COMPOSE) exec -T agent python -m scripts.health

seed:
	$(COMPOSE) exec -T agent python -m scripts.seed

test: up
	$(RUN) python -m pytest -q -p no:cacheprovider

eval:
	$(RUN) python -m scripts.eval --config $(CONFIG)

load:
	$(RUN) python -m scripts.load --config $(CONFIG) --concurrency $(CONCURRENCY)

down:
	$(COMPOSE) --profile local down

clean:
	$(COMPOSE) --profile local down -v

cli:
	$(COMPOSE) exec -T agent python -m scripts.cli $(ARGS)

dev-search:
	$(RUN) python -m scripts.dev_search

switch:
	CONFIG=$(CONFIG) $(COMPOSE) up -d --no-deps --force-recreate agent

regression-real:
	$(RUN) python -m scripts.eval --config $(CONFIG) --split eval --attempts 1 --critical

traces:
	$(COMPOSE) run --rm --no-deps -T -e EXPORT_TRACES=1 --user "$(shell id -u):$(shell id -g)" agent python -m pytest -q -p no:cacheprovider

score:
	$(RUN) python -m scripts.score $(RUN_DIR)

compare: audit-streams
	$(RUN) python -m scripts.compare $(BASE_RUN) $(CANDIDATE_RUN)

metrics:
	$(COMPOSE) exec -T agent python -m scripts.metrics

local-up: init
	$(COMPOSE) --profile local up -d llm

judge:
	$(RUN) python -m tools.llm_judge score $(RUN_DIR)

review-pack:
	$(RUN) python -m tools.llm_judge sample $(BASE_RUN) $(CANDIDATE_RUN)

eval-traces:
	$(RUN) python -m tools.export_eval_traces $(RUN_DIR)

apply-review:
	$(RUN) python -m tools.llm_judge apply $(BASE_RUN) $(CANDIDATE_RUN)

audit-streams:
	$(RUN) python -m tools.audit_streams $(BASE_RUN) $(CANDIDATE_RUN)
