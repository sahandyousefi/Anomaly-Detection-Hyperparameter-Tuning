# Pipeline entry points. Every stage reads $(CONFIG); set SYNTHETIC_ROWS to run
# on generated data instead of the PaySim file, for example
#   make train SYNTHETIC_ROWS=50000

PYTHON ?= python
CONFIG ?= configs/default.yaml
ARTIFACTS ?= artifacts
RAW_DATA ?= data/raw/PS_20174392719_1491204439457_log.csv
KAGGLE_DATASET ?= ealaxi/paysim1
BEST_PARAMS := $(ARTIFACTS)/tuning/best_params.yaml
MODEL_ARTIFACT ?= $(ARTIFACTS)/model/artifact
PORT ?= 8000
IMAGE ?= fraud-detection-scoring:0.1.0

CLI := $(PYTHON) -m fraud_detection.cli

ifdef SYNTHETIC_ROWS
DATA_ARGS := --synthetic-rows $(SYNTHETIC_ROWS)
DATA_DEP :=
else
DATA_ARGS :=
DATA_DEP := $(RAW_DATA)
endif

ifdef TRIALS
TUNE_ARGS += --n-trials $(TRIALS)
endif
ifdef FIGURES
TUNE_ARGS += --figures $(FIGURES)
endif

SCORE_INPUT ?= $(RAW_DATA)
ifdef START_STEP
SCORE_ARGS += --start-step $(START_STEP)
endif
ifdef END_STEP
SCORE_ARGS += --end-step $(END_STEP)
endif
ifdef REASONS
SCORE_ARGS += --max-reasons $(REASONS)
endif

.DEFAULT_GOAL := help
.PHONY: help install install-all data data-verify train train-tuned tune evaluate backtest \
	label-delay retraining cost-weighting feedback-loop evasion evasion-window evasion-ablation \
	evasion-augmentation \
	evasion-combined evasion-best-response evasion-iterated evasion-mule-chain evasion-shared-mule \
	evasion-mule-network evasion-routing \
	evasion-grid \
	compare-runs report \
	score test \
	lint format check smoke serve docker-build docker-up clean

help:  ## List the available targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "}; {printf "  %-12s %s\n", $$1, $$2}'

install:  ## Install the package with development tools
	$(PYTHON) -m pip install -e ".[dev]"

install-all:  ## Install every optional extra (boosting, tuning, deep learning, tracking, serving)
	$(PYTHON) -m pip install -e ".[dev,gbm,tune,dl,track,serve]"

data: $(RAW_DATA)  ## Download the PaySim log and pin its content hash

$(RAW_DATA):
	kaggle datasets download -d $(KAGGLE_DATASET) -p $(dir $(RAW_DATA)) --unzip
	@test -f $@ || { echo "Expected $@ after download, see data/README.md"; exit 1; }
	$(CLI) data pin --config $(CONFIG)

data-verify:  ## Check the raw file against its pinned SHA-256 manifest
	$(CLI) data verify --config $(CONFIG)

train: $(DATA_DEP)  ## Train and evaluate the model configured in CONFIG
	$(CLI) train --config $(CONFIG) --output $(ARTIFACTS)/model $(DATA_ARGS)

tune: $(DATA_DEP)  ## Optuna search on the tuning period (TRIALS=n, FIGURES=dir)
	$(CLI) tune --config $(CONFIG) --output $(ARTIFACTS)/tuning $(TUNE_ARGS) $(DATA_ARGS)

train-tuned: $(DATA_DEP)  ## Refit with the best parameters found by tune
	@test -f $(BEST_PARAMS) || { echo "Run make tune first"; exit 1; }
	$(CLI) train --config $(CONFIG) --params $(BEST_PARAMS) \
		--output $(ARTIFACTS)/model_tuned $(DATA_ARGS)

# The tuned model joins the comparison once tune has written its parameters
evaluate: $(DATA_DEP)  ## Compare model families on the same folds
	$(CLI) evaluate --config $(CONFIG) --output $(ARTIFACTS)/evaluation $(DATA_ARGS) \
		$$(test -f $(BEST_PARAMS) && echo --params $(BEST_PARAMS))

backtest: $(DATA_DEP)  ## Refit and evaluate at successive rolling origins
	$(CLI) backtest --config $(CONFIG) --output $(ARTIFACTS)/backtest $(DATA_ARGS)

label-delay: $(DATA_DEP)  ## Test PR-AUC when recent training labels are withheld
	$(CLI) label-delay --config $(CONFIG) --output $(ARTIFACTS)/label_delay $(DATA_ARGS)

retraining: $(DATA_DEP)  ## Retraining cadences against a static model over the last steps
	$(CLI) retraining --config $(CONFIG) --output $(ARTIFACTS)/retraining $(DATA_ARGS)

cost-weighting: $(DATA_DEP)  ## Amount-weighted training against threshold-only cost handling
	$(CLI) cost-weighting --config $(CONFIG) --output $(ARTIFACTS)/cost_weighting $(DATA_ARGS)

feedback-loop: $(DATA_DEP)  ## Refits on selectively labelled data against full labels
	$(CLI) feedback-loop --config $(CONFIG) --output $(ARTIFACTS)/feedback_loop $(DATA_ARGS)

evasion: $(DATA_DEP)  ## Test-fold event recall under the evasion strategies
	$(CLI) evasion --config $(CONFIG) --output $(ARTIFACTS)/evasion $(DATA_ARGS)
	$(CLI) evasion --config $(CONFIG) --strategy delayed-cash-out \
		--output $(ARTIFACTS)/evasion $(DATA_ARGS)
	$(CLI) evasion --config $(CONFIG) --strategy spread-splitting \
		--output $(ARTIFACTS)/evasion $(DATA_ARGS)

evasion-combined: $(DATA_DEP)  ## Event recall under spread splitting with a delayed cash-out
	$(CLI) evasion --config $(CONFIG) --strategy spread-and-delay \
		--output $(ARTIFACTS)/evasion $(DATA_ARGS)

evasion-best-response: $(DATA_DEP)  ## Event recall when each event takes its cheapest evading edit
	$(CLI) evasion --config $(CONFIG) --strategy best-response \
		--output $(ARTIFACTS)/evasion $(DATA_ARGS)

ROUNDS ?= 3

evasion-iterated: $(DATA_DEP)  ## Best-response recall after each round of refits against it
	$(CLI) iterated-response --config $(CONFIG) --rounds $(ROUNDS) \
		--output $(ARTIFACTS)/evasion $(DATA_ARGS)

evasion-mule-chain: $(DATA_DEP)  ## Event recall with thefts routed through intermediate accounts
	$(CLI) evasion --config $(CONFIG) --strategy mule-chain \
		--output $(ARTIFACTS)/evasion $(DATA_ARGS)

evasion-shared-mule: $(DATA_DEP)  ## Event recall and account ranking when thefts share a receiving account
	$(CLI) evasion --config $(CONFIG) --strategy shared-mule \
		--output $(ARTIFACTS)/evasion $(DATA_ARGS)

evasion-mule-network: $(DATA_DEP)  ## Event recall with thefts sharing a chain of intermediate accounts
	$(CLI) evasion --config $(CONFIG) --strategy mule-network \
		--output $(ARTIFACTS)/evasion $(DATA_ARGS)

WINDOWS ?= 0 6 24

evasion-window: $(DATA_DEP)  ## Evasion recall with and without the windowed aggregates
	$(CLI) evasion --config $(CONFIG) --window-steps $(WINDOWS) \
		--output $(ARTIFACTS)/evasion $(DATA_ARGS)
	$(CLI) evasion --config $(CONFIG) --strategy spread-splitting --window-steps $(WINDOWS) \
		--output $(ARTIFACTS)/evasion $(DATA_ARGS)

evasion-ablation: $(DATA_DEP)  ## Spread-splitting recall with each feature group disabled
	$(CLI) evasion --config $(CONFIG) --strategy spread-splitting \
		--ablate balance network window --window-steps 6 \
		--output $(ARTIFACTS)/evasion $(DATA_ARGS)

evasion-augmentation: $(DATA_DEP)  ## Event recall with and without evasion copies in training
	$(CLI) evasion-augmentation --config $(CONFIG) --parts 4 --steps 2 \
		--output $(ARTIFACTS)/evasion $(DATA_ARGS)

evasion-grid: $(DATA_DEP)  ## Fixed and drawn training edits scored on a grid of test edits
	$(CLI) evasion-augmentation --config $(CONFIG) --parts 4 --steps 2 \
		--random-parts 2 4 8 --random-steps 1 2 4 \
		--grid-parts 1 2 4 8 --grid-steps 1 2 4 --output $(ARTIFACTS)/evasion $(DATA_ARGS)

evasion-routing: $(DATA_DEP)  ## Training with copies of thefts routed through mule networks
	$(CLI) routing-augmentation --config $(CONFIG) \
		--output $(ARTIFACTS)/evasion $(DATA_ARGS)

compare-runs:  ## Champion-challenger test of ARTIFACTS/model against model_tuned
	@test -f $(ARTIFACTS)/model_tuned/test_scores.csv || { echo "Run make train-tuned first"; exit 1; }
	$(CLI) compare-runs --champion $(ARTIFACTS)/model --challenger $(ARTIFACTS)/model_tuned \
		--output $(ARTIFACTS)/champion_challenger

# Backtest, label-delay, and retraining tables are included when their
# directories exist
report:  ## Markdown report of the training run in ARTIFACTS/model
	@test -f $(ARTIFACTS)/model/metrics.json || { echo "Run make train first"; exit 1; }
	$(CLI) report --run $(ARTIFACTS)/model \
		$$(test -d $(ARTIFACTS)/backtest && echo --backtest $(ARTIFACTS)/backtest) \
		$$(test -d $(ARTIFACTS)/label_delay && echo --label-delay $(ARTIFACTS)/label_delay) \
		$$(test -d $(ARTIFACTS)/retraining && echo --retraining $(ARTIFACTS)/retraining) \
		$$(test -d $(ARTIFACTS)/evasion && echo --evasion $(ARTIFACTS)/evasion)

score:  ## Score SCORE_INPUT offline with MODEL_ARTIFACT (START_STEP, END_STEP, REASONS)
	@test -f $(MODEL_ARTIFACT)/manifest.json || { echo "Run make train first"; exit 1; }
	$(CLI) score --artifact $(MODEL_ARTIFACT) --input $(SCORE_INPUT) --config $(CONFIG) \
		--output $(ARTIFACTS)/scoring $(SCORE_ARGS)

test:  ## Run the test suite
	$(PYTHON) -m pytest

lint:  ## Check style and formatting without changing files
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:  ## Apply ruff fixes and formatting
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

check: lint test  ## Lint and test, as in CI

smoke:  ## Run tune, train-tuned, and evaluate end to end on synthetic data
	$(MAKE) tune train-tuned evaluate SYNTHETIC_ROWS=20000 TRIALS=3 \
		ARTIFACTS=$(ARTIFACTS)/smoke FIGURES=$(ARTIFACTS)/smoke/figures

serve:  ## Serve MODEL_ARTIFACT locally with uvicorn on PORT
	@test -f $(MODEL_ARTIFACT)/manifest.json || { echo "Run make train first"; exit 1; }
	FRAUD_DETECTION_ARTIFACT=$(MODEL_ARTIFACT) $(PYTHON) -m uvicorn \
		fraud_detection.serving.api:app --host 127.0.0.1 --port $(PORT)

docker-build:  ## Build the scoring image
	docker build --tag $(IMAGE) .

# docker-compose.yml mounts artifacts/model/artifact, the default train output
docker-up:  ## Run the scoring service with docker compose
	@test -f artifacts/model/artifact/manifest.json || { echo "Run make train first"; exit 1; }
	docker compose up --build

clean:  ## Remove generated artifacts and caches (keeps data/raw)
	rm -rf $(ARTIFACTS) .pytest_cache .ruff_cache .coverage htmlcov
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
