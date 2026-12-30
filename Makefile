.DEFAULT_GOAL := help

GO ?= go
GOFMT ?= gofmt
UV ?= uv
ARENA_ARGS ?=
TRAIN_ARGS ?=
# Go threads for the env process during training. On a Vast.ai 5090 container
# limited to 46 CPUs, 4-player smoke runs measured about 2,900-3,000
# env-steps/s at 12 and 16 against 2,291 at 32 and 2,234 at Go's own default:
# more Go threads made each turn slower. Re-measure on a machine with a very
# different CPU limit; `make train-4p GOMAXPROCS=16` overrides it per run.
GOMAXPROCS ?= 12
ENV_BINARY ?= .build/orrery-env
ARENA_LINUX_BINARY ?= .build/linux-amd64/arena
TURNS ?= 1
BATCH ?= 1
TABLE ?=
DIAG_ARGS ?=
# diagnose reads one rl-v2 training run, named by DIAG_RUN. It refuses a
# non-empty output folder, so each run writes to its own timestamped folder
# unless DIAG_OUT names one.
DIAG_RUN ?=
DIAG_OUT ?= runs/diagnosis-$(shell date +%Y%m%d-%H%M%S)
# Experiment sessions (run_experiments.py). EXP is the experiment file and
# EXP_OUT the session folder; running the same exp-run again resumes it.
# EXP_ONLY limits a run or preflight to one experiment by name.
EXP ?=
EXP_OUT ?=
EXP_ONLY ?=
EXP_SMOKE_OUT ?= runs/stage1-smoke-$(shell date +%Y%m%d-%H%M%S)
EXP_SMOKE_GPU_OUT ?= runs/stage1-smoke-gpu-$(shell date +%Y%m%d-%H%M%S)
BOT_ARGS ?=
# The O2 dataset check (sft-check). SPLIT is train or validation, and RUNS the
# split's run directories as a pattern, such as "runs/o2/train/*". SFT_OUT is
# where the split report goes: outside the run directories, so the next
# check's RUNS pattern can't pick the report up as one more run.
SPLIT ?=
RUNS ?=
SFT_OUT ?= runs/o2/reports/$(SPLIT)
# SFT_RUN_DIRS is RUNS expanded into absolute paths, sorted so the runs are
# always checked in the same order. Absolute, because the recipe runs the
# checks from inside python/.
SFT_RUN_DIRS = $(sort $(abspath $(wildcard $(RUNS))))

# Override the changed files for python-lint with paths relative to python/,
# e.g. RUFF_PATHS="orrery/llm/models.py tests/test_models.py".
RUFF_PATHS ?=

.PHONY: help sim arena arena-help arena-linux env smoke train train-4p random-baseline diagnose control-center exp-preflight exp-smoke exp-smoke-gpu exp-run exp-status exp-analyze botcheck sft-check sft-train python-test python-lint python-lint-check format-check build vet test race check

help:
	@printf '%s\n' \
		'Usage: make <target>' \
		'' \
		'Run Orrery:' \
		'  sim           Run the deterministic engine demonstration' \
		'  arena         Run scripted-agent matches (pass ARENA_ARGS="...")' \
		'  arena-help    Show every arena command-line option' \
		'  env           Start the long-lived env-v3 binary process' \
		'  smoke         Run eight complete episodes through the env process' \
		'  train         Start two-player rl-v2 CUDA training with GOMAXPROCS=12 (TRAIN_ARGS="...")' \
		'  train-4p      Start four-player rl-v2 CUDA training with GOMAXPROCS=12 (TRAIN_ARGS="...")' \
		'  random-baseline Run the 100-game random-controller acceptance baseline' \
		'  diagnose      Chart an rl-v2 run and play its latest checkpoint (DIAG_RUN=run DIAG_ARGS="--seeds 25")' \
		'  control-center Browse runs and reports; launch training and evaluations' \
		'' \
		'Run experiment sessions:' \
		'  exp-preflight Check an experiment file and count its work; run nothing (EXP=file [EXP_ONLY=name])' \
		'  exp-smoke     Run bot, probe and analysis jobs on 2 maps on the CPU (no training)' \
		'  exp-smoke-gpu Run every job type, training included, on 2 maps and 2 updates (Vast.ai)' \
		'  exp-run       Run or resume a session (EXP=file EXP_OUT=folder [EXP_ONLY=name])' \
		'  exp-status    Show each job: done, failed, unfinished or waiting (EXP_OUT=folder)' \
		'  exp-analyze   Write analysis.md and analysis.json into a session (EXP_OUT=folder)' \
		'  botcheck      Run opponentcheck by hand with any flags (BOT_ARGS="...")' \
		'' \
		'Check the SFT dataset:' \
		'  sft-check     Check an O2 dataset split: each run, then all together (SPLIT=train RUNS="runs/o2/train/*")' \
		'  sft-train     Train on checked teacher moves (CONFIG=configs/o3/tiny.toml)' \
		'' \
		'Package Orrery:' \
		'  arena-linux   Build a static linux/amd64 arena binary into .build/linux-amd64/' \
		'' \
		'Verify the repository:' \
		'  python-test   Run the Python client and controller tests' \
		'  python-lint   Fix and format changed Python files (override with RUFF_PATHS="files")' \
		'  python-lint-check  Check changed Python files with Ruff without editing them' \
		'  format-check  List unformatted Go files and fail if any exist' \
		'  build         Build every Go package' \
		'  vet           Run Go static analysis' \
		'  test          Run every Go test' \
		'  race          Run every Go test with the race detector' \
		'  check         Run Go checks, Python tests and Python lint'

sim:
	$(GO) run ./cmd/sim

arena:
	$(GO) run ./cmd/arena $(ARENA_ARGS)

arena-help:
	$(GO) run ./cmd/arena -h

# A static Linux binary for container images and VM disks, built from any
# host OS. CGO_ENABLED=0 drops the C-library dependency, so the binary runs in
# a FROM scratch image with no other files. GOARCH=amd64 matches the x86-64
# sandbox host. -trimpath strips this machine's file paths from the binary.
arena-linux:
	@mkdir -p $(dir $(ARENA_LINUX_BINARY))
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 $(GO) build -trimpath -o $(ARENA_LINUX_BINARY) ./cmd/arena

env:
	@printf '%s\n' 'Building the Orrery env-v2 executable...' >&2
	@mkdir -p $(dir $(ENV_BINARY))
	$(GO) build -o $(ENV_BINARY) ./cmd/env
	@printf '%s\n' \
		'Starting the Orrery env-v2 server...' \
		'Waiting for binary env-v2 frames on stdin; no prompt will appear.' \
		'Commands: create, reset, step, close. Press Ctrl-C to stop.' >&2
	$(ENV_BINARY)

smoke:
	cd python && $(UV) run python -m scripts.smoke

train:
	cd python && GOMAXPROCS=$(GOMAXPROCS) $(UV) run python -m orrery.train --config ../configs/rl-v2-2p.toml $(TRAIN_ARGS)

train-4p:
	cd python && GOMAXPROCS=$(GOMAXPROCS) $(UV) run python -m orrery.train --config ../configs/rl-v2-4p.toml $(TRAIN_ARGS)

random-baseline:
	cd python && $(UV) run pytest -s -m acceptance

# abspath resolves DIAG_RUN and DIAG_OUT from the repository root before the
# recipe moves into python/, so relative and absolute folders both work.
# DIAG_ARGS="--no-games" keeps only the training charts: no GPU or Go needed.
diagnose:
	@test -n "$(DIAG_RUN)" || { printf '%s\n' 'diagnose needs DIAG_RUN=<rl-v2 run directory>' >&2; exit 2; }
	cd python && $(UV) run --group analysis python -m scripts.diagnose --run-dir $(abspath $(DIAG_RUN)) --out $(abspath $(DIAG_OUT)) $(DIAG_ARGS)

control-center:
	cd python && $(UV) run --group analysis python -m scripts.control_center

# The experiment targets resolve EXP and EXP_OUT from the repository root with
# abspath before moving into python/, as diagnose does. The runner sets each
# job's own GOMAXPROCS, so none is passed here.
exp-preflight:
	@test -n "$(EXP)" || { printf '%s\n' 'exp-preflight needs EXP=<experiment file>' >&2; exit 2; }
	cd python && $(UV) run python -m scripts.run_experiments preflight $(abspath $(EXP)) $(if $(EXP_ONLY),--only $(EXP_ONLY))

# exp-smoke has no training job: an rl-v2 update is always full size, too
# slow for a laptop CPU. exp-smoke-gpu adds it, for the first step on Vast.ai.
exp-smoke:
	cd python && $(UV) run python -m scripts.run_experiments run $(abspath experiments/stage1-smoke.toml) --out $(abspath $(EXP_SMOKE_OUT))
	cd python && $(UV) run python -m scripts.analyze_experiments $(abspath $(EXP_SMOKE_OUT))

exp-smoke-gpu:
	cd python && $(UV) run python -m scripts.run_experiments run $(abspath experiments/stage1-smoke-gpu.toml) --out $(abspath $(EXP_SMOKE_GPU_OUT))
	cd python && $(UV) run python -m scripts.analyze_experiments $(abspath $(EXP_SMOKE_GPU_OUT))

exp-run:
	@test -n "$(EXP)" -a -n "$(EXP_OUT)" || { printf '%s\n' 'exp-run needs EXP=<experiment file> EXP_OUT=<session folder>' >&2; exit 2; }
	cd python && $(UV) run python -m scripts.run_experiments run $(abspath $(EXP)) --out $(abspath $(EXP_OUT)) $(if $(EXP_ONLY),--only $(EXP_ONLY))

exp-status:
	@test -n "$(EXP_OUT)" || { printf '%s\n' 'exp-status needs EXP_OUT=<session folder>' >&2; exit 2; }
	cd python && $(UV) run python -m scripts.run_experiments status $(abspath $(EXP_OUT))

exp-analyze:
	@test -n "$(EXP_OUT)" || { printf '%s\n' 'exp-analyze needs EXP_OUT=<session folder>' >&2; exit 2; }
	cd python && $(UV) run python -m scripts.analyze_experiments $(abspath $(EXP_OUT))

botcheck:
	$(GO) run ./cmd/opponentcheck $(BOT_ARGS)

# sft-check checks one O2 dataset split in two stages:
# 1. check_sft_dataset on each run directory alone. It counts tokens with the
#    pinned tokenizer, so it needs the llm group; the first run downloads the
#    tokenizer. It writes check-report.json into each run.
# 2. check_sft_split on all of them together. It reads only those reports,
#    never the tokenizer, so it runs without the llm group.
# It stops at the first run that fails stage 1, naming it, so stage 2 only
# ever reads reports from this check. Once SPLIT and RUNS are given, it marks
# the split report "did not finish" (--mark-incomplete) before checking that
# RUNS matched any run, and before stage 1. So a rerun that stops at either of
# those never leaves an earlier PASSED report behind; stage 2 replaces the
# mark. Example:
#   make sft-check SPLIT=train RUNS="runs/o2/train/*"
# checks runs/o2/train/random, runs/o2/train/random-random-v2, ... one by
# one, then writes runs/o2/reports/train/split-report.json and .md.
sft-check:
	@test -n "$(SPLIT)" || { printf '%s\n' 'sft-check needs SPLIT=train or SPLIT=validation' >&2; exit 2; }
	@test -n "$(RUNS)" || { printf '%s\n' 'sft-check needs RUNS="<run directories>", such as RUNS="runs/o2/train/*"' >&2; exit 2; }
	@cd python && $(UV) run python -m scripts.check_sft_split --split $(SPLIT) --out $(abspath $(SFT_OUT)) --mark-incomplete
	@test -n "$(SFT_RUN_DIRS)" || { printf '%s\n' 'sft-check: RUNS="$(RUNS)" matched no run directories' >&2; exit 2; }
	@for run in $(SFT_RUN_DIRS); do \
		printf '== dataset check: %s\n' "$$run"; \
		(cd python && $(UV) run --group llm python -m scripts.check_sft_dataset "$$run" --split $(SPLIT)) \
			|| { printf 'sft-check: dataset check failed for %s\n' "$$run" >&2; exit 1; }; \
	done
	@printf '== split check: %s\n' '$(SPLIT)'
	cd python && $(UV) run python -m scripts.check_sft_split --split $(SPLIT) --out $(abspath $(SFT_OUT)) $(SFT_RUN_DIRS)

sft-train:
	@test -n "$$CONFIG" || { printf '%s\n' 'sft-train needs CONFIG=<a run config>, such as CONFIG=configs/o3/tiny.toml' >&2; exit 2; }
	@printf 'Starting SFT with %s\n' "$$CONFIG" >&2
	@config="$$CONFIG"; case "$$config" in /*) ;; *) config="$$PWD/$$config" ;; esac; \
		cd python && $(UV) run --group llm python -m scripts.train_sft --config "$$config"

# python-test includes the llm group: the SFT tests build a tiny Qwen3 model,
# which needs transformers. No test downloads a model or a tokenizer.
python-test:
	cd python && $(UV) run --group llm pytest

# Both targets use the same tracked changes, including local edits. CI can
# set LINT_BASE to compare against a specific commit instead of the branch point.
# Keep paths separated by null bytes so spaces in filenames survive xargs.
python-lint python-lint-check: SHELL := /bin/bash
python-lint python-lint-check:
	@set -eo pipefail; cd python; \
	if [ "$@" = python-lint ]; then \
		check_flag=--fix; format_flag=; \
		paths=($(RUFF_PATHS)); \
	else \
		check_flag=--no-fix; format_flag=--check; \
		paths=(); \
	fi; \
	if [ "$${#paths[@]}" -gt 0 ]; then \
		lint_files() { printf '%s\0' "$${paths[@]}"; }; \
	else \
		base="$${LINT_BASE:-}"; \
		if [ -z "$$base" ]; then \
			base=$$(git merge-base origin/main HEAD); \
		fi; \
		lint_files() { \
			git diff --relative --name-only --diff-filter=ACMRT -z "$$base" -- '*.py' '*.pyi'; \
		}; \
	fi; \
	status=0; \
	lint_files | xargs -0 -r $(UV) run ruff check $$check_flag -- || status=1; \
	lint_files | xargs -0 -r $(UV) run ruff format $$format_flag -- || status=1; \
	exit $$status

format-check:
	@files="$$($(GOFMT) -l .)"; \
	if [ -n "$$files" ]; then \
		printf '%s\n' "$$files"; \
		exit 1; \
	fi

build:
	$(GO) build ./...

vet:
	$(GO) vet ./...

test:
	$(GO) test ./... -count=1

race:
	$(GO) test -race ./...

check: format-check build vet test python-test python-lint-check
