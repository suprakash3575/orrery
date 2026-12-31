# Orrery

Orrery is a turn-based space strategy game with no graphics: the game is
just a set of rules in code. This repository contains a deterministic game
engine written in Go and a Python reinforcement-learning (RL) trainer that
teaches a neural network to play it.

"Deterministic" means the same starting map, seed, and moves always produce
exactly the same game, so any match can be replayed and any test result
reproduced.

This is a personal learning project for understanding Go, RL, and transformer
models. It is a work in progress: commands, file formats, and configurations
may change without notice.

## The game in brief

The board is 100×100 with a sun in the middle. Planets orbit the sun or sit
still, and comets cross the board on elliptical paths. Two to four players
start with a few planets each. Every turn, each owned planet produces ships,
and players send fleets from planets they own to capture neutral or enemy
planets. A fleet that flies into the sun or off the board is destroyed.

A match ends after 500 turns, or earlier when only one player still owns
anything. The player with the most ships, counting those on planets, on comets,
and in flight, wins.

## What is in the repository

| Path | What it holds |
| --- | --- |
| [`game/`](game) | The rules engine: setup, launches, production, orbits, fleet movement, collisions, combat, and scoring. |
| [`scenario/`](scenario) | Seeded map generators, so a seed always produces the same map. |
| [`agent/`](agent) | Hand-written (scripted) players: random and heuristic opponents. |
| [`arena/`](arena), [`cmd/arena`](cmd/arena) | Runs matches between scripted players and summarizes the results. |
| [`mlenv/`](mlenv), [`cmd/env`](cmd/env) | The RL environment: turns game state into model inputs and runs many games at once behind a binary protocol. |
| [`cmd/sim`](cmd/sim) | A small demonstration that plays one fixed game. |
| [`python/orrery/`](python/orrery) | The Python side: environment client, transformer policy, PPO training, and evaluation. |
| [`python/scripts/`](python/scripts) | Diagnostics, run comparisons, and the control-center menu. |
| [`configs/`](configs) | Training configurations for two-player and four-player runs. |

The Go engine has no machine-learning dependencies. Python talks to it by
starting the Go environment as a separate process and exchanging messages
through that process's standard input and output.

## Requirements

- Go 1.27.4, as declared in [`go.mod`](go.mod).
- `make` for the convenience commands below.
- Python 3.11 or newer for the RL client and trainer.
- [`uv`](https://docs.astral.sh/uv/) to create the isolated Python environment
  and install its locked dependencies.
- A CUDA GPU for training. Everything else runs on a CPU.

Run the following commands from the repository root. See every available
command with:

```bash
make help
```

## Quick start

### Play one deterministic game

```bash
make sim
```

This runs one complete game from a fixed setup and seed. It prints turn events
and the final result, and produces the same output on repeated runs. It uses
the Go rules engine directly, not the RL environment.

### Run scripted players against each other

```bash
make arena
```

The default arena runs paired matches between the built-in heuristic and
random players. Each map is played twice with the players swapped, so the
summary can separate player strength from starting position.

To use static generated maps explicitly:

```bash
make arena ARENA_ARGS="-scenario generator-v1 -scenarios 10 -seed 1"
```

For generated maps with orbiting planets, the sun hazard, and scheduled
comets:

```bash
make arena ARENA_ARGS="-scenario generator-v2 -scenarios 10 -seed 1"
```

See every arena option with:

```bash
make arena-help
```

### Start the RL environment process

```bash
make env
```

This builds `cmd/env` as `.build/orrery-env`, then starts it as a
long-lived process speaking the `env-v3` protocol. Each request and response
is one binary frame: a small fixed header followed by a payload. The process
does not show a prompt or play a game by itself; a client must send `create`,
`reset`, `step`, and `close` frames through standard input. The Make target
prints startup guidance to standard error, so it is clear when the process is
waiting. Press Ctrl-C to stop an idle process.

`--players` chooses the maps for the whole process: `--players 2` (the
default) serves `generator-v2`, and `--players 4` serves `generator-v2-4p`.
Both place the same planets for a seed; in a two-player game the other two
planets of the home group stay neutral. Any other count exits with status 2
before reading any input.

See [`mlenv/README.md`](mlenv/README.md) for how the environment works.

### Check the Python-to-Go connection

```bash
make smoke
```

On the first run, `uv` creates `python/.venv` and installs the versions locked
in `python/uv.lock`. The script then starts `cmd/env`, creates eight
environments, resets them, sends "no launch" moves until every game finishes,
closes the process, and reports the total number of environment steps. It
checks the connection and the game lifecycle; it does not train or evaluate a
model.

## Train a policy

```bash
make train      # two players
make train-4p   # four players
```

Training uses PPO (Proximal Policy Optimization, a common RL algorithm) with a
transformer policy. The two targets select
[`configs/rl-v2-2p.toml`](configs/rl-v2-2p.toml) and
[`configs/rl-v2-4p.toml`](configs/rl-v2-4p.toml). Each PPO update collects 64
consecutive turns from each of 512 games, 32,768 game steps in all.

Each run writes its configuration, `metrics.csv`, `timings.csv`, checkpoints,
and validation results to a directory under `runs/`, which Git ignores.
Training regularly plays validation games against the built-in `heuristic-v1`
opponent. The first checkpoint that wins often enough is copied into
`runs/archive/` and training stops.

Pass extra options through `TRAIN_ARGS`. For example, run a single update as a
quick check, or resume from a saved checkpoint:

```bash
make train TRAIN_ARGS="--max-updates 1"
make train TRAIN_ARGS="--resume ../runs/<run>/checkpoints/<checkpoint>.pt"
```

`--resume` continues the same run with the same configuration. To start a
**new** run from another run's trained weights, for example to continue a
model trained against `random-v1` against `heuristic-v2`, use `--init-from`:

```bash
make train-4p TRAIN_ARGS="--init-from ../runs/<run>/checkpoints/<checkpoint>.pt \
  --run-dir ../runs/<new-run>"
```

Only the weights carry over. The new run counts its updates from zero, starts
a fresh optimizer and schedules, and may use a different training opponent or
learner seed. Its `manifest.json` records the starting checkpoint's path and
SHA-256 under `parent`. `--init-from` can't be combined with `--resume`.
`diagnose.py --untrained` on such a run rebuilds random weights from the
learner seed, not the starting checkpoint, so it isn't that run's baseline.

`training_opponent` in a config is one agent spec for every opponent seat,
or a **lineup**: one spec per opponent seat, joined by `|`, in board order
from the learner: clockwise, opposite, then counter-clockwise. A
four-player run takes three entries, and a two-player run takes a single
spec. For the same opponent in every seat, write the spec once. Any spec Go
accepts may be used, such as a weakened `heuristic-v2` with `epsilon`, but
it must be written in Go's canonical form, with parameters in alphabetical
order. Training compares the opponent Go reports back with the config's
text exactly, so any other spelling stops the run as it starts.
`go run ./cmd/opponentcheck -canonical '<spec>'` prints the canonical form.
The `configs/ladder-*` files are a mixed-opponent ladder:

| Rung | Configs | Clockwise | Opposite | Counter-clockwise |
|---|---|---|---|---|
| 1 | `ladder-r1-4p-s*.toml` | `heuristic-v2` | `random-v1` | `random-v1` |
| 2 | `ladder-r2-4p-s*.toml` | `heuristic-v2` | `heuristic-v2` | `random-v1` |
| 3 | `exp-a-4p-s*.toml` | `heuristic-v2` | `heuristic-v2` | `heuristic-v2` |

Each rung starts from the previous rung's checkpoint with `--init-from`.
Whatever the lineup, the pipeline gate still plays `random-v1` and release
readiness still plays `heuristic-v2`. The [mlenv README](mlenv/README.md#opponent-lineups)
describes how Go seats a lineup.

If a run has not passed its first validation check by 25 million steps,
training pauses. Resuming past that point also needs a written reason, such as
`--review-reason 'validation results are still improving'`.
### Inspect and evaluate runs

```bash
make control-center
```

This opens a terminal menu to start or resume training, validate a checkpoint,
compare runs, and read reports. To chart a run and play its latest checkpoint
on validation maps:

```bash
make diagnose DIAG_RUN=runs/<run> DIAG_OUT=runs/<report-dir>
```

It plays the first validation maps. To confirm a result on fresh maps that
played no part in choosing it, start further in with
`DIAG_ARGS="--seed-start 1005000"`. The maps must stay inside the
validation seeds, never training maps or the protected test pools.

### Experiment sessions

An experiment file in `experiments/` lists a whole session: bot-only games
(`[[botcheck]]`), diagnoses of trained models (`[[diagnose]]`), and training
runs whose checkpoints are then diagnosed (`[[train]]`). Each table of
choices expands into one job per combination, each with its own folder.
`experiments/stage1.toml` is stage 1's session. Two small copies check it
works: `stage1-smoke.toml` on a laptop, and `stage1-smoke-gpu.toml`, which
adds a training job, first on the GPU machine. A laptop CPU can't run the
training smoke: every rl-v2 update is full size (512 games × 64 turns).

```bash
make exp-preflight EXP=experiments/stage1.toml              # check and count, run nothing
make exp-smoke                                               # bots, probe, analysis; CPU, under a minute
make exp-smoke-gpu                                           # every job type, training included; GPU
make exp-run EXP=experiments/stage1.toml EXP_OUT=runs/stage1-<date>
make exp-status EXP_OUT=runs/stage1-<date>                   # done, failed, unfinished, waiting
make exp-analyze EXP_OUT=runs/stage1-<date>                  # analysis.md and analysis.json
```

Preflight refuses a missing checkpoint or an agent spec not written in
canonical form, before anything runs. Jobs then run one at a time, bot
jobs first (they take minutes, so their answers arrive early), then
diagnose and train jobs. Each job writes `done.json` last. Running the same `exp-run` again
skips finished jobs and renames any unfinished folder to
`<name>.partial-<n>` before rerunning it; nothing is deleted. A failed job is
recorded and the others carry on. `EXP_ONLY=<name>` runs one experiment, and
`make botcheck BOT_ARGS="..."` runs `opponentcheck` by hand.

The final held-out test of an archived checkpoint is a one-time step, because
each pool of test maps may be used only once:

```bash
cd python
uv run python -m orrery.evaluate \
    --archive ../runs/archive/<identifier> \
    --spend-eval eval-1
```

It plays 2,000 games against `heuristic-v1` and records every result inside the
archive. `runs/evaluation-pools-v1.json` records which pools have been used;
keep it with your runs, because deleting it would let a used pool be offered
again.

## Inspect supervised fine-tuning batches

With a checked training split, run this from `python/` to measure padding
before training.

```bash
uv run --group llm python -m scripts.sft_batches ../runs/datasets/teacher-v1/reports/train/split-report.json \
  --seed 1 --window 1000 --tokens-per-update 50000 --token-budget 25000
```

Sorting 1,000 shuffled examples at a time groups similar lengths to reduce
padding. Each weight change groups whole examples up to a target of 50,000 real
tokens. Each batch fits 25,000 tokens including padding. Lowering the batch
budget can split the work into more batches while keeping the same examples
together for each weight change.

## Train on the teacher's moves

Keep teacher examples in `runs/datasets/teacher-v1/`, with one directory
per lineup under `train/` and `validation/`. Each check writes its split
report under `reports/train/` or `reports/validation/` in the same dataset.
Run these commands from the repository root. Repeat both checks after
moving a dataset to refresh the absolute paths in the reports.

```bash
make sft-check SPLIT=train
make sft-check SPLIT=validation
make sft-train CONFIG=configs/sft/tiny.toml
```

For a different dataset, pass `SFT_DATASET=runs/datasets/teacher-v2` to
both checks and point `train_report` and `validation_report` in the training
configuration at the new reports. Existing `RUNS` and `SFT_OUT` overrides
still work for custom layouts.

The [tiny configuration](configs/sft/tiny.toml) runs a small model on the
CPU for up to three weight updates. It scores the same 16 validation boards
before and after training, eight at a time. The boards are evenly spaced
through the split. This short run checks that the training loop works.

The score before training shows where the model started. It also catches a
broken validation in minutes instead of after the first full epoch. Memory
use grows once training starts, so a later out-of-memory error is still
possible.

The terminal shows data loading, completed updates, training loss and
validation progress. Update numbers in `updates.csv` start at zero, so
the first row corresponds to 1 of 3 completed updates. Progress goes to
standard error and the final best epoch summary goes to standard output.

Once its checks and first validation pass, the trainer creates
`runs/sft/tiny-001/`. A run refused before that can be retried with the
same folder. The trainer refuses to overwrite an existing folder. For
another run, change `out_dir` to `../../runs/sft/tiny-002`. Relative paths
are resolved from the configuration file's directory.

| File | What it records |
|---|---|
| `manifest.json` | Settings, dataset hashes, hardware and software versions, and the planned number of updates. Git fields are `null` when unavailable. |
| `status.json` | `running`, `completed` or `failed`, with the error. A run that was killed stays at `running`. |
| `updates.csv` | Loss, learning rate, gradient size and token counts for each weight update. |
| `timings.csv` | Time spent in each part of an update. With timers off, only the header is written. |
| `epochs.csv` | Training speed and validation scores for each pass through the data, including a partial final pass. Epoch 0 is the score before training. |
| `best.json` | The best trained epoch so far, its validation scores and the folder holding its weights. Epoch 0 is never chosen. |
| `weights/epoch-N/` | The best epoch's weights and model settings. |

The highest fraction of exact moves wins. Lower validation loss breaks a
tie, followed by the earlier epoch.

Only the best epoch's weights are kept. When a later epoch takes the lead,
its weights are saved before the earlier ones are deleted, so leave disk
space for two copies. For the 0.6B model that is about 2 × 2.4 = 4.8 GB.
The weights are enough to play or test the model, but a stopped run can't
be resumed from them.

## Run the checks

```bash
make check
```

`make check` checks Go formatting, builds every Go package, runs `go vet`,
and runs the Go and fast Python tests. It also runs Ruff on Python files
changed since this branch split from `origin/main`. On pushes to `main`,
GitHub Actions checks the files changed by that push. CI runs
`make --keep-going check` so a Go failure still leaves you with Python
test and lint results. Any failed check fails the workflow.

Run the Python checks separately with these commands.

```bash
make python-test
make python-lint-check
```

`make python-lint-check` reports problems without editing files.
`make python-lint` applies Ruff's safe fixes and formats the same files.
Both select tracked `.py` and `.pyi` files under `python/` changed since
the branch split from `origin/main`, including local edits. Stage new files
to include them. Set `LINT_BASE` to compare against a specific commit,
for example `make python-lint LINT_BASE=HEAD` for uncommitted changes.
To fix only specific paths, use `make python-lint RUFF_PATHS="orrery/sft/adamw.py"`.

Two longer checks are kept separate:

```bash
make random-baseline   # 100 games: random controller vs heuristic-v1
make race              # Go tests with the race detector
```

## Further reading

- [arena/README.md](arena/README.md): running and reading scripted matches.
- [mlenv/README.md](mlenv/README.md): how the RL environment works.

## License

Orrery is released under the [MIT License](LICENSE).
