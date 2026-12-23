# Follow a final evaluation from start to finish

Start at [main() in evaluate.py](../python/orrery/evaluate.py#L477).
The goal is to answer one question. Can a saved model win enough games
on boards that were kept out of training and model selection?

Open the Markdown preview to see the flowcharts. Follow the numbered boxes
from top to bottom. A diamond asks a question. An arrow pointing back up
means the same code runs again.

## The whole path

`evaluate.py` and `evaluator.py` are Python modules (files). Most of the
work happens in functions. Classes such as `EvaluationResult` hold the data
that one function hands back to another.

```mermaid
flowchart TD
    A["1 · evaluate.py — main()<br/>Read the archive and pool name"]
    B["2 · run_held_out_evaluation()<br/>Load the model and prepare a private copy"]
    C["3 · _run_claimed_matches()<br/>Use the pool already marked spent"]
    D["4 · evaluator.py — run_rotated_matches()<br/>Start games in Go"]
    E["5 · _decide_packed()<br/>Choose moves and send them through step_packed()"]
    F{"6 · Any games left<br/>after refilling slots?"}
    G["7 · Return EvaluationResult<br/>Check the games in run_checked_matches()"]
    H["8 · Back in run_held_out_evaluation()<br/>Call requirements.assess_readiness(result)"]
    I["9 · _evaluation_evidence()<br/>Save the report and complete the pool record"]
    J["10 · Back in main()<br/>Print the verdict and return the exit code"]
    A --> B -->|Claim the pool| C --> D --> E --> F
    F -->|Yes, next turn| E
    F -->|No| G --> H --> I --> J
```

**Keep your place in the code.** `run_held_out_evaluation()` pauses at
[the pool claim](../python/orrery/evaluate.py#L158) while Python plays and checks
all the games. It resumes with `claim, matches` at step 8. The functions
below that line in the file run when called, so reading straight down the
file skips over much of the work.

## Steps 1–3 · Get the model and boards ready

A **checkpoint** saves the model's learned numbers, called weights, along
with training information. A frozen **archive** bundles a selected checkpoint
with proof that it passed validation. A **pool** is a named set of boards
reserved for a single final test. The command requires `--archive` and
`--spend-eval`. Following the code in your editor spends nothing.

```mermaid
flowchart TD
    A["1 · main()<br/>configure_cuda_workspace() and parse options"]
    B["2 · run_held_out_evaluation()<br/>loader defaults to load_archived_candidate()"]
    C["_archive_filename() checks file names<br/>load_checkpoint() reads verified weights"]
    D{"Archive, configuration and<br/>passing release record agree?"}
    E["Return ArchivedCandidate<br/>with model, configuration and checkpoint identity"]
    R{"Batch size valid and<br/>EvaluationRequirements.held_out() succeeds?"}
    F["prepare_evaluation_model()"]
    G{"Private model copy ready<br/>on the requested device?"}
    X["Stop before claiming a pool"]
    H["run_with_claimed_evaluation_pool()<br/>calls claim_evaluation_pool()"]
    I{"Next available pool and<br/>unused checkpoint and archive?"}
    J["Save spent-incomplete<br/>then call play(claim)"]
    K["3 · _run_claimed_matches()<br/>Read the pool record and build a MatchRequest"]
    L["run_checked_matches() calls the runner<br/>Continue at step 4"]
    A --> B --> C --> D
    D -->|No| X
    D -->|Yes| E --> R
    R -->|No| X
    R -->|Yes| F --> G
    G -->|No| X
    G -->|Yes| H --> I
    I -->|No| X
    I -->|Yes| J --> K --> L
```

In step 2, [EvaluationRequirements.held_out](../python/orrery/evaluate.py#L144)
sets the targets before the pool is spent. For example, 900 wins in 1,000
release games means a 90% target. For 2,000 held-out games, that becomes
1,800 wins. If the calculation gives a fraction of a win, Python stops
here and leaves the pool available.

Three calls have different names from the functions they run. Python lets
one function hand another function to a caller to run later.

| When you see | Follow this definition | What comes back |
| --- | --- | --- |
| [`loader(...)`](../python/orrery/evaluate.py#L133) | [`load_archived_candidate`](../python/orrery/evaluate.py#L254) | `ArchivedCandidate` |
| [`play(claim)`](../python/orrery/evaluation_pool.py#L230) | [`_run_claimed_matches`](../python/orrery/evaluate.py#L211) | `_ClaimedMatches` containing the pool snapshot and checked results |
| [`runner(...)`](../python/orrery/evaluator.py#L834) | [`run_rotated_matches`](../python/orrery/evaluator.py#L899) | `EvaluationResult` containing all games |

**How does execution get back from `evaluation_pool.py` to `evaluate.py`?**
Look for `play=partial(...)` in `run_held_out_evaluation`. Python's
`partial` remembers the function `_run_claimed_matches` and inputs such as
the model and batch size for later. The pool code supplies the last missing
input, the saved claim, when it calls `play(claim)`. Only then do games begin.

**The permanent change happens at the write to disk.** Before that write,
a broken archive or failed model copy leaves the pool available. After it,
even a failure to start Go leaves the pool spent. The shared record is
normally `runs/evaluation-pools-v1.json`.

## Step 4 · Start the games in evaluator.py

Start in [run_checked_matches](../python/orrery/evaluator.py#L818).
Each caller supplies a `MatchRequest` describing the boards, opponent,
batch size and run configuration. The helper reads the player count and
evaluation policy from that configuration. It passes the expected Go
settings to the runner, then waits for the completed games.

Follow the default runner to [run_rotated_matches](../python/orrery/evaluator.py#L899).
The final test hands it an already prepared `EvaluationModel`. The runner
checks the device and policy name and reuses the copy. Training can pass
a live model instead. In that case the runner calls
[prepare_evaluation_model](../python/orrery/evaluator.py#L872) itself.

```mermaid
flowchart TD
    A["4 · run_rotated_matches()<br/>Count games and check batch size"]
    B{"Already an EvaluationModel?"}
    C["Check the device and evaluation policy"]
    D["prepare_evaluation_model()<br/>Make a private copy"]
    E["Enter evaluation_context() and open EnvClient"]
    F["create() requests the rotate schedule"]
    M["EvaluationMetadata.from_mapping()<br/>Record Go and Python settings"]
    G{"Does require_matches() confirm<br/>the requested settings?"}
    H["Stop before playing"]
    I["reset() starts the first games<br/>Fill active and set counters to zero"]
    J["Continue at step 5"]
    A --> B
    B -->|Yes| C --> E
    B -->|No| D --> E
    E --> F --> M --> G
    G -->|No| H
    G -->|Yes| I --> J
```

A **seat** is the starting position the learner plays from.
A **seed** is a number Go uses to build a starting board with a particular
generator version. The seed range includes its start and excludes its end.
For a small example, use seeds `[40, 42)`, two players and a batch size of two.
The batch size limits how many games run together.

[EnvClient](../python/orrery/env_client.py) starts the Go environment.
`create` requests the opponent, seed range and `rotate` schedule. Python checks
the returned settings against the request before calling `reset` to start
games. [Go's scheduler](../mlenv/env.go) assigns the seats in order.

[EvaluationMetadata](../python/orrery/evaluation_metadata.py) holds the
settings needed to replay the games. Its `evaluation` field holds an
`EvaluationSettings` object with the policy, device and other details
about how Python chose moves. Both objects are **frozen**, so their fields
cannot be reassigned after creation.

For example, the runner receives the seed range as a list, `[40, 42]`.
It stores the two numbers as a **tuple**, `(40, 42)`, whose entries cannot
be changed. If the runner reuses the list for another batch, the first
result still identifies seeds 40 and 41. When a report needs the range,
`to_dict()` creates a fresh list for JSON.

| Assignment | Seed | Learner seat | When it starts |
| ---: | ---: | ---: | --- |
| 1 | 40 | 0 | First reset, environment slot 0 |
| 2 | 40 | 1 | First reset, environment slot 1 |
| 3 | 41 | 0 | First free slot |
| 4 | 41 | 1 | Next free slot |

There are `(42 − 40) × 2 = 4` games. An **environment slot** holds a game
temporarily. If slot 1 finishes first, it can next hold seed 41, seat 0.
Use the pair `(seed, seat)` to identify a game throughout the report.

[evaluation_context.py](../python/orrery/evaluation_context.py) temporarily
sets PyTorch to use repeatable operations at full 32-bit precision. It
restores the prior settings when the runner leaves the context, even on error.

## Step 5 · Choose moves for one turn

At [while active](../python/orrery/evaluator.py#L1060), `active` holds the
games currently running. Follow [the call to _decide_packed](../python/orrery/evaluator.py#L676)
into [decode_evaluation_targets](../python/orrery/evaluator.py#L520).
The first diamond describes the decision for each planet or comet.
Python calculates all those decisions together.

```mermaid
flowchart TD
    A["5 · _decide_packed()<br/>Build a fixed batch of observations"]
    B["model.py — run_policy_for_collection()<br/>Produce launch scores, target scores and values"]
    C["decode_evaluation_targets()<br/>Use the legal choices supplied by Go"]
    D{"Can this source launch<br/>and is its launch score above zero?"}
    E["Store -1 for this source"]
    F["Find the highest legal target score<br/>Break ties by lowest body ID"]
    G["Store the chosen target slot"]
    H["Check observation flags<br/>and call require_finite_scores()"]
    I{"Checks pass?"}
    J["Stop before sending moves to Go"]
    K["Return _PackedDecisions to run_rotated_matches()<br/>Count launches and optionally call on_turn"]
    L["EnvClient.step_packed() advances active games<br/>Continue at step 6"]
    A --> B --> C --> D
    D -->|No| E --> H
    D -->|Yes| F --> G --> H
    H --> I
    I -->|No| J
    I -->|Yes| K --> L
```

To follow the data in a debugger, watch one slot. After `reset`,
`active[0].observation` holds the board. After `_decide_packed`,
`decisions.targets[0]` holds the moves. After `step_packed`, find the
`StepResult` with `env_id == 0`. Its `terminated` flag tells you whether
to look next in `active` for another turn or in `outcomes` for the score.

### Go describes what the learner can do

An **observation** is the board as seen from the learner's seat. Within
each game there are 44 **body slots**, numbered 0–43, for planets and
comets. These are positions in the observation. A physical body has its
own separate ID in the game.

Go supplies [masks](../mlenv/observation_masks.go), tables of yes/no answers.
A source can launch if the learner owns it, it has ships and there is at
least one legal target. Any other real body can be a target, including a
friendly planet that needs reinforcements. Empty slots and the source itself
are excluded.

### Python scores the choices

`_decide_packed` groups observations into one batch. [model.py](../python/orrery/model.py)
runs the **policy**, the model that scores moves. For each game it returns
44 launch scores, a 44 × 44 table of target scores and one **value**,
the model's estimate of how the game will turn out. The value can help
explain a decision later. Go determines the actual result.

`decode_evaluation_targets` applies the fixed rules named `eval-policy-v2`.
Training can choose moves at random according to their probabilities.
Evaluation always uses the following decision for the same scores.

Suppose the learner owns the planet in slot 3 with 12 ships. Its launch
score is +0.6. It can launch, and +0.6 is strictly above zero, so Python
looks for the highest legal target score.

| Target slot | Body ID | Score | Decision |
| ---: | ---: | ---: | --- |
| 3 | 17 | 9.0 | Excluded because it is the source |
| 5 | 21 | 2.5 | Tied for best legal score |
| 8 | 6 | 2.5 | Wins the tie because 6 is smaller than 21 |

Python puts **8** at position **3** in the action row. The body ID **6**
broke the tie. The target slot **8** travels to Go. With a launch score of
exactly zero, position 3 would contain `-1`, meaning no launch. Every
source gets its own decision, so several fleets can launch in one turn.

Before sending the row, Python checks the observations and rejects invalid
numbers such as infinity or `NaN` (an undefined number) in launchable
sources' launch scores, their legal target scores and active games' values.
`require_finite_scores` expects exactly three checks, one for each group.
If the decoder sends only two, Python stops before sending any moves to Go.

### Go advances the game

`EnvClient.step_packed` sends one row of 44 integers per active game.
[Go's action decoder](../mlenv/action.go) checks the moves and translates
slots into game actions. In the example it sends all 12 ships, leaving
zero at the source immediately after launch, before production. Go tries to
aim ahead of the moving target and falls back to its current centre.
A legal launch can still miss.

Go combines the learner's moves with the opponents' moves, advances one
turn and returns the next observation and result. The runner then decides
what to do with each slot.

- **Still playing** — keep the new observation for the next decision.
- **Finished** — save the result, including launches on this last turn.
  Refill free slots in increasing slot order while assignments remain.
  Turn and launch counters restart at zero for each new game.
- **Cut short without a valid ending** — stop with an error. An unfinished
  game cannot be counted as a draw.

Near the end, only one of our two slots may still be active. Python copies
a live observation into the empty row as **padding**. Keeping the batch
shape fixed avoids changes in how the device rounds calculations as games
finish. Only the live row goes to Go. Padding adds no games or launches.

To trace a turn, [diagnose.py](../python/scripts/diagnose.py) can observe
the runner through callbacks, functions the runner calls at specific times.
`on_turn` sees the board and chosen move **before** Go advances it, starting
at turn 0. `on_game_end` sees the board **after** the final move, before
refill. A capture on the last turn is visible in that second record.

## Step 6 · Repeat a turn, start another game or finish

Back in [run_rotated_matches](../python/orrery/evaluator.py#L1060), one
call to `step_packed` can return several results. The inner loop reads
each result. The outer loop decides whether another turn is needed.

```mermaid
flowchart TD
    A["6 · Read the next StepResult from Go"]
    B{"Known active slot and<br/>game not cut short?"}
    X["Stop with an error"]
    C{"result.terminated?"}
    D["Keep the new board and turn number in active"]
    E["Call on_game_end if supplied<br/>Append EvaluationOutcome and free the slot"]
    F{"More results from this turn?"}
    G{"Free slots and unstarted games?"}
    H["reset the next slots<br/>Set turns and launches to zero"]
    I{"Any active games?"}
    J["Repeat step 5<br/>Choose moves and call step_packed()"]
    K["Leave the loop and go to step 7"]
    A --> B
    B -->|No| X
    B -->|Yes| C
    C -->|No| D --> F
    C -->|Yes| E --> F
    F -->|Yes| A
    F -->|No| G
    G -->|Yes| H --> I
    G -->|No| I
    I -->|Yes| J --> A
    I -->|No| K
```

For our four games, suppose slot 1 finishes first. There is now one saved
outcome and one active game. The runner computes
`remaining = 4 − 1 − 1 = 2` unstarted games. Only one slot is free, so
`reset([1])` starts seed 41, seat 0. Slot 0 keeps its existing board.
After the last game, `4 − 4 − 0 = 0`. No slot needs a reset and the loop ends.

## Step 7 · Return from evaluator.py to evaluate.py

```mermaid
flowchart TD
    A["run_rotated_matches() calls require_complete_results()<br/>Check every seed and seat, then sort"]
    B["Return EvaluationResult<br/>with outcomes, settings, rejected actions and timings"]
    C["evaluator.py — run_checked_matches()<br/>calls checked_evaluation_result()"]
    D{"Valid games, complete coverage,<br/>valid counts and expected settings?"}
    E["Stop without an official score<br/>Pool remains spent-incomplete"]
    F["Back in _run_claimed_matches()<br/>Return _ClaimedMatches with the checked result"]
    G["run_with_claimed_evaluation_pool() returns claim and matches<br/>Resume run_held_out_evaluation() at step 8"]
    A -->|Valid| B --> C --> D
    A -->|Invalid| E
    D -->|No| E
    D -->|Yes| F --> G
```

Why check twice? [require_complete_results](../python/orrery/evaluator.py#L1241)
protects the runner's own output. [checked_evaluation_result](../python/orrery/evaluator.py#L279)
checks the games again against settings rebuilt from the original request.
For example, if a substitute runner changes its copy of the opponent to
`idle-v1`, the request still says `heuristic-v2`. The mismatch stops the
evaluation before anyone scores those games.

Go checks for a finished match first. Strictly first by ships earns +1,
a tie for first or draw earns 0, and a loss earns −1. If play could continue
but the learner has no planet, comet or fleet left, Go ends the learner's
part of the game (its **episode**) with −1 for elimination. An ongoing turn
can also return zero. Only a finished episode contributes a score.

Here is one possible set of outcomes for our four assignments.

| Seed | Seat | Reward | Turns | Launches |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 0 | +1 | 80 | 4 |
| 40 | 1 | 0 | 100 | 0 |
| 41 | 0 | +1 | 60 | 3 |
| 41 | 1 | −1 | 40 | 1 |

1. `_check_outcome_fields` checks one game. In Python, `False` compares
   equal to 0 and `True` compares equal to 1. Without a type check, a
   seat of `False` and a reward of `True` could count as a win from seat 0.
   The check also rejects negative turns or launches and checks how the game ended.
2. `require_complete_results` uses each checked seed and seat to find missing
   or repeated games. A second `(40, 0)` could hide a missing `(41, 1)` even
   with four rows. It returns the games sorted by seed and seat.
3. `checked_evaluation_result` checks the rejected action count and calls
   `require_complete_results` again. It uses `metadata.require_matches()`
   to compare the settings with the original request, then checks the
   evaluation policy. The checked result keeps the same frozen settings
   that the runner recorded in step 4.

**A bad count and a failed test have different outcomes.** If Go rejected
one action, the count is valid and the model fails at step 8. A count of
−1 is impossible. Python stops at step 7 and leaves the pool `spent-incomplete`.

`validation_summary` makes it easier to see what the overall score hides.

- Two wins, one draw and one loss give `2 ÷ 4 = 50%`. A draw stays in the
  denominator. Seat 0 won `2 ÷ 2 = 100%` and seat 1 won `0 ÷ 2 = 0%`.
- The learner launched `(4 + 0 + 3 + 1) ÷ 4 = 2` times per game on average.
  One game had no launches.
- Sorted episode lengths are 40, 60, 80 and 100. The median is
  `(60 + 80) ÷ 2 = 70`. For the 90th percentile, round `0.90 × 4 = 3.6`
  up to position 4. That gives 100 turns.

## Steps 8–10 · Judge the games and return to main()

At [the gate call in evaluate.py](../python/orrery/evaluate.py#L178), the games
are over. A **gate** is a pass/fail rule. An honest low score is a completed
test, so both decisions below go through the same report-writing code.

```mermaid
flowchart TD
    A["8 · requirements.assess_readiness(result)<br/>Count games, wins, losses and draws"]
    B["clopper_pearson_interval()<br/>Calculate the lower and upper win-rate estimates"]
    C{"Exact game count, zero rejections,<br/>enough wins and high enough lower bound?"}
    D["Record passed = true"]
    E["Record passed = false and every failed check"]
    F["9 · _evaluation_evidence()<br/>Add validation_summary(), interval_evidence()<br/>and timings_evidence() when available"]
    G["write_json_exclusive() saves a new report<br/>sha256_file() fingerprints its contents"]
    H["complete_evaluation_pool()<br/>Verify the report and save spent-complete"]
    I["Return HeldOutEvaluation to main()"]
    J{"10 · Print the verdict<br/>Did the model pass?"}
    K["Return 0"]
    L["Return 1"]
    A --> B --> C
    C -->|Yes| D --> F
    C -->|No| E --> F
    F --> G --> H --> I --> J
    J -->|Yes| K
    J -->|No| L
```

Follow [EvaluationRequirements.assess_readiness](../python/orrery/evaluator.py#L1494) for
the decision and [_evaluation_evidence](../python/orrery/evaluate.py#L386)
for the saved fields. The decision keeps the same requirements object
created in step 2. The report reads the targets from that object, so
you can see exactly which rules produced the verdict.

The four-game example above illustrates the loop.
A real protected test uses the full configured game count.

Why check a lower estimate? Winning 90% of a small sample leaves more
uncertainty than winning 90% of a large one. `clopper_pearson_interval`
turns wins and non-wins into a range of plausible win probabilities called
a **confidence interval**. The gate compares the low end of the two-sided
95% interval with 85%.

- 90 wins in 100 games gives 90% observed and about 82.38% at the low end.
  That falls below 85%.
- 900 wins in 1,000 games gives 90% observed and about 87.97% at the low end.
  With complete, valid results and zero rejections, this passes two-player
  release readiness.

The report calls 95% **nominal**. The calculation assumes independent games
with the same win chance. Seats on the same board share conditions, so the
percentage cannot guarantee that level of confidence on new boards.

For a completed held-out attempt, `evaluate.py` writes
`held-out-<pool>-<attempt>.json` in the archive. Read `passed` and
`failed_checks` first. Compare `requirements` with `aggregate`, then use
`summary` and `outcomes` to investigate individual games. The report also
records the checkpoint, pool, versions and execution settings. In `timings`,
decision time covers Python's model work and environment time includes
communication with Go. Total time also includes setup and shutdown.

Finally, Python verifies the result file's fingerprint and records its path
and outcome in the shared pool record. **Both a pass and a fail become
`spent-complete`.** The command returns 0 for a pass and 1 for a completed
failure. An interrupted attempt left at `spent-incomplete` has no completed
verdict. Neither spent state allows a retry.

## Where training joins this flow

Training, checkpoint reports and diagnostics all enter at **step 4** through
`run_checked_matches` with reusable boards. Each chooses its own seeds and
opponent before calling the helper. During training, after step 7 the results
go back to [train.py](../python/orrery/train.py). Its `_validation_record`
calls `pipeline_gate` for the early check. For the later check, it uses
`EvaluationRequirements.release(config)` to set the targets and calls
the same `assess_readiness(result)` method as step 8. Training reports record the
number of boards as `validation_seeds`. Held-out reports record the number
of seats on each board as `seats_per_seed`.

A release pass freezes a checkpoint. The separate final
command starts at step 1 only when someone chooses to spend a pool.

During training we want frequent feedback. For a final score we want boards
that never helped us select the model. That is why Orrery separates reusable
**validation** boards from protected **held-out** boards.

These are the win requirements in the [two-player](../configs/rl-v2-2p.toml) and
[four-player](../configs/rl-v2-4p.toml) configurations.

| Question | Boards | Opponent | Two players | Four players |
| --- | ---: | --- | ---: | ---: |
| Pipeline gate — is the learner making progress? | First 100 validation boards | `random-v1` | 160 wins in 200 | 320 in 400 |
| Release readiness — should we freeze this checkpoint? | First 500 validation boards | `heuristic-v2` | 900 in 1,000 | 1,800 in 2,000 |
| Held-out evaluation — does it still win on unseen boards? | 1,000 boards in one protected pool | `heuristic-v2` | 1,800 in 2,000 | 3,600 in 4,000 |

[config.py](../python/orrery/config.py) fixes the evaluation opponents even
when training uses a different opponent. The first 100 validation boards
also appear in the larger validation sample. Each protected pool is separate.

## Follow the workflow in tests

From the repository root, these tests exercise the runner and protected
attempts without spending a real evaluation pool.

```bash
cd python
.venv/bin/python -m pytest -q tests/test_eval*.py
```

Start with [the decoder and runner tests](../python/tests/test_evaluator.py),
then follow [training's phase changes](../python/tests/test_train.py),
[the protected pool rules](../python/tests/test_evaluation_pool.py) and
[the final command](../python/tests/test_evaluate.py).
