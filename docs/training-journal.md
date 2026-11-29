# Training journal: experiments, results and next steps

This covers the work from the first full training run to the strongest
model so far, in the order it happened. Each section says how something was
measured before giving its result.

## Contents

1. [The goal](#1-the-goal)
2. [Words used in this document](#2-words-used-in-this-document)
3. [Where it started: the first full training run](#3-where-it-started-the-first-full-training-run)
4. [Experiment 1: does an easier training opponent help?](#4-experiment-1-does-an-easier-training-opponent-help)
5. [Experiment 2: continue B against heuristic-v2](#5-experiment-2-continue-b-against-heuristic-v2)
6. [Tools built along the way](#6-tools-built-along-the-way)
7. [Experiment 3: the mixed-opponent ladder, rung 1](#7-experiment-3-the-mixed-opponent-ladder-rung-1)
8. [Experiment 4: probing for an in-between opponent](#8-experiment-4-probing-for-an-in-between-opponent)
9. [Tools built for Stage 1](#9-tools-built-for-stage-1)
10. [Stage 1: four checks in one session](#10-stage-1-four-checks-in-one-session)
11. [Stage 2: training against the release opponent](#11-stage-2-training-against-the-release-opponent)
12. [Stage 3: longer training against the release opponent](#12-stage-3-longer-training-against-the-release-opponent)
13. [What we've learned](#13-what-weve-learned)
14. [Next steps](#14-next-steps)
15. [Where the files are](#15-where-the-files-are)

## 1. The goal

The model has to pass two gates, in this order:

| Gate | Opponents | Games | Needed | What it shows |
|---|---|---|---|---|
| **Pipeline gate** | `random-v1` in every seat | 400 | 320 wins (80%) | Training works at all: an easy, random bot is beaten reliably. |
| **Release gate** | `heuristic-v2` in every seat | 2,000 | 1,800 wins (90%), with the 95% lower bound at 85% or more | The model is genuinely strong. |

All games here are **four-player**. A win means finishing **strictly first**,
so a player as good as its opponents wins about **25%** of games.

## 2. Words used in this document

| Word | Meaning |
|---|---|
| **Opponent bots** | `random-v1` launches fleets at random (30% chance a turn, 20–80% of a planet's ships). `heuristic-v1` is an older rule-based bot. `heuristic-v2` is the current rule-based bot: it predicts where fleets will land and aims ahead of moving targets. |
| **Update** | One round of learning: 512 games run side by side for 64 turns each (32,768 turns), then PPO adjusts the model's weights. |
| **153 updates** | About 5 million turns, the length of every training run here. |
| **Checkpoint** | A saved copy of the model at one update, used to measure it later or continue from it. |
| **Seed** | The number that sets the model's random starting weights, and the random draws it makes while training. Seeds 1501, 1502 and 1503 are three independent attempts. In Stages 1 and 2 every run used seed 1501, so a name such as `s1502` there only says which of B's models the run started from (sections 10 and 11). |
| **Release opponent** | What the release gate plays: three `heuristic-v2` bots, one in every opponent seat, each with its standard settings, `heuristic-v2:candidates=4,enemy_bonus=1,margin=0.1`, and nothing weakened or limited. One such bot on its own is **standard `heuristic-v2`**. |
| **Epsilon** | A `heuristic-v2` setting that weakens it on purpose. Every turn, each of its planets rolls a die: with chance `epsilon` that planet makes `random-v1`'s move instead of its own. Epsilon 0 is standard `heuristic-v2`; epsilon 0.5 means about half its moves are random. |
| **Training wins** | Games won **while learning**. The model picks moves with some randomness, weighted by its preferences. |
| **Diagnosis** | A measurement of one checkpoint: **400 games** (100 validation maps × each of the 4 seats), always playing the model's top move, so the same model always gets the same result. Nothing is trained. Sections 3 to 10 use the same 100 maps; Stages 2 and 3 use fresh maps each time (section 11). |
| **Release-size check** | A diagnosis of **2,000 games** (500 maps × 4 seats) against the release opponent: the same size as the release gate, on maps no earlier step used, but not the formal gate. |
| **95% range** | How sure a difference is. `compare_diagnoses.py` re-samples the 100 maps many times; a difference counts only when its whole 95% range is on one side of zero. |
| **Board roles** | Positions around the sun relative to the learner: **clockwise**, **opposite** and **counter-clockwise**. Seat numbers run 0 → 1 → 3 → 2 clockwise, so roles, not numbers, say where a bot sits. |

## 3. Where it started: the first full training run

**How it was run:** one training run of 153 updates against three
`heuristic-v2` bots, then the pipeline gate and a diagnosis.

| Measure | Result |
|---|---|
| Training games won | **0 of 42,692** |
| Pipeline gate | **106 of 400** (needs 320) |
| Win rate against `random-v1` | 26.5%, against 23% before training: no real difference |
| Most planets held at once | 7.7, against 1 before training |

**Reading it:** training taught the model to **expand** (take planets) but
not to **win**. Every training game ended with reward −1, so there was no
winning game to learn from. PPO learns by comparing games ("do more of what
happened in the better ones"), and here every game was a loss.

What is established is only this: there was **no winning game** to learn
from. That doesn't mean the games all looked the same to PPO.

Rewards are **discounted**: a reward that arrives later counts for slightly
less. Here each turn of delay multiplies it by 0.999. Seen from the first
turn:

| Learner knocked out at | Reward as seen from turn 0 |
|---|---|
| Turn 100 | −1 × 0.999¹⁰⁰ = **−0.90** |
| Turn 140 | −1 × 0.999¹⁴⁰ = **−0.87** |

So losing later scores a little better, and that is the only reward
difference between these games. **"Lose later" is one possible explanation**
of what training learned, and expanding could help with it. It is an
explanation, not a tested result: why training stalls against
`heuristic-v2` is still unknown.

### Where this happens in the code

| Stage | Code | What it does |
|---|---|---|
| 1. Pick moves | [`_sample_actions`](../python/orrery/model.py#L652) in model.py | For each owned planet, a weighted coin flip decides launch or hold (`torch.bernoulli`). For a launch, a weighted die picks the target (`softmax`, then `torch.multinomial`). The probability of each chosen move is recorded ([rollout.py](../python/orrery/rollout.py#L424)). |
| 2. Reward | [`terminalReward`](../mlenv/env.go#L1059) in env.go | +1 for a sole winner, 0 for a tie for first, −1 otherwise. Every other turn gives 0. |
| 3. Better or worse than expected | [`gae`](../python/orrery/gae.py#L68) in gae.py | The **critic**, a second output of the model, predicts the reward still to come. Each turn's **advantage** is what actually happened minus that prediction. |
| 4. Compare turns | [ppo.py](../python/orrery/ppo.py#L482-L486) | Subtracts the batch's average advantage and divides by its spread, so about half the turns count as "better than average" **even when every game was lost**. |
| 5. Adjust weights | [`clipped_policy_loss`](../python/orrery/ppo.py#L353) in ppo.py | Makes moves with a positive advantage more likely and those with a negative one less likely. The clip (`clip_epsilon = 0.2`) stops rewarding any change beyond 20% in one update. |

**What this means when every game is lost:** the critic learns to expect a
loss, about −0.88, so advantages only reflect timing:

| Game | What happened | Critic expected | Advantage |
|---|---|---|---|
| Lost at turn 100 | −0.90 | −0.88 | −0.02 |
| Lost at turn 140 | −0.87 | −0.88 | +0.01 |
| A win (never happened) | +1 | −0.88 | +1.88 |

Stage 4 scales those small timing gaps up to full size, so PPO still pushes
the model in some direction: towards whatever lost later, plus noise.

**Hypothesis:** the model needs to win some training games to learn what
winning looks like.

## 4. Experiment 1: does an easier training opponent help?

### How it was set up

| | A (control) | B (change) |
|---|---|---|
| Training opponents | 3 × `heuristic-v2` | 3 × `random-v1` |
| Seeds | 1501, 1502, 1503 | the same three |
| Length | 153 updates each | 153 updates each |

A and B with the same seed start from **identical weights**, so the opponent
is the only difference within a pair. A is the **control group**: without it,
a good B result could just mean "any training helps".

**Measurement:** each seed's untrained model, and checkpoints at updates 30,
60, 90, 120 and 153 of both A and B, each diagnosed against both `random-v1`
and `heuristic-v2`: 66 reports, 26,400 games.

**Success rules, fixed before running:** judged at update 153 only (no
picking the best checkpoint afterwards). The win rate against `random-v1`
must beat the same seed's untrained model by **at least 15 points**, with the
95% range above zero, in **at least 2 of 3 seeds**.

### Results

| Seed | Untrained | A at update 153 | A's gain | B at update 153 | B's gain | B − A |
|---|---|---|---|---|---|---|
| 1501 | 24.8% | 38.0% | +13.2 ✗ | **100.0%** | **+75.2** ✓ | +62.0 |
| 1502 | 24.8% | 32.5% | +7.8 ✗ | **86.5%** | **+61.8** ✓ | +54.0 |
| 1503 | 27.5% | 44.5% | +17.0 ✓ | **95.8%** | **+68.2** ✓ | +51.2 |
| | | | **1 of 3: fails** | | **3 of 3: succeeds** | **B better in every seed** |

- **Pipeline gate:** all three B runs passed (400, 346 and 383 of 400). All
  three A runs failed (152, 130 and 178).
- **Training wins:** A won 0 games; B won about 90% of its training games
  (for example 17,176 of 18,544 for seed 1501).
- **Against `heuristic-v2`:** every model, A or B, trained or untrained, won
  **0 of 400**.
- **Unstable learning:** B's win rate swung between checkpoints. Seed 1501
  went 95.8% → 47.2% → 100% at updates 90, 120 and 153.
- **Expansion isn't winning:** A seed 1502 held two planets by turn 50 in 89%
  of games and won 32.5%. B seed 1502 did so in 3.5% and won 86.5%.

**Conclusion:** training against an opponent the model can beat works far
better than training against one it never beats. The idea was confirmed. But
B's skill didn't carry over to `heuristic-v2` at all.

## 5. Experiment 2: continue B against heuristic-v2

**How it was run:** B's three update-153 models continued training for **10
updates** against three `heuristic-v2` bots, counting training wins. This
cheap check came before any long run.

**Result:** **1 win in 30 updates**, roughly 1 in 8,000 finished games. One
win among thousands of losses barely moves the weights, so this is the same
dead end as A.

## 6. Tools built along the way

Experiment 2 and the ladder that followed needed three things the code
couldn't do yet.

### Starting a new run from a trained model

**The problem:** experiment 2 had to take B's trained models and keep
training them against a different opponent. `--resume` continues a run
exactly where it stopped, and it refuses a changed opponent on purpose: a
run that switches opponents halfway would mix two experiments in one record.

**What was added:** `--init-from <checkpoint>` starts a **new** run whose
weights are copied from another run's checkpoint. Only the weights carry
over:

| | `--resume` | `--init-from` |
|---|---|---|
| Run | The same run, continued | A new run in its own folder |
| Update count | Continues, for example from 153 | Starts again at 0 |
| Optimizer and schedules (for example the exploration bonus) | Continue | Start fresh |
| Opponent and seed | Must stay the same | May change |

The new run's `manifest.json` records which checkpoint it started from, with
a fingerprint (SHA-256) of that file, so its history can be traced. The two
options can't be combined.

### A different bot in each opponent seat

**The problem:** every game had the same bot in all three opponent seats.
The ladder (section 7) needed mixes, such as one `heuristic-v2` bot and two
`random-v1` bots.

**What was added:** the Go environment accepts a **lineup**: one bot per
opponent seat, joined by `|`. For example, `heuristic-v2|random-v1|random-v1`
(each with its settings) puts `heuristic-v2` clockwise of the learner and
`random-v1` in the other two seats.

The entries follow **board roles** (clockwise, opposite, counter-clockwise),
not seat numbers. The learner sits in a different seat each game, so with
fixed seat numbers, the hard bot would sometimes be beside the learner and
sometimes across from it, and sometimes its seat would be the learner's own.
With roles, every game has the same mix in the same places around the board.

A few rules keep this safe:

- A four-player game takes 1 or 3 entries, and unknown bots or empty
  entries are refused.
- One bot written once still means that bot in every seat, so existing
  runs play exactly the same games as before.
- Three identical entries are recorded as that one bot, so both spellings
  give the same games.

### Lineups in training and measurement

> **Note: what a lineup is.** A lineup says which bot plays each of the
> three opponent seats. Without one, a single bot fills every seat:
> `heuristic-v2` means three `heuristic-v2` bots. A lineup names one bot per
> seat, joined by `|`, in this order:
>
> | Position in the lineup | Seat it fills |
> |---|---|
> | 1st | **Clockwise** of the learner |
> | 2nd | **Opposite** the learner |
> | 3rd | **Counter-clockwise** of the learner |
>
> So `heuristic-v2|random-v1|random-v1` is one strong bot, always clockwise
> of the learner, and two easy ones. This is what lets the ladder in section
> 7 make the opponents harder one bot at a time, instead of only "all easy"
> or "all hard".

**The problem:** the Go change alone didn't let Python train or measure
against a lineup.

**What was added:**

- **Training configs:** `training_opponent` accepts a lineup. Training
  checks that Go reports back exactly the lineup the config asked for, and
  stops at the start if not.
- **Ladder configs:** `configs/ladder-r1-*` and `configs/ladder-r2-*`, one
  per seed, for rungs 1 and 2 of section 7.
- **Diagnosis:** `diagnose.py --opponent` accepts a lineup, which is how
  section 8 measured B against each mix.
- **Summaries:** experiment tables show each lineup's bots, so rungs that
  differ only in their mix are easy to tell apart.

The gates don't change with the lineup: the pipeline gate always plays
three `random-v1` bots and the release gate always plays three
`heuristic-v2` bots, whatever the model trained against.

## 7. Experiment 3: the mixed-opponent ladder, rung 1

**The plan** was to raise the difficulty one hard bot at a time:

| Rung | Clockwise | Opposite | Counter-clockwise |
|---|---|---|---|
| 1 | `heuristic-v2` | `random-v1` | `random-v1` |
| 2 | `heuristic-v2` | `heuristic-v2` | `random-v1` |
| 3 | `heuristic-v2` | `heuristic-v2` | `heuristic-v2` |

Each rung's rules were fixed before running: a starting-point diagnosis, then
a 10-update win check that needs **at least 1%** of training games won, then
153 updates.

### Starting point: B's update-153 models against rung 1

| Seed | Wins | Game ended for everyone | Learner knocked out first | Median game length | Median most planets |
|---|---|---|---|---|---|
| 1501 | **0 / 400** | 299 | 101 | 141 turns | 4 |
| 1502 | **0 / 400** | 257 | 143 | 136 turns | 2 |
| 1503 | **0 / 400** | 214 | 186 | 122 turns | 1 |

Games normally last up to 500 turns. A game ends early only when **one
player owns everything**, and the learner never won. So a single
`heuristic-v2` bot conquered the whole table in about 130 turns.

### Win check

| Seed | Training wins in 10 updates |
|---|---|
| 1501 | 0 of 2,212 |
| 1502 | 0 of 2,348 |
| 1503 | 0 of 2,555 |

**0 wins in 7,115 games**, so under the rules fixed before the run, rung 1
stopped here.

## 8. Experiment 4: probing for an in-between opponent

Rung 1 showed that even one `heuristic-v2` bot is too strong to start from.
This experiment looked for an opponent that sits between `random-v1` and
`heuristic-v2`.

**How it was measured:** no training. Each of B's three update-153 models
was diagnosed (400 games) against each candidate lineup.

**What we were looking for:** a lineup B wins about **10–40%** of the time.
Fewer wins leaves too little to learn from, as in rung 1. Many more leaves
little room to improve.

**The two bots tried besides `random-v1` and `heuristic-v2`:**

| Name in the table | Exact setting | What it is |
|---|---|---|
| `heuristic-v1` | `heuristic-v1:aggression=1.2,defense=0.1,economy=1,efficiency=1` | The older rule-based bot. It doesn't predict where fleets will land. |
| cut-down `heuristic-v2` | `heuristic-v2:candidates=1,enemy_bonus=0,margin=0.1` | `heuristic-v2` with two features turned down from its default (`candidates=4,enemy_bonus=1`): each planet considers only its 1 best-looking target instead of 4, and players' planets are worth no more than neutral ones. |

The cut-down bot keeps everything else in `heuristic-v2`: it predicts where
fleets land, keeps enough ships at home to survive attacks it sees coming,
sends exactly the ships a capture needs, and never attacks a target its own
fleets are already taking.

**Results:** B's win rate against each lineup, 400 games per cell.

| Lineup: clockwise, opposite, counter-clockwise | Seed 1501 | Seed 1502 | Seed 1503 |
|---|---|---|---|
| random, random, random (experiment 1) | 100% | 86.5% | 95.8% |
| heuristic-v1, random, random | 81.2% | 53.2% | 78.5% |
| heuristic-v1, heuristic-v1, random | 78.0% | 41.8% | 71.5% |
| heuristic-v1 × 3 | 66.0% | 23.0% | 58.2% |
| cut-down heuristic-v2, random, random | 0.5% | 0% | 0% |
| heuristic-v2, random, random | 0% | 0% | 0% |
| heuristic-v2, heuristic-v1, heuristic-v1 | 0% | 0% | 0% |

**Reading it:** the lineups split into two groups with nothing between them.
With only `heuristic-v1` and `random-v1` bots, B wins 23–81%; only seed 1502
against three `heuristic-v1` bots (23%) lands inside the 10–40% band. Any
lineup with a `heuristic-v2` bot, cut-down or not, gives 0–0.5%.

## 9. Tools built for Stage 1

After experiment 4, a list of proposed checks and changes was written.
Stage 1 turned the first ones into four checks that run together in one session on a rented GPU machine. The
session needed four new tools.

### New settings for heuristic-v2

**The problem:** two of the checks needed a different `heuristic-v2`. One
gives it the learner's limits, to see what they cost a strong bot. The
other weakens it in small steps, to find an opponent between `random-v1`
and standard `heuristic-v2`.

**What was added**, in
[heuristic_v2_config.go](../agent/heuristic_v2_config.go):

| Setting | What it does |
|---|---|
| `whole_garrison` | Every launch sends all of the planet's ships, as the learner's do. The bot can still choose not to launch. |
| `garrison_cost` | How a whole-garrison launch is scored: by every ship sent, or only by the ships the capture needs, since the rest land on the captured planet and aren't lost. |
| `reserve` | What a whole-garrison bot does at a planet that needs defenders: hold, or launch anyway. |
| `learner_aim` | Aims the way the learner does: once, with the fleet it has. If no aim ahead is found, it fires straight at where the target is now. |
| `no_aim_check` | Chooses its target before aiming, so it can't skip targets it can't hit. Needs `learner_aim`. |
| `epsilon` | The difficulty dial ([Epsilon in section 2](#2-words-used-in-this-document)): each turn, each of its planets makes `random-v1`'s move instead of its own with this chance. |

All of them are off unless set, so standard `heuristic-v2`, the gates and every earlier
run play exactly as before.

### A runner for bots only

**The problem:** these checks measure bots against each other. Loading a
model, or using the GPU, would only slow them down.

**What was added:** [cmd/opponentcheck](../cmd/opponentcheck), a Go program
that plays one bot in a tested seat against three opponents, or against a
lineup (section 6), and moves the tested bot through all 4 seats on every
map. No model, Python or GPU is involved. Besides wins, losses and draws, it:

- counts how often the tested bot tried to aim ahead, failed, and fired
  straight instead;
- for the bot with all three learner limits, checks every launch against the
  learner's decoder, the code that turns the learner's choices into
  launches. The decoder must build exactly the same launch: same planet,
  same ships, same heading. Any difference fails the game, and a run with a
  failed game gives no result. This proves the limited bot really played
  with the learner's controls.

### Training against any opponent, and measuring on fresh maps

**The problem:** training only accepted a fixed list of opponents, so it
couldn't train against `heuristic-v2` with `epsilon` set. And every diagnosis played the
same 100 maps, so a model picked because it did well on them would be
flattered by measuring it there again.

**What was added:**

- Training accepts any opponent or lineup the Go environment accepts. It
  still checks that Go reports back exactly the opponent the config asked
  for.
- `diagnose.py --seed-start` chooses the first map a diagnosis plays, so a
  later step can use maps no earlier step saw. It refuses maps outside the
  validation range, so a diagnosis can never play training maps or the
  held-out evaluation maps.

### A runner for a whole session

**The problem:** Stage 1 was dozens of jobs: bot checks, diagnoses and
training runs. Running them one by one by hand on a rented machine is slow,
easy to get wrong, and hard to pick up again after an interruption.

**What was added:** an experiment runner
([run_experiments.py](../python/scripts/run_experiments.py)) and its
analysis ([analyze_experiments.py](../python/scripts/analyze_experiments.py)),
started with `make exp-run` and `make exp-analyze`:

- **One file lists every job**, such as
  [experiments/stage1.toml](../experiments/stage1.toml).
- **It checks everything first:** every path, and every bot's settings.
  A mistake stops the session in seconds, before anything runs.
- **It runs the jobs one at a time**, the quick bot checks first, so their
  answers arrive early.
- **It resumes after an interruption.** Running the same command again
  skips finished jobs and redoes unfinished ones. An unfinished job's folder
  is renamed, never deleted.
- **It writes each experiment's tables and answer** using rules fixed
  before the session ran, so nobody picks a reading after seeing the
  results.

## 10. Stage 1: four checks in one session

**How it was run:** one session ran every job in
[experiments/stage1.toml](../experiments/stage1.toml). Every measurement used
maps 1,000,000 to 1,000,099, each from all 4 seats: **400 games**.

The first proposal wasn't run. It asked whether B seed 1501 really got
worse between updates 90 and 120 (section 4), or only looked worse because
a diagnosis always plays the top move while training samples. B seed 1501's
own training games already answer it. Training samples moves, and its training
games were won 139 of 140 times around update 90 and 150 of 150 around
update 120. Over the same updates, its top-move diagnosis fell from 95.8% to
47.2%. So the model didn't get worse: a single top-move diagnosis can
misjudge a checkpoint. From here on, each checkpoint's training win rate is
shown next to its diagnosis as a cross-check.

### A strong bot limited to the learner's controls

**How it was measured:** `heuristic-v2` in one seat, with some of the
learner's limits switched on, against the release opponent: three standard
`heuristic-v2` bots. No model is involved. Each row is 400 games.

| Tester | Limits switched on | Wins | Losses | Draws |
|---|---|---|---|---|
| Normal | None: `heuristic-v2` playing itself | 20 | 60 | **320** |
| Ships | Sends its whole garrison | 63 | 337 | 0 |
| Ships, capture cost | The same, but scores a launch only by the ships the capture needs | 55 | 345 | 0 |
| Ships, no defenders | The same, and keeps no defenders at home | 80 | 320 | 0 |
| Aim | The learner's aiming | 20 | 380 | 0 |
| Ships + aim | Whole garrison and the learner's aiming | 7 | 393 | 0 |
| All three | Whole garrison, the learner's aiming, and choosing before aiming: exactly the learner's moves | 8 | 392 | 0 |
| All three, capture cost | The same, with capture cost | 4 | 396 | 0 |

"The learner's aiming" means: aim once with the fleet it has, and if no aim
ahead is found, fire straight at where the target is now. The runner checked
every launch of the two "All three" bots against the learner's own decoder,
about 27,000 launches each, and every one matched.

**Reading it:**

- **Normal draws 80% of its games.** Four identical bots make identical
  moves, so on 80 of the 100 maps nobody finishes strictly first. That makes
  Normal's 5% win rate a poor baseline: any change to the tested bot breaks
  the tie, and every other row has 0 draws. The session's automatic answer
  was "Unclear" because its rule compared win rates with that 5%.
- **A better yardstick is 25%**, the share a bot as strong as its three
  opponents wins (section 1).
  - **Whole garrison alone** wins 14–20%: weaker than standard `heuristic-v2`, but not
    by much.
  - **The learner's aiming alone** wins 5% and loses 380 of 400: much
    weaker. Half of its launches (50%) fired straight, because it couldn't
    aim ahead with the fleet it had chosen.
  - **Both together** win 1–2% and are knocked out in 98–99% of games.
- So `heuristic-v2`'s hand-written plan breaks almost completely under the
  learner's controls, and the aiming limit costs it more than the ship limit.
- **That isn't a ceiling on the learner.** With exactly these controls, the
  model trained in Stage 3 wins 85% against the release opponent (section
  12). This check shows what `heuristic-v2`'s own plan loses under the
  controls, not what a learned plan can do with them.

### Does epsilon weaken heuristic-v2 smoothly?

**How it was measured:** `heuristic-v2` with `epsilon` set, in one seat,
against the release opponent, 400 games each.

| Tested bot | Wins of 400 |
|---|---|
| Standard `heuristic-v2` (epsilon 0) | 20 (5.0%), plus 320 draws |
| Epsilon 0.25 | 18 (4.5%) |
| Epsilon 0.5 | 9 (2.2%) |
| Epsilon 0.75 | 2 (0.5%) |
| Epsilon 0.5, every random move launches | 0 |

**Reading it:** the win rate falls at every step, so `epsilon` works as a
difficulty dial.

### Is there an opponent B wins 10–40% against?

**How it was measured:** each of B's three update-153 models, diagnosed
against four lineups. This is section 8's probe, with the new settings.

| Lineup | Seed 1501 | Seed 1502 | Seed 1503 |
|---|---|---|---|
| Three `heuristic-v2` at epsilon 0.75 | 19.8% | 24.2% | 40.8% |
| Three `heuristic-v2` at epsilon 0.5 | 4.0% | 14.0% | 20.8% |
| `heuristic-v2` at epsilon 0.25, two `random-v1` | 0% | 3.0% | 2.8% |
| `heuristic-v2` limited to whole garrison, two `random-v1` | 0% | 0% | 0% |

**Reading it:** yes. Three `heuristic-v2` bots at epsilon 0.75 or 0.5 put B
inside the 10–40% band in 2 of 3 seeds: the in-between opponent section 8
couldn't find.

### Can training against a weakened heuristic-v2 move the 0%?

**How it was run:** from each of B's three update-153 models, 153 updates
against three `heuristic-v2` bots at epsilon 0.75, and again at epsilon 0.5:
6 runs. Each starting model, and every 30th checkpoint, was diagnosed
against the release opponent.

| Training opponent | Seed 1501 | Seed 1502 | Seed 1503 |
|---|---|---|---|
| `heuristic-v2` at epsilon 0.75 | 0 → 28 | 0 → 92 | 0 → 10 |
| `heuristic-v2` at epsilon 0.5 | 0 → **130** | 0 → **124** | 0 → 1 |

Each cell is wins against the release opponent, out of 400, for the starting
model and then the final checkpoint.

**Reading it:**

- **The first wins against the release opponent from any training.** Every
  run started at 0 and gained some.
- **Epsilon 0.5 taught more** in two seeds: about 31–32% against the release
  opponent.
- **Seed 1503 at epsilon 0.5 learned the wrong thing.** It won up to 78% of
  its training games against its weakened opponent, but only 1 of 400 against
  the release opponent. It learned to beat that weakened bot, not standard
  `heuristic-v2`.
- All six runs used training seed 1501. The seed in each name is the B model
  it started from.

## 11. Stage 2: training against the release opponent

**Why now:** a model learns to win only from games it wins (section 3).
After Stage 1, two models already won about 31% against the release
opponent, which is enough wins to learn from. So they could train against
the release opponent itself.

**How it was run:** the two best Stage 1 models (epsilon 0.5, seeds 1501 and
1502, update 153) trained 153 more updates against the release opponent.
Both still used training seed 1501.

These two models were picked because they did best on Stage 1's maps, so
measuring them on those maps again would flatter them. Stage 2 diagnosed on
fresh maps, 1,000,100 to 1,000,199.

| Checkpoint | Start | 30 | 60 | 90 | 120 | 150 | 153 |
|---|---|---|---|---|---|---|---|
| Seed 1501, wins against the release opponent | 52.5% | 52.5% | 66.5% | 81.5% | 82.0% | 83.8% | 82.0% |
| Seed 1502, wins against the release opponent | 29.0% | 45.5% | 68.2% | 76.5% | 78.5% | 83.0% | 80.5% |

**Release-size check:** each update-153 model, 2,000 games on maps 1,000,200
to 1,000,699:

| Model | Wins of 2,000 |
|---|---|
| Seed 1501 | 1,566 (78.3%) |
| Seed 1502 | 1,550 (77.5%) |

**Reading it:**

- **Training against the release opponent works** once a model already wins
  some games against it: from about 30% to about 78%.
- **Training wins were lower, 55–64%,** than the diagnoses. Training samples
  moves to explore, and diagnosis plays the top move.
- **100 maps are a small sample.** Seed 1501's starting model won 32.5% on
  Stage 1's maps and 52.5% on these. The 2,000-game checks are the numbers
  to trust.

## 12. Stage 3: longer training against the release opponent

**How it was run:** both Stage 2 update-153 models trained **300** more
updates against the release opponent. This time each run used its own
training seed, 1501 and 1502. Diagnoses used fresh maps, 1,000,700 to 1,000,799.

| Checkpoint | Start | 30 | 60 | 90 | 120 | 150 | 180 | 210 | 240 | 270 | 300 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Seed 1501 | 71.5% | 82.8 | 80.8 | 78.2 | 81.0 | 84.0 | 78.5 | 85.0 | 83.5 | 82.5 | 84.0 |
| Seed 1502 | 78.0% | 85.2 | 74.5 | 75.5 | 79.2 | 76.0 | 75.2 | 82.8 | 82.0 | 79.8 | 83.5 |

Each cell is wins against the release opponent, out of 400.

**Release-size check:** each update-300 model, 2,000 games on maps 1,000,800
to 1,001,299:

| Model | Wins of 2,000 | Short of 1,800 by |
|---|---|---|
| Seed 1501 | **1,697 (84.9%)** | 103 |
| Seed 1502 | 1,625 (81.3%) | 175 |

**Reading it:**

- **Both models gained,** by about 6.6 and 3.8 points at release size.
- **But the gain came early.** Seed 1501 reached its level by update 30,
  then moved between 78% and 85% for 270 updates. With 400 games, about ±4
  points is noise, so that is a plateau.
- **Seed 1502 dipped** to about 75% between updates 60 and 180, then
  recovered: a sign of unstable training.
- **Training wins kept rising** for seed 1501, from 55% to 73%, while its
  diagnoses stayed level. That is likely not extra skill. The exploration
  bonus shrinks over a run, so sampled moves get closer to the top move.
- **Seed 1501 is about 5 points short** of the release gate.

## 13. What we've learned

**The path so far**, measured against the release opponent:

| Step | Trained against | Wins against the release opponent |
|---|---|---|
| B (section 4) | `random-v1` | 0% |
| Stage 1 (section 10) | `heuristic-v2` at epsilon 0.5 | about 31% (400 games) |
| Stage 2 (section 11) | The release opponent, 153 updates | about 78% (2,000 games) |
| Stage 3 (section 12) | The release opponent, 300 more updates | **84.9%** best (2,000 games) |
| Release gate | | 90% needed |

1. **The training pipeline works.** From random weights, B learned to beat
   `random-v1` 86–100% of the time and passed the pipeline gate in every seed.
2. **The model needs wins to learn to win.** Training with no wins (A, the
   first full run, and the ladder) taught expansion but not winning. Every
   step that worked started with an opponent the model already beat some of
   the time: `random-v1` for B, `heuristic-v2` at epsilon 0.5 once B won
   4–21% against it, and the release opponent once the model won about 30%.
3. **A curriculum broke the wall.** Section 8 found no bot between
   `heuristic-v1` and `heuristic-v2`. The `epsilon` dial made one, and the
   steps `random-v1` → `heuristic-v2` at epsilon 0.5 → the release opponent
   took the model from 0% to 85%. `heuristic-v2` was a wall only for a model that never won against
   it.
4. **The learner's controls aren't the ceiling the limited bot suggested.**
   `heuristic-v2` held to the learner's controls loses 98–99% of its games,
   and the learner's aiming costs it most (section 10). Yet the learner, with
   exactly those controls, wins 85%. A learned plan can do far more with the
   controls than `heuristic-v2`'s hand-written one. Whether the controls cap the last few points
   is still open.
5. **Progress has levelled off at about 82–85%.** In Stage 3, the gain came
   in the first 30 updates; 270 more added little. Training is also noisy:
   checkpoints of one run swing by several points, and one run dipped by
   about 10 points before recovering.
6. **Losses cluster on certain maps.** At release size, seed 1501's 303
   losses fall on 85 of the 500 maps, and on 67 of them it loses from all 4
   seats. Every loss ends before turn 500 with a single `heuristic-v2` bot owning the
   whole board, and 74 of them are knockouts of the learner along the way.
7. **100 maps are a small sample.** The same model won 32.5% on one set of
   100 maps and 52.5% on another. Decisions should rest on 2,000-game checks
   on fresh maps.
8. **Seeds matter.** Seed 1502 was the weakest B model, and it is still the
   weaker of the two final models (81.3% against 84.9%).

**Caveats:**

- Sections 3 to 10 all measured on the same 100 maps. Stages 2 and 3 used
  fresh maps for every measurement.
- Stages 1 and 2 used training seed 1501 for every run, so the two final
  models share their training draws up to Stage 3.
- Each stage tried one training length.

## 14. Next steps

The best model wins 84.9% against the release opponent; the release gate
needs 90%. The
gain has levelled off (section 13), so more of the same training is
unlikely to close the gap. **None of these steps has been run.**

| Priority | Step | Needs the GPU? | Start when |
|---|---|---|---|
| 1 | Find out how the best model loses | No | Now |
| 2 | Steadier training | Yes, short runs | Step 1 doesn't point at the controls |
| 3 | Change the learner's controls: aiming first, then fleet size | Yes, and new code | Step 1 points at the controls |
| 4 | A bigger model | Yes | Step 2 rules out noisy training |

### 1. Find out how the best model loses

- **What:** study the 303 games seed 1501's update-300 model lost at release
  size. Their results are already recorded, game by game, with each map
  seed and seat, so this needs no new games to start.
- **Questions:**
  - What do the 85 maps it loses on have in common? On 67 of them it loses
    from every seat, so the map, not the seat, decides those games.
  - When does each loss turn? For example, the turn the learner first falls
    behind in planets, and whether it lost them to one attack or slowly.
  - What do its fleets do in those games? Replay a few losses turn by turn
    (a diagnosis writes these traces for every lost game) and look for
    fleets fired straight that miss, garrisons emptied just before an
    attack, or planets it never contests.
- **Reading the result:**

  | If losses show… | Next |
  |---|---|
  | Missed shots, or launches the controls forced (a whole garrison when a few ships would do) | Step 3 |
  | Mistakes on some maps that the model makes from every seat, with no pattern in the controls | Step 2, and check whether training maps cover these layouts |
  | No clear pattern | Step 2 |

### 2. Steadier training

- **What:** short runs from the Stage 3 model, each changing one training
  setting, such as a smaller `learning_rate` or more games per update.
  Measure how much checkpoints swing, not only their average.
- **Why:** Stage 3's checkpoints moved by several points between neighbours,
  and one run dipped about 10 points. Noise like that can hide a few points
  of real strength, and it makes every comparison less certain.
- **Cost:** about 1.5 hours of GPU time per run.

### 3. Change the learner's controls

The learner can only make the moves its controls offer
([action.go](../mlenv/action.go)), so no amount of training teaches a move
that isn't there. Two changes, in this order:

**Aiming first.**

- **What:** today, when no aim ahead exists, the learner's launch fires
  straight at where the target is now and may miss. One option is to not
  offer such targets, as `heuristic-v2` skips them; another is to show the
  model which targets it can aim ahead at.
- **Why first:** the learner's aiming cost the limited `heuristic-v2` bot
  the most. On its own it dropped that bot to 5% wins, against 14–20% for
  the whole-garrison limit on its own (section 10).

**Fleet size second.**

- **What:** let the learner choose how many of a planet's ships to send,
  such as 25%, 50% or 100%, instead of always all of them.
- **Why:** with 100 ships at home and a target that needs 30, taking it and
  keeping 70 at home can be the better move. Today the learner can only
  send all 100, leaving home empty, or none. Fleet size also sets fleet
  speed, so it changes when a fleet arrives and where it must aim.
- **Limit:** a few fixed fractions can't match `heuristic-v2`'s exact
  counts. If it sends 37 of 100 ships, the nearest choices are 25, which may
  be too few to capture, and 50, which leaves 13 fewer ships defending.

**Cost of both:** large. Fleet size changes the action format in Go and the
model's outputs, so today's models likely can't load into the new one. The
aiming options change which targets the model is offered or what it is
shown, which may also need a new model. Each needs its own plan first.

### 4. A bigger model

- **What:** more layers or wider layers, then retrain along the same
  curriculum.
- **Why:** before Stage 1, this document noted that model size starts to
  matter once a model wins some games against `heuristic-v2` and then stops
  improving. That is now the situation.
- **Cost:** retraining from the start, and slower updates. Do it only once
  step 2 shows the plateau isn't just noise.

### Considered but not planned

Two ideas proposed before Stage 1 aren't on the list now, but could come
back if the steps above stall:

| Idea | Why it isn't planned now |
|---|---|
| Copy `heuristic-v2`'s moves first (imitation), then improve with RL | The model already wins 85% against the release opponent, so copying `heuristic-v2` would teach it less. Its exact ship counts could also only be copied approximately. |
| Partial reward for surviving longer or finishing higher | Training now has wins to learn from. Extra reward could teach the model to survive instead of to win. |

### A rule for every step: fresh maps

Maps 1,000,000 to 1,001,299 have all been used to pick or measure models.
The formal release gate plays maps 1,000,000 to 1,000,499, which Stages 1
and 2 used to pick these models, so a pass there would flatter them. The
held-out evaluation pools, from map 1,010,000, have never been used: they
are the final word, and are spent once.

## 15. Where the files are

| What | Where |
|---|---|
| Experiment 1 configs | [`configs/exp-a-4p-s*.toml`, `configs/exp-b-4p-s*.toml`](../configs) |
| Ladder configs | [`configs/ladder-r1-4p-s*.toml`, `configs/ladder-r2-4p-s*.toml`](../configs) |
| Lineup format (Go) | [mlenv/README.md](../mlenv/README.md#opponent-lineups) |
| Lineups in training configs, and `--init-from` | [README.md](../README.md) (training section) |
| Measuring a checkpoint | [diagnose.py](../python/scripts/diagnose.py) |
| Comparing two measurements, with the 95% range | [compare_diagnoses.py](../python/scripts/compare_diagnoses.py) |
| Learning-curve and comparison tables | [summarize_experiment.py](../python/scripts/summarize_experiment.py) |
| `heuristic-v2` settings: the learner's limits and `epsilon` | [heuristic_v2_config.go](../agent/heuristic_v2_config.go) |
| Bot-only runner | [cmd/opponentcheck](../cmd/opponentcheck) |
| Stage 1's experiment file | [experiments/stage1.toml](../experiments/stage1.toml) |
| Running a session, and its answers | [run_experiments.py](../python/scripts/run_experiments.py), [analyze_experiments.py](../python/scripts/analyze_experiments.py), and `make exp-run` / `make exp-analyze` in the [Makefile](../Makefile) |

Stages 2 and 3 ran from experiment files kept on the training machine,
with the settings described in sections 11 and 12.

Training runs, checkpoints and diagnosis reports are written under `runs/`,
which Git ignores, so the raw data behind these tables isn't in the
repository.
