package main

import (
	"context"
	"strings"
	"testing"

	"orrery/agent"
	"orrery/game"
	"orrery/mlenv"
)

// TestCheckMoveDecodeCases plays one real game with the move-decode check on,
// and the standard heuristic-v2 bot in every seat, as a dataset run would.
//
// The check runs on every turn of the tested seat, and any mismatch fails
// the game. So a completed game means every turn passed. On its own that
// could hide a gap: a game might never contain, say, a launch at a moving
// target. So the tested bot is wrapped in caseCounter, which sorts each of
// its turns into the four cases the plan names, and each case must have come
// up at least once.
//
// Last, it checks that a tester with only one setting changed is refused
// before any game is played.
func TestCheckMoveDecodeCases(t *testing.T) {
	ctx := context.Background()
	standard, err := agent.ParseFactory(agent.HeuristicV2Default)
	if err != nil {
		t.Fatal(err)
	}
	// The tester this test plays must be one the real run accepts.
	if err := checkMoveDecodeAllowed(standard); err != nil {
		t.Fatalf("checkMoveDecodeAllowed(standard heuristic-v2) = %v, want accepted", err)
	}

	// Each case says whether one turn of the bot is an example of it. view
	// is the board the bot decided on, choices its (source, target) pairs,
	// and actions its launches.
	cases := []struct {
		name string
		is   func(view agent.View, choices []agent.LaunchChoice, actions []game.Action) bool
	}{
		{
			// The bot launched nothing: the move is written "hold" and must
			// decode to no launches.
			name: "a hold",
			is: func(_ agent.View, _ []agent.LaunchChoice, actions []game.Action) bool {
				return len(actions) == 0
			},
		},
		{
			// Some launch sent fewer ships than its source held, so the text
			// must carry the exact ship count, not "everything".
			name: "a launch that leaves defenders",
			is: func(view agent.View, _ []agent.LaunchChoice, actions []game.Action) bool {
				for _, a := range actions {
					if a.Ships < garrison(view, a.PlanetID) {
						return true
					}
				}
				return false
			},
		},
		{
			// Two or more launches in one turn: the text has several lines,
			// written in source order, and each must pair with the right
			// launch of the bot's.
			name: "several launches in one turn",
			is: func(_ agent.View, _ []agent.LaunchChoice, actions []game.Action) bool {
				return len(actions) >= 2
			},
		},
		{
			// Some launch aimed at a body that moves, so the decoder must
			// aim where it will be, exactly as the bot did. The target is
			// only in the choices: an action holds a direction, not a target.
			name: "a moving target",
			is: func(view agent.View, choices []agent.LaunchChoice, _ []game.Action) bool {
				for _, c := range choices {
					if movingTarget(view, c.Target) {
						return true
					}
				}
				return false
			},
		},
	}

	// seen[i] counts the turns that were an example of cases[i].
	seen := make([]int, len(cases))
	count := func(view agent.View, choices []agent.LaunchChoice, actions []game.Action) {
		for i, c := range cases {
			if c.is(view, choices, actions) {
				seen[i]++
			}
		}
	}

	config := testConfig(t)
	config.opponents = mlenv.SingleOpponent(standard)
	config.checkMoveDecode = true
	config.newTester = func(ctx context.Context, j job, _ *game.Game) (agent.Agent, error) {
		a, err := standard.New(ctx, agent.AgentInit{PlayerID: j.seat})
		if err != nil {
			return nil, err
		}
		return caseCounter{HeuristicV2Agent: a.(*agent.HeuristicV2Agent), count: count}, nil
	}
	record := playGame(ctx, config, job{tester: specTester, seed: 1_000_000, seat: 0})

	// A completed game means the check passed on every turn. The checked
	// count must also cover every launch, so the check really ran.
	if record.Status != statusCompleted {
		t.Fatalf("game %s: %s, want completed", record.Status, record.Message)
	}
	if record.TesterCounts == nil || record.MoveDecodeCheckedLaunches != record.Launches || record.Launches == 0 {
		t.Fatalf("record %+v, want every one of its launches move-decode checked", record)
	}

	for i, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if seen[i] == 0 {
				t.Fatalf("no turn in the game was %s; pick a seed that has one", c.name)
			}
		})
	}
	// The cases above prove the check passes on good turns; this one proves
	// it can fail. The same game is played with the bot's first launch of
	// each turn turned by the smallest step a float64 can take
	// (alteredAngle, in decodecheck_test.go). Its choices are unchanged, so
	// the text and the decoded launch are what the bot meant, but no longer
	// what it sent. The game must fail on the move-decode check, in the
	// tested seat: that shows angles are compared exactly, not "close
	// enough".
	t.Run("fails a launch whose angle was altered", func(t *testing.T) {
		altered := config
		altered.newTester = func(ctx context.Context, j job, _ *game.Game) (agent.Agent, error) {
			a, err := standard.New(ctx, agent.AgentInit{PlayerID: j.seat})
			if err != nil {
				return nil, err
			}
			return alteredAngle{a.(*agent.HeuristicV2Agent)}, nil
		}
		r := playGame(ctx, altered, job{tester: specTester, seed: 1_000_000, seat: 0})
		if r.Status != statusFailed || !strings.Contains(r.Message, "move-decode check") || r.FailSeat == nil || *r.FailSeat != r.Seat {
			t.Fatalf("record %+v, want a game failed by the move-decode check in the tested seat", r)
		}
	})

	t.Run("refuses a tester with only margin changed", func(t *testing.T) {
		// Same bot, same settings, but a different margin, so the spec
		// can't match agent.HeuristicV2Default.
		changed := strings.Replace(agent.HeuristicV2Default, "margin=0.1", "margin=0.2", 1)
		if changed == agent.HeuristicV2Default {
			t.Fatalf("%q has no margin=0.1 to change; update this test", agent.HeuristicV2Default)
		}
		tester, err := agent.ParseFactory(changed)
		if err != nil {
			t.Fatal(err)
		}
		err = checkMoveDecodeAllowed(tester)
		if err == nil || !strings.Contains(err.Error(), "needs the tester") {
			t.Fatalf("checkMoveDecodeAllowed(%q) = %v, want refused", changed, err)
		}
	})
}

// caseCounter is the standard heuristic-v2 bot, unchanged, plus a hook that
// sees each of its turns. Embedding the bot keeps its LastChoices and
// AimStats methods, so playGame checks and counts it as it would the bot
// itself.
type caseCounter struct {
	*agent.HeuristicV2Agent
	// count receives the board the bot decided on, its choices and its
	// launches, once per turn.
	count func(view agent.View, choices []agent.LaunchChoice, actions []game.Action)
}

func (c caseCounter) Decide(ctx context.Context, request agent.TurnRequest) (agent.Decision, error) {
	decision, err := c.HeuristicV2Agent.Decide(ctx, request)
	if err == nil {
		c.count(request.View, c.LastChoices(), decision.Actions)
	}
	return decision, err
}

// garrison is how many ships body id holds on view's board, or 0 if no such
// body exists. Planets and comets share one ID space.
func garrison(view agent.View, id int) int {
	for _, p := range view.Planets {
		if p.ID == id {
			return p.Ships
		}
	}
	for _, c := range view.Comets {
		if c.ID == id {
			return c.Ships
		}
	}
	return 0
}

// movingTarget reports whether body id moves between turns: a comet, or a
// planet on an orbit. Aiming at one means aiming where it will be, not
// where it is.
func movingTarget(view agent.View, id int) bool {
	for _, p := range view.Planets {
		if p.ID == id {
			return p.Orbit != nil
		}
	}
	for _, c := range view.Comets {
		if c.ID == id {
			return true
		}
	}
	return false
}
