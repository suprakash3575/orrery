package main

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"

	"orrery/agent"
	"orrery/game"
	"orrery/textplay"
)

// TestDatasetEligibility checks which turns the dataset may save: those on
// which the tested seat could launch something. It first tries canLaunch on
// small boards. Then it plays a real game, to check that those turns are
// remembered and the others, the forced holds, are only counted. Last, it
// checks that a game that fails partway hands over nothing.
func TestDatasetEligibility(t *testing.T) {
	const seat = 2

	// Every board also holds other players' ships, which seat can't launch.
	others := []game.Planet{
		{ID: 1, OwnerID: 0, Ships: 50},
		{ID: 2, OwnerID: game.NeutralPlayer, Ships: 50},
	}
	tests := []struct {
		name    string
		planets []game.Planet
		comets  []game.Comet
		fleets  []game.Fleet
		want    bool
	}{
		{name: "planet with ships", planets: []game.Planet{{ID: 3, OwnerID: seat, Ships: 1}}, want: true},
		{name: "comet with ships", comets: []game.Comet{{ID: 3, OwnerID: seat, Ships: 1}}, want: true},
		{name: "planet with no ships", planets: []game.Planet{{ID: 3, OwnerID: seat, Ships: 0}}, want: false},
		{name: "only fleets in flight", fleets: []game.Fleet{{ID: 3, OwnerID: seat, Ships: 40}}, want: false},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			g := &game.Game{Planets: append(test.planets, others...), Comets: test.comets, Fleets: test.fleets}
			if got := canLaunch(g, seat); got != test.want {
				t.Fatalf("canLaunch = %v, want %v", got, test.want)
			}
		})
	}

	t.Run("a real game", func(t *testing.T) {
		// holdCounter never launches, so all its turns are holds. It tells
		// the two kinds apart itself, from the ships it sees at home each
		// turn, and playGame must agree.
		var chosen []int
		var forced int
		config := testConfig(t)
		config.checkMoveDecode = true
		config.dataset = true
		config.newTester = func(context.Context, job, *game.Game) (agent.Agent, error) {
			return holdCounter{chosen: &chosen, forced: &forced}, nil
		}
		record := playGame(context.Background(), config, job{tester: "idle", seed: 1_000_000, seat: 0})
		if record.Status != statusCompleted {
			t.Fatalf("game %s: %s", record.Status, record.Message)
		}
		// Without both kinds of hold, the checks below would prove nothing.
		if len(chosen) == 0 || forced == 0 {
			t.Fatalf("%d chosen and %d forced holds; this test needs some of each", len(chosen), forced)
		}
		if record.forcedHolds != forced {
			t.Errorf("forcedHolds = %d, want %d", record.forcedHolds, forced)
		}
		// Exactly the chosen holds are remembered, in order.
		var turns []int
		for _, e := range record.examples {
			turns = append(turns, e.turn)
			// The board's first line gives its turn. Drawing it after the
			// turn advanced would show the next turn instead.
			if want := fmt.Sprintf("turn %d/", e.turn); !strings.HasPrefix(e.board, want) {
				t.Errorf("turn %d: board starts %.12q, want %q", e.turn, e.board, want)
			}
			if e.move != textplay.HoldText {
				t.Errorf("turn %d: move = %q, want %q", e.turn, e.move, textplay.HoldText)
			}
		}
		if !slices.Equal(turns, chosen) {
			t.Errorf("remembered turns %v, want %v", turns, chosen)
		}
	})

	t.Run("a failed game", func(t *testing.T) {
		// The tester plays a few turns before failing, and none of them may
		// reach the dataset.
		config := testConfig(t)
		config.dataset = true
		config.newTester = func(context.Context, job, *game.Game) (agent.Agent, error) {
			return failOnTurn{turn: 3}, nil
		}
		record := playGame(context.Background(), config, job{tester: "idle", seed: 1_000_000, seat: 0})
		if record.Status != statusFailed || record.FailTurn != 3 {
			t.Fatalf("game %s on turn %d, want it failed on turn 3", record.Status, record.FailTurn)
		}
		if len(record.examples) != 0 {
			t.Fatalf("a failed game handed over %d turns, want none", len(record.examples))
		}
	})
}

// TestDatasetTurnChoice checks which of a game's turns are saved. It first
// tries pickTurns on made-up turns, then plays real games to check that
// playGame uses it.
func TestDatasetTurnChoice(t *testing.T) {
	// remembered returns n made-up examples, on consecutive turns from
	// first. Only the turn numbers matter to pickTurns.
	remembered := func(first, n int) []turnExample {
		examples := make([]turnExample, n)
		for i := range examples {
			examples[i].turn = first + i
		}
		return examples
	}
	turnsOf := func(examples []turnExample) []int {
		turns := make([]int, len(examples))
		for i, e := range examples {
			turns[i] = e.turn
		}
		return turns
	}

	t.Run("keeps every turn", func(t *testing.T) {
		want := turnsOf(remembered(0, 45))
		// No limit, exactly as many turns as the limit, and fewer.
		for _, count := range []int{0, 45, 60} {
			if got := turnsOf(pickTurns(remembered(0, 45), count, 12, 0)); !slices.Equal(got, want) {
				t.Errorf("count %d: picked turns %v, want all 45", count, got)
			}
		}
	})

	t.Run("one turn from each group", func(t *testing.T) {
		const n, count = 45, 20
		picked := turnsOf(pickTurns(remembered(0, n), count, 12, 0))
		if len(picked) != count {
			t.Fatalf("picked %d turns, want %d", len(picked), count)
		}
		// The turns start at 0, so a turn's number is also its position.
		for i, turn := range picked {
			if start, stop := i*n/count, (i+1)*n/count; turn < start || turn >= stop {
				t.Errorf("group %d: picked turn %d, want one from %d up to but not including %d", i, turn, start, stop)
			}
		}
	})

	t.Run("exact turns", func(t *testing.T) {
		// The groups are turns 35-36 and 37-39. The hashes below come from
		// shasum, not from this package, so a mistake in turnHash, such as
		// swapping seed and seat, can't hide:
		//
		//	printf '12/0/35' | shasum -a 256
		//
		//	12/0/35  801d9efc...  lowest of its group
		//	12/0/36  d8e8ce37...
		//	12/0/37  30f29a85...  lowest of its group
		//	12/0/38  85020451...
		//	12/0/39  b1e23d8d...
		got := turnsOf(pickTurns(remembered(35, 5), 2, 12, 0))
		if want := []int{35, 37}; !slices.Equal(got, want) {
			t.Fatalf("picked turns %v, want %v", got, want)
		}
	})

	// The idle bot holds with ships at home for far more than three turns,
	// so only the settings decide how many are saved. A limit of 0 is
	// covered by TestDatasetEligibility.
	games := []struct {
		name    string
		dataset bool
		turns   int
		want    int
	}{
		{name: "game without a dataset", dataset: false, turns: 0, want: 0},
		{name: "game with a limit of three", dataset: true, turns: 3, want: 3},
	}
	for _, test := range games {
		t.Run(test.name, func(t *testing.T) {
			config := testConfig(t)
			config.dataset, config.datasetTurns = test.dataset, test.turns
			record := playGame(context.Background(), config, job{tester: "idle", seed: 1_000_000, seat: 0})
			if record.Status != statusCompleted {
				t.Fatalf("game %s: %s", record.Status, record.Message)
			}
			if got := len(record.examples); got != test.want {
				t.Fatalf("the game handed over %d turns, want %d", got, test.want)
			}
		})
	}
}

// holdCounter is a tester that always holds. Each turn, it adds the turn to
// chosen if it has any ships at home, and adds 1 to forced if it has none.
type holdCounter struct {
	chosen *[]int
	forced *int
}

func (holdCounter) ID() string { return "hold-counter" }

// LastChoices lets the move-decode check run: no launches, so no choices.
func (holdCounter) LastChoices() []agent.LaunchChoice { return nil }

func (h holdCounter) Decide(_ context.Context, request agent.TurnRequest) (agent.Decision, error) {
	ships := 0
	for _, p := range request.View.Planets {
		if p.OwnerID == request.PlayerID {
			ships += p.Ships
		}
	}
	for _, c := range request.View.Comets {
		if c.OwnerID == request.PlayerID {
			ships += c.Ships
		}
	}
	if ships > 0 {
		*h.chosen = append(*h.chosen, request.View.Turn)
	} else {
		*h.forced++
	}
	return agent.Decision{}, nil
}
