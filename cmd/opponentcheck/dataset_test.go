package main

import (
	"context"
	"testing"

	"orrery/agent"
	"orrery/game"
)

// TestDatasetEligibility checks which turns the dataset may save: those on
// which the tested seat could launch something. It first tries canLaunch on
// small boards, then plays a real game to check that exactly the other
// turns, the forced holds, are counted.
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

	t.Run("forced holds are counted", func(t *testing.T) {
		// holdCounter never launches, so all its turns are holds. It counts
		// both kinds itself, from the ships it sees at home each turn, and
		// playGame's count must agree.
		var chosen, forced int
		config := testConfig(t)
		config.dataset = true
		config.newTester = func(context.Context, job, *game.Game) (agent.Agent, error) {
			return holdCounter{chosen: &chosen, forced: &forced}, nil
		}
		record := playGame(context.Background(), config, job{tester: "idle", seed: 1_000_000, seat: 0})
		if record.Status != statusCompleted {
			t.Fatalf("game %s: %s", record.Status, record.Message)
		}
		// Without both kinds of hold, the count below would prove nothing.
		if chosen == 0 || forced == 0 {
			t.Fatalf("%d chosen and %d forced holds; this test needs some of each", chosen, forced)
		}
		if record.forcedHolds != forced {
			t.Fatalf("forcedHolds = %d, want %d", record.forcedHolds, forced)
		}
	})
}

// holdCounter is a tester that always holds. Each turn it adds 1 to chosen
// if it has any ships at home, and to forced if it has none.
type holdCounter struct {
	chosen, forced *int
}

func (holdCounter) ID() string { return "hold-counter" }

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
		*h.chosen++
	} else {
		*h.forced++
	}
	return agent.Decision{}, nil
}
