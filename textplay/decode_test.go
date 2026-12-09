package textplay

import (
	"testing"

	"orrery/game"
	"orrery/scenario"
)

// decodeSeed picks the generated four-player map every Decode test starts
// from. Each test builds its own copy, so a change one test makes to the
// board can't leak into another.
const decodeSeed = 3

// TestDecodeAimsLikeLeadAim checks that a launch at a moving target decodes
// into one action with exactly LeadAim's angle, for the ship count asked
// for, and that the engine accepts it.
func TestDecodeAimsLikeLeadAim(t *testing.T) {
	g := newBoard(t)
	home := homeOf(t, g, 0)
	// Half the garrison, not all of it, so the test also shows Decode sends
	// the count asked for. Fleet speed depends on the count, so LeadAim's
	// angle does too.
	ships := home.Ships / 2
	target := movingTarget(t, g, home.ID, ships)

	actions, err := Decode(g, 0, Move{{Source: home.ID, Target: target, Ships: ships}})
	if err != nil {
		t.Fatal(err)
	}
	aim, _ := g.LeadAim(home.ID, target, ships)
	want := game.Action{PlayerID: 0, PlanetID: home.ID, Ships: ships, Angle: aim.Angle}
	// == on the angle is on purpose: the decoder must give LeadAim's exact
	// float, not one that is merely close.
	if len(actions) != 1 || actions[0] != want {
		t.Fatalf("actions = %+v, want [%+v]", actions, want)
	}
	if err := g.AdvanceTurn(actions); err != nil {
		t.Fatalf("engine rejected the decoded action: %v", err)
	}
}

// TestDecodeRejects checks that each kind of bad launch is an error and
// gives no actions at all, even when a valid launch came before it.
func TestDecodeRejects(t *testing.T) {
	tests := []struct {
		name string
		// move builds the move on a fresh board. It may change the board
		// first, to set up the case.
		move func(t *testing.T, g *game.Game) Move
	}{
		{
			name: "not the owner",
			move: func(t *testing.T, g *game.Game) Move {
				return Move{{Source: homeOf(t, g, 1).ID, Target: homeOf(t, g, 0).ID, Ships: 1}}
			},
		},
		{
			name: "unknown target",
			move: func(t *testing.T, g *game.Game) Move {
				return Move{{Source: homeOf(t, g, 0).ID, Target: 9_999, Ships: 1}}
			},
		},
		{
			// With nothing moving, the opposite home sits straight behind
			// the sun. The one heading LeadAim tries runs into the sun, so it
			// finds no aim.
			name: "no way to aim",
			move: func(t *testing.T, g *game.Game) Move {
				g.Config.OrbitsEnabled = false
				for i := range g.Planets {
					g.Planets[i].Orbit = nil
				}
				home := homeOf(t, g, 0)
				target := farthestHome(t, g, home)
				if _, ok := g.LeadAim(home.ID, target, 1); ok {
					t.Fatal("fixture: LeadAim found an aim, so the case can't test its failure")
				}
				return Move{{Source: home.ID, Target: target, Ships: 1}}
			},
		},
		{
			// The first launch is valid. Only the second asks for more
			// ships than its source holds.
			name: "second launch overspends",
			move: func(t *testing.T, g *game.Game) Move {
				home := homeOf(t, g, 0)
				second := neutralPlanet(t, g)
				second.OwnerID, second.Ships = 0, 5
				return Move{
					{Source: home.ID, Target: movingTarget(t, g, home.ID, 1), Ships: 1},
					{Source: second.ID, Target: home.ID, Ships: 6},
				}
			},
		},
		{
			name: "same source twice",
			move: func(t *testing.T, g *game.Game) Move {
				home := homeOf(t, g, 0)
				target := movingTarget(t, g, home.ID, 1)
				return Move{
					{Source: home.ID, Target: target, Ships: 1},
					{Source: home.ID, Target: target, Ships: 1},
				}
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newBoard(t)
			actions, err := Decode(g, 0, tt.move(t, g))
			if err == nil || actions != nil {
				t.Fatalf("Decode = %+v, %v; want no actions and an error", actions, err)
			}
			// Shown with -v, to check by eye that each case fails for the
			// reason its name gives.
			t.Log(err)
		})
	}
}

// newBoard builds the starting board of the generated map decodeSeed.
func newBoard(t *testing.T) *game.Game {
	t.Helper()
	g, err := scenario.GeneratorV2{FourPlayer: true}.New(decodeSeed)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

// homeOf returns the planet player owns. At turn 0 of a generated map that
// is the player's only planet, its home.
func homeOf(t *testing.T, g *game.Game, player int) *game.Planet {
	t.Helper()
	for i := range g.Planets {
		if g.Planets[i].OwnerID == player {
			return &g.Planets[i]
		}
	}
	t.Fatalf("player %d owns no planet", player)
	return nil
}

// movingTarget returns the first orbiting planet, in the board's order, that
// LeadAim can hit from source with this many ships. It must orbit: aiming at
// a planet that stands still is the same as aiming straight at it, so it
// wouldn't show that Decode leads its target.
func movingTarget(t *testing.T, g *game.Game, source, ships int) int {
	t.Helper()
	for _, p := range g.Planets {
		if p.Orbit == nil || p.ID == source {
			continue
		}
		if _, ok := g.LeadAim(source, p.ID, ships); ok {
			return p.ID
		}
	}
	t.Fatal("fixture: LeadAim can't hit any orbiting planet")
	return 0
}

// farthestHome returns the other player's home farthest from home. On a
// generated map that is the opposite home, mirrored through the sun.
func farthestHome(t *testing.T, g *game.Game, home *game.Planet) int {
	t.Helper()
	best, bestDistance := 0, -1.0
	for _, p := range g.Planets {
		if p.OwnerID == game.NeutralPlayer || p.ID == home.ID {
			continue
		}
		if d := p.Position.Distance(home.Position); d > bestDistance {
			best, bestDistance = p.ID, d
		}
	}
	if bestDistance < 0 {
		t.Fatal("fixture: no other player's home")
	}
	return best
}

// neutralPlanet returns the first planet no player owns.
func neutralPlanet(t *testing.T, g *game.Game) *game.Planet {
	t.Helper()
	for i := range g.Planets {
		if g.Planets[i].OwnerID == game.NeutralPlayer {
			return &g.Planets[i]
		}
	}
	t.Fatal("fixture: no neutral planet")
	return nil
}
