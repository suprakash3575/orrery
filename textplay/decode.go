package textplay

import (
	"errors"
	"fmt"

	"orrery/game"
)

// Decode turns a move into the engine actions that carry it out for player.
//
// A move only says where to send how many ships. The engine also needs a
// direction to fly in. Decode works it out with g.LeadAim, the same lead
// aiming standard heuristic-v2 uses. So a move copied from heuristic-v2's
// choice decodes into the launch heuristic-v2 actually made.
//
// Each launch goes through these stages, in order:
//
//	check the source: player owns it, and launches from it only once
//	  → check the target: a body in the game, not the source itself
//	  → check the ship count: at least 1, at most what the source holds
//	  → aim with LeadAim
//	  → collect the action
//
// The ship count is checked before aiming, so a launch that asks for too
// many ships is always an error, even when its target is easy to hit.
//
// If any launch fails a check, Decode returns no actions at all, not the
// ones decoded before the failure. The caller then rejects the whole move,
// and can never submit half a turn by mistake. A hold (an empty move)
// decodes to no actions and no error.
//
// Decode uses the live board, g, and never the turned board the model reads.
// Launches name bodies by the engine's own IDs, and the returned angles are
// in the engine's directions, so the actions go straight to the engine.
//
// Decode only reads g: LeadAim simulates on a copy of its own, and only
// Game.AdvanceTurn applies the returned actions.
func Decode(g *game.Game, player int, m Move) ([]game.Action, error) {
	if g == nil {
		return nil, errors.New("decode move: nil game")
	}
	// Neutral planets are "owned" by NeutralPlayer, so without this check
	// the owner check below would let the neutral side launch from them.
	if player == game.NeutralPlayer {
		return nil, errors.New("decode move: the neutral side can't launch")
	}

	// launched records each source already used in this move. ParseMove
	// already rejects a repeated source, but a Move can also be built in
	// code. Two launches from one source would each be checked against the
	// whole garrison, and together could ask for more ships than it holds.
	// The map is only looked up by key, never iterated, so it can't change
	// the order of the actions.
	launched := make(map[int]bool, len(m))
	actions := make([]game.Action, 0, len(m))

	for _, l := range m {
		// fail adds which launch went wrong to the reason, written the way
		// FormatMove writes it, for example `decode move "3>7 11": ...`.
		fail := func(reason string, args ...any) error {
			return fmt.Errorf("decode move %q: %s", fmt.Sprintf("%d>%d %d", l.Source, l.Target, l.Ships), fmt.Sprintf(reason, args...))
		}

		// Stage 1: the source.
		source, ok := findBody(g, l.Source)
		if !ok {
			return nil, fail("source %d is not in the game", l.Source)
		}
		if source.OwnerID != player {
			return nil, fail("source %d belongs to player %d, not player %d", l.Source, source.OwnerID, player)
		}
		if launched[l.Source] {
			return nil, fail("source %d launches twice; send its ships in one launch", l.Source)
		}
		launched[l.Source] = true

		// Stage 2: the target.
		if _, ok := findBody(g, l.Target); !ok {
			return nil, fail("target %d is not in the game", l.Target)
		}
		if l.Target == l.Source {
			return nil, fail("source and target are both %d; a planet can't launch at itself", l.Source)
		}

		// Stage 3: the ship count. Launches happen before production in a
		// turn, so the garrison now is exactly what can leave.
		if l.Ships < 1 || l.Ships > source.Ships {
			return nil, fail("asks for %d ships, but source %d holds %d", l.Ships, l.Source, source.Ships)
		}

		// Stage 4: aim. There is no fallback to aiming straight at the
		// target. Standard heuristic-v2 skips a target LeadAim can't hit,
		// so a move copied from it never needs one, and a model's move
		// that does is treated as invalid.
		aim, ok := g.LeadAim(l.Source, l.Target, l.Ships)
		if !ok {
			return nil, fail("LeadAim finds no way to hit target %d with %d ships", l.Target, l.Ships)
		}

		// Stage 5: collect, in the move's own order.
		actions = append(actions, game.Action{
			PlayerID: player,
			PlanetID: l.Source,
			Ships:    l.Ships,
			Angle:    aim.Angle,
		})
	}
	return actions, nil
}

// body is the part of a planet or comet that Decode checks.
type body struct {
	OwnerID int // the player who owns it, or game.NeutralPlayer
	Ships   int // its garrison right now
}

// findBody looks up a planet or comet by its engine ID. Planets and comets
// share one ID space, and either can launch or be a target.
func findBody(g *game.Game, id int) (body, bool) {
	for _, p := range g.Planets {
		if p.ID == id {
			return body{OwnerID: p.OwnerID, Ships: p.Ships}, true
		}
	}
	for _, c := range g.Comets {
		if c.ID == id {
			return body{OwnerID: c.OwnerID, Ships: c.Ships}, true
		}
	}
	return body{}, false
}
