package main

import "orrery/game"

// The dataset (-dataset) saves some of the tested bot's turns as training
// examples: the board as text, and the bot's move as text. A model trained
// on them learns to make the same moves.
//
// A turn is worth saving only if the bot had something to decide. Holding
// (launching nothing) comes in two kinds:
//
//   - A chosen hold: the bot has ships at home and keeps them there, say to
//     defend. That is a decision, so the turn can be saved.
//   - A forced hold: the bot has no ships at home, so holding is all it can
//     do. That teaches nothing, so the turn is skipped and counted.

// canLaunch reports whether seat could launch anything from this board: it
// owns at least one planet or comet with at least one ship. Fleets already
// in flight don't count, because they can't launch again.
//
// Call it before the turn advances. Launches are the first thing a turn
// does with ships, so the counts on the board now are what the bot can send.
//
// It must be asked again every turn. A seat with only fleets left can't
// launch now, but can once one of them captures a planet.
func canLaunch(g *game.Game, seat int) bool {
	for _, p := range g.Planets {
		if p.OwnerID == seat && p.Ships > 0 {
			return true
		}
	}
	for _, c := range g.Comets {
		if c.OwnerID == seat && c.Ships > 0 {
			return true
		}
	}
	return false
}
