package textplay

import (
	"fmt"
	"strconv"
	"strings"

	"orrery/agent"
	"orrery/game"
	"orrery/mlenv"
)

// BoardFormat names the board text RenderBoard writes. It is recorded in
// every dataset example. Any change to the text, even to one number's
// rounding, needs a new name, so examples written in two formats are never
// mixed by mistake.
const BoardFormat = "board-text-v1"

// roleNames are the owner names the board text uses, one per mlenv.Role.
// Players are named by where they sit relative to the reader, not by player
// number, so the same situation reads the same from every seat.
var roleNames = [...]string{
	mlenv.RoleMe:       "me",
	mlenv.RoleCW:       "cw",  // the seat a quarter-turn clockwise
	mlenv.RoleOpposite: "opp", // the seat across the sun
	mlenv.RoleCCW:      "ccw", // the seat a quarter-turn counter-clockwise
}

// RenderBoard writes the board as frame's player sees it, in BoardFormat.
// For example:
//
//	turn 37/500
//	orbit-rate 0.03712
//	planets
//	3 me 42 p3 (512.4,301.0) orbit
//	7 neutral 11 p1 (220.0,410.5)
//	comets
//	21 neutral 6 (100.0,40.0) v(2.8,-2.9) leaves-in 12
//	fleets
//	opp 25 (300.0,300.0) v(1.0,4.2)
//
// The planet line "3 me 42 p3 (512.4,301.0) orbit" reads: body 3, owned by
// me, 42 ships, makes 3 ships a turn, at (512.4, 301.0), and orbits the sun.
// The three section headers are always written, even with nothing under
// them, so every board has the same shape.
//
// The board is turned so every seat sees it the same way round: frame turns
// it about the sun until the reader's starting home sits where seat 0's
// home does. Positions and velocities are turned first, then rounded.
//
// Bodies keep their engine IDs, though, because a move names bodies by ID
// and Decode looks them up on the real, unturned board.
//
// frame must be the one mlenv.NewSeatFrame built for this game at turn 0.
// Roles describe where players started, so a frame built later could swap
// them. RenderBoard can't check that the frame belongs to the same game as
// view; that is the caller's job.
//
// It returns an error only for a board a real game can't produce: an owner
// with no seat in frame, or a comet with no current point on its path.
func RenderBoard(view agent.View, frame mlenv.SeatFrame) (string, error) {
	var b strings.Builder

	// The header. view.Turn counts turns already played, so the first
	// board of a game says "turn 0/500".
	fmt.Fprintf(&b, "turn %d/%d\n", view.Turn, view.Config.MaxTurns)
	// One shared rate for the whole board: every orbiting planet turns by
	// this many radians each turn, in the same direction. A planet's orbit
	// radius is its distance from the sun, so it isn't written.
	fmt.Fprintf(&b, "orbit-rate %s\n", formatRate(view.Config.AngularVelocity))

	// agent.NewView sorts planets, comets and fleets by ID, so the same
	// board always gives the same lines in the same order.
	b.WriteString("planets\n")
	for _, p := range view.Planets {
		owner, err := ownerName(frame, p.OwnerID)
		if err != nil {
			return "", fmt.Errorf("render board: planet %d: %w", p.ID, err)
		}
		fmt.Fprintf(&b, "%d %s %d p%d %s", p.ID, owner, p.Ships, p.Production, formatPoint(frame.Position(p.Position)))
		if p.Orbit != nil {
			b.WriteString(" orbit")
		}
		b.WriteString("\n")
	}

	b.WriteString("comets\n")
	for _, c := range view.Comets {
		owner, err := ownerName(frame, c.OwnerID)
		if err != nil {
			return "", fmt.Errorf("render board: comet %d: %w", c.ID, err)
		}
		// The engine removes a comet as soon as it steps past its last
		// point, so a comet on the board always has a current point.
		if c.PathIndex < 0 || c.PathIndex >= len(c.Path) {
			return "", fmt.Errorf("render board: comet %d has path index %d outside its %d points", c.ID, c.PathIndex, len(c.Path))
		}
		// A comet's velocity is its next step along its path. On the last
		// point there is no next step: the comet stays still this turn and
		// then leaves, so its velocity is zero.
		var velocity game.Vec2
		if next := c.PathIndex + 1; next < len(c.Path) {
			velocity = c.Path[next].Sub(c.Path[c.PathIndex])
		}
		// leaves-in counts the current point too, so a comet on its last
		// point shows "leaves-in 1": it is here for this turn only.
		leavesIn := len(c.Path) - c.PathIndex
		fmt.Fprintf(&b, "%d %s %d %s %s leaves-in %d\n",
			c.ID, owner, c.Ships, formatPoint(frame.Position(c.Position)), formatVelocity(frame.Vector(velocity)), leavesIn)
	}

	// Fleets show no ID and no target: a move can't name a fleet, and the
	// engine doesn't give fleets a target. Their velocity shows where they
	// are going.
	b.WriteString("fleets\n")
	for _, f := range view.Fleets {
		owner, err := ownerName(frame, f.OwnerID)
		if err != nil {
			return "", fmt.Errorf("render board: fleet %d: %w", f.ID, err)
		}
		fmt.Fprintf(&b, "%s %d %s %s\n", owner, f.Ships, formatPoint(frame.Position(f.Position)), formatVelocity(frame.Vector(f.Velocity)))
	}

	// Drop the last newline, as FormatMove does, so the board text ends on
	// its last line.
	return strings.TrimSuffix(b.String(), "\n"), nil
}

// ownerName returns the board text's name for player: "neutral", or the
// player's role from frame.
func ownerName(frame mlenv.SeatFrame, player int) (string, error) {
	if player == game.NeutralPlayer {
		return "neutral", nil
	}
	role, ok := frame.RoleOf(player)
	if !ok {
		return "", fmt.Errorf("owner %d has no seat in the frame", player)
	}
	return roleNames[role], nil
}

// formatPoint writes a position as "(x,y)", each with one decimal place.
func formatPoint(p game.Vec2) string {
	return "(" + formatOneDecimal(p.X) + "," + formatOneDecimal(p.Y) + ")"
}

// formatVelocity writes a velocity as "v(x,y)", each with one decimal place.
func formatVelocity(v game.Vec2) string {
	return "v(" + formatOneDecimal(v.X) + "," + formatOneDecimal(v.Y) + ")"
}

// formatOneDecimal writes x rounded to one decimal place, for example 3.14
// as "3.1".
//
// A small negative number such as -0.04 rounds to "-0.0". The model would
// read that as a different number from "0.0", though they are the same, so
// it is written as "0.0". Turning the board makes this common: a quarter-turn
// can make a coordinate that was exactly 0 into -0.
func formatOneDecimal(x float64) string {
	s := strconv.FormatFloat(x, 'f', 1, 64)
	if s == "-0.0" {
		return "0.0"
	}
	return s
}

// formatRate writes the orbit rate to 4 significant digits, for example
// 0.0371234 as "0.03712", and a rate of zero (orbits off) as "0".
//
// Nothing rebuilds the board from this text (Decode aims on the live board),
// so the model only needs the rate precise enough to read. Rates are
// between game.MinOrbitRate and game.MaxOrbitRate, or zero, so the text
// never switches to exponent form such as "3.712e-02".
func formatRate(x float64) string {
	s := strconv.FormatFloat(x, 'g', 4, 64)
	if s == "-0" {
		return "0"
	}
	return s
}
