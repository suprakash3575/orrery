package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"

	"orrery/game"
	"orrery/textplay"
)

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

// turnExample is one turn of the tested bot, remembered as a training
// example. The seed and seat are the same for a whole game, so they are in
// the game's record instead.
type turnExample struct {
	// turn counts the turns already played, so a game's first turn is 0.
	turn int
	// board is what the bot saw when it chose its move, written as text by
	// textplay.RenderBoard.
	board string
	// move is what the bot did on that board, as text, such as "3>7 11" or
	// "hold". It is the text that passed checkMoveDecode.
	move string
}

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

// pickTurns chooses which of a game's remembered turns to save: at most
// count of them, spread from early in the game to late. A count of 0 means
// no limit.
//
// It cuts the turns into count groups of neighbours, as equal in size as
// possible, and saves one turn from each: the one with the lowest turnHash.
// For example, five turns and a count of 2:
//
//	positions  0  1 | 2  3  4
//	turns     35 36 | 37 38 39
//
// The hash stands in for a random choice. It looks random, but the same
// game always picks the same turns, so a dataset can be rebuilt exactly.
func pickTurns(examples []turnExample, count int, seed int64, seat int) []turnExample {
	n := len(examples)
	if count == 0 || n <= count {
		return examples
	}
	// A new slice, not a part of examples, so that the boards that weren't
	// picked can be freed from memory.
	picked := make([]turnExample, 0, count)
	for i := range count {
		// Group i stops just before the next group starts, so every turn is
		// in exactly one group. No group is empty, because there are more
		// turns than groups.
		group := examples[i*n/count : (i+1)*n/count]
		best := group[0]
		bestHash := turnHash(seed, seat, best.turn)
		for _, e := range group[1:] {
			hash := turnHash(seed, seat, e.turn)
			// Strictly lower, so that of two equal hashes the earlier turn
			// is kept.
			if bytes.Compare(hash[:], bestHash[:]) < 0 {
				best, bestHash = e, hash
			}
		}
		picked = append(picked, best)
	}
	return picked
}

// turnHash is the SHA-256 of the text "seed/seat/turn" in decimal, such as
// "12/0/35". The text is part of how a dataset is rebuilt: changing it
// would pick different turns.
func turnHash(seed int64, seat, turn int) [sha256.Size]byte {
	return sha256.Sum256(fmt.Appendf(nil, "%d/%d/%d", seed, seat, turn))
}

// exampleLine is one training example as written to the dataset file, one
// JSON object per line. The fields are written in this order.
type exampleLine struct {
	Seed int64 `json:"seed"`
	Seat int   `json:"seat"`
	Turn int   `json:"turn"`
	// Lineup is who the bot played against, in canonical form: one agent
	// spec, or three joined by "|".
	Lineup string `json:"lineup"`
	// Format names the version of the board text (textplay.BoardFormat).
	Format string `json:"format"`
	Board  string `json:"board"`
	Move   string `json:"move"`
}

// datasetWriter writes the turns picked from each game to the dataset file.
// Only one goroutine may use it.
type datasetWriter struct {
	w io.Writer
	// lineup is the same for every game of a run (see exampleLine).
	lineup string
	// picked is how many turns the games have handed over so far. It is
	// counted from the games and not from the file, so comparing the two
	// shows whether any line went missing.
	picked int
}

// writeGame writes one line per turn picked from the game, in one write, so
// a crash loses at most the game being written. A game that handed over no
// turns, such as a failed one, writes nothing.
func (d *datasetWriter) writeGame(r gameRecord) error {
	if len(r.examples) == 0 {
		return nil
	}
	d.picked += len(r.examples)
	var lines bytes.Buffer
	encoder := json.NewEncoder(&lines)
	// By default Go's JSON writes ">" as a code: a backslash, then u003e.
	// It means the same, but makes moves hard for a person to read.
	encoder.SetEscapeHTML(false)
	for _, e := range r.examples {
		// Encode ends each object with a newline.
		err := encoder.Encode(exampleLine{
			Seed: r.Seed, Seat: r.Seat, Turn: e.turn,
			Lineup: d.lineup, Format: textplay.BoardFormat, Board: e.board, Move: e.move,
		})
		if err != nil {
			return err
		}
	}
	_, err := d.w.Write(lines.Bytes())
	return err
}
