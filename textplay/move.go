// Package textplay writes Orrery moves and boards as plain text, and reads
// moves back, so a language model can play the game.
//
// A language model reads and writes text, not numbers in fixed slots. This
// package defines that text: how a move is written (this file) and how it is
// turned back into engine actions. The dataset builder and the model's player
// must both use this package, so a move means exactly the same thing in
// training as it does in play.
//
// Like mlenv, it sits outside package game: the engine stays the authority on
// the rules, and this package only re-expresses what the engine gives it.
package textplay

import (
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// HoldText is the whole text of a move with no launches. An empty string is
// not a valid move: the model must say "hold" on purpose, so that a model
// that writes nothing at all is counted as an invalid move, not a hold.
const HoldText = "hold"

// Launch is one order to send ships from one body to another.
//
// Source and Target are the engine's own body IDs (the IDs game.Game uses),
// never positions in some other list. That keeps a launch meaningful on the
// real board, whichever way the board text was turned for the model.
type Launch struct {
	Source int // body the ships leave from; the player must own it
	Target int // body the ships are aimed at; a planet or a comet
	Ships  int // how many ships to send; at least 1
}

// Move is everything one player does in one turn: zero or more launches.
// An empty (or nil) Move means hold, written as HoldText.
type Move []Launch

// FormatMove writes a move as text, one launch per line, in the form
// "source>target ships". For example, sending 11 ships from body 3 to body 7
// and 5 ships from body 9 to body 2 is written:
//
//	3>7 11
//	9>2 5
//
// Lines are joined by "\n" with no newline after the last one, and a move
// with no launches is written as HoldText.
//
// The launches are sorted by source first (on a copy, so m is not changed).
// Sorting gives every move exactly one way to be written, so the model never
// sees two different texts for the same move.
//
// FormatMove does not check the move. Text made from a move with a repeated
// source, a ship count below 1, or a source that is also its target will be
// rejected by ParseMove, so callers building a dataset must not pass such
// moves.
func FormatMove(m Move) string {
	if len(m) == 0 {
		return HoldText
	}

	// SortStableFunc keeps launches with the same source in their original
	// order, so even a bad move always formats the same way.
	sorted := slices.Clone(m)
	slices.SortStableFunc(sorted, func(a, b Launch) int {
		return a.Source - b.Source
	})

	lines := make([]string, len(sorted))
	for i, l := range sorted {
		lines[i] = fmt.Sprintf("%d>%d %d", l.Source, l.Target, l.Ships)
	}
	return strings.Join(lines, "\n")
}

// ParseMove reads text written in FormatMove's form back into a move.
//
// It is strict: only text that FormatMove could have written is accepted.
// Anything else is an error, including:
//   - an empty text, or a blank line
//   - extra spaces anywhere, or a newline after the last line
//   - a number with a sign ("+3", "-3") or a leading zero ("07")
//   - a ship count of zero
//   - a launch whose source and target are the same body ("3>3 5")
//   - the same source twice
//   - launches not sorted by source
//
// The model's player counts every error as an invalid move. Being strict
// means each move has exactly one valid text, so a model can't get credit
// for a sloppy answer that happens to parse.
//
// ParseMove only checks the text. Whether the player owns the source, and
// whether the target exists, needs the board: Decode checks those.
func ParseMove(text string) (Move, error) {
	if text == HoldText {
		return Move{}, nil
	}
	if text == "" {
		return nil, errors.New("empty move: a move with no launches must be written as " + strconv.Quote(HoldText))
	}

	lines := strings.Split(text, "\n")
	move := make(Move, 0, len(lines))
	for i, line := range lines {
		lineNumber := i + 1 // people count lines from 1, so errors do too

		launch, err := parseLaunch(line)
		if err != nil {
			return nil, fmt.Errorf("line %d %q: %w", lineNumber, line, err)
		}

		// Comparing with the previous launch is enough to check the whole
		// order: if every source is bigger than the one before it, the list
		// is sorted and no source can appear twice.
		if i > 0 {
			previous := move[i-1].Source
			switch {
			case launch.Source == previous:
				return nil, fmt.Errorf("line %d %q: source %d launches twice; send its ships in one launch", lineNumber, line, launch.Source)
			case launch.Source < previous:
				return nil, fmt.Errorf("line %d %q: launches must be sorted by source, but %d comes after %d", lineNumber, line, launch.Source, previous)
			}
		}

		move = append(move, launch)
	}
	return move, nil
}

// parseLaunch reads one line of the form "source>target ships".
func parseLaunch(line string) (Launch, error) {
	// Split at the single space first, then at ">". strings.Cut splits at
	// the first match only, so any second space stays inside shipsText and
	// fails parseNumber below. That is how extra spaces are rejected.
	route, shipsText, found := strings.Cut(line, " ")
	if !found {
		return Launch{}, errors.New(`want "source>target ships"`)
	}
	sourceText, targetText, found := strings.Cut(route, ">")
	if !found {
		return Launch{}, errors.New(`want "source>target ships"`)
	}

	source, err := parseNumber(sourceText)
	if err != nil {
		return Launch{}, fmt.Errorf("source: %w", err)
	}
	target, err := parseNumber(targetText)
	if err != nil {
		return Launch{}, fmt.Errorf("target: %w", err)
	}
	ships, err := parseNumber(shipsText)
	if err != nil {
		return Launch{}, fmt.Errorf("ships: %w", err)
	}
	if ships == 0 {
		return Launch{}, errors.New("ships: must be at least 1")
	}
	// Sending ships to the planet they are already on does nothing useful,
	// and no correct move contains it. Rejecting it here, from the text
	// alone, means Decode never has to ask LeadAim to aim at the source.
	if source == target {
		return Launch{}, fmt.Errorf("source and target are both %d; a planet can't launch at itself", source)
	}

	return Launch{Source: source, Target: target, Ships: ships}, nil
}

// parseNumber reads a whole number written only with the digits 0–9.
//
// strconv.Atoi alone is too forgiving for this format: it accepts "+3",
// "-3" and "007". Each of those is rejected here first, so that every number
// has exactly one valid spelling, the one FormatMove writes ("3", "7").
func parseNumber(text string) (int, error) {
	if text == "" {
		return 0, errors.New("missing number")
	}
	for _, r := range text {
		if r < '0' || r > '9' {
			return 0, fmt.Errorf("%q is not a number made of digits 0-9", text)
		}
	}
	if len(text) > 1 && text[0] == '0' {
		return 0, fmt.Errorf("%q has a leading zero", text)
	}

	// Only digits are left, so Atoi can fail only when the number is too
	// big to fit in an int.
	n, err := strconv.Atoi(text)
	if err != nil {
		return 0, fmt.Errorf("%q is too big", text)
	}
	return n, nil
}
