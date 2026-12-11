package main

import (
	"cmp"
	"errors"
	"fmt"
	"slices"

	"orrery/agent"
	"orrery/game"
	"orrery/textplay"
)

// The move-decode check (-check-move-decode) proves that the text labels of
// a language-model dataset mean exactly what the bot did. Each turn it takes
// the standard heuristic-v2 bot's choices, writes them as a textplay move,
// reads that text back, and decodes it on the live board. The launches the
// decoder builds must be exactly the bot's: same sources, same ship counts,
// same angles to the last bit. Any difference fails the game.
//
// This is the text version of the -check-decode check (decodecheck.go). That
// one tests the slot actions of the current learner, which can only send a
// whole garrison, so it needs a restricted bot. A text move carries its own
// ship count, so this check tests the standard bot, the one the dataset
// copies.
//
// Exact angles are expected, not merely close ones: standard heuristic-v2
// aims with lead aiming on a copy of the board, and textplay.Decode with
// Game.LeadAim on the live game, which run the same code on the same state.

// checkMoveDecodeAllowed refuses -check-move-decode unless the tester is
// exactly the pinned heuristic-v2, agent.HeuristicV2Default.
//
// A bot with any other setting can still make legal moves, but not the
// moves the dataset is meant to teach. Even a changed margin (how many
// spare ships the bot sends) changes the ship counts. So the whole canonical
// spec must match, not just the bot's name. The canonical spec writes every
// setting in one fixed form, so comparing the strings is enough.
func checkMoveDecodeAllowed(tester agent.Factory) error {
	if tester == nil {
		return errors.New("-check-move-decode needs -tester-spec")
	}
	if spec := tester.Spec().String(); spec != agent.HeuristicV2Default {
		return fmt.Errorf("-check-move-decode needs the tester %q, not %q", agent.HeuristicV2Default, spec)
	}
	return nil
}

// checkMoveDecode checks one turn of the tested bot through the move text.
// live must be the board the bot just decided on, not yet advanced; seat is
// the tested player.
//
// The stages are, in order:
//
//	pair each choice with its action, and build the move
//	  → write it as text and read it back; it must be the same move
//	  → decode the move on the live board
//	  → compare the decoded launches with the bot's
//
// A turn with no launches still goes through every stage: it must be
// written as "hold" and decode to no launches.
//
// It returns the text that passed, so that the dataset (dataset.go) saves
// exactly the text that was checked. On any error the text is empty.
func checkMoveDecode(live *game.Game, seat int, choices []agent.LaunchChoice, actions []game.Action) (string, error) {
	// Stage 1: build the move. LastChoices()[i] describes actions[i], so the
	// counts must agree, and each pair must name the same source.
	if len(choices) != len(actions) {
		return "", fmt.Errorf("%d choices for %d launches", len(choices), len(actions))
	}
	move := make(textplay.Move, len(choices))
	for i, c := range choices {
		// A random move has Target agent.NoTarget: it flies in a random
		// direction, which no text move can say. The standard bot never
		// makes one, so seeing one means the tester isn't what was checked.
		if c.Target == agent.NoTarget {
			return "", fmt.Errorf("launch %d: body %d made a random move, which no text move can say", i, c.Source)
		}
		if c.Source != actions[i].PlanetID {
			return "", fmt.Errorf("launch %d: choice says body %d, action says body %d", i, c.Source, actions[i].PlanetID)
		}
		// The choice gives where the ships go; the action gives how many.
		move[i] = textplay.Launch{Source: c.Source, Target: c.Target, Ships: actions[i].Ships}
	}

	// Stage 2: the text round trip. FormatMove sorts the launches by
	// source, so the parsed move comes back in that order. Sorting a copy
	// of the built move the same way lets the two be compared directly.
	text := textplay.FormatMove(move)
	parsed, err := textplay.ParseMove(text)
	if err != nil {
		return "", fmt.Errorf("parse %q: %w", text, err)
	}
	want := slices.Clone(move)
	slices.SortFunc(want, func(a, b textplay.Launch) int { return cmp.Compare(a.Source, b.Source) })
	// slices.Equal treats a nil move and an empty one as equal, so a hold
	// matches whichever of the two ParseMove returns.
	if !slices.Equal(parsed, want) {
		return "", fmt.Errorf("text %q reads back as %+v, want %+v", text, parsed, want)
	}

	// Stage 3: decode on the live board, as the model's moves will be.
	decoded, err := textplay.Decode(live, seat, parsed)
	if err != nil {
		return "", fmt.Errorf("decode %q: %w", text, err)
	}

	// Stage 4: compare. Decode keeps the parsed move's order (by source),
	// and the bot uses its own. Each source launches at most once (Decode
	// rejects a repeat), so sorting the bot's launches by source pairs
	// each one with its decoded twin.
	got := slices.Clone(actions)
	slices.SortFunc(got, func(a, b game.Action) int { return cmp.Compare(a.PlanetID, b.PlanetID) })
	if len(decoded) != len(got) {
		return "", fmt.Errorf("decoder made %d launches from %d choices", len(decoded), len(got))
	}
	for i := range got {
		if !sameLaunch(got[i], decoded[i]) {
			return "", fmt.Errorf("body %d: bot launched %+v, decoder made %+v", got[i].PlanetID, got[i], decoded[i])
		}
	}
	return text, nil
}
