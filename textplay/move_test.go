package textplay

import (
	"slices"
	"testing"
)

// TestMoveTextRoundTrip checks that FormatMove writes the expected text, and
// that ParseMove reads that text back into the same move.
func TestMoveTextRoundTrip(t *testing.T) {
	tests := []struct {
		name string
		move Move
		text string
	}{
		{name: "hold", move: Move{}, text: "hold"},
		{name: "one launch", move: Move{{Source: 3, Target: 7, Ships: 11}}, text: "3>7 11"},
		{
			name: "several launches",
			move: Move{{Source: 0, Target: 9, Ships: 1}, {Source: 3, Target: 7, Ships: 11}, {Source: 12, Target: 3, Ships: 40}},
			text: "0>9 1\n3>7 11\n12>3 40",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := FormatMove(tt.move); got != tt.text {
				t.Fatalf("FormatMove = %q, want %q", got, tt.text)
			}
			got, err := ParseMove(tt.text)
			if err != nil {
				t.Fatalf("ParseMove(%q) error: %v", tt.text, err)
			}
			if !slices.Equal(got, tt.move) {
				t.Fatalf("ParseMove(%q) = %v, want %v", tt.text, got, tt.move)
			}
		})
	}
}

// TestParseMoveRejects checks that ParseMove refuses each kind of malformed
// text, with one case per rule.
func TestParseMoveRejects(t *testing.T) {
	tests := []struct {
		name string
		text string
	}{
		{name: "empty text", text: ""},
		{name: "newline after the last line", text: "3>7 11\n"},
		{name: "extra space", text: "3>7  11"},
		{name: "plus sign", text: "+3>7 11"},
		{name: "leading zero", text: "3>07 11"},
		{name: "zero ships", text: "3>7 0"},
		{name: "source is the target", text: "3>3 5"},
		{name: "same source twice", text: "3>7 11\n3>9 2"},
		{name: "not sorted by source", text: "9>2 5\n3>7 11"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			move, err := ParseMove(tt.text)
			if err == nil {
				t.Fatalf("ParseMove(%q) = %v, want an error", tt.text, move)
			}
		})
	}
}
