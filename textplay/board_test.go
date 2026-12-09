package textplay

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"orrery/agent"
	"orrery/game"
	"orrery/mlenv"
)

// TestRenderBoardGolden renders one small hand-built board and compares it
// with the text written out below, so the format can be read at a glance.
//
// The seat frame comes from the generated board, seen by player 0, so it
// turns nothing: positions here are printed as given, only rounded. Player
// 0's roles are 0 me, 1 cw, 3 opp and 2 ccw. The board itself is a
// hand-written agent.View, so every value is easy to check by eye.
//
// It also covers two edge cases: a comet on its last point (comet 22), and
// a velocity that rounds to -0.0 (the ccw fleet's -0.04).
func TestRenderBoardGolden(t *testing.T) {
	frame := seatFrame(t, newBoard(t), 0)
	view := agent.View{
		Turn:   37,
		Config: agent.ConfigView{MaxTurns: 500, AngularVelocity: 0.0371234},
		Planets: []game.Planet{
			{ID: 3, OwnerID: 0, Ships: 42, Production: 3, Position: game.Vec2{X: 51.24, Y: 30.1}, Orbit: &game.Orbit{}},
			{ID: 7, OwnerID: game.NeutralPlayer, Ships: 11, Production: 1, Position: game.Vec2{X: 22, Y: 41.06}},
			{ID: 9, OwnerID: 1, Ships: 18, Production: 2, Position: game.Vec2{X: 70.02, Y: 9.53}, Orbit: &game.Orbit{}},
		},
		Comets: []game.Comet{
			{
				ID: 21, OwnerID: game.NeutralPlayer, Ships: 6, Position: game.Vec2{X: 10, Y: 4},
				Path: []game.Vec2{{X: 10, Y: 4}, {X: 12.8, Y: 1.1}, {X: 15, Y: 0}}, PathIndex: 0,
			},
			{
				ID: 22, OwnerID: 3, Ships: 2, Position: game.Vec2{X: 6, Y: 6},
				Path: []game.Vec2{{X: 5, Y: 5}, {X: 6, Y: 6}}, PathIndex: 1,
			},
		},
		Fleets: []game.Fleet{
			{ID: 30, OwnerID: 0, Ships: 40, Position: game.Vec2{X: 53.01, Y: 31.02}, Velocity: game.Vec2{X: -3.1, Y: 2}},
			{ID: 31, OwnerID: 2, Ships: 25, Position: game.Vec2{X: 30, Y: 30}, Velocity: game.Vec2{X: -0.04, Y: 4.2}},
		},
	}

	want := strings.Join([]string{
		"turn 37/500",
		"orbit-rate 0.03712",
		"planets",
		"3 me 42 p3 (51.2,30.1) orbit",
		"7 neutral 11 p1 (22.0,41.1)",
		"9 cw 18 p2 (70.0,9.5) orbit",
		"comets",
		"21 neutral 6 (10.0,4.0) v(2.8,-2.9) leaves-in 3",
		"22 opp 2 (6.0,6.0) v(0.0,0.0) leaves-in 1",
		"fleets",
		"me 40 (53.0,31.0) v(-3.1,2.0)",
		"ccw 25 (30.0,30.0) v(0.0,4.2)",
	}, "\n")

	got, err := RenderBoard(view, frame)
	if err != nil {
		t.Fatal(err)
	}
	if got != want {
		t.Fatalf("RenderBoard =\n%s\n\nwant\n%s", got, want)
	}
}

// TestRenderBoardRotation renders the same generated board for two seats
// and checks that each seat reads the same board.
//
// The generated map is symmetric: each player's start looks like every
// other player's, turned about the sun. So once each seat's text is turned
// to face that seat, the two texts should list the same planets, with the
// same roles, ships, production and positions. That shows both that roles
// are named from the reader's seat, and that the board is turned the right
// way.
//
// Body IDs are left out of the comparison, because they are the engine's
// and differ by seat: the planet at a given spot for seat 0 is a different
// planet from the one at that spot for seat 2. Positions may differ by 0.1,
// in case rounding puts a number either side of a tenth.
func TestRenderBoardRotation(t *testing.T) {
	g := newBoard(t)
	view := agent.NewView(g)

	// Seat 2's frame turns the board a quarter-turn; seat 0's turns nothing.
	var rows [2][]planetRow
	for i, seat := range []int{0, 2} {
		text, err := RenderBoard(view, seatFrame(t, g, seat))
		if err != nil {
			t.Fatal(err)
		}
		rows[i] = planetRows(t, text)
	}

	if len(rows[0]) != len(rows[1]) {
		t.Fatalf("seat 0 sees %d planets, seat 2 sees %d", len(rows[0]), len(rows[1]))
	}
	used := make([]bool, len(rows[1]))
	for _, want := range rows[0] {
		found := false
		for j, got := range rows[1] {
			if !used[j] && got.sameAs(want) {
				used[j], found = true, true
				break
			}
		}
		if !found {
			t.Errorf("seat 0 sees %+v, but seat 2 sees no such planet", want)
		}
	}
}

// planetRow is one planet line of the board text, without its body ID.
type planetRow struct {
	owner      string
	ships      int
	production int
	x, y       float64
	orbit      bool
}

// sameAs reports whether two rows describe the same planet, allowing each
// position to differ by 0.1 for rounding.
func (r planetRow) sameAs(o planetRow) bool {
	const tolerance = 0.1 + 1e-9 // a tenth, plus room for float error in the subtraction
	return r.owner == o.owner && r.ships == o.ships && r.production == o.production && r.orbit == o.orbit &&
		math.Abs(r.x-o.x) <= tolerance && math.Abs(r.y-o.y) <= tolerance
}

// planetRows reads the planet lines of a board text: the lines between the
// "planets" and "comets" headers.
func planetRows(t *testing.T, text string) []planetRow {
	t.Helper()
	_, afterHeader, found := strings.Cut(text, "\nplanets\n")
	if !found {
		t.Fatalf("no planets section in:\n%s", text)
	}
	section, _, found := strings.Cut(afterHeader, "\ncomets")
	if !found {
		t.Fatalf("no comets section in:\n%s", text)
	}

	var rows []planetRow
	for line := range strings.SplitSeq(section, "\n") {
		var id int
		var r planetRow
		// %f stops reading at the comma and the closing bracket, so the
		// position splits cleanly into x and y.
		if _, err := fmt.Sscanf(line, "%d %s %d p%d (%f,%f)", &id, &r.owner, &r.ships, &r.production, &r.x, &r.y); err != nil {
			t.Fatalf("planet line %q: %v", line, err)
		}
		r.orbit = strings.HasSuffix(line, " orbit")
		rows = append(rows, r)
	}
	return rows
}

// seatFrame builds seat's frame on g, which must be at turn 0.
func seatFrame(t *testing.T, g *game.Game, seat int) mlenv.SeatFrame {
	t.Helper()
	frame, err := mlenv.NewSeatFrame(g, seat)
	if err != nil {
		t.Fatal(err)
	}
	return frame
}
