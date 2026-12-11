package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"orrery/agent"
	"orrery/game"
	"orrery/textplay"
)

// TestDatasetEligibility checks which turns the dataset may save: those on
// which the tested seat could launch something. It first tries canLaunch on
// small boards. Then it plays a real game, to check that those turns are
// remembered and the others, the forced holds, are only counted. Last, it
// checks that a game that fails partway hands over nothing.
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

	t.Run("a real game", func(t *testing.T) {
		// holdCounter never launches, so all its turns are holds. It tells
		// the two kinds apart itself, from the ships it sees at home each
		// turn, and playGame must agree.
		var chosen []int
		var forced int
		config := testConfig(t)
		config.checkMoveDecode = true
		config.dataset = true
		config.newTester = func(context.Context, job, *game.Game) (agent.Agent, error) {
			return holdCounter{chosen: &chosen, forced: &forced}, nil
		}
		record := playGame(context.Background(), config, job{tester: "idle", seed: 1_000_000, seat: 0})
		if record.Status != statusCompleted {
			t.Fatalf("game %s: %s", record.Status, record.Message)
		}
		// Without both kinds of hold, the checks below would prove nothing.
		if len(chosen) == 0 || forced == 0 {
			t.Fatalf("%d chosen and %d forced holds; this test needs some of each", len(chosen), forced)
		}
		if record.forcedHolds != forced {
			t.Errorf("forcedHolds = %d, want %d", record.forcedHolds, forced)
		}
		// Exactly the chosen holds are remembered, in order.
		var turns []int
		for _, e := range record.examples {
			turns = append(turns, e.turn)
			// The board's first line gives its turn. Drawing it after the
			// turn advanced would show the next turn instead.
			if want := fmt.Sprintf("turn %d/", e.turn); !strings.HasPrefix(e.board, want) {
				t.Errorf("turn %d: board starts %.12q, want %q", e.turn, e.board, want)
			}
			if e.move != textplay.HoldText {
				t.Errorf("turn %d: move = %q, want %q", e.turn, e.move, textplay.HoldText)
			}
		}
		if !slices.Equal(turns, chosen) {
			t.Errorf("remembered turns %v, want %v", turns, chosen)
		}
	})

	t.Run("a failed game", func(t *testing.T) {
		// The tester plays a few turns before failing, and none of them may
		// reach the dataset.
		config := testConfig(t)
		config.dataset = true
		config.newTester = func(context.Context, job, *game.Game) (agent.Agent, error) {
			return failOnTurn{turn: 3}, nil
		}
		record := playGame(context.Background(), config, job{tester: "idle", seed: 1_000_000, seat: 0})
		if record.Status != statusFailed || record.FailTurn != 3 {
			t.Fatalf("game %s on turn %d, want it failed on turn 3", record.Status, record.FailTurn)
		}
		if len(record.examples) != 0 {
			t.Fatalf("a failed game handed over %d turns, want none", len(record.examples))
		}
	})
}

// TestDatasetTurnChoice checks which of a game's turns are saved. It first
// tries pickTurns on made-up turns, then plays real games to check that
// playGame uses it.
func TestDatasetTurnChoice(t *testing.T) {
	// remembered returns n made-up examples, on consecutive turns from
	// first. Only the turn numbers matter to pickTurns.
	remembered := func(first, n int) []turnExample {
		examples := make([]turnExample, n)
		for i := range examples {
			examples[i].turn = first + i
		}
		return examples
	}
	turnsOf := func(examples []turnExample) []int {
		turns := make([]int, len(examples))
		for i, e := range examples {
			turns[i] = e.turn
		}
		return turns
	}

	t.Run("keeps every turn", func(t *testing.T) {
		want := turnsOf(remembered(0, 45))
		// No limit, exactly as many turns as the limit, and fewer.
		for _, count := range []int{0, 45, 60} {
			if got := turnsOf(pickTurns(remembered(0, 45), count, 12, 0)); !slices.Equal(got, want) {
				t.Errorf("count %d: picked turns %v, want all 45", count, got)
			}
		}
	})

	t.Run("one turn from each group", func(t *testing.T) {
		const n, count = 45, 20
		picked := turnsOf(pickTurns(remembered(0, n), count, 12, 0))
		if len(picked) != count {
			t.Fatalf("picked %d turns, want %d", len(picked), count)
		}
		// The turns start at 0, so a turn's number is also its position.
		for i, turn := range picked {
			if start, stop := i*n/count, (i+1)*n/count; turn < start || turn >= stop {
				t.Errorf("group %d: picked turn %d, want one from %d up to but not including %d", i, turn, start, stop)
			}
		}
	})

	t.Run("exact turns", func(t *testing.T) {
		// The groups are turns 35-36 and 37-39. The hashes below come from
		// shasum, not from this package, so a mistake in turnHash, such as
		// swapping seed and seat, can't hide:
		//
		//	printf '12/0/35' | shasum -a 256
		//
		//	12/0/35  801d9efc...  lowest of its group
		//	12/0/36  d8e8ce37...
		//	12/0/37  30f29a85...  lowest of its group
		//	12/0/38  85020451...
		//	12/0/39  b1e23d8d...
		got := turnsOf(pickTurns(remembered(35, 5), 2, 12, 0))
		if want := []int{35, 37}; !slices.Equal(got, want) {
			t.Fatalf("picked turns %v, want %v", got, want)
		}
	})

	// The idle bot holds with ships at home for far more than three turns,
	// so only the settings decide how many are saved. A limit of 0 is
	// covered by TestDatasetEligibility.
	games := []struct {
		name    string
		dataset bool
		turns   int
		want    int
	}{
		{name: "game without a dataset", dataset: false, turns: 0, want: 0},
		{name: "game with a limit of three", dataset: true, turns: 3, want: 3},
	}
	for _, test := range games {
		t.Run(test.name, func(t *testing.T) {
			config := testConfig(t)
			config.dataset, config.datasetTurns = test.dataset, test.turns
			record := playGame(context.Background(), config, job{tester: "idle", seed: 1_000_000, seat: 0})
			if record.Status != statusCompleted {
				t.Fatalf("game %s: %s", record.Status, record.Message)
			}
			if got := len(record.examples); got != test.want {
				t.Fatalf("the game handed over %d turns, want %d", got, test.want)
			}
		})
	}
}

// TestDatasetWriting checks how examples reach the file: the exact text of a
// line, a short run's lines, and that a failed write stops the run.
func TestDatasetWriting(t *testing.T) {
	ctx := context.Background()

	t.Run("exact lines", func(t *testing.T) {
		var file bytes.Buffer
		data := &datasetWriter{w: &file, lineup: "idle-v1"}
		err := data.writeGame(gameRecord{Seed: 12, Seat: 3, examples: []turnExample{
			{turn: 35, board: "turn 35/500\nplanets", move: "3>7 11\n12>9 40"},
			{turn: 37, board: "turn 37/500\nplanets", move: "hold"},
		}})
		if err != nil {
			t.Fatal(err)
		}
		// In JSON, a line break inside a text is written as \n, so each
		// example stays on one line.
		want := `{"seed":12,"seat":3,"turn":35,"lineup":"idle-v1","format":"board-text-v1","board":"turn 35/500\nplanets","move":"3>7 11\n12>9 40"}` + "\n" +
			`{"seed":12,"seat":3,"turn":37,"lineup":"idle-v1","format":"board-text-v1","board":"turn 37/500\nplanets","move":"hold"}` + "\n"
		if got := file.String(); got != want {
			t.Errorf("wrote:\n%s\nwant:\n%s", got, want)
		}
		if data.picked != 2 {
			t.Errorf("picked = %d, want 2", data.picked)
		}
	})

	t.Run("a short run", func(t *testing.T) {
		opts, config := idleRun(t, 4)
		if complete, err := runWith(ctx, opts, config, io.Discard); err != nil || !complete {
			t.Fatalf("complete = %v, err = %v; want a complete run", complete, err)
		}
		file, err := os.ReadFile(filepath.Join(opts.out, "examples.partial.jsonl"))
		if err != nil {
			t.Fatal(err)
		}
		perSeat := map[int]int{}
		for line := range strings.Lines(string(file)) {
			var e exampleLine
			if err := json.Unmarshal([]byte(line), &e); err != nil {
				t.Fatalf("line %q: %v", line, err)
			}
			if e.Seed != opts.seedStart || e.Lineup != defaultOpponent {
				t.Errorf("seed %d against %q, want seed %d against %q", e.Seed, e.Lineup, opts.seedStart, defaultOpponent)
			}
			perSeat[e.Seat]++
		}
		turns := config.datasetTurns
		if want := map[int]int{0: turns, 1: turns, 2: turns, 3: turns}; !maps.Equal(perSeat, want) {
			t.Errorf("examples per seat = %v, want %v", perSeat, want)
		}
	})

	t.Run("a failed write", func(t *testing.T) {
		// One worker plays the games in turn. The first game's write fails,
		// so the run must stop before completing them all.
		var jobs []job
		for seat := range players {
			jobs = append(jobs, job{tester: "idle", seed: 1_000_000, seat: seat})
		}
		config := testConfig(t)
		config.dataset, config.datasetTurns = true, 3
		data := &datasetWriter{w: fullDisk{}}
		records, err := playAll(ctx, 1, jobs, config, io.Discard, data, io.Discard, time.Now())
		if !errors.Is(err, errFullDisk) {
			t.Fatalf("error = %v, want %v", err, errFullDisk)
		}
		completed := 0
		for _, r := range records {
			if r.Status == statusCompleted {
				completed++
			}
		}
		if completed == len(jobs) {
			t.Errorf("all %d games were played, want the run stopped early", completed)
		}
	})
}

// TestDatasetDeterministic checks the final file, examples.jsonl: its lines
// are sorted, so the same run always gives the same file, and a run with a
// failed game doesn't make one.
func TestDatasetDeterministic(t *testing.T) {
	ctx := context.Background()

	t.Run("sorting", func(t *testing.T) {
		// Seeds and turns must be compared as numbers: as text, 10 would
		// come before 9.
		want := []string{
			`{"seed":9,"seat":0,"turn":9,"board":"a","move":"3>7 11"}`,
			`{"seed":9,"seat":0,"turn":10,"board":"b","move":"hold"}`,
			`{"seed":9,"seat":1,"turn":2,"board":"c","move":"hold"}`,
			`{"seed":10,"seat":0,"turn":1,"board":"d","move":"hold"}`,
		}
		shuffled := []string{want[3], want[1], want[2], want[0]}
		dir := t.TempDir()
		partial, final := filepath.Join(dir, "partial"), filepath.Join(dir, "final")
		if err := os.WriteFile(partial, []byte(strings.Join(shuffled, "\n")+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		count, err := sortExamples(partial, final)
		if err != nil || count != len(want) {
			t.Fatalf("count = %d, err = %v; want %d lines", count, err, len(want))
		}
		got, err := os.ReadFile(final)
		if err != nil {
			t.Fatal(err)
		}
		if want := strings.Join(want, "\n") + "\n"; string(got) != want {
			t.Errorf("sorted lines:\n%s\nwant:\n%s", got, want)
		}
	})

	t.Run("any number of workers", func(t *testing.T) {
		files := map[int][]byte{}
		for _, workers := range []int{1, 4} {
			opts, config := idleRun(t, workers)
			if complete, err := runWith(ctx, opts, config, io.Discard); err != nil || !complete {
				t.Fatalf("%d workers: complete = %v, err = %v; want a complete run", workers, complete, err)
			}
			file, err := os.ReadFile(filepath.Join(opts.out, "examples.jsonl"))
			if err != nil {
				t.Fatal(err)
			}
			files[workers] = file
		}
		// Two empty files would match too, so check there is something.
		if len(files[1]) == 0 || !bytes.Equal(files[1], files[4]) {
			t.Errorf("examples.jsonl differs or is empty:\n1 worker:\n%s\n4 workers:\n%s", files[1], files[4])
		}
	})

	t.Run("a failed game", func(t *testing.T) {
		// Seat 2's game fails and the other three complete, so there are
		// examples a final file could wrongly be made from.
		opts, config := idleRun(t, 4)
		config.newTester = func(ctx context.Context, j job, _ *game.Game) (agent.Agent, error) {
			if j.seat == 2 {
				return failOnTurn{turn: 3}, nil
			}
			return agent.IdleFactory{}.New(ctx, agent.AgentInit{PlayerID: j.seat})
		}
		if complete, err := runWith(ctx, opts, config, io.Discard); err != nil || complete {
			t.Fatalf("complete = %v, err = %v; want an incomplete run and no error", complete, err)
		}
		partial, err := os.ReadFile(filepath.Join(opts.out, "examples.partial.jsonl"))
		if err != nil || len(partial) == 0 {
			t.Fatalf("partial file has %d bytes, err = %v; want some examples", len(partial), err)
		}
		if _, err := os.Stat(filepath.Join(opts.out, "examples.jsonl")); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("looking for examples.jsonl: err = %v, want it not to exist", err)
		}
	})
}

// TestDatasetManifest checks manifest.json: after a complete run it must
// describe that run and its file, and a run that didn't complete must not
// have one.
func TestDatasetManifest(t *testing.T) {
	t.Run("a complete run", func(t *testing.T) {
		ctx := context.Background()
		opts, config := idleRun(t, 4)
		if complete, err := runWith(ctx, opts, config, io.Discard); err != nil || !complete {
			t.Fatalf("complete = %v, err = %v; want a complete run", complete, err)
		}
		examples, err := os.ReadFile(filepath.Join(opts.out, "examples.jsonl"))
		if err != nil {
			t.Fatal(err)
		}
		text, err := os.ReadFile(filepath.Join(opts.out, "manifest.json"))
		if err != nil {
			t.Fatal(err)
		}
		var got manifest
		if err := json.Unmarshal(text, &got); err != nil {
			t.Fatal(err)
		}

		// Play the same four games again to count their forced holds.
		forcedHolds := 0
		for seat := range players {
			forcedHolds += playGame(ctx, config, job{tester: specTester, seed: opts.seedStart, seat: seat}).forcedHolds
		}
		if forcedHolds == 0 {
			t.Fatal("no game had a forced hold; this test needs some to count")
		}
		want := manifest{
			Command: os.Args, Commit: buildCommit(), GoVersion: runtime.Version(),
			Platform: runtime.GOOS + "/" + runtime.GOARCH, Generator: "generator-v2-4p",
			Teacher: "idle-v1", Opponent: defaultOpponent,
			SeedStart: opts.seedStart, Seeds: opts.seeds, BoardFormat: "board-text-v1",
			TurnsPerSeatGame: config.datasetTurns, TurnHash: "sha256", TurnHashInput: "seed/seat/turn",
			ForcedHolds: forcedHolds, Examples: bytes.Count(examples, []byte("\n")),
			ExamplesSHA256: fmt.Sprintf("%x", sha256.Sum256(examples)),
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("manifest:\n%+v\nwant:\n%+v", got, want)
		}
	})

	// One worker plays the seats in order. Seats 0 and 1 complete, and then
	// seat 2 ends the run early, so there are examples a manifest could
	// wrongly describe.
	for _, test := range []struct {
		name      string
		cancelled bool
	}{
		{name: "a cancelled run", cancelled: true},
		{name: "a run with a failed game", cancelled: false},
	} {
		t.Run(test.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			opts, config := idleRun(t, 1)
			config.newTester = func(ctx context.Context, j job, _ *game.Game) (agent.Agent, error) {
				if j.seat == 2 {
					if !test.cancelled {
						return failOnTurn{turn: 3}, nil
					}
					cancel()
				}
				return agent.IdleFactory{}.New(ctx, agent.AgentInit{PlayerID: j.seat})
			}
			if complete, err := runWith(ctx, opts, config, io.Discard); err != nil || complete {
				t.Fatalf("complete = %v, err = %v; want an incomplete run and no error", complete, err)
			}
			partial, err := os.ReadFile(filepath.Join(opts.out, "examples.partial.jsonl"))
			if err != nil || len(partial) == 0 {
				t.Fatalf("partial file has %d bytes, err = %v; want some examples", len(partial), err)
			}
			if _, err := os.Stat(filepath.Join(opts.out, "manifest.json")); !errors.Is(err, os.ErrNotExist) {
				t.Errorf("looking for manifest.json: err = %v, want it not to exist", err)
			}
		})
	}
}

// idleRun sets up a short dataset run: the idle bot plays one seed from each
// of the four seats, and up to three turns of each game are saved.
func idleRun(t *testing.T, workers int) (options, matchConfig) {
	t.Helper()
	opts := testOptions(t, "run", workers)
	opts.testers = []string{specTester}
	config := testConfig(t)
	config.tester = agent.IdleFactory{}
	config.dataset, config.datasetTurns = true, 3
	return opts, config
}

// fullDisk is a file that can't be written to.
type fullDisk struct{}

var errFullDisk = errors.New("disk full")

func (fullDisk) Write([]byte) (int, error) { return 0, errFullDisk }

// holdCounter is a tester that always holds. Each turn, it adds the turn to
// chosen if it has any ships at home, and adds 1 to forced if it has none.
type holdCounter struct {
	chosen *[]int
	forced *int
}

func (holdCounter) ID() string { return "hold-counter" }

// LastChoices lets the move-decode check run: no launches, so no choices.
func (holdCounter) LastChoices() []agent.LaunchChoice { return nil }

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
		*h.chosen = append(*h.chosen, request.View.Turn)
	} else {
		*h.forced++
	}
	return agent.Decision{}, nil
}
