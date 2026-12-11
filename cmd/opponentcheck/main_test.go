package main

import (
	"bytes"
	"context"
	"encoding/csv"
	"encoding/json"
	"errors"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"orrery/agent"
	"orrery/game"
	"orrery/mlenv"
	"orrery/scenario"
)

// testConfig is the run's matchConfig with the pinned default agents.
func testConfig(t *testing.T) matchConfig {
	t.Helper()
	opponent, err := agent.ParseFactory(defaultOpponent)
	if err != nil {
		t.Fatal(err)
	}
	random, err := agent.ParseFactory(defaultRandom)
	if err != nil {
		t.Fatal(err)
	}
	return matchConfig{opponents: mlenv.SingleOpponent(opponent), random: random, launchProbability: 0.42}
}

// testOptions is a one-tester, one-seed run into a fresh directory.
func testOptions(t *testing.T, name string, workers int) options {
	return options{
		testers: []string{"diag-lead"}, seedStart: 1_000_000, seeds: 1,
		launchProbability: 0.42, workers: workers,
		opponent: defaultOpponent, random: defaultRandom,
		out: filepath.Join(t.TempDir(), name),
	}
}

// TestRunIsIndependentOfWorkerCount plays the same four games (one tester, one
// seed, every seat) with 1 and with 4 workers. Games finish in a different
// order with more workers, but the sorted games.csv must be byte-identical,
// so the worker count can never change a result.
//
// The failure case checks the failure contract on the same small run: an
// agent that errors on turn 3 must leave every game failed, unscored, written
// to games.jsonl, and the run incomplete with no verdict.
func TestRunIsIndependentOfWorkerCount(t *testing.T) {
	ctx := context.Background()
	outputs := map[int][]byte{}
	for _, workers := range []int{1, 4} {
		opts := testOptions(t, "run", workers)
		complete, err := runWith(ctx, opts, testConfig(t), io.Discard)
		if err != nil || !complete {
			t.Fatalf("workers %d: complete = %v, err = %v; want a complete run", workers, complete, err)
		}
		data, err := os.ReadFile(filepath.Join(opts.out, "games.csv"))
		if err != nil {
			t.Fatal(err)
		}
		rows, err := csv.NewReader(bytes.NewReader(data)).ReadAll()
		if err != nil {
			t.Fatal(err)
		}
		if len(rows) != 1+players {
			t.Fatalf("workers %d: games.csv has %d rows, want a header and %d games", workers, len(rows), players)
		}
		for _, row := range rows[1:] {
			if row[3] != statusCompleted {
				t.Fatalf("workers %d: game %v has status %q, want completed", workers, row[:3], row[3])
			}
		}
		outputs[workers] = data
	}
	if !bytes.Equal(outputs[1], outputs[4]) {
		t.Fatalf("games.csv differs between 1 and 4 workers:\n1 worker:\n%s\n4 workers:\n%s", outputs[1], outputs[4])
	}

	t.Run("a failing agent leaves an incomplete, unscored run", func(t *testing.T) {
		opts := testOptions(t, "failing", 2)
		config := testConfig(t)
		config.newTester = func(context.Context, job, *game.Game) (agent.Agent, error) {
			return failOnTurn{turn: 3}, nil
		}
		complete, err := runWith(ctx, opts, config, io.Discard)
		if err != nil || complete {
			t.Fatalf("complete = %v, err = %v; want an incomplete run and no error", complete, err)
		}

		var summary struct {
			Run struct {
				Status    string `json:"status"`
				Completed int    `json:"completed"`
			} `json:"run"`
			Testers []testerSummary `json:"testers"`
			Verdict string          `json:"verdict"`
		}
		data, err := os.ReadFile(filepath.Join(opts.out, "summary.json"))
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(data, &summary); err != nil {
			t.Fatal(err)
		}
		if summary.Run.Completed != 0 || !strings.HasPrefix(summary.Run.Status, "incomplete") {
			t.Fatalf("run = %+v, want incomplete with 0 completed", summary.Run)
		}
		if !strings.HasPrefix(summary.Verdict, "no verdict") {
			t.Fatalf("verdict = %q, want no verdict", summary.Verdict)
		}
		tester := summary.Testers[0]
		if tester.Failed != players || tester.Completed != 0 || tester.Wins+tester.Losses+tester.Draws != 0 {
			t.Fatalf("tester summary = %+v, want %d failed games and nothing scored", tester, players)
		}

		// Every finished game, failed ones included, is already in games.jsonl.
		stream, err := os.ReadFile(filepath.Join(opts.out, "games.jsonl"))
		if err != nil {
			t.Fatal(err)
		}
		lines := strings.Split(strings.TrimSpace(string(stream)), "\n")
		if len(lines) != players {
			t.Fatalf("games.jsonl has %d lines, want %d", len(lines), players)
		}
		for _, line := range lines {
			var r gameRecord
			if err := json.Unmarshal([]byte(line), &r); err != nil {
				t.Fatal(err)
			}
			if r.Status != statusFailed || r.FailTurn != 3 || r.FailSeat == nil || *r.FailSeat != r.Seat {
				t.Fatalf("record %+v, want failed on turn 3 in the tested seat", r)
			}
		}
	})
}

// TestVerdictAppliesOnlyToTheAgreedConfiguration checks that the decision
// criteria are applied only to the configuration they were fixed for, and
// that a verdict names the opponent actually played. The unit cases use
// results that would otherwise read as "keep"; the last case is the
// reported reproduction, run end to end: idle opponents and p = 0 must not
// produce a verdict about heuristic-v1.
func TestVerdictAppliesOnlyToTheAgreedConfiguration(t *testing.T) {
	agreed := runMeta{Opponent: defaultOpponent, Random: defaultRandom, LaunchProbability: defaultLaunchProbability}
	keepResults := []testerSummary{
		{Tester: "heuristic", WinRate: 0.10},
		{Tester: "idle", WinRate: 0.02},
		{Tester: "diag-lead", WinRate: 0.12},
	}
	override := func(change func(*runMeta)) runMeta {
		meta := agreed
		change(&meta)
		return meta
	}
	tests := []struct {
		name       string
		meta       runMeta
		wantPrefix string
		wantText   string
	}{
		{name: "agreed configuration", meta: agreed, wantPrefix: "keep ", wantText: defaultOpponent},
		// The pinned heuristic-v2 spec is judged against the same thresholds,
		// and the verdict names it rather than heuristic-v1.
		{name: "pinned heuristic-v2 opponent", meta: override(func(m *runMeta) { m.Opponent = agent.HeuristicV2Default }), wantPrefix: "keep ", wantText: agent.HeuristicV2Default},
		// Only the pinned spec: heuristic-v2 with other weights is not agreed.
		{name: "other heuristic-v2 weights", meta: override(func(m *runMeta) { m.Opponent = "heuristic-v2:candidates=4,enemy_bonus=1,margin=0.2" }), wantPrefix: "no verdict", wantText: "margin=0.2"},
		{name: "opponent overridden", meta: override(func(m *runMeta) { m.Opponent = "idle-v1" }), wantPrefix: "no verdict", wantText: `opponent "idle-v1"`},
		{name: "random tester overridden", meta: override(func(m *runMeta) { m.Random = "random-v1:launch_probability=1,max_fraction=1,min_fraction=1" }), wantPrefix: "no verdict", wantText: "launch_probability=1"},
		{name: "launch probability overridden", meta: override(func(m *runMeta) { m.LaunchProbability = 0.5 }), wantPrefix: "no verdict", wantText: "p = 0.5"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got, _ := verdict(test.meta, true, keepResults, calibration{Seeds: 1, Passed: true})
			if !strings.HasPrefix(got, test.wantPrefix) || !strings.Contains(got, test.wantText) {
				t.Fatalf("verdict = %q, want it to start %q and mention %q", got, test.wantPrefix, test.wantText)
			}
		})
	}

	t.Run("reported reproduction, end to end", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "override")
		opts, err := parseOptions([]string{
			"-opponent", "idle-v1", "-launch-probability", "0", "-seeds", "1",
			"-testers", "heuristic,idle,diag-lead", "-workers", "4", "-out", out,
		}, io.Discard)
		if err != nil {
			t.Fatal(err)
		}
		complete, err := run(context.Background(), opts, io.Discard)
		if err != nil || !complete {
			t.Fatalf("complete = %v, err = %v; want a complete run", complete, err)
		}
		var summary struct {
			Verdict string `json:"verdict"`
		}
		data, err := os.ReadFile(filepath.Join(out, "summary.json"))
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(data, &summary); err != nil {
			t.Fatal(err)
		}
		if !strings.HasPrefix(summary.Verdict, "no verdict") || !strings.Contains(summary.Verdict, `opponent "idle-v1"`) {
			t.Fatalf("verdict = %q, want no verdict naming opponent idle-v1", summary.Verdict)
		}
	})
}

// TestCalibrationPassesForRandomSelfPlay plays random-v1 against itself, so
// every seat draws random numbers. Calibration must pass whether the
// opponent plays itself as the heuristic tester or through -tester-spec: each
// seat is seeded by its seat, so moving the "tested" label between seats
// can't change the game.
func TestCalibrationPassesForRandomSelfPlay(t *testing.T) {
	tests := []struct {
		name  string
		flags []string
	}{
		{name: "heuristic tester", flags: []string{"-testers", "heuristic"}},
		{name: "tester spec", flags: []string{"-tester-spec", defaultRandom}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			out := filepath.Join(t.TempDir(), "out")
			args := append([]string{"-opponent", defaultRandom, "-seeds", "1", "-workers", "4", "-out", out}, test.flags...)
			opts, err := parseOptions(args, io.Discard)
			if err != nil {
				t.Fatal(err)
			}
			if complete, err := run(context.Background(), opts, io.Discard); err != nil || !complete {
				t.Fatalf("complete = %v, err = %v; want a complete run", complete, err)
			}
			var summary struct {
				Calibration calibration `json:"calibration"`
			}
			data, err := os.ReadFile(filepath.Join(out, "summary.json"))
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(data, &summary); err != nil {
				t.Fatal(err)
			}
			if c := summary.Calibration; c.Seeds != 1 || !c.Passed {
				t.Fatalf("calibration = %+v, want 1 seed checked and passed", c)
			}
		})
	}
}

// TestBuildAgentsSeatsLineupByRole gives -opponent a lineup of three
// different agents and checks, for every tested seat, that each opponent
// seat gets the entry for its board role: entry 0 clockwise of the tested
// seat, entry 1 opposite, entry 2 counter-clockwise. Going clockwise around
// the sun the seats run 0 → 1 → 3 → 2, written out here rather than taken
// from SeatFrame, so the test doesn't share the code it checks.
func TestBuildAgentsSeatsLineupByRole(t *testing.T) {
	const seed = 1_000_000
	lineup, err := mlenv.ParseLineup("idle-v1|"+defaultRandom+"|"+defaultOpponent, agent.ParseFactory)
	if err != nil {
		t.Fatal(err)
	}
	entries := []string{"idle-v1", "random-v1", "heuristic-v1"}
	clockwise := []int{0, 1, 3, 2}

	config := testConfig(t)
	config.opponents = lineup
	for i, tested := range clockwise {
		g, err := scenario.GeneratorV2{FourPlayer: true}.New(seed)
		if err != nil {
			t.Fatal(err)
		}
		frame, err := mlenv.NewSeatFrame(g, tested)
		if err != nil {
			t.Fatal(err)
		}
		agents, err := buildAgents(context.Background(), config, job{tester: "idle", seed: seed, seat: tested}, g, frame)
		if err != nil {
			t.Fatal(err)
		}
		// Steps 1, 2 and 3 round the circle from the tested seat are its
		// clockwise, opposite and counter-clockwise neighbours.
		for step, want := range entries {
			seat := clockwise[(i+1+step)%players]
			if got := agents[seat].ID(); got != want {
				t.Errorf("tested seat %d: seat %d plays %s, want %s (lineup entry %d)", tested, seat, got, want, step)
			}
		}
	}
}

// TestSummarizeCountsRates checks the counts summary on hand-made records:
// totals and rates add up across games and appear in summary.md, a rate with
// nothing to divide by is undefined (nil) rather than 0, and records without
// counts give no summary.
func TestSummarizeCountsRates(t *testing.T) {
	counted := []gameRecord{
		{Launches: 10, TesterCounts: &TesterCounts{AimAttempts: 8, AimFailures: 2, FallbackLaunches: 2, RandomMoves: 3, DecodeCheckedLaunches: 10}},
		{Launches: 30, TesterCounts: &TesterCounts{AimAttempts: 12, AimFailures: 3, FallbackLaunches: 3, RandomMoves: 5, DecodeCheckedLaunches: 30}},
	}
	c := summarizeCounts(counted)
	if c == nil {
		t.Fatal("summarizeCounts = nil, want totals")
	}
	// 5 failures in 20 attempts; 5 fallbacks in 40 launches; 8 random moves in 2 games.
	if c.AimAttempts != 20 || c.AimFailures != 5 || c.FallbackLaunches != 5 || c.RandomMoves != 8 || c.DecodeCheckedLaunches != 40 {
		t.Fatalf("totals = %+v, want 20 attempts, 5 failures, 5 fallbacks, 8 random moves, 40 checked", *c)
	}
	if c.AimFailureRate == nil || *c.AimFailureRate != 0.25 || c.FallbackRate == nil || *c.FallbackRate != 0.125 || c.RandomMovesPerGame != 4 {
		t.Fatalf("rates = %v, %v, %v; want 0.25, 0.125, 4", c.AimFailureRate, c.FallbackRate, c.RandomMovesPerGame)
	}

	// summary.md shows every total, the random-move total included, next to
	// the rates and the per-game average.
	markdown := markdownSummary(runMeta{TesterSpec: "heuristic-v2"}, []testerSummary{{Tester: specTester, CounterSummary: c}}, calibration{}, "no verdict", nil)
	if row := "| spec | 20 | 5 | 25.0% | 5 | 12.5% | 8 | 4.0 | 40 |"; !strings.Contains(markdown, row) {
		t.Fatalf("summary.md has no counts row %q:\n%s", row, markdown)
	}

	// A bot that never aimed ahead or launched: both rates are undefined.
	idle := summarizeCounts([]gameRecord{{TesterCounts: &TesterCounts{RandomMoves: 6}}})
	if idle == nil || idle.AimFailureRate != nil || idle.FallbackRate != nil {
		t.Fatalf("summary = %+v, want both rates undefined (nil)", idle)
	}

	if got := summarizeCounts([]gameRecord{{Launches: 5}}); got != nil {
		t.Fatalf("summarizeCounts of records without counts = %+v, want nil", *got)
	}
}

// TestCanonicalForms checks that -canonical rewrites each spelling of a spec
// to the one canonical form, and that bad inputs give no forms at all and an
// error naming every one of them.
func TestCanonicalForms(t *testing.T) {
	tests := []struct {
		name  string
		input string
		want  string
	}{
		{name: "already canonical", input: agent.HeuristicV2Default, want: agent.HeuristicV2Default},
		{name: "parameters out of order", input: "heuristic-v2:margin=0.1,candidates=4,enemy_bonus=1", want: agent.HeuristicV2Default},
		{name: "a setting at its default", input: agent.HeuristicV2Default + ",learner_aim=0", want: agent.HeuristicV2Default},
		{name: "a number with a trailing zero", input: agent.HeuristicV2Default + ",epsilon=0.50", want: "heuristic-v2:candidates=4,enemy_bonus=1,epsilon=0.5,margin=0.1"},
		{name: "a lineup of three identical entries", input: "idle-v1|idle-v1|idle-v1", want: "idle-v1"},
	}
	inputs := make([]string, len(tests))
	for i, test := range tests {
		inputs[i] = test.input
	}
	forms, err := canonicalForms(inputs)
	if err != nil {
		t.Fatal(err)
	}
	for i, test := range tests {
		if forms[i] != test.want {
			t.Errorf("%s: canonical form of %q = %q, want %q", test.name, test.input, forms[i], test.want)
		}
	}

	t.Run("bad inputs", func(t *testing.T) {
		misspelled := agent.HeuristicV2Default + ",whole_garison=1"
		tooShort := "idle-v1|idle-v1"
		forms, err := canonicalForms([]string{misspelled, "idle-v1", tooShort})
		if forms != nil || err == nil {
			t.Fatalf("forms = %q, err = %v; want no forms and an error", forms, err)
		}
		for _, bad := range []string{misspelled, tooShort} {
			if !strings.Contains(err.Error(), bad) {
				t.Errorf("error %q does not name the bad input %q", err, bad)
			}
		}
	})
}

// TestParseOptionsRefusesBadFlags checks that a flag given a value that means
// nothing, or flags that cannot both be honoured, are refused before
// anything runs.
func TestParseOptionsRefusesBadFlags(t *testing.T) {
	tests := []struct {
		name    string
		args    []string
		wantErr string
	}{
		// -tester-spec replaces the fixed testers, so naming both is a mistake.
		{name: "tester spec with testers", args: []string{"-tester-spec", "idle-v1", "-testers", "idle"}, wantErr: "-tester-spec cannot be combined with -testers"},
		// A blank -tester-spec, such as an unset variable in a script, must
		// not fall back to the fixed testers, alone or next to -testers.
		{name: "empty tester spec", args: []string{"-tester-spec", ""}, wantErr: "-tester-spec must not be empty"},
		{name: "whitespace tester spec", args: []string{"-tester-spec", "  "}, wantErr: "-tester-spec must not be empty"},
		{name: "empty tester spec with testers", args: []string{"-tester-spec", "", "-testers", "idle"}, wantErr: "-tester-spec must not be empty"},
		// -canonical plays nothing, so a flag that shapes a run means the
		// command was put together by mistake.
		{name: "canonical with seeds", args: []string{"-canonical", "-seeds", "3", "idle-v1"}, wantErr: "-canonical cannot be combined with other flags"},
		// A seat-game cannot save fewer than no turns.
		{name: "negative dataset", args: []string{"-dataset", "-1"}, wantErr: "-dataset must be at least 0"},
		// Only a move that passed the move-decode check may be saved.
		{name: "dataset without move check", args: []string{"-dataset", "20"}, wantErr: "-dataset needs -check-move-decode"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			args := append(test.args, "-out", filepath.Join(t.TempDir(), "out"))
			_, err := parseOptions(args, io.Discard)
			if err == nil || !strings.Contains(err.Error(), test.wantErr) {
				t.Fatalf("parseOptions(%q) error = %v, want one containing %q", test.args, err, test.wantErr)
			}
		})
	}
}

// TestParseOptionsDataset checks that leaving -dataset out (save nothing)
// and typing -dataset 0 (save every eligible turn) are told apart, although
// the turn count is 0 in both.
func TestParseOptionsDataset(t *testing.T) {
	tests := []struct {
		name      string
		args      []string
		want      bool
		wantTurns int
	}{
		{name: "left out", args: nil, want: false, wantTurns: 0},
		{name: "zero", args: []string{"-dataset", "0", "-check-move-decode"}, want: true, wantTurns: 0},
		{name: "twenty", args: []string{"-dataset", "20", "-check-move-decode"}, want: true, wantTurns: 20},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			args := append(test.args, "-out", filepath.Join(t.TempDir(), "out"))
			opts, err := parseOptions(args, io.Discard)
			if err != nil {
				t.Fatal(err)
			}
			if opts.dataset != test.want || opts.datasetTurns != test.wantTurns {
				t.Fatalf("parseOptions(%q): dataset = %v, turns = %d; want %v, %d", test.args, opts.dataset, opts.datasetTurns, test.want, test.wantTurns)
			}
		})
	}
}

// failOnTurn is a tester that plays idle until its chosen turn, then fails.
type failOnTurn struct{ turn int }

func (failOnTurn) ID() string { return "fail-on-turn" }

func (a failOnTurn) Decide(_ context.Context, request agent.TurnRequest) (agent.Decision, error) {
	if request.View.Turn == a.turn {
		return agent.Decision{}, errors.New("planned failure")
	}
	return agent.Decision{}, nil
}

// TestDiagAgentsChooseAlikeAndAimAsSpecified checks the diagnostic agents'
// contract on a real starting board, with p = 1 so every source launches:
// on the same state both make the same choices, every launch sends all of
// its source's ships, diag-direct aims at the target's current position, and
// diag-lead takes LeadAim's heading when it verifies one and the current
// position otherwise.
func TestDiagAgentsChooseAlikeAndAimAsSpecified(t *testing.T) {
	const seed = 1_000_000
	g, err := scenario.GeneratorV2{FourPlayer: true}.New(seed)
	if err != nil {
		t.Fatal(err)
	}
	view := agent.NewView(g)
	for seat := range players {
		direct := newDiagAgent(false, g, 1, seed, seat).choose(view, seat)
		lead := newDiagAgent(true, g, 1, seed, seat).choose(view, seat)
		if len(direct) == 0 {
			t.Fatalf("seat %d: no launch chosen with p = 1", seat)
		}
		if !slices.Equal(direct, lead) {
			t.Fatalf("seat %d: diag-direct chose %+v, diag-lead chose %+v", seat, direct, lead)
		}
		for _, c := range direct {
			if c.source.owner != seat || c.target.id == c.source.id {
				t.Fatalf("seat %d: choice %+v is not from an owned source to another body", seat, c)
			}
		}

		// Fresh agents draw the same stream again, so their actions follow the
		// choices checked above, in the same order.
		request := agent.TurnRequest{PlayerID: seat, View: view}
		directActions, err := newDiagAgent(false, g, 1, seed, seat).Decide(context.Background(), request)
		if err != nil {
			t.Fatal(err)
		}
		leadActions, err := newDiagAgent(true, g, 1, seed, seat).Decide(context.Background(), request)
		if err != nil {
			t.Fatal(err)
		}
		for i, c := range direct {
			d, l := directActions.Actions[i], leadActions.Actions[i]
			if d.PlanetID != c.source.id || d.Ships != c.source.ships || l.PlanetID != c.source.id || l.Ships != c.source.ships {
				t.Fatalf("seat %d launch %d: actions %+v and %+v, want all %d ships from body %d", seat, i, d, l, c.source.ships, c.source.id)
			}
			delta := c.target.position.Sub(c.source.position)
			current := math.Atan2(delta.Y, delta.X)
			if d.Angle != current {
				t.Fatalf("seat %d launch %d: diag-direct angle %v, want the current-position heading %v", seat, i, d.Angle, current)
			}
			want := current
			if aim, ok := g.LeadAim(c.source.id, c.target.id, c.source.ships); ok {
				want = aim.Angle
			}
			if l.Angle != want {
				t.Fatalf("seat %d launch %d: diag-lead angle %v, want %v", seat, i, l.Angle, want)
			}
		}
	}
}
