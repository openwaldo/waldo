// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package latex

import (
	"fmt"
	"maps"
	"slices"
	"strings"
	"testing"
)

func TestPlanNestedDocuments(t *testing.T) {
	files := map[string]string{
		"other.tex": strings.Repeat("% \\input{missing}\r\n", 5000) + `\begin{document}Other\end{document}`,
		"a/main.tex": `\documentclass{book}
\begin{document}First \input {ch/uno}. \include{dos.tex} Last.\end{document}`,
		"a/ch/uno.tex": `uno \subfile{sub}`,
		"a/ch/sub.tex": `\documentclass[../main.tex]{subfiles}
\begin{document}sub \input{../leaf}\end{document}`,
		"a/leaf.tex": `fin`,
		"a/dos.tex":  `dos`,
	}
	before := maps.Clone(files)
	want := []Project{
		{Root: "a/main.tex", Members: []string{"a/ch/sub.tex", "a/ch/uno.tex", "a/dos.tex", "a/leaf.tex", "a/main.tex"}, Expanded: `\documentclass{book}
\begin{document}First uno sub fin. dos Last.\end{document}`},
		{Root: "other.tex", Members: []string{"other.tex"}, Expanded: `\begin{document}Other\end{document}`},
	}
	for range 5 {
		got, err := Plan(files)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != len(want) {
			t.Fatalf("projects = %+v", got)
		}
		for i, p := range got {
			if p.Root != want[i].Root || p.Expanded != want[i].Expanded || !slices.Equal(p.Members, want[i].Members) {
				t.Fatalf("project %d = %+v", i, p)
			}
		}
	}
	if !maps.Equal(before, files) {
		t.Fatal("planner changed source")
	}
}

func TestPlanEscapesAndComments(t *testing.T) {
	input := `\begin{document}a% \input{ignored}` + "\r\n\t  " + `b\% c\\% \end{document}` + "\r" + `\\input{literal} \input% join
  {part}\end{document}`
	got, err := Plan(map[string]string{"r.tex": input, "part.tex": "P"})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Expanded != `\begin{document}ab\% c\\\\input{literal} P\end{document}` {
		t.Fatalf("projects = %+v", got)
	}
}

func TestPlanRejectsAmbiguousSources(t *testing.T) {
	doc := func(body string) string { return `\begin{document}` + body + `\end{document}` }
	for name, files := range map[string]map[string]string{
		"empty":              {},
		"orphan":             {"r.tex": doc("X"), "extra.tex": "unreferenced"},
		"non-tex":            {"r.tex": doc("X"), "extra.bib": "ignored"},
		"missing":            {"r.tex": doc(`\input{missing}`)},
		"same child twice":   {"r.tex": doc(`\input{a}\include{./a.tex}`), "a.tex": "A"},
		"shared chapter":     {"q.tex": doc(`\input{a}`), "r.tex": doc(`\input{a}`), "a.tex": "A"},
		"cycle":              {"a.tex": `\input{b}`, "b.tex": `\input{a}`},
		"disconnected cycle": {"q.tex": doc("Q"), "a.tex": `\input{a}`},
		"wrapped input":      {"r.tex": doc(`\input{a}`), "a.tex": doc("A")},
		"ambiguous subfile":  {"r.tex": doc(`\subfile{a}`), "a.tex": `\documentclass{article}` + doc("A")},
		"wrong parent":       {"r.tex": doc(`\subfile{a}`), "a.tex": `\documentclass[other.tex]{subfiles}` + doc("A")},
		"preamble input":     {"r.tex": `\input{a}` + doc("X"), "a.tex": "A"},
		"outside root":       {"r.tex": doc("X") + `\input{a}`, "a.tex": "A"},
		"two documents":      {"r.tex": doc("X") + doc("Y")},
		"unclosed":           {"r.tex": `\begin{document}X`},
		"bad key":            {"../r.tex": doc("X")},
		"malformed UTF-8":    {"r.tex": doc("\xff")},
		"nul":                {"r.tex": doc("\x00")},
	} {
		t.Run(name, func(t *testing.T) {
			if got, err := Plan(files); err == nil || got != nil {
				t.Fatalf("got %+v, %v", got, err)
			}
		})
	}
}

func TestPlanRequiresLiteralLocalIncludes(t *testing.T) {
	for _, command := range []string{`\input x`, `\input{}`, `\input{x`, `\input{{x}}`, `\input{\name}`, `\input{#1}`, `\input{/x}`, `\input{C:/x}`, `\include{../../x}`, `\subfile{a\x}`, `\input{foo.sty}`, `\input{../x}`} {
		_, err := Plan(map[string]string{"root.tex": `\begin{document}` + command + `\end{document}`, "x.tex": "X"})
		if err == nil {
			t.Errorf("accepted %q", command)
		}
	}
}

func TestPlanLimitsDepth(t *testing.T) {
	files := map[string]string{"root.tex": `\begin{document}\input{1}\end{document}`, "80.tex": "Z"}
	for i := 1; i < 80; i++ {
		files[fmt.Sprintf("%d.tex", i)] = fmt.Sprintf(`\input{%d}`, i+1)
	}
	if _, err := Plan(files); err == nil || !strings.Contains(err.Error(), "depth") {
		t.Fatalf("depth error = %v", err)
	}
}

func TestPlanDoesNotCreateCommandsAcrossComments(t *testing.T) {
	files := map[string]string{"r.tex": "\\begin{document}\\in% no command\nput{x}\\end{document}", "x.tex": "X"}
	if _, err := Plan(files); err == nil {
		t.Fatal("comment turned an unclaimed file into an include")
	}
}

func TestControlWordsAtIncludeBoundaries(t *testing.T) {
	for _, test := range []struct{ name, body, part, want string }{
		{"enter", `First\par\input{part}`, "Second.", "First\n\nSecond."},
		{"leave", `\input{part}Second.`, `First\par`, "First\n\nSecond."},
		{"math", `$\alpha\input{part}$`, "x", `$\alpha x$`},
		{"plain text", `r\input{part}d`, "e", "red"},
		{"unsupported", `\input{part}bf{A}`, `\text`, ""},
	} {
		t.Run(test.name, func(t *testing.T) {
			projects, err := Plan(map[string]string{
				"book.tex": `\begin{document}` + test.body + `\end{document}`,
				"part.tex": test.part,
			})
			if err != nil {
				t.Fatal(err)
			}
			got, err := projects[0].Text()
			if test.want == "" {
				if err == nil || !strings.Contains(err.Error(), "part.tex") || got != "" {
					t.Fatalf("unsupported command joined across files: %q, %v", got, err)
				}
			} else if err != nil || got != test.want {
				t.Fatalf("Text() = %q, %v, want %q", got, err, test.want)
			}
		})
	}
}

func TestPlanRejectsDuplicateBeforeLaterSyntaxError(t *testing.T) {
	files := map[string]string{"r.tex": "\\begin{document}\\input{x}\\input{x}\\input{", "x.tex": "X"}
	if _, err := Plan(files); err == nil || !strings.Contains(err.Error(), "duplicate LaTeX dependency") {
		t.Fatalf("expected duplicate error, got %v", err)
	}
}

func TestCycleIdentifiesMember(t *testing.T) {
	_, err := Plan(map[string]string{
		"other.tex": `\begin{document}OK\end{document}`,
		"a.tex":     `\input{b}`, "b.tex": `\input{a}`,
	})
	if err == nil || !strings.Contains(err.Error(), "cycle") || !strings.Contains(err.Error(), "a.tex") {
		t.Fatalf("cycle error = %v", err)
	}
}

func TestUnsupportedMathInIncludedFileNamesFragment(t *testing.T) {
	projects, err := Plan(map[string]string{
		"book.tex":    `\begin{document}$x + \input{terms/y}$\end{document}`,
		"terms/y.tex": `\unknown{y}`,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := projects[0].Text(); err == nil || !strings.Contains(err.Error(), "terms/y.tex") {
		t.Fatalf("unsupported math control: %v", err)
	}
}

func TestUnsupportedMarkupNamesIncludedFile(t *testing.T) {
	for _, markup := range []string{`\includegraphics{plot}`, `\begin{tabular}x\end{tabular}`, `$x`} {
		projects, err := Plan(map[string]string{
			"book.tex":        `\begin{document}Before \input{part} after.\end{document}`,
			"part.tex":        `\input{nested/leaf}`,
			"nested/leaf.tex": markup,
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := projects[0].Text(); err == nil || !strings.Contains(err.Error(), "nested/leaf.tex") {
			t.Fatalf("markup %q: %v", markup, err)
		}
	}
}
