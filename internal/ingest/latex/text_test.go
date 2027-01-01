// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package latex

import (
	"strings"
	"testing"
)

func extractText(doc string) (string, error) {
	return (Project{Expanded: doc}).Text()
}

func TestText(t *testing.T) {
	for _, test := range []struct{ name, input, want string }{
		{"project", "\\documentclass{article}\n\\begin{document}\n\\section{Proof}\nIntro with $a+b$\n\\[a+b=c\\]\n\\end{document}", "Proof\n\nIntro with $a+b$\n\n\\[a+b=c\\]"},
		{"paragraphs", "\\begin{document}  A\n  B  \t C\n \n\n  D\\par E.  \\end{document}", "A B C\n\nD\n\nE."},
		{"headings", `\documentclass[11pt]{book}\begin{document}\chapter{One}\section*{A \emph{small} heading}Body.\subsection{More}Next.\end{document}`, "One\n\nA small heading\n\nBody.\n\nMore\n\nNext."},
		{"groups", `\documentclass{report}\begin{document}Café: {un\textbf{do}} \emph{a \textit{nested} group}. 中文~字\end{document}`, "Café: undo a nested group. 中文 字"},
		{"escapes", `\begin{document}\{x\_1\} costs \$2 \& 5\% for \#3.\end{document}`, "{x_1} costs $2 & 5% for #3."},
		{"equation", `\begin{document}\begin{equation}x=\sqrt{a^2+b^2}\end{equation}\end{document}`, `\begin{equation}x=\sqrt{a^2+b^2}\end{equation}`},
		{"math", `\documentclass{article}\usepackage{amsmath}\begin{document}Given \(x_{i}\), $\frac{a}{b} + \$1$.\begin{equation*}\sum_{i=1}^n x_i\end{equation*}Then $$a+b=c$$\end{document}`, `Given \(x_{i}\), $\frac{a}{b} + \$1$.

\begin{equation*}\sum_{i=1}^n x_i\end{equation*}

Then

$$a+b=c$$`},
	} {
		t.Run(test.name, func(t *testing.T) {
			for range 2 {
				got, err := extractText(test.input)
				if err != nil || got != test.want {
					t.Fatalf("Text() = %q, %v, want %q", got, err, test.want)
				}
			}
		})
	}
}

func TestTextRejectsUnsupportedOrIncompleteDocuments(t *testing.T) {
	for _, doc := range []string{
		`fragment`,
		`\begin{document}missing end`,
		`\begin{document}ok\end{document}trailing`,
		`\documentclass{unknown}\begin{document}x\end{document}`,
		`\documentclass[main.tex]{subfiles}\begin{document}x\end{document}`,
		`\documentclass{book}\usepackage{unknown}\begin{document}x\end{document}`,
		`\newcommand{\foo}{bar}\begin{document}x\end{document}`,
	} {
		if got, err := extractText(doc); err == nil || got != "" {
			t.Errorf("accepted %q as %q", doc, got)
		}
	}
	deep := strings.Repeat("{", 65) + "x" + strings.Repeat("}", 65)
	for _, body := range []string{
		"", " \n\t", "\u00a0", "\x00", "\xff", `a}`, `a{b`, deep,
		`\section{}`, `\section bad`, `\textbf{\chapter{nested}}`, `\emph word`,
		`\input{chapter}`, `\begin{verbatim}x\end{verbatim}`, `\unknown{a}`,
		`\verb|abc|`, `a%comment`, `\begin{document}twice`, `\halign{a}`,
		`$x`, `$x{a$`, `$x}$`, `\[x\)`, `\(a$b\)`, `\begin{equation}x\end{equation*}`,
		`$\foo{y}$`, `\[\input{chapter}\]`, `$ $`, "$" + deep + "$",
	} {
		if got, err := extractText(`\begin{document}` + body + `\end{document}`); err == nil || got != "" {
			t.Errorf("accepted body %q as %q", body, got)
		}
	}
}

func TestTextUnclosedMathAtDocumentEnd(t *testing.T) {
	for _, open := range []string{"$", "$$", `\(`, `\[`, `\begin{equation}`} {
		_, err := extractText(`\begin{document}` + open + `x\end{document}`)
		if err == nil || !strings.Contains(err.Error(), "unclosed LaTeX math") {
			t.Errorf("open %q: got %v, want unclosed math", open, err)
		}
	}
}
