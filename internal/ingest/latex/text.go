// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package latex

import (
	"fmt"
	"strings"
	"unicode/utf8"
)

const maxTextDepth = 64

// Text extracts the body of a single document after Plan has normalized
// line endings, stripped comments and expanded its literal dependencies.
// It never loads packages, evaluates macros or typesets math.
func (project Project) Text() (string, error) {
	expanded := project.Expanded
	if !utf8.ValidString(expanded) || strings.ContainsRune(expanded, 0) {
		return "", fmt.Errorf("expected NUL-free UTF-8 LaTeX")
	}
	p := textReader{rest: expanded}
	p.skipSpace()
	if p.take(`\documentclass`) {
		p.skipSpace()
		if p.take("[") && !p.take("10pt]") && !p.take("11pt]") && !p.take("12pt]") {
			return "", fmt.Errorf("unsupported LaTeX document class option")
		}
		p.skipSpace()
		if !p.take("{article}") && !p.take("{book}") && !p.take("{report}") {
			return "", fmt.Errorf("unsupported LaTeX document class")
		}
		p.skipSpace()
		for p.take(`\usepackage`) {
			p.skipSpace()
			if !p.take("{amsmath}") && !p.take("{amssymb}") && !p.take("{subfiles}") {
				return "", fmt.Errorf("unsupported LaTeX package")
			}
			p.skipSpace()
		}
	}
	if !p.take(`\begin{document}`) {
		return "", fmt.Errorf("unsupported LaTeX preamble or missing document")
	}
	if err := p.body(0); err != nil {
		offset := len(expanded) - p.tokenRemaining
		for _, segment := range project.origins {
			if offset < segment.end {
				return "", fmt.Errorf("%s: %w", segment.path, err)
			}
		}
		return "", err
	}
	p.skipSpace()
	if p.rest != "" || strings.TrimSpace(p.out.String()) == "" {
		return "", fmt.Errorf("empty LaTeX body or trailing content")
	}
	return p.out.String(), nil
}

type textReader struct {
	rest           string
	out            strings.Builder
	gap            string
	tokenRemaining int // bytes remaining at the start of the current body token
}

func (p *textReader) take(prefix string) bool {
	var ok bool
	p.rest, ok = strings.CutPrefix(p.rest, prefix)
	return ok
}

func (p *textReader) skipSpace() string {
	before := p.rest
	p.rest = strings.TrimLeft(p.rest, " \t\n")
	return before[:len(before)-len(p.rest)]
}

func (p *textReader) write(value string) {
	if p.out.Len() > 0 {
		p.out.WriteString(p.gap)
	}
	p.gap = ""
	p.out.WriteString(value)
}

// Consume one control word, escaped symbol, or ordinary byte.
func (p *textReader) token() string {
	s := p.rest
	n := 1
	if s[0] == '\\' && len(s) > 1 {
		for n < len(s) && (s[n] >= 'a' && s[n] <= 'z' || s[n] >= 'A' && s[n] <= 'Z') {
			n++
		}
		if n == 1 {
			n++
		}
	}
	p.rest = s[n:]
	return s[:n]
}

func (p *textReader) body(depth int) error {
	if depth > maxTextDepth {
		return fmt.Errorf("LaTeX group nesting exceeds %d", maxTextDepth)
	}
	for p.rest != "" {
		if gap := p.skipSpace(); gap != "" {
			if strings.Count(gap, "\n") >= 2 {
				p.gap = "\n\n"
			} else if p.gap == "" {
				p.gap = " "
			}
			continue
		}
		if (depth == 0 && p.take(`\end{document}`)) || (depth > 0 && p.take("}")) {
			return nil
		}
		start := p.rest
		p.tokenRemaining = len(start)
		token := p.token()
		switch token {
		case `\section`, `\subsection`, `\subsubsection`, `\chapter`:
			if depth != 0 {
				return fmt.Errorf("nested LaTeX heading")
			}
			p.take("*")
			p.gap = "\n\n"
			before := p.out.Len()
			if err := p.group(depth); err != nil {
				return err
			}
			if p.out.Len() == before {
				return fmt.Errorf("empty LaTeX heading")
			}
			p.gap = "\n\n"
		case `\emph`, `\textbf`, `\textit`, `\texttt`:
			if err := p.group(depth); err != nil {
				return err
			}
		case "{":
			if err := p.body(depth + 1); err != nil {
				return err
			}
		case `\par`:
			p.gap = "\n\n"
		case "~", `\ `:
			if p.gap == "" {
				p.gap = " "
			}
		case `\$`, `\%`, `\&`, `\_`, `\#`, `\{`, `\}`:
			p.write(token[1:])
		case "$", `\(`, `\[`, `\begin`:
			if err := p.math(start, token); err != nil {
				return err
			}
		case "}", "&", "#", "_", "^", "%":
			return fmt.Errorf("unexpected LaTeX character %q", token)
		default:
			if token[0] == '\\' {
				return fmt.Errorf("unsupported LaTeX control %.48q", token)
			}
			p.write(token)
		}
	}
	return fmt.Errorf("unclosed LaTeX group or document")
}

func (p *textReader) group(depth int) error {
	p.skipSpace()
	if !p.take("{") {
		return fmt.Errorf("expected braced LaTeX argument")
	}
	return p.body(depth + 1)
}

// Preserve delimited math literally. Check grouping and control names,
// without attempting to interpret the mathematical expression.
func (p *textReader) math(start, token string) error {
	var close string
	switch token {
	case "$":
		close = "$"
		if p.take("$") {
			close = "$$"
		}
	case `\(`:
		close = `\)`
	case `\[`:
		close = `\]`
	case `\begin`:
		switch {
		case p.take("{equation}"):
			close = `\end{equation}`
		case p.take("{equation*}"):
			close = `\end{equation*}`
		default:
			return fmt.Errorf("unsupported LaTeX environment")
		}
	}
	depth := 0
	content := p.rest
	for p.rest != "" {
		if strings.HasPrefix(p.rest, `\end{document}`) {
			return fmt.Errorf("unclosed LaTeX math, expected %q", close)
		}
		if strings.HasPrefix(p.rest, close) {
			if depth != 0 || strings.TrimSpace(content[:len(content)-len(p.rest)]) == "" {
				return fmt.Errorf("unbalanced or empty LaTeX math")
			}
			p.rest = p.rest[len(close):]
			display := close != "$" && close != `\)`
			if display {
				p.gap = "\n\n"
			}
			p.write(start[:len(start)-len(p.rest)])
			if display {
				p.gap = "\n\n"
			}
			return nil
		}
		// An included fragment may supply a token inside this formula.
		p.tokenRemaining = len(p.rest)
		t := p.token()
		switch t {
		case "{":
			depth++
			if depth > maxTextDepth {
				return fmt.Errorf("LaTeX math nesting exceeds %d", maxTextDepth)
			}
		case "}":
			depth--
			if depth < 0 {
				return fmt.Errorf("unmatched brace in LaTeX math")
			}
		case "$", "%", "#", "&":
			return fmt.Errorf("unexpected LaTeX math character %q", t)
		case `\$`, `\%`, `\&`, `\_`, `\#`, `\{`, `\}`, `\,`, `\;`, `\!`,
			`\frac`, `\sqrt`, `\sum`, `\prod`, `\int`, `\lim`, `\infty`, `\to`,
			`\alpha`, `\beta`, `\gamma`, `\delta`, `\pi`, `\theta`, `\lambda`,
			`\times`, `\cdot`, `\pm`, `\leq`, `\geq`, `\neq`, `\approx`:
		default:
			if t[0] == '\\' {
				return fmt.Errorf("unsupported LaTeX math control %.48q", t)
			}
		}
		p.tokenRemaining = len(start)
	}
	return fmt.Errorf("unclosed LaTeX math")
}
