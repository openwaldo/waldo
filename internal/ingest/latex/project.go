// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package latex

import (
	"fmt"
	"io/fs"
	"maps"
	"path"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Project owns a single logical document in one verified source tree.
type Project struct {
	Root     string
	Members  []string
	Expanded string
	origins  []origin
}

// Keep one boundary per literal segment, not one entry per byte.
type origin struct {
	end             int
	path            string
	endsControlWord bool
}

func (project *Project) appendSegment(out *strings.Builder, name, text string) {
	if text == "" {
		return
	}
	// An include boundary ends a control word. Keep ordinary text contiguous.
	if n := len(project.origins); n > 0 && project.origins[n-1].endsControlWord && projectLetter(text[0]) {
		out.WriteByte(' ')
	}
	out.WriteString(text)
	i := len(text)
	for i > 0 && projectLetter(text[i-1]) {
		i--
	}
	project.origins = append(project.origins, origin{
		end: out.Len(), path: name,
		endsControlWord: i > 0 && i < len(text) && text[i-1] == '\\',
	})
}

type projectFile struct {
	text      string
	body, end int // body is zero for an unwrapped fragment
	includes  []projectInclude
}

type projectInclude struct {
	start, end int
	target     string
	subfile    bool
}

// Plan consumes the entire bounded, verified source. Paths are slash-relative
// to that source, never filesystem lookups. Every file has at most one parent.
func Plan(files map[string]string) ([]Project, error) {
	if len(files) == 0 {
		return nil, fmt.Errorf("empty LaTeX source")
	}
	names := slices.Sorted(maps.Keys(files))
	parsed := make(map[string]projectFile, len(files))
	parent := make(map[string]string)
	for _, name := range names {
		if !fs.ValidPath(name) || strings.ContainsAny(name, "\\:\x00") || path.Ext(name) != ".tex" {
			return nil, fmt.Errorf("unsupported LaTeX source path %q", name)
		}
		// Claim as we scan so repeated includes cannot build an unbounded list.
		claim := func(target string) error {
			if _, ok := files[target]; !ok {
				return fmt.Errorf("missing dependency %q", target)
			}
			if other, ok := parent[target]; ok {
				return fmt.Errorf("duplicate LaTeX dependency %q, already included by %q", target, other)
			}
			parent[target] = name
			return nil
		}
		file, err := scanProjectFile(name, files[name], claim)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		parsed[name] = file
	}
	var projects []Project

	for _, name := range names {
		if parent[name] != "" {
			continue
		}
		if parsed[name].body == 0 {
			return nil, fmt.Errorf("unclaimed LaTeX fragment %q", name)
		}
		project := Project{Root: name}
		var text strings.Builder
		if err := project.expand(parsed, name, false, 1, &text); err != nil {
			return nil, err
		}
		slices.Sort(project.Members)
		for _, member := range project.Members {
			delete(parsed, member)
		}
		project.Expanded = text.String()
		projects = append(projects, project)
	}
	// With at most one parent per file, only cycles and their descendants
	// can remain unreachable from all parentless files.
	if len(parsed) > 0 {
		name := slices.Min(slices.Collect(maps.Keys(parsed)))
		// Follow parents past any descendants to identify a cycle member.
		for range len(parsed) {
			name = parent[name]
		}
		return nil, fmt.Errorf("cycle in LaTeX dependencies at %q", name)
	}
	return projects, nil
}

func (project *Project) expand(files map[string]projectFile, name string, subfile bool, depth int, out *strings.Builder) error {
	if depth > 64 {
		return fmt.Errorf("LaTeX include depth exceeds 64 at %q", name)
	}
	f := files[name]
	start, end := 0, len(f.text)
	if name != project.Root && f.body != 0 {
		if !subfile || !f.subfileOf(name, project.Root) {
			return fmt.Errorf("ambiguous included document %q in %q", name, project.Root)
		}
		start, end = f.body, f.end
	}
	project.Members = append(project.Members, name)
	for _, ref := range f.includes {
		project.appendSegment(out, name, f.text[start:ref.start])
		if err := project.expand(files, ref.target, ref.subfile, depth+1, out); err != nil {
			return err
		}
		start = ref.end
	}
	project.appendSegment(out, name, f.text[start:end])
	return nil
}

const projectBegin = `\begin{document}`
const projectEnd = `\end{document}`

// Do not silently discard arbitrary preamble material from a wrapped subfile.
func (file projectFile) subfileOf(name, root string) bool {
	preamble := strings.TrimSpace(file.text[:file.body-len(projectBegin)])
	if preamble == "" {
		return true
	}
	arg, ok := strings.CutPrefix(preamble, `\documentclass[`)
	if !ok {
		return false
	}
	arg, ok = strings.CutSuffix(arg, `]{subfiles}`)
	if !ok {
		return false
	}
	target, err := projectTarget(name, arg)
	return err == nil && target == root
}

func projectTarget(name, arg string) (string, error) {
	if arg == "" || path.IsAbs(arg) || path.Base(arg) == "." || path.Base(arg) == ".." || strings.HasSuffix(arg, "/") {
		return "", fmt.Errorf("expected a relative LaTeX path, got %q", arg)
	}
	for _, c := range arg {
		if !unicode.IsLetter(c) && !unicode.IsDigit(c) && !strings.ContainsRune("/._-", c) {
			return "", fmt.Errorf("unsupported LaTeX path %q", arg)
		}
	}
	if path.Ext(arg) == "" {
		arg += ".tex"
	}
	target := path.Join(path.Dir(name), arg)
	if !fs.ValidPath(target) || path.Ext(target) != ".tex" {
		return "", fmt.Errorf("invalid LaTeX dependency %q", arg)
	}
	return target, nil
}

func scanProjectFile(name, raw string, claim func(string) error) (projectFile, error) {
	var file projectFile
	if !utf8.ValidString(raw) || strings.IndexByte(raw, 0) >= 0 {
		return file, fmt.Errorf("expected NUL-free UTF-8")
	}
	text := stripProjectComments(raw)
	file.text = text
	depth := 0
	for i := 0; i < len(text); {
		start := i
		ch := text[i]
		i++
		switch ch {
		case '{':
			depth++
			continue
		case '}':
			depth--
			if depth < 0 {
				return file, fmt.Errorf("unmatched closing brace")
			}
			continue
		case '\\':
		default:
			continue
		}
		for i < len(text) && projectLetter(text[i]) {
			i++
		}
		if i == start+1 {
			if i == len(text) {
				return file, fmt.Errorf("unfinished control sequence")
			}
			i++ // escaped symbol, including a second backslash
			continue
		}
		cmd := text[start+1 : i]
		switch cmd {
		case "begin", "end":
			if strings.HasPrefix(text[start:], projectBegin) {
				if depth != 0 || file.body != 0 || len(file.includes) > 0 {
					return file, fmt.Errorf("unexpected document start or preamble include")
				}
				i = start + len(projectBegin)
				file.body = i
			} else if strings.HasPrefix(text[start:], projectEnd) {
				if depth != 0 || file.body == 0 || strings.TrimSpace(text[start+len(projectEnd):]) != "" {
					return file, fmt.Errorf("unexpected document end or trailing material")
				}
				file.end = start
				return file, nil
			}
		case "input", "include", "subfile":
			if depth != 0 {
				return file, fmt.Errorf("nested include argument is unsupported")
			}
			for i < len(text) && strings.ContainsRune(" \t\n", rune(text[i])) {
				i++
			}
			if i == len(text) || text[i] != '{' {
				return file, fmt.Errorf("expected braced path for %s", cmd)
			}
			arg, _, ok := strings.Cut(text[i+1:], "}")
			if !ok {
				return file, fmt.Errorf("unterminated path for %s", cmd)
			}
			target, err := projectTarget(name, arg)
			if err != nil {
				return file, err
			}
			if err := claim(target); err != nil {
				return file, err
			}
			i += len(arg) + 2
			file.includes = append(file.includes, projectInclude{start, i, target, cmd == "subfile"})
		case "verb", "includeonly", "inputIfFileExists", "InputIfFileExists":
			return file, fmt.Errorf("unsupported LaTeX command %q", cmd)
		}
	}
	if file.body != 0 || depth != 0 {
		return file, fmt.Errorf("unclosed document or group")
	}
	return file, nil
}

func projectLetter(c byte) bool {
	return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z'
}

func stripProjectComments(text string) string {
	text = strings.ReplaceAll(strings.ReplaceAll(text, "\r\n", "\n"), "\r", "\n")
	if !strings.Contains(text, "%") {
		return text
	}
	var out strings.Builder
	wordEnd := -1
	for i := 0; i < len(text); {
		switch text[i] {
		case '\\':
			start := i
			i++
			if i < len(text) && projectLetter(text[i]) {
				for i < len(text) && projectLetter(text[i]) {
					i++
				}
				wordEnd = out.Len() + i - start
			} else if i < len(text) {
				i++
			}
			out.WriteString(text[start:i])
		case '%':
			n := strings.IndexByte(text[i:], '\n')
			if n < 0 {
				return out.String()
			}
			i += n + 1
			for i < len(text) && (text[i] == ' ' || text[i] == '\t') {
				i++
			}
			// A comment terminates a control word. Never join two halves of a command.
			if wordEnd == out.Len() && i < len(text) && projectLetter(text[i]) {
				out.WriteByte(' ')
			}
		default:
			out.WriteByte(text[i])
			i++
		}
	}
	return out.String()
}
