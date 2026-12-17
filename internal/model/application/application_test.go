// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package application

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	git "github.com/go-git/go-git/v5"
	"github.com/go-git/go-git/v5/plumbing"
	"github.com/go-git/go-git/v5/plumbing/object"
)

const trainerManifest = `kind: waldo-trainer
schema: 1
name: test
protocol: 1
entrypoint: {module: trainer.main}
commands: {resolve: resolve, train: train, evaluate: evaluate}
launch_profiles: [single-process]
objectives: [causal-language-modeling]
output: huggingface
schemas: {architecture: architecture.json, parameters: parameters.json}
environments:
  cpu: {kind: python-lock, lock: pylock.toml, python: 3.12.3}
`
const tokenizerManifest = `kind: waldo-tokenizer
schema: 1
name: test
protocol: 1
entrypoint: {script: tokenizer.py}
commands: {serve: serve}
tokenizer: {name: test, vocabulary_size: 259, special_tokens: {pad: 0, bos: 1, eos: 2}, deterministic: true}
schemas: {configuration: configuration.json}
environments:
  cpu: {kind: python-lock, lock: pylock.toml, python: 3.12.3}
`

func TestManifest(t *testing.T) {
	for _, fixture := range []struct{ kind, data string }{{"waldo-trainer", trainerManifest}, {"waldo-tokenizer", tokenizerManifest}} {
		m, hash, err := ParseManifest([]byte(fixture.data), fixture.kind)
		if err != nil {
			t.Fatal(err)
		}
		if hash != Digest([]byte(fixture.data)) {
			t.Fatal("manifest bytes not hashed")
		}
		b, err := json.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		if _, _, err := ParseManifest(b, fixture.kind); err != nil {
			t.Fatal(err)
		}
	}
	cases := map[string]string{
		"missing schema":   strings.Replace(trainerManifest, "parameters: parameters.json", "parameters: ../escape.json", 1),
		"unknown output":   strings.Replace(trainerManifest, "output: huggingface", "output: invalid", 1),
		"probe":            strings.Replace(trainerManifest, "evaluate: evaluate", "probe: probe", 1),
		"kind":             strings.Replace(trainerManifest, "waldo-trainer", "trainer", 1),
		"schema":           strings.Replace(trainerManifest, "schema: 1", "schema: 2", 1),
		"protocol":         strings.Replace(trainerManifest, "protocol: 1", "protocol: 2", 1),
		"executable":       strings.Replace(trainerManifest, "module: trainer.main", "executable: trainer", 1),
		"both entrypoints": strings.Replace(trainerManifest, "module: trainer.main", "module: trainer.main, script: train.py", 1),
		"escape script":    strings.Replace(trainerManifest, "module: trainer.main", "script: ../train.py", 1),
		"environment":      strings.Replace(trainerManifest, "python-lock", "venv", 1),
		"lock escape":      strings.Replace(trainerManifest, "pylock.toml", "../pylock.toml", 1),
		"unknown nested":   strings.Replace(trainerManifest, "python: 3.12.3", "python: 3.12.3, extra: true", 1),
		"extra doc":        trainerManifest + "---\n{}\n",
	}
	for name, data := range cases {
		t.Run(name, func(t *testing.T) {
			if _, _, err := ParseManifest([]byte(data), "waldo-trainer"); err == nil {
				t.Fatal("accepted invalid manifest")
			}
		})
	}
}
func TestSourcePins(t *testing.T) {
	for _, commit := range []string{"main", "v1", "abcd", strings.Repeat("g", 40)} {
		if (Source{Repository: "https://example.invalid/repo", Commit: commit, Path: "."}).Validate() == nil {
			t.Fatalf("accepted %q", commit)
		}
	}
	for _, path := range []string{"", "../x", "/x", "a/../x", "a\\b", "C:/x"} {
		if (Source{Repository: "https://example.invalid/repo", Commit: strings.Repeat("a", 40), Path: path}).Validate() == nil {
			t.Fatalf("accepted path %q", path)
		}
	}
}
func fixtureRepo(t *testing.T) (string, string) {
	t.Helper()
	root := t.TempDir()
	repo, err := git.PlainInit(root, false)
	if err != nil {
		t.Fatal(err)
	}
	files := map[string]string{"app/waldo-trainer.yaml": trainerManifest, "app/waldo-tokenizer.yaml": tokenizerManifest, "app/tokenizer.py": "# not executed\n", "app/architecture.json": "{}", "app/parameters.json": "{}", "app/configuration.json": "{}", "app/pylock.toml": "lock-version = '1.0'\n"}
	for name, data := range files {
		p := filepath.Join(root, name)
		if err := os.MkdirAll(filepath.Dir(p), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(data), 0644); err != nil {
			t.Fatal(err)
		}
	}
	wt, err := repo.Worktree()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := wt.Add("."); err != nil {
		t.Fatal(err)
	}
	hash, err := wt.Commit("fixture", &git.CommitOptions{Author: &object.Signature{Name: "Test", Email: "test@example.invalid", When: time.Unix(1, 0)}})
	if err != nil {
		t.Fatal(err)
	}
	return root, hash.String()
}
func TestSourceCache(t *testing.T) {
	repo, commit := fixtureRepo(t)
	cache := t.TempDir()
	t.Cleanup(func() { removeTemporarySource(cache) })
	source := Source{Repository: "https://example.invalid/trainer.git", Commit: commit, Path: "app"}
	first, err := fixtureResolve(t, repo, cache, source, "waldo-trainer", "cpu")
	if err != nil {
		t.Fatal(err)
	}
	second, err := fixtureResolve(t, repo, cache, source, "waldo-tokenizer", "cpu")
	if err != nil {
		t.Fatal(err)
	}
	if first.Directory != second.Directory || first.Tree != second.Tree || first.ManifestSHA256 != Digest([]byte(trainerManifest)) {
		t.Fatal("source identity/cache mismatch")
	}
	r, err := git.PlainOpen(repo)
	if err != nil {
		t.Fatal(err)
	}
	commitObject, err := r.CommitObject(plumbing.NewHash(commit))
	if err != nil {
		t.Fatal(err)
	}
	tree, err := commitObject.Tree()
	if err != nil {
		t.Fatal(err)
	}
	subtree, err := tree.Tree("app")
	if err != nil {
		t.Fatal(err)
	}
	if first.Tree != subtree.Hash.String() {
		t.Fatal("selected path tree hash not recorded")
	}
	// Prove reuse without a remote, and verify every file rather than just HEAD.
	if err := os.Rename(repo, repo+"-offline"); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Rename(repo+"-offline", repo) })
	if _, err := fixtureResolve(t, repo, cache, source, "waldo-trainer", "cpu"); err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(first.Directory, "pylock.toml")
	if err := os.Chmod(p, 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte("tampered"), 0444); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(p, 0444); err != nil {
		t.Fatal(err)
	}
	if _, err := fixtureResolve(t, repo, cache, source, "waldo-trainer", "cpu"); err == nil || !strings.Contains(err.Error(), "hash mismatch") {
		t.Fatalf("tampering: %v", err)
	}
}
func TestSourceRefusals(t *testing.T) {
	repo, commit := fixtureRepo(t)
	for _, tc := range []struct{ name, path, environment, commit string }{{"missing path", "missing", "cpu", commit}, {"missing env", "app", "gpu", commit}, {"missing commit", "app", "cpu", strings.Repeat("a", 40)}} {
		t.Run(tc.name, func(t *testing.T) {
			cache := t.TempDir()
			t.Cleanup(func() { removeTemporarySource(cache) })
			_, err := fixtureResolve(t, repo, cache, Source{Repository: "https://example.invalid/trainer.git", Commit: tc.commit, Path: tc.path}, "waldo-trainer", tc.environment)
			if err == nil {
				t.Fatal("accepted invalid source")
			}
		})
	}
	if err := os.Symlink("/etc/passwd", filepath.Join(repo, "escape")); err != nil {
		t.Fatal(err)
	}
	r, _ := git.PlainOpen(repo)
	wt, _ := r.Worktree()
	_, _ = wt.Add("escape")
	hash, err := wt.Commit("link", &git.CommitOptions{Author: &object.Signature{Name: "Test", Email: "test@example.invalid", When: time.Unix(2, 0)}})
	if err != nil {
		t.Fatal(err)
	}
	cache := t.TempDir()
	t.Cleanup(func() { removeTemporarySource(cache) })
	_, err = fixtureResolve(t, repo, cache, Source{Repository: "https://example.invalid/trainer.git", Commit: hash.String(), Path: "app"}, "waldo-trainer", "cpu")
	if err == nil {
		t.Fatal("accepted symlink")
	}
}
func TestConcurrentSourceCache(t *testing.T) {
	repo, commit := fixtureRepo(t)
	cache := t.TempDir()
	t.Cleanup(func() { removeTemporarySource(cache) })
	source := Source{Repository: "https://example.invalid/trainer.git", Commit: commit, Path: "app"}
	results := make(chan error, 4)
	for i := 0; i < 4; i++ {
		go func() {
			_, err := fixtureResolve(t, repo, cache, source, "waldo-trainer", "cpu")
			results <- err
		}()
	}
	for i := 0; i < 4; i++ {
		if err := <-results; err != nil {
			t.Fatal(err)
		}
	}
	entries, err := os.ReadDir(cache)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 {
		t.Fatalf("cache has %d entries after concurrent fetch", len(entries))
	}
}

// The checkout is the trainer's working directory and import root, so a file
// planted in a cached checkout (for example bytecode) must fail verification.
func TestSourceCacheRejectsPlantedFiles(t *testing.T) {
	for _, planted := range []string{"app/sitecustomize.py", "app/__pycache__/trainer.cpython-312.pyc"} {
		t.Run(planted, func(t *testing.T) {
			repo, commit := fixtureRepo(t)
			cache := t.TempDir()
			t.Cleanup(func() { removeTemporarySource(cache) })
			source := Source{Repository: "https://example.invalid/trainer.git", Commit: commit, Path: "app"}
			first, err := fixtureResolve(t, repo, cache, source, "waldo-trainer", "cpu")
			if err != nil {
				t.Fatal(err)
			}
			checkout := filepath.Dir(first.Directory)
			p := filepath.Join(checkout, filepath.FromSlash(planted))
			for dir := filepath.Dir(p); ; dir = filepath.Dir(dir) {
				if _, err := os.Stat(dir); err == nil {
					if err := os.Chmod(dir, 0755); err != nil {
						t.Fatal(err)
					}
					break
				}
			}
			if err := os.MkdirAll(filepath.Dir(p), 0755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(p, []byte("planted"), 0444); err != nil {
				t.Fatal(err)
			}
			_ = filepath.WalkDir(checkout, func(path string, d os.DirEntry, err error) error {
				if err == nil && d.IsDir() {
					return os.Chmod(path, 0555)
				}
				return err
			})
			if _, err := fixtureResolve(t, repo, cache, source, "waldo-trainer", "cpu"); err == nil || !strings.Contains(err.Error(), "unexpected source cache file") {
				t.Fatalf("planted file accepted: %v", err)
			}
		})
	}
}

func fixtureResolve(t *testing.T, repo, cache string, source Source, kind, environment string) (ResolvedSource, error) {
	t.Helper()
	return resolveSource(context.Background(), cache, source, kind, environment, func(ctx context.Context, dest string, bare bool, options *git.CloneOptions) (*git.Repository, error) {
		options.URL = repo
		return git.PlainCloneContext(ctx, dest, bare, options)
	})
}
func TestSourceCredentials(t *testing.T) {
	for _, repository := range []string{"https://secret@example.com/repo", "https://user:secret@example.com/repo", "https://example.com/repo?token=secret", "https://example.com/repo#secret", "ssh://secret@example.com/repo"} {
		source := Source{Repository: repository, Commit: strings.Repeat("a", 40), Path: "."}
		if err := source.Validate(); err == nil || strings.Contains(err.Error(), "secret") {
			t.Fatalf("credential accepted or leaked: %v", err)
		}
	}
	if err := (Source{Repository: "https://example.com/repo", Commit: strings.Repeat("a", 40), Path: "."}).Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestTokenizerMayInheritEnvironment(t *testing.T) {
	raw := strings.Split(tokenizerManifest, "environments:")[0]
	m, _, err := ParseManifest([]byte(raw), "waldo-tokenizer")
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Environments) != 0 {
		t.Fatal("unexpected environment")
	}
	m.Tokenizer.SpecialTokens["eos"] = 259
	if err = m.Validate("waldo-tokenizer"); err == nil {
		t.Fatal("invalid special token accepted")
	}
	m.Tokenizer = nil
	if err = m.Validate("waldo-tokenizer"); err == nil {
		t.Fatal("missing static facts accepted")
	}
}

// Each refusal must hold on its own; assert the specific reason.
func TestManifestCapabilityRefusals(t *testing.T) {
	for name, tc := range map[string]struct{ kind, data, reason string }{
		"trainer serve":            {"waldo-trainer", strings.Replace(trainerManifest, "evaluate: evaluate}", "evaluate: evaluate, serve: serve}", 1), "resolve, train and evaluate only"},
		"option command":           {"waldo-trainer", strings.Replace(trainerManifest, "train: train", "train: --train", 1), "resolve, train and evaluate only"},
		"unknown launch profile":   {"waldo-trainer", strings.Replace(trainerManifest, "[single-process]", "[single-process, mpi]", 1), "unsupported launch profile"},
		"unknown objective":        {"waldo-trainer", strings.Replace(trainerManifest, "[causal-language-modeling]", "[preference-optimization]", 1), "unsupported objective"},
		"trainer configuration":    {"waldo-trainer", strings.Replace(trainerManifest, "parameters: parameters.json}", "parameters: parameters.json, configuration: configuration.json}", 1), "architecture and parameters schema paths"},
		"trainer tokenizer facts":  {"waldo-trainer", trainerManifest + "tokenizer: {name: test, vocabulary_size: 259, special_tokens: {pad: 0, bos: 1, eos: 2}, deterministic: true}\n", "trainer cannot declare tokenizer facts"},
		"inexact python":           {"waldo-trainer", strings.Replace(trainerManifest, "python: 3.12.3", "python: \"3.12\"", 1), "exact Python 3.x.y"},
		"tokenizer launch profile": {"waldo-tokenizer", tokenizerManifest + "launch_profiles: [single-process]\n", "serve only"},
		"tokenizer objective":      {"waldo-tokenizer", tokenizerManifest + "objectives: [causal-language-modeling]\n", "serve only"},
		"tokenizer output":         {"waldo-tokenizer", tokenizerManifest + "output: safetensors\n", "serve only"},
		"tokenizer train":          {"waldo-tokenizer", strings.Replace(tokenizerManifest, "{serve: serve}", "{serve: serve, train: train}", 1), "serve only"},
		"tiny vocabulary":          {"waldo-tokenizer", strings.Replace(tokenizerManifest, "vocabulary_size: 259, special_tokens: {pad: 0, bos: 1, eos: 2}", "vocabulary_size: 2, special_tokens: {pad: 0, bos: 1, eos: 1}", 1), "name, vocabulary and deterministic"},
		"eos outside vocabulary":   {"waldo-tokenizer", strings.Replace(tokenizerManifest, "eos: 2}", "eos: 259}", 1), "valid eos token"},
		"nondeterministic":         {"waldo-tokenizer", strings.Replace(tokenizerManifest, "deterministic: true", "deterministic: false", 1), "deterministic encoding"},
	} {
		t.Run(name, func(t *testing.T) {
			if _, _, err := ParseManifest([]byte(tc.data), tc.kind); err == nil || !strings.Contains(err.Error(), tc.reason) {
				t.Fatalf("want %q, got %v", tc.reason, err)
			}
		})
	}
	m, _, err := ParseManifest([]byte(strings.Replace(trainerManifest, "output: huggingface\n", "", 1)), "waldo-trainer")
	if err != nil || m.Output != "safetensors" {
		t.Fatalf("default output profile: %q %v", m.Output, err)
	}
}

func TestSourceRepositoryForms(t *testing.T) {
	for _, repository := range []string{"http://example.com/repo", "https:///repo", "https:repo", "https://example.com\\repo", "https://example.com/org\\repo", "git@example.com:org/repo.git", "file:///srv/repo"} {
		if err := (Source{Repository: repository, Commit: strings.Repeat("a", 40), Path: "."}).Validate(); err == nil || !strings.Contains(err.Error(), "HTTPS URL without credentials") {
			t.Fatalf("accepted %q: %v", repository, err)
		}
	}
	// Acquisition is SHA-1 only, so validation refuses SHA-256 object names too.
	if err := (Source{Repository: "https://example.com/repo", Commit: strings.Repeat("a", 64), Path: "."}).Validate(); err == nil || !strings.Contains(err.Error(), "SHA-1") {
		t.Fatalf("Validate accepted SHA-256 commit: %v", err)
	}
	// Source identity is the exact lowercase SHA-1 a compose names: no
	// abbreviations, uppercase spellings or trailing characters.
	for _, commit := range []string{strings.Repeat("A", 40), strings.Repeat("a", 39), strings.Repeat("a", 41), strings.Repeat("a", 40) + "\n", "g" + strings.Repeat("a", 39)} {
		if err := (Source{Repository: "https://example.com/repo", Commit: commit, Path: "."}).Validate(); err == nil || !strings.Contains(err.Error(), "full lowercase git commit hash") {
			t.Fatalf("Validate accepted commit %q: %v", commit, err)
		}
	}
	if err := (Source{Repository: "https://example.com/repo", Commit: strings.Repeat("a", 40), Path: "."}).Validate(); err != nil {
		t.Fatalf("Validate refused a full SHA-1 commit: %v", err)
	}
	_, err := resolveSource(context.Background(), t.TempDir(), Source{Repository: "https://example.com/repo", Commit: strings.Repeat("a", 64), Path: "."}, "waldo-trainer", "cpu", func(context.Context, string, bool, *git.CloneOptions) (*git.Repository, error) {
		t.Fatal("fetched an unsupported object format")
		return nil, nil
	})
	if err == nil || !strings.Contains(err.Error(), "SHA-1") {
		t.Fatalf("SHA-256 commit: %v", err)
	}
}

// Cached sources must stay read-only and link-free, independently of content.
func TestSourceCacheRejectsPermissionAndLinkChanges(t *testing.T) {
	for name, tc := range map[string]struct {
		change func(t *testing.T, entry, directory string)
		reason string
	}{
		"writable file": {func(t *testing.T, _, directory string) {
			if err := os.Chmod(filepath.Join(directory, "pylock.toml"), 0644); err != nil {
				t.Fatal(err)
			}
		}, "not read-only"},
		"writable directory": {func(t *testing.T, _, directory string) {
			if err := os.Chmod(directory, 0755); err != nil {
				t.Fatal(err)
			}
		}, "writable source cache path"},
		"link in repository store": {func(t *testing.T, entry, _ string) {
			git := filepath.Join(entry, "git")
			if err := os.Chmod(git, 0755); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink("/etc", filepath.Join(git, "planted")); err != nil {
				t.Fatal(err)
			}
			if err := os.Chmod(git, 0555); err != nil {
				t.Fatal(err)
			}
		}, "symlink in source cache"},
	} {
		t.Run(name, func(t *testing.T) {
			repo, commit := fixtureRepo(t)
			cache := t.TempDir()
			t.Cleanup(func() { removeTemporarySource(cache) })
			source := Source{Repository: "https://example.invalid/trainer.git", Commit: commit, Path: "app"}
			first, err := fixtureResolve(t, repo, cache, source, "waldo-trainer", "cpu")
			if err != nil {
				t.Fatal(err)
			}
			tc.change(t, filepath.Dir(filepath.Dir(first.Directory)), first.Directory)
			if _, err := fixtureResolve(t, repo, cache, source, "waldo-trainer", "cpu"); err == nil || !strings.Contains(err.Error(), tc.reason) {
				t.Fatalf("want %q, got %v", tc.reason, err)
			}
		})
	}
}

// A file the manifest names must be a regular file in the pinned tree.
func TestSourceRequiresRegularApplicationFiles(t *testing.T) {
	root := t.TempDir()
	repo, err := git.PlainInit(root, false)
	if err != nil {
		t.Fatal(err)
	}
	files := map[string]string{"app/waldo-trainer.yaml": trainerManifest, "app/architecture.json": "{}", "app/parameters.json": "{}", "app/pylock.toml/nested": "lock"}
	for name, data := range files {
		p := filepath.Join(root, name)
		if err := os.MkdirAll(filepath.Dir(p), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(data), 0644); err != nil {
			t.Fatal(err)
		}
	}
	wt, err := repo.Worktree()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := wt.Add("."); err != nil {
		t.Fatal(err)
	}
	hash, err := wt.Commit("directory lock", &git.CommitOptions{Author: &object.Signature{Name: "Test", Email: "test@example.invalid", When: time.Unix(3, 0)}})
	if err != nil {
		t.Fatal(err)
	}
	cache := t.TempDir()
	t.Cleanup(func() { removeTemporarySource(cache) })
	_, err = fixtureResolve(t, root, cache, Source{Repository: "https://example.invalid/trainer.git", Commit: hash.String(), Path: "app"}, "waldo-trainer", "cpu")
	if err == nil || !strings.Contains(err.Error(), "is not regular") {
		t.Fatalf("directory lock: %v", err)
	}
}

// Schema loading and environment materialization re-check the checkout for
// links, and environment materialization requires a python-lock declaration.
func TestResolvedSourceUseRefusals(t *testing.T) {
	dir := t.TempDir()
	for name, data := range map[string]string{"architecture.json": "{}", "pylock.toml": "lock"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(data), 0644); err != nil {
			t.Fatal(err)
		}
	}
	source := ResolvedSource{Directory: dir, Manifest: Manifest{Environments: map[string]Environment{"cpu": {Kind: "python-lock", Lock: "pylock.toml", Python: "3.12.3"}, "venv": {Kind: "venv", Lock: "pylock.toml", Python: "3.12.3"}}}}
	if _, err := source.EnsureEnvironment(context.Background(), "venv", "python3", t.TempDir()); err == nil || !strings.Contains(err.Error(), "invalid or missing python-lock environment") {
		t.Fatalf("non python-lock environment: %v", err)
	}
	if _, err := source.LoadSchema("architecture.json", true); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("/etc/passwd", filepath.Join(dir, "planted")); err != nil {
		t.Fatal(err)
	}
	if _, err := source.LoadSchema("architecture.json", true); err == nil || !strings.Contains(err.Error(), "symlink in source cache") {
		t.Fatalf("schema load with link: %v", err)
	}
	if _, err := source.EnsureEnvironment(context.Background(), "cpu", "python3", t.TempDir()); err == nil || !strings.Contains(err.Error(), "symlink in source cache") {
		t.Fatalf("environment with link: %v", err)
	}
}
