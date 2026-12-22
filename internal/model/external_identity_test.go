// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/model/pythonenv"
	"github.com/openwaldo/waldo/internal/training"
	"gopkg.in/yaml.v3"
)

// identityVariant changes one input of the external lifecycle fixture.
type identityVariant struct {
	builder     func(*Builder)
	compose     func(*Compose, *PreparedStage)
	trainer     func(*testing.T, *application.ResolvedSource)
	tokenizer   func(*testing.T, *application.ResolvedSource)
	environment func(*testing.T, string, *pythonenv.Result)
	// planOnly accepts a training failure after the immutable plan is written.
	planOnly bool
}

// copySource copies a fixture source directory and replaces one file.
func copySource(t *testing.T, source *application.ResolvedSource, name, content string) {
	t.Helper()
	dir := t.TempDir()
	entries, err := os.ReadDir(source.Directory)
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		raw, err := os.ReadFile(filepath.Join(source.Directory, entry.Name()))
		if err != nil {
			t.Fatal(err)
		}
		if entry.Name() == name {
			raw = []byte(content)
		}
		if err := os.WriteFile(filepath.Join(dir, entry.Name()), raw, 0444); err != nil {
			t.Fatal(err)
		}
	}
	source.Directory = dir
}

// externalIdentity composes the tokenizer lifecycle fixture, with a separate
// tokenizer environment, after applying v. It returns the immutable model ID.
func externalIdentity(t *testing.T, v identityVariant) Inspection {
	t.Helper()
	b, c, p := tokenizerLifecycleFixture(t, true, false)
	resolve, ensure := b.External.ResolveSource, b.External.EnsureEnvironment
	b.External.ResolveSource = func(ctx context.Context, cache string, source application.Source, kind, env string) (application.ResolvedSource, error) {
		resolved, err := resolve(ctx, cache, source, kind, env)
		if err != nil {
			return resolved, err
		}
		// The fixture resolver ignores its request; pin what was requested.
		resolved.Source = source
		if kind == "waldo-trainer" && v.trainer != nil {
			v.trainer(t, &resolved)
		}
		if kind == "waldo-tokenizer" && v.tokenizer != nil {
			v.tokenizer(t, &resolved)
		}
		return resolved, nil
	}
	b.External.EnsureEnvironment = func(ctx context.Context, source application.ResolvedSource, name, python, cache string) (pythonenv.Result, error) {
		result, err := ensure(ctx, source, name, python, cache)
		result.Identity.Name = name
		role := "trainer"
		if source.Manifest.Kind == "waldo-tokenizer" {
			role = "tokenizer"
		}
		if err == nil && v.environment != nil {
			v.environment(t, role, &result)
		}
		return result, err
	}
	if v.builder != nil {
		v.builder(&b)
	}
	if v.compose != nil {
		v.compose(&c, &p)
	}
	inspection, err := b.Compose(context.Background(), "identity", c, []PreparedStage{p})
	if err != nil && v.planOnly {
		inspection, err = Inspect(b.Root, "identity")
	}
	if err != nil {
		t.Fatal(err)
	}
	if inspection.Plan.Tokenizer == nil || inspection.Plan.Tokenizer.Environment == nil || inspection.Plan.Tokenizer.SchemaDocument == "" {
		t.Fatalf("tokenizer identity incomplete: %+v", inspection.Plan.Tokenizer)
	}
	return inspection
}

// Decision 1 and ADR 0092: each portable input forks the model identity, and
// host or launch facts never do. This uses the real compose builder, rather
// than hashing a hand-built plan.
func TestExternalComposeIdentityCoversPortableInputsOnly(t *testing.T) {
	control := externalIdentity(t, identityVariant{})
	if again := externalIdentity(t, identityVariant{}); again.Model.ID != control.Model.ID {
		t.Fatal("identical external composes produced different model IDs")
	}
	altered := func(old, replacement string) func(*testing.T, *application.ResolvedSource) {
		return func(t *testing.T, s *application.ResolvedSource) {
			raw, err := os.ReadFile(filepath.Join(s.Directory, old))
			if err != nil {
				t.Fatal(err)
			}
			copySource(t, s, old, strings.Replace(string(raw), `"type":"object"`, replacement, 1))
		}
	}
	portable := map[string]identityVariant{
		"trainer repository":        {compose: func(c *Compose, _ *PreparedStage) { c.Trainer.Source.Repository = "https://example.com/other.git" }},
		"trainer commit":            {compose: func(c *Compose, _ *PreparedStage) { c.Trainer.Source.Commit = strings.Repeat("e", 40) }},
		"trainer path":              {compose: func(c *Compose, _ *PreparedStage) { c.Trainer.Source.Path = "trainer" }},
		"trainer tree":              {trainer: func(_ *testing.T, s *application.ResolvedSource) { s.Tree = strings.Repeat("f", 40) }},
		"trainer manifest":          {trainer: func(_ *testing.T, s *application.ResolvedSource) { s.ManifestSHA256 = strings.Repeat("f", 64) }},
		"output profile":            {planOnly: true, trainer: func(_ *testing.T, s *application.ResolvedSource) { s.Manifest.Output = "huggingface" }},
		"interaction":               {compose: func(c *Compose, _ *PreparedStage) { c.Interaction = Interaction{Template: InteractionChatMLV1} }},
		"architecture schema bytes": {trainer: altered("architecture.json", `"type":"object","title":"changed"`)},
		"parameter schema bytes":    {trainer: altered("parameters.json", `"type":"object","title":"changed"`)},
		"environment name": {
			compose: func(c *Compose, _ *PreparedStage) { c.Trainer.Environment = "other" },
			trainer: func(_ *testing.T, s *application.ResolvedSource) {
				environments := map[string]application.Environment{}
				for name, e := range s.Manifest.Environments {
					environments[name] = e
				}
				environments["other"] = environments["cpu"]
				s.Manifest.Environments = environments
			},
		},
		"environment lock": {
			trainer: func(t *testing.T, s *application.ResolvedSource) { copySource(t, s, "pylock.toml", "changed lock") },
			environment: func(_ *testing.T, role string, r *pythonenv.Result) {
				if role == "trainer" {
					r.Identity.LockSHA256 = application.Digest([]byte("changed lock"))
				}
			},
		},
		"interpreter version": {
			trainer: func(_ *testing.T, s *application.ResolvedSource) {
				environments := map[string]application.Environment{}
				for name, e := range s.Manifest.Environments {
					e.Python = "3.99.0"
					environments[name] = e
				}
				s.Manifest.Environments = environments
			},
			environment: func(_ *testing.T, role string, r *pythonenv.Result) {
				if role == "trainer" {
					r.Identity.InterpreterVersion = "3.99.0"
				}
			},
		},
		"architecture": {compose: func(c *Compose, _ *PreparedStage) { c.Architecture.External.Values["custom_width"] = 41 }},
		"requested trainer parameters": {compose: func(c *Compose, p *PreparedStage) {
			c.Stages[0].Parameters.ExternalTrainerParameters = map[string]any{"rate": 0.5}
			p.Stage.Parameters.ExternalTrainerParameters = map[string]any{"rate": 0.5}
		}},
		"shared data policy": {compose: func(c *Compose, p *PreparedStage) {
			c.Stages[0].Parameters.Seed = 8
			p.Stage.Parameters.Seed = 8
		}},
		"tokenizer repository": {compose: func(c *Compose, _ *PreparedStage) {
			c.Tokenizer.Source.Repository = "https://example.com/other-tokenizer.git"
		}},
		"tokenizer commit":   {compose: func(c *Compose, _ *PreparedStage) { c.Tokenizer.Source.Commit = strings.Repeat("e", 40) }},
		"tokenizer tree":     {tokenizer: func(_ *testing.T, s *application.ResolvedSource) { s.Tree = strings.Repeat("f", 40) }},
		"tokenizer manifest": {tokenizer: func(_ *testing.T, s *application.ResolvedSource) { s.ManifestSHA256 = strings.Repeat("f", 64) }},
		"tokenizer static facts": {tokenizer: func(_ *testing.T, s *application.ResolvedSource) {
			facts := *s.Manifest.Tokenizer
			facts.Name = "renamed-byte"
			s.Manifest.Tokenizer = &facts
		}},
		"tokenizer schema bytes": {tokenizer: altered("configuration.json", `"type":"object","title":"changed"`)},
		"tokenizer environment lock": {
			tokenizer: func(t *testing.T, s *application.ResolvedSource) { copySource(t, s, "pylock.toml", "changed lock") },
			environment: func(_ *testing.T, role string, r *pythonenv.Result) {
				if role == "tokenizer" {
					r.Identity.LockSHA256 = application.Digest([]byte("changed lock"))
				}
			},
		},
	}
	// The fixture's tokenizer configuration schema forbids properties; use a
	// permissive schema to vary the configuration value itself.
	portable["tokenizer configuration"] = identityVariant{
		tokenizer: altered("configuration.json", `"type":"object","properties":{"lowercase":{"type":"boolean"}}`),
		compose:   func(c *Compose, _ *PreparedStage) { c.Tokenizer.Configuration = map[string]any{"lowercase": true} },
	}
	permissive := externalIdentity(t, identityVariant{tokenizer: portable["tokenizer configuration"].tokenizer})
	seen := map[string]string{control.Model.ID: "control", permissive.Model.ID: "permissive tokenizer schema"}
	for name, variant := range portable {
		t.Run(name, func(t *testing.T) {
			id := externalIdentity(t, variant).Model.ID
			if previous, ok := seen[id]; ok {
				t.Fatalf("model ID %s also produced by %s", id, previous)
			}
			seen[id] = name
		})
	}

	host := map[string]identityVariant{
		"environment run evidence": {environment: func(t *testing.T, _ string, r *pythonenv.Result) {
			r.Run.InterpreterSHA256 = strings.Repeat("e", 64)
			r.Run.PlatformTag = "cp399-cp399-other_platform"
			r.Run.InstallerVersion = "99.0"
			r.Run.Wheels = map[string]string{"other.whl": strings.Repeat("e", 64)}
		}},
		"environment cache location": {environment: func(t *testing.T, _ string, r *pythonenv.Result) {
			moved := filepath.Join(t.TempDir(), "env")
			if err := os.MkdirAll(filepath.Join(moved, "bin"), 0755); err != nil {
				t.Fatal(err)
			}
			target, err := os.Readlink(filepath.Join(r.Run.CachePath, "bin", "python"))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(target, filepath.Join(moved, "bin", "python")); err != nil {
				t.Fatal(err)
			}
			r.Run.CachePath = moved
		}},
		"launch and cache options": {builder: func(b *Builder) {
			b.External.Cache = filepath.Join(b.Root, "elsewhere")
			b.External.Python = "/opt/other/python3"
			b.External.NCCLInterface = "eth9"
			b.External.NCCLHCA = "mlx5_9"
			b.External.NCCLGDRLevel = "PHB"
		}},
		"tokenizer runtime evidence": {tokenizer: func(t *testing.T, s *application.ResolvedSource) {
			raw, err := os.ReadFile(filepath.Join(s.Directory, "codec.py"))
			if err != nil {
				t.Fatal(err)
			}
			copySource(t, s, "codec.py", strings.Replace(string(raw), `{"python":sys.version.split()[0]}`, `{"python":"9.9.9","other":"runtime"}`, 1))
		}},
	}
	// Host facts are still recorded, as run evidence.
	recorded := map[string]func(training.ExternalExecution) bool{
		"environment run evidence": func(e training.ExternalExecution) bool {
			trainer, tokenizer := e.Environments["trainer"], e.Environments["tokenizer"]
			return trainer.InterpreterSHA256 == strings.Repeat("e", 64) && trainer.PlatformTag == "cp399-cp399-other_platform" && tokenizer.InstallerVersion == "99.0"
		},
		"tokenizer runtime evidence": func(e training.ExternalExecution) bool { return e.TokenizerRuntime["python"] == "9.9.9" },
	}
	for name, variant := range host {
		t.Run(name, func(t *testing.T) {
			inspection := externalIdentity(t, variant)
			if inspection.Model.ID != control.Model.ID {
				t.Fatalf("host fact changed model ID: %s != %s", inspection.Model.ID, control.Model.ID)
			}
			if check := recorded[name]; check != nil && !check(*inspection.RunBOMs[0].Execution.External) {
				t.Fatalf("host fact missing from run evidence: %+v", inspection.RunBOMs[0].Execution.External)
			}
		})
	}
}

const nativeIdentityCompose = "kind: waldo-model-compose\nschema: 1\n" +
	"architecture:\n  family: decoder-transformer\n  context_tokens: 128\n  vocabulary_size: 256\n  hidden_size: 64\n  intermediate_size: 192\n  layers: 2\n  attention_heads: 4\n  key_value_heads: 2\n  tie_embeddings: true\n  parameter_dtype: float32\n  tokenizer:\n    name: byte\n    revision: sha256:example\n" +
	"stages:\n  - name: pretrain\n    type: pre-training\n    objective: causal-language-modeling\n    corpora:\n      - example\n    parameters:\n      steps: 2\n      batch_size: 1\n      sequence_length: 64\n      learning_rate: 0.001\n      weight_decay: 0.01\n      warmup_steps: 1\n      gradient_accumulation_steps: 1\n      seed: 7\n"

// A compose without a trainer block must behave exactly as upstream. These
// digests were produced by this test's builder path at upstream c07ed8a; they
// cover compose decoding, built-in parameter defaults, plan and run BOM.
func TestNativeComposeIdentityMatchesUpstream(t *testing.T) {
	file := filepath.Join(t.TempDir(), "compose.yaml")
	if err := os.WriteFile(file, []byte(nativeIdentityCompose), 0600); err != nil {
		t.Fatal(err)
	}
	c, _, err := LoadCompose(file)
	if err != nil {
		t.Fatal(err)
	}
	b := lineageBuilder(t.TempDir())
	if c, err = b.ResolveCompose(context.Background(), "native", c, false); err != nil {
		t.Fatal(err)
	}
	i, err := b.Compose(context.Background(), "native", c, []PreparedStage{preparedFixture(t, c.Stages[0])})
	if err != nil {
		t.Fatal(err)
	}
	compose, _ := hashJSON(c)
	run, _ := hashJSON(i.RunBOMs[0])
	for name, pair := range map[string][2]string{
		"compose":  {compose, "a31c9dce63599b8da614a47e79ae924a579b3529ac95e1add2218be2415128c8"},
		"model ID": {i.Model.ID, "85f83122fa673a5b8309b5ff2ef0692a07362d1fcccde118d09db66af285ed68"},
		"run BOM":  {run, "62f55c0df33c31e3c7c89cc91f4ca1c07b6592635d15d4286482546eacbc97e3"},
		"run pin":  {i.Model.Runs[0].BOMSHA256, "62f55c0df33c31e3c7c89cc91f4ca1c07b6592635d15d4286482546eacbc97e3"},
	} {
		if pair[0] != pair[1] {
			t.Errorf("native %s digest %s differs from upstream %s", name, pair[0], pair[1])
		}
	}
	if i.Plan.Kind != "waldo-model-plan" || i.Model.Kind != "waldo-model" || i.Plan.Trainer != nil || i.Plan.Environment != nil {
		t.Fatalf("native records gained external facts: %+v", i.Plan)
	}
}

const externalTokenizerBlock = `tokenizer:
  source:
    repository: https://example.com/tokenizers.git
    commit: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
    path: tokenizers/tiny
  configuration: {}
`

// Compose refusals each name their own reason, so one check cannot mask
// another (an error from a later check would otherwise satisfy err != nil).
func TestExternalApplicationBlockRefusalReasons(t *testing.T) {
	native := strings.Replace(nativeIdentityCompose, "      weight_decay: 0.01\n      warmup_steps: 1\n      gradient_accumulation_steps: 1\n", "", 1)
	for name, tc := range map[string]struct{ text, reason string }{
		"tokenizer without trainer":     {native + externalTokenizerBlock, "requires a top-level trainer"},
		"native null trainer map":       {native + "      external_trainer_parameters: null\n", "requires a top-level trainer"},
		"native empty trainer map":      {native + "      external_trainer_parameters: {}\n", "requires a top-level trainer"},
		"invalid trainer environment":   {strings.Replace(externalComposeFixture, "  environment: cpu", "  environment: CPU/../x", 1), "named environment"},
		"missing trainer environment":   {strings.Replace(externalComposeFixture, "  environment: cpu\n", "", 1), "named environment"},
		"invalid tokenizer environment": {externalComposeFixture + strings.Replace(externalTokenizerBlock, "  configuration: {}\n", "  environment: CPU/../x\n  configuration: {}\n", 1), "invalid tokenizer environment"},
		"tokenizer credential":          {externalComposeFixture + strings.Replace(externalTokenizerBlock, "https://example.com", "https://user:secret@example.com", 1), "without credentials"},
		"tokenizer branch":              {externalComposeFixture + strings.Replace(externalTokenizerBlock, strings.Repeat("b", 40), "main", 1), "full lowercase git commit"},
		"outer optimizer":               {strings.Replace(externalComposeFixture, "      tokens: 128", "      weight_decay: 0\n      tokens: 128", 1), "must move into parameters.external_trainer_parameters"},
		"shared field override":         {strings.Replace(externalComposeFixture, "        optimizer: custom", "        sequence_length: 64", 1), "cannot override shared field"},
		"shared data override":          {strings.Replace(externalComposeFixture, "        optimizer: custom", "        data: {}", 1), "cannot override shared field"},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := loadExternalFixture(t, tc.text)
			if err == nil || !strings.Contains(err.Error(), tc.reason) {
				t.Fatalf("want %q, got %v", tc.reason, err)
			}
		})
	}
	with, err := loadExternalFixture(t, externalComposeFixture+externalTokenizerBlock)
	if err != nil {
		t.Fatal(err)
	}
	if with.Tokenizer == nil || with.Tokenizer.Source.Path != "tokenizers/tiny" {
		t.Fatalf("tokenizer block lost: %+v", with.Tokenizer)
	}
	// Older strict readers refuse a tokenizer block, in both encodings.
	data, _ := json.Marshal(with)
	var old legacyCompose
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	if err := d.Decode(&old); err == nil {
		t.Fatal("old JSON reader accepted tokenizer")
	}
	y := yaml.NewDecoder(strings.NewReader(nativeIdentityCompose + externalTokenizerBlock))
	y.KnownFields(true)
	if err := y.Decode(&old); err == nil {
		t.Fatal("old YAML reader accepted tokenizer")
	}
}

// An explicit null trainer keeps native semantics in both encodings.
func TestNullTrainerIsNative(t *testing.T) {
	plain, err := loadExternalFixture(t, nativeIdentityCompose)
	if err != nil {
		t.Fatal(err)
	}
	want, _ := hashJSON(plain)
	text := strings.Replace(nativeIdentityCompose, "schema: 1\n", "schema: 1\ntrainer: null\n", 1)
	data, _ := json.Marshal(plain)
	asJSON := strings.Replace(string(data), "{", `{"trainer":null,`, 1)
	for name, raw := range map[string]string{"yaml": text, "json": asJSON} {
		t.Run(name, func(t *testing.T) {
			c, err := loadExternalFixture(t, raw)
			if err != nil {
				t.Fatal(err)
			}
			if got, _ := hashJSON(c); got != want || c.Stages[0].external {
				t.Fatalf("null trainer changed native compose: %s != %s", got, want)
			}
		})
	}
}

// validateExternalPlan re-checks every pinned identity fact on read. Each
// inconsistency is refused for its own reason.
func TestExternalPlanRejectsInconsistentPins(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "model", nil)
	configuration := map[string]any{"lowercase": false}
	configurationHash, _ := hashJSON(configuration)
	schema := `{"type":"object","properties":{"lowercase":{"type":"boolean"}},"additionalProperties":false}`
	base := i.Plan
	base.Tokenizer = &TokenizerIdentity{
		Source:        ApplicationSourcePin{Source: application.Source{Repository: "https://example.com/tokenizer.git", Commit: strings.Repeat("b", 40), Path: "."}, Tree: strings.Repeat("c", 40), ManifestSHA256: strings.Repeat("d", 64)},
		Environment:   &ApplicationEnvironment{Name: "tok", Kind: "python-lock", LockSHA256: strings.Repeat("e", 64), InterpreterVersion: "3.12.3"},
		Configuration: configuration, ConfigurationSHA256: configurationHash, SchemaDocument: schema, SchemaSHA256: application.Digest([]byte(schema)),
		Name: "byte", VocabularySize: 259, SpecialTokens: map[string]int64{"pad": 0, "bos": 1, "eos": 2}, Deterministic: true,
	}
	clone := func() Plan {
		data, err := json.Marshal(base)
		if err != nil {
			t.Fatal(err)
		}
		var p Plan
		if err := json.Unmarshal(data, &p); err != nil {
			t.Fatal(err)
		}
		return p
	}
	if err := validateExternalPlan(clone()); err != nil {
		t.Fatal(err)
	}
	schemaPin := func(p *Plan, architecture bool, document string) {
		if architecture {
			p.TrainerSchemas.ArchitectureDocument = document
			p.TrainerSchemas.ArchitectureSHA256 = application.Digest([]byte(document))
		} else {
			p.TrainerSchemas.ParametersDocument = document
			p.TrainerSchemas.ParametersSHA256 = application.Digest([]byte(document))
		}
	}
	for name, tc := range map[string]struct {
		mutate func(*Plan)
		reason string
	}{
		"trainer tree":            {func(p *Plan) { p.Trainer.Tree = "main" }, "invalid application tree or manifest pin"},
		"trainer manifest":        {func(p *Plan) { p.Trainer.ManifestSHA256 = "abc" }, "invalid application tree or manifest pin"},
		"tokenizer tree":          {func(p *Plan) { p.Tokenizer.Source.Tree = "main" }, "invalid application tree or manifest pin"},
		"tokenizer credential":    {func(p *Plan) { p.Tokenizer.Source.Source.Repository = "https://user:secret@example.com/t.git" }, "without credentials"},
		"tokenizer environment":   {func(p *Plan) { p.Tokenizer.Environment.InterpreterVersion = "3.12" }, "invalid portable application environment"},
		"environment":             {func(p *Plan) { p.Environment.Kind = "venv" }, "invalid portable application environment"},
		"architecture schema pin": {func(p *Plan) { p.TrainerSchemas.ArchitectureSHA256 = strings.Repeat("0", 64) }, "pinned schema hash mismatch"},
		"parameters schema pin":   {func(p *Plan) { p.TrainerSchemas.ParametersSHA256 = strings.Repeat("0", 64) }, "pinned schema hash mismatch"},
		"architecture schema":     {func(p *Plan) { schemaPin(p, true, `{"type":"object","required":["missing"]}`) }, "external architecture"},
		"parameters schema":       {func(p *Plan) { schemaPin(p, false, `{"type":"object","additionalProperties":false}`) }, "pinned trainer schema"},
		"architecture hash":       {func(p *Plan) { p.ArchitectureSHA256 = strings.Repeat("0", 64) }, "external architecture hash mismatch"},
		"output":                  {func(p *Plan) { p.Output = "gguf" }, "invalid external output profile"},
		"origin base":             {func(p *Plan) { p.OriginBOMSHA256 = strings.Repeat("0", 64) }, "cannot use an origin base"},
		"tokenizer configuration": {func(p *Plan) { p.Tokenizer.Configuration["lowercase"] = true }, "invalid tokenizer identity"},
		"tokenizer schema pin":    {func(p *Plan) { p.Tokenizer.SchemaSHA256 = strings.Repeat("0", 64) }, "tokenizer schema hash mismatch"},
		"tokenizer schema": {func(p *Plan) {
			p.Tokenizer.Configuration = map[string]any{"lowercase": "yes"}
			p.Tokenizer.ConfigurationSHA256, _ = hashJSON(p.Tokenizer.Configuration)
		}, "lowercase"},
		"tokenizer nondeterministic": {func(p *Plan) { p.Tokenizer.Deterministic = false }, "invalid tokenizer identity"},
		"tokenizer special token":    {func(p *Plan) { p.Tokenizer.SpecialTokens["eos"] = 259 }, "eos token"},
		"duplicate stage":            {func(p *Plan) { p.Stages = append(p.Stages, p.Stages[0]) }, "invalid external plan stage"},
		"stage corpus":               {func(p *Plan) { p.Stages[0].CorpusBOMSHA256 = "abc" }, "invalid external plan stage"},
		"stage parameters hash": {func(p *Plan) {
			p.Stages[0].Parameters.ExternalTrainerParameters["optimizer"] = "other"
		}, "external trainer parameters hash mismatch"},
	} {
		t.Run(name, func(t *testing.T) {
			p := clone()
			tc.mutate(&p)
			if err := validateExternalPlan(p); err == nil || !strings.Contains(err.Error(), tc.reason) {
				t.Fatalf("want %q, got %v", tc.reason, err)
			}
		})
	}
}
