// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package tokenizerapp

import (
	"context"
	"github.com/openwaldo/waldo/internal/model/applaunch"
	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/model/pythonenv"
	"github.com/openwaldo/waldo/internal/testpython"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func fixture(t *testing.T, code string) applaunch.Request {
	t.Helper()
	interpreter := testpython.Require(t)
	python := interpreter.Path
	root := t.TempDir()
	source := filepath.Join(root, "source")
	env := filepath.Join(root, "env")
	scratch := filepath.Join(root, "scratch")
	for _, dir := range []string{source, filepath.Join(env, "bin"), scratch} {
		if err := os.MkdirAll(dir, 0755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Symlink(python, filepath.Join(env, "bin", "python")); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(source, "app.py"), []byte(code), 0444); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(source, "pylock.toml"), []byte("fixture lock"), 0444); err != nil {
		t.Fatal(err)
	}
	for name, raw := range map[string]string{"architecture.json": `{"type":"object"}`, "parameters.json": `{"type":"object","properties":{"lr":{"type":"number"}},"additionalProperties":false}`} {
		if err := os.WriteFile(filepath.Join(source, name), []byte(raw), 0444); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Chmod(source, 0555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(source, 0755) })
	return applaunch.Request{Source: application.ResolvedSource{Directory: source, Manifest: application.Manifest{Kind: "waldo-tokenizer", Tokenizer: ptrFacts(), Schema: 1, Protocol: 1, Name: "test", Entrypoint: application.Entrypoint{Module: "app"}, Commands: application.Commands{Serve: "serve"}, Schemas: application.Schemas{Configuration: "architecture.json"}, Environments: map[string]application.Environment{"cpu": {Kind: "python-lock", Lock: "pylock.toml", Python: interpreter.Version}}}}, Environment: pythonenv.Result{Identity: pythonenv.Identity{Name: "cpu", Kind: "python-lock", InterpreterVersion: interpreter.Version, LockSHA256: application.Digest([]byte("fixture lock"))}, Run: pythonenv.RunEvidence{CachePath: env}}, Command: "resolve", Scratch: scratch}
}

const program = `import sys,json
for line in sys.stdin:
 r=json.loads(line)
 o={"kind":r["kind"],"protocol":1,"id":r["id"]}
 if r["kind"]=="serve": o["runtime"]={"python":sys.version.split()[0]}
 elif r["kind"]=="encode": o["tokens"]=[b+3 for b in r.get("text", "").encode()]
 else: o["text"]=bytes(t-3 for t in r.get("tokens",[])).decode()
 print(json.dumps(o),flush=True)
`

func facts() Facts {
	return Facts{Name: "fixture", VocabularySize: 259, SpecialTokens: map[string]int{"pad": 0, "bos": 1, "eos": 2}, Deterministic: true}
}
func TestCodecRoundTrip(t *testing.T) {
	r := fixture(t, program)
	c, err := Open(context.Background(), r, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	for _, text := range []string{"", "hello", "é😀"} {
		if got := c.Decode(c.Encode(text)); got != text {
			t.Fatalf("got %q: %v", got, c.Err())
		}
		if c.Count(text) != len([]byte(text)) {
			t.Fatal("count")
		}
	}
	if c.Err() != nil {
		t.Fatal(c.Err())
	}
}
func TestCodecFailures(t *testing.T) {
	for name, replacement := range map[string]string{
		"not-json":       `print("not JSON",flush=True); continue`,
		"unknown":        "o['unexpected']=True",
		"wrong-id":       "o['id']+=1",
		"wrong-kind":     "o['kind']='other'",
		"wrong-protocol": "o['protocol']=2",
		"out-of-range":   "o['tokens']=[259]",
		"negative":       "o['tokens']=[-1]",
		"error":          "o={'kind':'error','protocol':1,'id':r['id'],'error':'bad','error_class':'input'}",
		"exit":           "sys.exit(1)",
		"oversize":       "o['tokens']=[1]*6000000",
	} {
		t.Run(name, func(t *testing.T) {
			code := strings.Replace(program, "print(json.dumps(o),flush=True)", "if r['kind']=='encode': "+replacement+"\n print(json.dumps(o),flush=True)", 1)
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			c, err := Open(ctx, fixture(t, code), map[string]any{})
			if err != nil {
				t.Fatal(err)
			}
			defer c.Close()
			c.Encode("x")
			if c.Err() == nil {
				t.Fatal("accepted invalid response")
			}
			c.Encode("again")
		})
	}
}
func TestCodecCancellation(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	_, err := Open(ctx, fixture(t, "import time; time.sleep(60)"), map[string]any{})
	if err == nil {
		t.Fatal("accepted missing handshake")
	}
}

func ptrFacts() *Facts { f := facts(); return &f }

func TestCodecRejectsUnsolicitedResponse(t *testing.T) {
	code := strings.Replace(program, "print(json.dumps(o),flush=True)", "print(json.dumps(o),flush=True)\n if r['kind']=='encode': print(json.dumps(o),flush=True)", 1)
	c, err := Open(context.Background(), fixture(t, code), map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	c.Encode("one")
	c.Encode("two")
	if c.Err() == nil {
		t.Fatal("accepted unsolicited response")
	}
}
func TestCodecRejectsMissingRuntime(t *testing.T) {
	code := strings.Replace(program, `o["runtime"]={"python":sys.version.split()[0]}`, `o["runtime"]={}`, 1)
	if c, err := Open(context.Background(), fixture(t, code), map[string]any{}); err == nil {
		c.Close()
		t.Fatal("accepted missing runtime")
	}
}
