// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package application

import "testing"

func TestStaticSchemaValidation(t *testing.T) {
	raw := []byte(`{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","properties":{"rate":{"type":"number","exclusiveMinimum":0}},"additionalProperties":false}`)
	schema, err := CompileSchema(raw, false)
	if err != nil {
		t.Fatal(err)
	}
	if schema.SHA256() != Digest(raw) {
		t.Fatal("schema bytes changed")
	}
	for _, v := range []map[string]any{{"rate": 0}, {"rate": "bad"}, {"unsupported": 1}} {
		if err := schema.Validate(v); err == nil {
			t.Fatalf("accepted %v", v)
		}
	}
	if err := schema.Validate(map[string]any{"rate": 0.1}); err != nil {
		t.Fatal(err)
	}
	for _, raw := range []string{`{"$ref":"https://example.com/schema.json"}`, `{"$ref":"file:///etc/passwd"}`, `{"$schema":"http://json-schema.org/draft-07/schema#"}`} {
		if _, err := CompileSchema([]byte(raw), false); err == nil {
			t.Fatalf("accepted external schema %s", raw)
		}
	}
}
