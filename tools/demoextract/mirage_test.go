package main

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

func TestArrowSinkUsesZstd(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ticks.arrow")
	sink, err := newArrowSink(path, "test_only", allowedMapName)
	if err != nil {
		t.Fatal(err)
	}
	if err := sink.append(rawFrame{players: []map[string]any{{"name": "bot"}}}); err != nil {
		t.Fatal(err)
	}
	if err := sink.close(); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(data, []byte{0x28, 0xb5, 0x2f, 0xfd}) {
		t.Fatal("missing Zstandard frame in Arrow IPC file")
	}
}

func TestProjectileEntityReuse(t *testing.T) {
	lives := make(lifetimes)
	lives.start(12, 101, 2, "Smoke", 1)
	if lives.match(12, 2, "Smoke") != 101 || lives.match(12, 3, "Smoke") != 0 {
		t.Fatal("incorrect attribution")
	}
	lives.end(12, 101)
	if lives.match(12, 2, "Smoke") != 0 {
		t.Fatal("stale match")
	}
	lives.start(12, 102, 2, "Smoke", 2)
	lives.end(12, 101)
	if lives.match(12, 2, "Smoke") != 102 {
		t.Fatal("reused entity")
	}
	lives.start(12, 103, 2, "Smoke", 3)
	if lives.match(12, 2, "Smoke") != 0 {
		t.Fatal("ambiguous match")
	}
}

func TestLegacyOutputUnchanged(t *testing.T) {
	sink, err := openEvents("", "unused")
	if err != nil || sink != nil {
		t.Fatal("unexpected sidecar")
	}
	s := rawSchemaV1("test_only", "de_mirage")
	if len(s.Fields()) != 5 || s.Field(4).Name != "events_json" || rawSchema != "RawTickV1" {
		t.Fatal("legacy schema")
	}
}
