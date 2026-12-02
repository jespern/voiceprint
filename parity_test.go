package voiceprint

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/jespern/voiceprint/fbank"
)

// Parity with the reference (kaldi-native-fbank and onnxruntime, see
// testdata/ref.py): VOICEPRINT_REF names a directory holding the model as
// model.onnx and the vectors ref.py writes.
func refDir(t *testing.T) string {
	d := os.Getenv("VOICEPRINT_REF")
	if d == "" {
		t.Skip("VOICEPRINT_REF not set")
	}
	return d
}

func readF32(t *testing.T, path string) []float32 {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

func maxDiff(a, b []float32) float64 {
	var d float64
	for i := range a {
		d = max(d, math.Abs(float64(a[i]-b[i])))
	}
	return d
}

func TestFbankMatchesKaldi(t *testing.T) {
	dir := refDir(t)
	for _, c := range []struct{ audio, feats string }{{"wide16k", "wide"}, {"phone16k", "phone"}} {
		x := readF32(t, filepath.Join(dir, "vectors", c.audio+".f32"))
		want := readF32(t, filepath.Join(dir, "vectors", c.feats+".fbank.f32"))
		rows := fbank.New(fbank.Default()).Compute(x)
		fbank.SubtractMean(rows)
		if len(rows)*80 != len(want) {
			t.Fatalf("%s: %d frames, want %d", c.audio, len(rows), len(want)/80)
		}
		var got []float32
		for _, r := range rows {
			got = append(got, r...)
		}
		d := maxDiff(got, want)
		if d > 2e-3 {
			t.Errorf("%s: features differ by up to %g", c.audio, d)
		}
		t.Logf("%s: features within %.2g", c.audio, d)
	}
}

func TestUpsampleMatchesReference(t *testing.T) {
	dir := refDir(t)
	got := Upsample2(readF32(t, filepath.Join(dir, "vectors", "phone8k.f32")))
	want := readF32(t, filepath.Join(dir, "vectors", "phone16k.f32"))
	if len(got) != len(want) {
		t.Fatalf("%d samples, want %d", len(got), len(want))
	}
	if d := maxDiff(got, want); d > 1e-5 {
		t.Errorf("samples differ by up to %g", d)
	}
}

func TestEmbeddingMatchesOnnxruntime(t *testing.T) {
	dir := refDir(t)
	f, err := os.Open(filepath.Join(dir, "model.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	m, err := Load(f)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		audio string
		rate  int
		emb   string
	}{{"wide16k", 16000, "wide"}, {"phone8k", 8000, "phone"}} {
		x := readF32(t, filepath.Join(dir, "vectors", c.audio+".f32"))
		want := readF32(t, filepath.Join(dir, "vectors", c.emb+".emb.f32"))
		start := time.Now()
		got, err := m.Embed(x, c.rate)
		if err != nil {
			t.Fatal(err)
		}
		took := time.Since(start)
		s := Similarity(got, want)
		if s < 0.9999 {
			t.Errorf("%s: similarity to onnxruntime's embedding %.6f", c.audio, s)
		}
		t.Logf("%s: similarity %.7f; %.1f s of audio in %s", c.audio, s, float64(len(x))/float64(c.rate), took.Round(time.Millisecond))
	}
}
