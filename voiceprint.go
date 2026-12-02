// Package voiceprint turns speech into a speaker embedding with a published
// speaker-verification network exported to ONNX (tested with 3D-Speaker and
// WeSpeaker models as sherpa-onnx publishes them), in pure Go: no cgo, no
// dependencies.
//
// Two embeddings of the same voice score high on Similarity whatever was
// said; where to draw the line depends on the model and the audio, so
// measure it on your own recordings.
package voiceprint

import (
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"

	"github.com/jespern/voiceprint/fbank"
	"github.com/jespern/voiceprint/onnx"
)

// Model is a loaded speaker-embedding network. It is safe for concurrent
// use.
type Model struct {
	net        *onnx.Model
	bank       *fbank.Bank
	rate       int
	input      string
	output     string
	subtract   bool // global mean normalisation of the features
	normalized bool // samples in [-1, 1] rather than 16-bit integers
}

// Load reads an ONNX speaker-embedding model. It expects sherpa-onnx's
// metadata (sample_rate, normalize_samples, feature_normalize_type) and one
// input of features shaped [batch, frames, 80].
func Load(r io.Reader) (*Model, error) {
	net, err := onnx.Load(r)
	if err != nil {
		return nil, err
	}
	if len(net.Inputs) != 1 || len(net.Outputs) != 1 {
		return nil, fmt.Errorf("voiceprint: want one input and one output, have %d and %d", len(net.Inputs), len(net.Outputs))
	}
	m := &Model{net: net, input: net.Inputs[0], output: net.Outputs[0], rate: 16000, normalized: true}
	md := net.Metadata
	if v, ok := md["sample_rate"]; ok {
		if m.rate, err = strconv.Atoi(v); err != nil || m.rate <= 0 {
			return nil, fmt.Errorf("voiceprint: sample_rate %q", v)
		}
	}
	if md["normalize_samples"] == "0" {
		m.normalized = false
	}
	if m.subtract, err = subtractsMean(md); err != nil {
		return nil, err
	}
	o := fbank.Default()
	o.SampleRate = m.rate
	m.bank = fbank.New(o)
	return m, nil
}

// subtractsMean says whether a model's features have the mean over frames
// subtracted, from its metadata. WeSpeaker's runtime subtracts it
// (SpeakerEngine::ApplyMean), but sherpa-onnx's WeSpeaker exports do not
// say so; without it their embeddings barely tell voices apart.
func subtractsMean(md map[string]string) (bool, error) {
	switch norm := md["feature_normalize_type"]; norm {
	case "global-mean":
		return true, nil
	case "":
		return md["framework"] == "wespeaker", nil
	default:
		return false, fmt.Errorf("voiceprint: feature_normalize_type %q is not supported", norm)
	}
}

// SampleRate is the rate the network was trained at.
func (m *Model) SampleRate() int { return m.rate }

// ErrTooShort is returned for audio shorter than one feature window.
var ErrTooShort = errors.New("voiceprint: too little audio")

// Embed returns the unit-length embedding of samples in [-1, 1] at rate,
// which is the model's rate or half of it (telephone audio is doubled
// first).
func (m *Model) Embed(samples []float32, rate int) ([]float32, error) {
	switch rate {
	case m.rate:
	case m.rate / 2:
		samples = Upsample2(samples)
	default:
		return nil, fmt.Errorf("voiceprint: rate %d: want %d or %d", rate, m.rate, m.rate/2)
	}
	if !m.normalized {
		scaled := make([]float32, len(samples))
		for i, v := range samples {
			scaled[i] = v * 32768
		}
		samples = scaled
	}
	rows := m.bank.Compute(samples)
	if len(rows) == 0 {
		return nil, ErrTooShort
	}
	if m.subtract {
		fbank.SubtractMean(rows)
	}
	e, err := m.Features(rows)
	if err != nil {
		return nil, err
	}
	normalize(e)
	return e, nil
}

// Features runs the network on prepared feature rows and returns its raw
// output.
func (m *Model) Features(rows [][]float32) ([]float32, error) {
	dim := len(rows[0])
	flat := make([]float32, 0, len(rows)*dim)
	for _, r := range rows {
		flat = append(flat, r...)
	}
	out, err := m.net.Run(map[string]*onnx.Tensor{m.input: onnx.NewFloat([]int{1, len(rows), dim}, flat)})
	if err != nil {
		return nil, err
	}
	t := out[m.output]
	if t.Kind != onnx.Float || len(t.F) == 0 {
		return nil, fmt.Errorf("voiceprint: output %v", t)
	}
	return append([]float32(nil), t.F...), nil
}

func normalize(v []float32) {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	if s == 0 {
		return
	}
	k := float32(1 / math.Sqrt(s))
	for i := range v {
		v[i] *= k
	}
}

// Similarity is the cosine similarity of two embeddings: near 1 for the same
// voice, lower for different ones.
func Similarity(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / math.Sqrt(na*nb)
}
