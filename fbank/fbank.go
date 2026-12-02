// Package fbank computes Kaldi-compatible log mel filterbank features, as
// Kaldi's compute-fbank-feats and kaldi-native-fbank do with dithering off.
package fbank

import (
	"math"
	"math/cmplx"
)

// Options mirrors the Kaldi options this package supports. The zero value
// is not useful; start from Default.
type Options struct {
	SampleRate    int     // samples per second
	FrameLength   float64 // window length, ms
	FrameShift    float64 // hop, ms
	Bins          int     // mel bins
	LowFreq       float64 // Hz
	HighFreq      float64 // Hz; zero or negative counts back from Nyquist
	Preemph       float64
	RemoveDC      bool
	SnipEdges     bool // frames only where the whole window fits
	PoveyExponent float64
}

// Default is Kaldi's fbank with 80 bins at 16 kHz and dithering off: the
// front end of 3D-Speaker and WeSpeaker models.
func Default() Options {
	return Options{SampleRate: 16000, FrameLength: 25, FrameShift: 10, Bins: 80, LowFreq: 20, HighFreq: 0, Preemph: 0.97, RemoveDC: true, SnipEdges: true, PoveyExponent: 0.85}
}

// Bank is a ready filterbank for one set of options.
type Bank struct {
	o              Options
	length, shift  int
	padded         int
	window         []float64
	first          []int       // first FFT bin of each mel bin
	weights        [][]float64 // weights from first on
	twiddle        []complex128
	logFloor       float64
	featuresPerRow int
}

// New prepares the window, mel weights and FFT tables.
func New(o Options) *Bank {
	b := &Bank{o: o, featuresPerRow: o.Bins}
	b.length = int(float64(o.SampleRate) * o.FrameLength / 1000)
	b.shift = int(float64(o.SampleRate) * o.FrameShift / 1000)
	b.padded = 1
	for b.padded < b.length {
		b.padded <<= 1
	}
	b.window = make([]float64, b.length)
	for i := range b.window {
		b.window[i] = math.Pow(0.5-0.5*math.Cos(2*math.Pi*float64(i)/float64(b.length-1)), o.PoveyExponent)
	}
	nyquist := float64(o.SampleRate) / 2
	high := o.HighFreq
	if high <= 0 {
		high += nyquist
	}
	mel := func(f float64) float64 { return 1127 * math.Log(1+f/700) }
	lo, hi := mel(o.LowFreq), mel(high)
	delta := (hi - lo) / float64(o.Bins+1)
	fftBins := b.padded / 2
	width := float64(o.SampleRate) / float64(b.padded)
	b.first = make([]int, o.Bins)
	b.weights = make([][]float64, o.Bins)
	for m := 0; m < o.Bins; m++ {
		left := lo + float64(m)*delta
		center, right := left+delta, left+2*delta
		b.first[m] = -1
		for i := 0; i < fftBins; i++ {
			f := mel(width * float64(i))
			if f <= left || f >= right {
				continue
			}
			w := (f - left) / (center - left)
			if f > center {
				w = (right - f) / (right - center)
			}
			if b.first[m] < 0 {
				b.first[m] = i
			}
			// Kaldi keeps the span from the first to the last non-zero bin.
			for len(b.weights[m]) < i-b.first[m] {
				b.weights[m] = append(b.weights[m], 0)
			}
			b.weights[m] = append(b.weights[m], w)
		}
		if b.first[m] < 0 {
			b.first[m] = 0
		}
	}
	b.twiddle = make([]complex128, b.padded/2)
	for i := range b.twiddle {
		b.twiddle[i] = cmplx.Exp(complex(0, -2*math.Pi*float64(i)/float64(b.padded)))
	}
	b.logFloor = float64(math.Nextafter32(1, 2) - 1) // FLT_EPSILON, Kaldi's log floor
	return b
}

// Frames is how many feature rows n samples give.
func (b *Bank) Frames(n int) int {
	if b.o.SnipEdges {
		if n < b.length {
			return 0
		}
		return 1 + (n-b.length)/b.shift
	}
	return (n + b.shift/2) / b.shift
}

// Compute returns the features of samples (in [-1, 1] or any fixed scale)
// as rows of Bins values.
func (b *Bank) Compute(samples []float32) [][]float32 {
	rows := make([][]float32, b.Frames(len(samples)))
	frame := make([]float64, b.length)
	buf := make([]complex128, b.padded)
	power := make([]float64, b.padded/2+1)
	for r := range rows {
		b.extract(samples, r, frame)
		if b.o.RemoveDC {
			var mean float64
			for _, v := range frame {
				mean += v
			}
			mean /= float64(len(frame))
			for i := range frame {
				frame[i] -= mean
			}
		}
		if p := b.o.Preemph; p != 0 {
			for i := len(frame) - 1; i > 0; i-- {
				frame[i] -= p * frame[i-1]
			}
			frame[0] -= p * frame[0]
		}
		for i := range buf {
			buf[i] = 0
		}
		for i, v := range frame {
			buf[i] = complex(v*b.window[i], 0)
		}
		b.fft(buf)
		for i := range power {
			power[i] = real(buf[i])*real(buf[i]) + imag(buf[i])*imag(buf[i])
		}
		row := make([]float32, b.o.Bins)
		for m := range row {
			var e float64
			for j, w := range b.weights[m] {
				e += w * power[b.first[m]+j]
			}
			row[m] = float32(math.Log(max(e, b.logFloor)))
		}
		rows[r] = row
	}
	return rows
}

// extract copies frame r, reflecting at the edges when edges are kept.
func (b *Bank) extract(s []float32, r int, out []float64) {
	start := r * b.shift
	if !b.o.SnipEdges {
		start += b.shift/2 - b.length/2
	}
	n := len(s)
	for i := range out {
		j := start + i
		for j < 0 || j >= n { // Kaldi reflects around the ends
			if j < 0 {
				j = -j - 1
			} else {
				j = 2*n - 1 - j
			}
		}
		out[i] = float64(s[j])
	}
}

// fft is an in-place radix-2 FFT; len(x) is a power of two.
func (b *Bank) fft(x []complex128) {
	n := len(x)
	for i, j := 1, 0; i < n; i++ {
		bit := n >> 1
		for ; j&bit != 0; bit >>= 1 {
			j ^= bit
		}
		j ^= bit
		if i < j {
			x[i], x[j] = x[j], x[i]
		}
	}
	for size := 2; size <= n; size <<= 1 {
		step := n / size
		for start := 0; start < n; start += size {
			for k := 0; k < size/2; k++ {
				t := b.twiddle[k*step] * x[start+k+size/2]
				x[start+k+size/2] = x[start+k] - t
				x[start+k] += t
			}
		}
	}
}

// SubtractMean removes each bin's mean over the rows (Kaldi's CMN without
// variance normalisation, 3D-Speaker's "global-mean").
func SubtractMean(rows [][]float32) {
	if len(rows) == 0 {
		return
	}
	mean := make([]float64, len(rows[0]))
	for _, r := range rows {
		for i, v := range r {
			mean[i] += float64(v)
		}
	}
	for i := range mean {
		mean[i] /= float64(len(rows))
	}
	for _, r := range rows {
		for i := range r {
			r[i] = float32(float64(r[i]) - mean[i])
		}
	}
}
