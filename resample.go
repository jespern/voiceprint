package voiceprint

import "math"

// upTaps is the low-pass used to double the rate: a 63-tap Hamming-windowed
// sinc at a quarter of the output rate (the input's Nyquist frequency).
var upTaps = func() []float64 {
	const taps, cutoff = 63, 0.25
	h := make([]float64, taps)
	var sum float64
	for i := range h {
		n := float64(i) - (taps-1)/2.0
		x := 2 * cutoff * n
		s := 1.0
		if x != 0 {
			s = math.Sin(math.Pi*x) / (math.Pi * x)
		}
		h[i] = 2 * cutoff * s * (0.54 - 0.46*math.Cos(2*math.Pi*float64(i)/(taps-1)))
		sum += h[i]
	}
	for i := range h {
		h[i] /= sum
	}
	return h
}()

// Upsample2 doubles the sample rate (8 kHz telephone audio to the 16 kHz
// the models expect): zeros between samples, then the low-pass, keeping the
// input's length and timing.
func Upsample2(x []float32) []float32 {
	h := upTaps
	half := (len(h) - 1) / 2
	n := 2 * len(x)
	out := make([]float32, n)
	for i := range out {
		var acc float64
		// out[i] = Σ_j h[j]·y[i+half-j], where y is x with zeros between.
		for j := range h {
			k := i + half - j
			if k < 0 || k >= n || k%2 != 0 {
				continue
			}
			acc += h[j] * float64(x[k/2])
		}
		out[i] = float32(2 * acc)
	}
	return out
}
