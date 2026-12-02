package onnx

import (
	"math"
	"slices"
	"testing"
)

func f(shape []int, v ...float32) *Tensor { return NewFloat(shape, v) }

func i64(v ...int64) *Tensor { return &Tensor{Kind: Int, Shape: []int{len(v)}, I: v} }

func run(t *testing.T, op string, attrs map[string]attr, in ...*Tensor) *Tensor {
	t.Helper()
	if attrs == nil {
		attrs = map[string]attr{}
	}
	out, err := ops[op](&node{op: op, attrs: attrs}, in, nil)
	if err != nil {
		t.Fatalf("%s: %v", op, err)
	}
	return out[0]
}

func TestBroadcastAdd(t *testing.T) {
	got := run(t, "Add", nil, f([]int{2, 3}, 1, 2, 3, 4, 5, 6), f([]int{2, 1}, 10, 20))
	if !slices.Equal(got.Shape, []int{2, 3}) || !slices.Equal(got.F, []float32{11, 12, 13, 24, 25, 26}) {
		t.Fatalf("got %v %v", got.Shape, got.F)
	}
}

func TestSliceNegativeAndStep(t *testing.T) {
	x := f([]int{6}, 0, 1, 2, 3, 4, 5)
	got := run(t, "Slice", nil, x, i64(-1), i64(-7), i64(0), i64(-2))
	if !slices.Equal(got.F, []float32{5, 3, 1}) {
		t.Fatalf("got %v", got.F)
	}
	got = run(t, "Slice", nil, x, i64(1), i64(math.MaxInt64), i64(0), i64(2))
	if !slices.Equal(got.F, []float32{1, 3, 5}) {
		t.Fatalf("got %v", got.F)
	}
}

func TestGatherScalarIndex(t *testing.T) {
	got := run(t, "Gather", nil, f([]int{2, 2}, 1, 2, 3, 4), &Tensor{Kind: Int, Shape: []int{}, I: []int64{-1}})
	if !slices.Equal(got.Shape, []int{2}) || !slices.Equal(got.F, []float32{3, 4}) {
		t.Fatalf("got %v %v", got.Shape, got.F)
	}
}

// AveragePool with ceil_mode keeps a partial last window and, without
// count_include_pad, averages only what it covers (CAM++'s segment pooling).
func TestAveragePoolCeil(t *testing.T) {
	x := f([]int{1, 1, 5}, 1, 2, 3, 4, 5)
	got := run(t, "AveragePool", map[string]attr{"kernel_shape": {is: []int64{2}}, "strides": {is: []int64{2}}, "ceil_mode": {i: 1}}, x)
	if !slices.Equal(got.F, []float32{1.5, 3.5, 5}) {
		t.Fatalf("got %v", got.F)
	}
}

// Conv against a direct sum, 2-D with stride, padding and dilation.
func TestConvMatchesDirect(t *testing.T) {
	const c, h, w, m = 2, 5, 6, 3
	x := newFloat([]int{1, c, h, w})
	for i := range x.F {
		x.F[i] = float32(math.Sin(float64(i)))
	}
	wt := newFloat([]int{m, c, 3, 3})
	for i := range wt.F {
		wt.F[i] = float32(math.Cos(float64(i)))
	}
	b := f([]int{m}, 0.5, -1, 2)
	attrs := map[string]attr{"strides": {is: []int64{2, 1}}, "pads": {is: []int64{1, 2, 1, 2}}, "dilations": {is: []int64{1, 2}}}
	got := run(t, "Conv", attrs, x, wt, b)
	oh, ow := (h+2-3)/2+1, (w+4-5)/1+1
	if !slices.Equal(got.Shape, []int{1, m, oh, ow}) {
		t.Fatalf("shape %v", got.Shape)
	}
	for o := 0; o < m; o++ {
		for y := 0; y < oh; y++ {
			for xo := 0; xo < ow; xo++ {
				want := float64(b.F[o])
				for ch := 0; ch < c; ch++ {
					for i := 0; i < 3; i++ {
						for j := 0; j < 3; j++ {
							sy, sx := y*2-1+i, xo-2+j*2
							if sy < 0 || sy >= h || sx < 0 || sx >= w {
								continue
							}
							want += float64(wt.F[((o*c+ch)*3+i)*3+j]) * float64(x.F[(ch*h+sy)*w+sx])
						}
					}
				}
				if d := math.Abs(float64(got.F[(o*oh+y)*ow+xo]) - want); d > 1e-4 {
					t.Fatalf("out[%d,%d,%d] off by %g", o, y, xo, d)
				}
			}
		}
	}
}

func TestReduceMeanKeepdims(t *testing.T) {
	got := run(t, "ReduceMean", map[string]attr{"axes": {is: []int64{-1}}, "keepdims": {i: 1}}, f([]int{2, 2}, 1, 3, 5, 7))
	if !slices.Equal(got.Shape, []int{2, 1}) || !slices.Equal(got.F, []float32{2, 6}) {
		t.Fatalf("got %v %v", got.Shape, got.F)
	}
}

// Gemm against a direct sum: B transposed, alpha, and a bias row
// broadcast over the rows; A transposed too.
func TestGemm(t *testing.T) {
	a := f([]int{2, 3}, 1, 2, 3, 4, 5, 6)
	b := f([]int{4, 3}, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1) // 4×3, used as 3×4
	c := f([]int{4}, 10, 20, 30, 40)
	got := run(t, "Gemm", map[string]attr{"transB": {i: 1}, "alpha": {f: 2}, "beta": {f: 0.5}}, a, b, c)
	want := []float32{2 + 5, 4 + 10, 6 + 15, 12 + 20, 8 + 5, 10 + 10, 12 + 15, 30 + 20}
	if !slices.Equal(got.Shape, []int{2, 4}) || !slices.Equal(got.F, want) {
		t.Fatalf("got %v %v", got.Shape, got.F)
	}
	at := f([]int{3, 2}, 1, 4, 2, 5, 3, 6) // a, transposed
	got = run(t, "Gemm", map[string]attr{"transA": {i: 1}, "transB": {i: 1}}, at, b)
	if !slices.Equal(got.F, []float32{1, 2, 3, 6, 4, 5, 6, 15}) {
		t.Fatalf("transA: got %v", got.F)
	}
	if _, err := ops["Gemm"](&node{attrs: map[string]attr{}}, []*Tensor{a, a}, nil); err == nil {
		t.Fatal("mismatched inner dimensions accepted")
	}
}

func TestFlatten(t *testing.T) {
	x := newFloat([]int{2, 3, 4, 5})
	for axis, want := range map[int64][]int{0: {1, 120}, 1: {2, 60}, 2: {6, 20}, 4: {120, 1}, -1: {24, 5}} {
		got := run(t, "Flatten", map[string]attr{"axis": {i: axis}}, x)
		if !slices.Equal(got.Shape, want) {
			t.Errorf("axis %d: %v, want %v", axis, got.Shape, want)
		}
	}
}
