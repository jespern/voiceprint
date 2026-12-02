package onnx

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

type opFunc func(n *node, in []*Tensor, r *reuse) ([]*Tensor, error)

// reuse offers an op the buffers of its inputs that nothing reads after it,
// so an elementwise op can write its result over its input instead of
// beside it: on a long input that halves the memory the largest layers
// take. A nil reuse offers none.
type reuse struct{ free []*Tensor }

// float is a float tensor of shape: the buffer of one of from that is free
// and the same size, else a new one. An op reads each element of from
// before it writes that element.
func (r *reuse) float(shape []int, from ...*Tensor) *Tensor {
	if r != nil {
		for _, t := range from {
			if i := slices.Index(r.free, t); i >= 0 && t.Kind == Float && slices.Equal(t.Shape, shape) {
				r.free = slices.Delete(r.free, i, i+1)
				return &Tensor{Kind: Float, Shape: slices.Clone(shape), F: t.F}
			}
		}
	}
	return newFloat(shape)
}

var ops map[string]opFunc

func init() {
	ops = map[string]opFunc{
		"Add":                elementwise(func(a, b float32) float32 { return a + b }, func(a, b int64) int64 { return a + b }),
		"Sub":                elementwise(func(a, b float32) float32 { return a - b }, func(a, b int64) int64 { return a - b }),
		"Mul":                elementwise(func(a, b float32) float32 { return a * b }, func(a, b int64) int64 { return a * b }),
		"Div":                elementwise(func(a, b float32) float32 { return a / b }, divInt),
		"Equal":              equal,
		"Where":              where,
		"Relu":               unary(func(x float32) float32 { return max(x, 0) }),
		"Sigmoid":            unary(sigmoid),
		"Sqrt":               unary(func(x float32) float32 { return float32(math.Sqrt(float64(x))) }),
		"Cast":               cast,
		"Constant":           constant,
		"ConstantOfShape":    constantOfShape,
		"Shape":              shapeOp,
		"Gather":             gather,
		"Unsqueeze":          unsqueeze,
		"Squeeze":            squeeze,
		"Concat":             concat,
		"Reshape":            reshape,
		"Expand":             expand,
		"Slice":              sliceOp,
		"Transpose":          transpose,
		"ReduceMean":         reduce(false),
		"ReduceProd":         reduce(true),
		"BatchNormalization": batchNorm,
		"Conv":               conv,
		"AveragePool":        averagePool,
		"Identity":           func(_ *node, in []*Tensor, _ *reuse) ([]*Tensor, error) { return one(in[0]) },
		"Flatten":            flatten,
		"Gemm":               gemmOp,
	}
}

func one(t *Tensor) ([]*Tensor, error) { return []*Tensor{t}, nil }

func (n *node) int(name string, def int64) int64 {
	if a, ok := n.attrs[name]; ok {
		return a.i
	}
	return def
}

func (n *node) ints(name string) []int {
	a, ok := n.attrs[name]
	if !ok {
		return nil
	}
	out := make([]int, len(a.is))
	for i, v := range a.is {
		out[i] = int(v)
	}
	return out
}

func axis(a, rank int) (int, error) {
	if a < 0 {
		a += rank
	}
	if a < 0 || a >= rank {
		return 0, fmt.Errorf("axis %d out of range for rank %d", a, rank)
	}
	return a, nil
}

func sigmoid(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }

func divInt(a, b int64) int64 {
	if b == 0 {
		return 0
	}
	return a / b
}

// broadcastShape is numpy's broadcast of shapes.
func broadcastShape(shapes ...[]int) ([]int, error) {
	rank := 0
	for _, s := range shapes {
		rank = max(rank, len(s))
	}
	out := make([]int, rank)
	for i := range out {
		out[i] = 1
	}
	for _, s := range shapes {
		for i, d := range s {
			j := rank - len(s) + i
			switch {
			case out[j] == 1:
				out[j] = d
			case d != 1 && d != out[j]:
				return nil, fmt.Errorf("shapes %v do not broadcast", shapes)
			}
		}
	}
	return out, nil
}

// bstrides are the strides of shape s read as broadcast to out: 0 on a
// broadcast axis.
func bstrides(s, out []int) []int {
	st := strides(s)
	r := make([]int, len(out))
	for i := range s {
		j := len(out) - len(s) + i
		if s[i] != 1 {
			r[j] = st[i]
		}
	}
	return r
}

// each walks the elements of out, giving each input's flat index.
func each(out []int, ins [][]int, f func(o int, idx []int)) {
	n := size(out)
	if n == 0 {
		return
	}
	st := make([][]int, len(ins))
	for i, s := range ins {
		st[i] = bstrides(s, out)
	}
	idx := make([]int, len(ins))
	pos := make([]int, len(out))
	for o := 0; o < n; o++ {
		f(o, idx)
		for d := len(out) - 1; d >= 0; d-- {
			pos[d]++
			for i := range idx {
				idx[i] += st[i][d]
			}
			if pos[d] < out[d] {
				break
			}
			for i := range idx {
				idx[i] -= st[i][d] * pos[d]
			}
			pos[d] = 0
		}
	}
}

func elementwise(ff func(a, b float32) float32, fi func(a, b int64) int64) opFunc {
	return func(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
		a, b := in[0], in[1]
		if (a.Kind == Float) != (b.Kind == Float) {
			return nil, errors.New("mixed float and integer operands")
		}
		out, err := broadcastShape(a.Shape, b.Shape)
		if err != nil {
			return nil, err
		}
		if a.Kind == Float {
			t := r.float(out, a, b)
			if slices.Equal(a.Shape, b.Shape) {
				for i := range t.F {
					t.F[i] = ff(a.F[i], b.F[i])
				}
				return one(t)
			}
			if len(b.F) == 1 {
				v := b.F[0]
				if slices.Equal(a.Shape, out) {
					for i := range t.F {
						t.F[i] = ff(a.F[i], v)
					}
					return one(t)
				}
			}
			each(out, [][]int{a.Shape, b.Shape}, func(o int, idx []int) { t.F[o] = ff(a.F[idx[0]], b.F[idx[1]]) })
			return one(t)
		}
		t := newInt(Int, out)
		each(out, [][]int{a.Shape, b.Shape}, func(o int, idx []int) { t.I[o] = fi(a.I[idx[0]], b.I[idx[1]]) })
		return one(t)
	}
}

func equal(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	a, b := in[0], in[1]
	out, err := broadcastShape(a.Shape, b.Shape)
	if err != nil {
		return nil, err
	}
	t := newInt(Bool, out)
	each(out, [][]int{a.Shape, b.Shape}, func(o int, idx []int) {
		if a.at(idx[0]) == b.at(idx[1]) {
			t.I[o] = 1
		}
	})
	return one(t)
}

func where(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	c, x, y := in[0], in[1], in[2]
	if (x.Kind == Float) != (y.Kind == Float) {
		return nil, errors.New("mixed float and integer branches")
	}
	out, err := broadcastShape(c.Shape, x.Shape, y.Shape)
	if err != nil {
		return nil, err
	}
	if x.Kind == Float {
		t := newFloat(out)
		each(out, [][]int{c.Shape, x.Shape, y.Shape}, func(o int, idx []int) {
			if c.I[idx[0]] != 0 {
				t.F[o] = x.F[idx[1]]
			} else {
				t.F[o] = y.F[idx[2]]
			}
		})
		return one(t)
	}
	t := newInt(x.Kind, out)
	each(out, [][]int{c.Shape, x.Shape, y.Shape}, func(o int, idx []int) {
		if c.I[idx[0]] != 0 {
			t.I[o] = x.I[idx[1]]
		} else {
			t.I[o] = y.I[idx[2]]
		}
	})
	return one(t)
}

func unary(f func(float32) float32) opFunc {
	return func(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
		x := in[0]
		if x.Kind != Float {
			return nil, errors.New("want floats")
		}
		t := r.float(x.Shape, x)
		for i, v := range x.F {
			t.F[i] = f(v)
		}
		return one(t)
	}
}

func cast(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	x := in[0]
	switch to := n.int("to", 0); to {
	case dtFloat:
		t := newFloat(x.Shape)
		for i := range t.F {
			t.F[i] = float32(x.at(i))
		}
		return one(t)
	case dtInt64, dtInt32, dtBool:
		kind := Int
		if to == dtBool {
			kind = Bool
		}
		t := newInt(kind, x.Shape)
		for i := range t.I {
			v := x.at(i)
			if kind == Bool {
				if v != 0 {
					t.I[i] = 1
				}
				continue
			}
			t.I[i] = int64(v)
		}
		return one(t)
	default:
		return nil, fmt.Errorf("cast to type %d is not supported", to)
	}
}

func constant(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	if a, ok := n.attrs["value"]; ok && a.t != nil {
		return one(a.t)
	}
	if a, ok := n.attrs["value_int"]; ok {
		return one(&Tensor{Kind: Int, Shape: []int{}, I: []int64{a.i}})
	}
	if a, ok := n.attrs["value_ints"]; ok {
		return one(&Tensor{Kind: Int, Shape: []int{len(a.is)}, I: a.is})
	}
	if a, ok := n.attrs["value_float"]; ok {
		return one(&Tensor{Kind: Float, Shape: []int{}, F: []float32{a.f}})
	}
	if a, ok := n.attrs["value_floats"]; ok {
		return one(&Tensor{Kind: Float, Shape: []int{len(a.fs)}, F: a.fs})
	}
	return nil, errors.New("no supported value")
}

func constantOfShape(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	shape, err := in[0].ints()
	if err != nil {
		return nil, err
	}
	v := &Tensor{Kind: Float, F: []float32{0}}
	if a, ok := n.attrs["value"]; ok && a.t != nil {
		v = a.t
	}
	if v.Kind == Float {
		t := newFloat(shape)
		for i := range t.F {
			t.F[i] = v.F[0]
		}
		return one(t)
	}
	t := newInt(v.Kind, shape)
	for i := range t.I {
		t.I[i] = v.I[0]
	}
	return one(t)
}

func shapeOp(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	s := in[0].Shape
	t := newInt(Int, []int{len(s)})
	for i, d := range s {
		t.I[i] = int64(d)
	}
	return one(t)
}

func gather(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	data, indices := in[0], in[1]
	ax, err := axis(int(n.int("axis", 0)), len(data.Shape))
	if err != nil {
		return nil, err
	}
	idx, err := indices.ints()
	if err != nil {
		return nil, err
	}
	dim := data.Shape[ax]
	for i, v := range idx {
		if v < 0 {
			idx[i] += dim
		}
		if idx[i] < 0 || idx[i] >= dim {
			return nil, fmt.Errorf("index %d out of range %d", v, dim)
		}
	}
	outer := size(data.Shape[:ax])
	inner := size(data.Shape[ax+1:])
	shape := append(append(append([]int{}, data.Shape[:ax]...), indices.Shape...), data.Shape[ax+1:]...)
	var t *Tensor
	if data.Kind == Float {
		t = newFloat(shape)
	} else {
		t = newInt(data.Kind, shape)
	}
	o := 0
	for a := 0; a < outer; a++ {
		for _, j := range idx {
			src := (a*dim + j) * inner
			if data.Kind == Float {
				copy(t.F[o:o+inner], data.F[src:src+inner])
			} else {
				copy(t.I[o:o+inner], data.I[src:src+inner])
			}
			o += inner
		}
	}
	return one(t)
}

// flatten makes x a matrix: the dimensions before axis (default 1) become
// its rows, the rest its columns.
func flatten(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	x := in[0]
	a := int(n.int("axis", 1))
	if a < 0 {
		a += len(x.Shape)
	}
	if a < 0 || a > len(x.Shape) {
		return nil, fmt.Errorf("axis %d out of range for rank %d", a, len(x.Shape))
	}
	return one(view(x, []int{size(x.Shape[:a]), size(x.Shape[a:])}))
}

// gemmOp is alpha·A'·B' + beta·C, A' and B' transposed when transA and
// transB say, C broadcast to the product's shape (floats only).
func gemmOp(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	a, b := in[0], in[1]
	if a.Kind != Float || b.Kind != Float || len(a.Shape) != 2 || len(b.Shape) != 2 {
		return nil, errors.New("Gemm wants two float matrices")
	}
	m, k := a.Shape[0], a.Shape[1]
	af := a.F
	if n.int("transA", 0) != 0 {
		m, k = k, m
		af = transpose2(a.F, a.Shape[0], a.Shape[1])
	}
	kb, nn := b.Shape[0], b.Shape[1]
	bf := b.F
	if n.int("transB", 0) != 0 {
		kb, nn = nn, kb
		bf = transpose2(b.F, b.Shape[0], b.Shape[1])
	}
	if k != kb {
		return nil, fmt.Errorf("Gemm: inner dimensions %d and %d", k, kb)
	}
	out := newFloat([]int{m, nn})
	gemm(af, bf, out.F, m, k, nn)
	alpha, beta := float32(1), float32(1)
	if at, ok := n.attrs["alpha"]; ok {
		alpha = at.f
	}
	if at, ok := n.attrs["beta"]; ok {
		beta = at.f
	}
	if alpha != 1 {
		for i := range out.F {
			out.F[i] *= alpha
		}
	}
	if len(in) > 2 && in[2] != nil && beta != 0 {
		c := in[2]
		if c.Kind != Float {
			return nil, errors.New("Gemm: C is not float")
		}
		if s, err := broadcastShape(out.Shape, c.Shape); err != nil || !slices.Equal(s, out.Shape) {
			return nil, fmt.Errorf("Gemm: C %v does not broadcast to %v", c.Shape, out.Shape)
		}
		each(out.Shape, [][]int{c.Shape}, func(o int, idx []int) {
			out.F[o] += beta * c.F[idx[0]]
		})
	}
	return one(out)
}

// transpose2 is the r×c row-major matrix x transposed.
func transpose2(x []float32, r, c int) []float32 {
	out := make([]float32, len(x))
	for i := range r {
		for j := range c {
			out[j*r+i] = x[i*c+j]
		}
	}
	return out
}

// view returns x with a new shape, sharing its data.
func view(x *Tensor, shape []int) *Tensor {
	return &Tensor{Kind: x.Kind, Shape: shape, F: x.F, I: x.I}
}

func unsqueeze(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	axes, err := in[1].ints()
	if err != nil {
		return nil, err
	}
	rank := len(in[0].Shape) + len(axes)
	ins := make([]bool, rank)
	for _, a := range axes {
		a, err := axis(a, rank)
		if err != nil {
			return nil, err
		}
		ins[a] = true
	}
	shape := make([]int, 0, rank)
	src := in[0].Shape
	for i := 0; i < rank; i++ {
		if ins[i] {
			shape = append(shape, 1)
		} else {
			shape, src = append(shape, src[0]), src[1:]
		}
	}
	return one(view(in[0], shape))
}

func squeeze(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	x := in[0]
	drop := make([]bool, len(x.Shape))
	if len(in) > 1 && in[1] != nil {
		axes, err := in[1].ints()
		if err != nil {
			return nil, err
		}
		for _, a := range axes {
			a, err := axis(a, len(x.Shape))
			if err != nil {
				return nil, err
			}
			if x.Shape[a] != 1 {
				return nil, fmt.Errorf("axis %d has size %d", a, x.Shape[a])
			}
			drop[a] = true
		}
	} else {
		for i, d := range x.Shape {
			drop[i] = d == 1
		}
	}
	var shape []int
	for i, d := range x.Shape {
		if !drop[i] {
			shape = append(shape, d)
		}
	}
	return one(view(x, shape))
}

func concat(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	first := in[0]
	ax, err := axis(int(n.int("axis", 0)), len(first.Shape))
	if err != nil {
		return nil, err
	}
	shape := append([]int{}, first.Shape...)
	shape[ax] = 0
	for _, t := range in {
		if len(t.Shape) != len(shape) || (t.Kind == Float) != (first.Kind == Float) {
			return nil, errors.New("mismatched inputs")
		}
		for i := range shape {
			if i != ax && t.Shape[i] != first.Shape[i] {
				return nil, fmt.Errorf("shapes %v and %v differ off the axis", first.Shape, t.Shape)
			}
		}
		shape[ax] += t.Shape[ax]
	}
	outer := size(shape[:ax])
	inner := size(shape[ax+1:])
	var out *Tensor
	if first.Kind == Float {
		out = newFloat(shape)
	} else {
		out = newInt(first.Kind, shape)
	}
	o := 0
	for a := 0; a < outer; a++ {
		for _, t := range in {
			k := t.Shape[ax] * inner
			if t.Kind == Float {
				copy(out.F[o:o+k], t.F[a*k:(a+1)*k])
			} else {
				copy(out.I[o:o+k], t.I[a*k:(a+1)*k])
			}
			o += k
		}
	}
	return one(out)
}

func reshape(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	x := in[0]
	want, err := in[1].ints()
	if err != nil {
		return nil, err
	}
	shape := make([]int, len(want))
	infer := -1
	known := 1
	for i, d := range want {
		switch {
		case d == 0 && n.int("allowzero", 0) == 0:
			if i >= len(x.Shape) {
				return nil, errors.New("0 past the input's rank")
			}
			d = x.Shape[i]
		case d == -1:
			if infer >= 0 {
				return nil, errors.New("more than one -1")
			}
			infer = i
			continue
		}
		shape[i] = d
		known *= d
	}
	total := x.Len()
	if infer >= 0 {
		if known == 0 || total%known != 0 {
			return nil, fmt.Errorf("cannot reshape %v to %v", x.Shape, want)
		}
		shape[infer] = total / known
	} else if known != total {
		return nil, fmt.Errorf("cannot reshape %v to %v", x.Shape, want)
	}
	return one(view(x, shape))
}

func expand(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	x := in[0]
	want, err := in[1].ints()
	if err != nil {
		return nil, err
	}
	out, err := broadcastShape(x.Shape, want)
	if err != nil {
		return nil, err
	}
	if x.Kind == Float {
		t := newFloat(out)
		each(out, [][]int{x.Shape}, func(o int, idx []int) { t.F[o] = x.F[idx[0]] })
		return one(t)
	}
	t := newInt(x.Kind, out)
	each(out, [][]int{x.Shape}, func(o int, idx []int) { t.I[o] = x.I[idx[0]] })
	return one(t)
}

func sliceOp(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	x := in[0]
	rank := len(x.Shape)
	starts, err := in[1].ints()
	if err != nil {
		return nil, err
	}
	ends, err := in[2].ints()
	if err != nil {
		return nil, err
	}
	axes := make([]int, len(starts))
	for i := range axes {
		axes[i] = i
	}
	if len(in) > 3 && in[3] != nil {
		if axes, err = in[3].ints(); err != nil {
			return nil, err
		}
	}
	steps := make([]int, len(starts))
	for i := range steps {
		steps[i] = 1
	}
	if len(in) > 4 && in[4] != nil {
		if steps, err = in[4].ints(); err != nil {
			return nil, err
		}
	}
	begin := make([]int, rank)
	step := make([]int, rank)
	shape := append([]int{}, x.Shape...)
	for i := range step {
		step[i] = 1
	}
	for i, a := range axes {
		a, err := axis(a, rank)
		if err != nil {
			return nil, err
		}
		d, s := x.Shape[a], steps[i]
		if s == 0 {
			return nil, errors.New("step 0")
		}
		b, e := starts[i], ends[i]
		if b < 0 {
			b += d
		}
		if e < 0 {
			e += d
		}
		if s > 0 {
			b, e = min(max(b, 0), d), min(max(e, 0), d)
			shape[a] = max(0, (e-b+s-1)/s)
		} else {
			b, e = min(max(b, -1), d-1), min(max(e, -1), d-1)
			shape[a] = max(0, (b-e-s-1)/(-s))
		}
		begin[a], step[a] = b, s
	}
	st := strides(x.Shape)
	base := 0
	vst := make([]int, rank)
	for i := range st {
		base += begin[i] * st[i]
		vst[i] = step[i] * st[i]
	}
	var t *Tensor
	if x.Kind == Float {
		t = newFloat(shape)
	} else {
		t = newInt(x.Kind, shape)
	}
	pos := make([]int, rank)
	for o := 0; o < size(shape); o++ {
		src := base
		for i := range pos {
			src += pos[i] * vst[i]
		}
		if x.Kind == Float {
			t.F[o] = x.F[src]
		} else {
			t.I[o] = x.I[src]
		}
		for d := rank - 1; d >= 0; d-- {
			if pos[d]++; pos[d] < shape[d] {
				break
			}
			pos[d] = 0
		}
	}
	return one(t)
}

func transpose(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	x := in[0]
	rank := len(x.Shape)
	perm := n.ints("perm")
	if perm == nil {
		for i := rank - 1; i >= 0; i-- {
			perm = append(perm, i)
		}
	}
	shape := make([]int, rank)
	st := strides(x.Shape)
	pst := make([]int, rank)
	for i, p := range perm {
		shape[i] = x.Shape[p]
		pst[i] = st[p]
	}
	var t *Tensor
	if x.Kind == Float {
		t = newFloat(shape)
	} else {
		t = newInt(x.Kind, shape)
	}
	pos := make([]int, rank)
	src := 0
	for o := 0; o < size(shape); o++ {
		if x.Kind == Float {
			t.F[o] = x.F[src]
		} else {
			t.I[o] = x.I[src]
		}
		for d := rank - 1; d >= 0; d-- {
			pos[d]++
			src += pst[d]
			if pos[d] < shape[d] {
				break
			}
			src -= pst[d] * pos[d]
			pos[d] = 0
		}
	}
	return one(t)
}

// reduce is ReduceMean or ReduceProd, with axes as an attribute (opset 13).
func reduce(prod bool) opFunc {
	return func(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
		x := in[0]
		rank := len(x.Shape)
		red := make([]bool, rank)
		axes := n.ints("axes")
		if len(in) > 1 && in[1] != nil { // opset 18 moves axes to an input
			a, err := in[1].ints()
			if err != nil {
				return nil, err
			}
			axes = a
		}
		if len(axes) == 0 {
			for i := range red {
				red[i] = true
			}
		}
		for _, a := range axes {
			a, err := axis(a, rank)
			if err != nil {
				return nil, err
			}
			red[a] = true
		}
		keep := n.int("keepdims", 1) != 0
		var full, shape []int
		for i, d := range x.Shape {
			if red[i] {
				full = append(full, 1)
				if keep {
					shape = append(shape, 1)
				}
			} else {
				full = append(full, d)
				shape = append(shape, d)
			}
		}
		count := x.Len() / max(size(full), 1)
		acc := make([]float64, size(full))
		if prod {
			for i := range acc {
				acc[i] = 1
			}
		}
		ost := bstrides(full, x.Shape)
		pos := make([]int, rank)
		o := 0
		for i := 0; i < x.Len(); i++ {
			if prod {
				acc[o] *= x.at(i)
			} else {
				acc[o] += x.at(i)
			}
			for d := rank - 1; d >= 0; d-- {
				pos[d]++
				o += ost[d]
				if pos[d] < x.Shape[d] {
					break
				}
				o -= ost[d] * pos[d]
				pos[d] = 0
			}
		}
		if x.Kind == Float {
			t := newFloat(shape)
			for i, v := range acc {
				if !prod {
					v /= float64(count)
				}
				t.F[i] = float32(v)
			}
			return one(t)
		}
		if !prod {
			return nil, errors.New("ReduceMean of integers is not supported")
		}
		t := newInt(x.Kind, shape)
		for i, v := range acc {
			t.I[i] = int64(v)
		}
		return one(t)
	}
}

func batchNorm(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	x, scale, bias, mean, variance := in[0], in[1], in[2], in[3], in[4]
	if x.Kind != Float || len(x.Shape) < 2 {
		return nil, errors.New("want float input of rank 2 or more")
	}
	eps := float64(1e-5)
	if a, ok := n.attrs["epsilon"]; ok {
		eps = float64(a.f)
	}
	c := x.Shape[1]
	inner := size(x.Shape[2:])
	t := r.float(x.Shape, x)
	for b := 0; b < x.Shape[0]; b++ {
		for ch := 0; ch < c; ch++ {
			k := float32(float64(scale.F[ch]) / math.Sqrt(float64(variance.F[ch])+eps))
			off := bias.F[ch] - mean.F[ch]*k
			base := (b*c + ch) * inner
			for i := base; i < base+inner; i++ {
				t.F[i] = x.F[i]*k + off
			}
		}
	}
	return one(t)
}

// geometry is a 1-D or 2-D convolution or pooling window, as 2-D (a 1-D
// one has height 1).
type geometry struct {
	h, w, kh, kw, sh, sw, dh, dw, ph0, pw0, oh, ow int
}

func windows(x []int, kernel, strides, pads, dilations []int, ceil bool) (geometry, error) {
	spatial := x[2:]
	g := geometry{h: 1, kh: 1, sh: 1, dh: 1}
	if len(kernel) != len(spatial) || len(spatial) < 1 || len(spatial) > 2 {
		return g, fmt.Errorf("kernel %v for input %v: only 1-D and 2-D are supported", kernel, x)
	}
	r := len(spatial)
	get := func(v []int, i, def int) int {
		if len(v) == 0 {
			return def
		}
		return v[i]
	}
	if len(pads) != 0 && len(pads) != 2*r {
		return g, fmt.Errorf("pads %v for rank %d", pads, r)
	}
	out := func(i int) (in, k, s, d, p0, o int) {
		in, k, s, d = spatial[i], kernel[i], get(strides, i, 1), get(dilations, i, 1)
		p0, p1 := get(pads, i, 0), get(pads, i+r, 0)
		span := d*(k-1) + 1
		num := in + p0 + p1 - span
		if ceil {
			o = (num+s-1)/s + 1
			if (o-1)*s >= in+p0 { // the last window must start inside the input or its left pad
				o--
			}
		} else {
			o = num/s + 1
		}
		return
	}
	if r == 2 {
		g.h, g.kh, g.sh, g.dh, g.ph0, g.oh = out(0)
		g.w, g.kw, g.sw, g.dw, g.pw0, g.ow = out(1)
	} else {
		g.w, g.kw, g.sw, g.dw, g.pw0, g.ow = out(0)
		g.oh = 1
	}
	if g.oh < 1 || g.ow < 1 {
		return g, fmt.Errorf("input %v is smaller than kernel %v", x, kernel)
	}
	return g, nil
}

func (g geometry) outShape(n, c int, rank int) []int {
	if rank == 4 {
		return []int{n, c, g.oh, g.ow}
	}
	return []int{n, c, g.ow}
}

func conv(n *node, in []*Tensor, r *reuse) ([]*Tensor, error) {
	x, w := in[0], in[1]
	var b *Tensor
	if len(in) > 2 {
		b = in[2]
	}
	if ap, ok := n.attrs["auto_pad"]; ok && ap.s != "" && ap.s != "NOTSET" {
		return nil, fmt.Errorf("auto_pad %s is not supported", ap.s)
	}
	groups := int(n.int("group", 1))
	kernel := n.ints("kernel_shape")
	if kernel == nil {
		kernel = w.Shape[2:]
	}
	g, err := windows(x.Shape, kernel, n.ints("strides"), n.ints("pads"), n.ints("dilations"), false)
	if err != nil {
		return nil, err
	}
	batch, cin, cout := x.Shape[0], x.Shape[1], w.Shape[0]
	if cin%groups != 0 || cout%groups != 0 || w.Shape[1] != cin/groups {
		return nil, fmt.Errorf("weights %v for input %v in %d groups", w.Shape, x.Shape, groups)
	}
	cg, mg := cin/groups, cout/groups
	k := cg * g.kh * g.kw
	cols := g.oh * g.ow
	t := newFloat(g.outShape(batch, cout, len(x.Shape)))
	direct := g.kh == 1 && g.kw == 1 && g.sh == 1 && g.sw == 1 && g.ph0 == 0 && g.pw0 == 0 && g.oh == g.h && g.ow == g.w
	// The windows are laid out a block of output columns at a time, so the
	// buffer stays near colBlock floats however long the input is: laid
	// out whole, the first convolution of a speaker network on a minute
	// of audio takes over half a gigabyte. Each output still sums its
	// products in the same order, so the result is the same.
	block := cols
	var col []float32
	if !direct {
		block = min(cols, max(colBlock/k, 64))
		col = make([]float32, k*block)
	}
	for bi := 0; bi < batch; bi++ {
		for gi := 0; gi < groups; gi++ {
			src := x.F[(bi*cin+gi*cg)*g.h*g.w : (bi*cin+(gi+1)*cg)*g.h*g.w]
			dst := t.F[(bi*cout+gi*mg)*cols : (bi*cout+(gi+1)*mg)*cols]
			if b != nil {
				for m := 0; m < mg; m++ {
					v := b.F[gi*mg+m]
					row := dst[m*cols : (m+1)*cols]
					for i := range row {
						row[i] = v
					}
				}
			}
			wg := w.F[gi*mg*k : (gi+1)*mg*k]
			if direct {
				gemm(wg, src, dst, mg, k, cols)
				continue
			}
			for lo := 0; lo < cols; lo += block {
				hi := min(lo+block, cols)
				im2col(src, cg, g, col[:k*(hi-lo)], lo, hi)
				gemmStride(wg, col, dst[lo:], mg, k, hi-lo, cols)
			}
		}
	}
	return one(t)
}

// colBlock is about how many floats a convolution's window buffer holds:
// 4 MiB.
const colBlock = 1 << 20

// im2col lays out the windows of src (c channels of h×w) for output
// columns lo to hi, each as a column: row (ch, i, j) of the kernel, column
// (y, x) of the output, less lo.
func im2col(src []float32, c int, g geometry, col []float32, lo, hi int) {
	n := hi - lo
	r := 0
	for ch := 0; ch < c; ch++ {
		plane := src[ch*g.h*g.w : (ch+1)*g.h*g.w]
		for i := 0; i < g.kh; i++ {
			for j := 0; j < g.kw; j++ {
				row := col[r*n : (r+1)*n]
				y, xo := lo/g.ow, lo%g.ow
				for o := range row {
					sy := y*g.sh - g.ph0 + i*g.dh
					sx := xo*g.sw - g.pw0 + j*g.dw
					if sy < 0 || sy >= g.h || sx < 0 || sx >= g.w {
						row[o] = 0
					} else {
						row[o] = plane[sy*g.w+sx]
					}
					if xo++; xo == g.ow {
						xo, y = 0, y+1
					}
				}
				r++
			}
		}
	}
}

func averagePool(n *node, in []*Tensor, _ *reuse) ([]*Tensor, error) {
	x := in[0]
	if ap, ok := n.attrs["auto_pad"]; ok && ap.s != "" && ap.s != "NOTSET" {
		return nil, fmt.Errorf("auto_pad %s is not supported", ap.s)
	}
	g, err := windows(x.Shape, n.ints("kernel_shape"), n.ints("strides"), n.ints("pads"), n.ints("dilations"), n.int("ceil_mode", 0) != 0)
	if err != nil {
		return nil, err
	}
	includePad := n.int("count_include_pad", 0) != 0
	planes := x.Shape[0] * x.Shape[1]
	t := newFloat(g.outShape(x.Shape[0], x.Shape[1], len(x.Shape)))
	pads := n.ints("pads")
	r := len(x.Shape) - 2
	// The padded extent: with ceil_mode a window may run past it, and those
	// positions never count.
	hEnd, wEnd := g.h, g.w
	if len(pads) == 2*r {
		if r == 2 {
			hEnd += pads[2]
			wEnd += pads[3]
		} else {
			wEnd += pads[1]
		}
	}
	for p := 0; p < planes; p++ {
		plane := x.F[p*g.h*g.w : (p+1)*g.h*g.w]
		out := t.F[p*g.oh*g.ow : (p+1)*g.oh*g.ow]
		for y := 0; y < g.oh; y++ {
			for xo := 0; xo < g.ow; xo++ {
				var sum float64
				count := 0
				for i := 0; i < g.kh; i++ {
					sy := y*g.sh - g.ph0 + i*g.dh
					for j := 0; j < g.kw; j++ {
						sx := xo*g.sw - g.pw0 + j*g.dw
						inside := sy >= 0 && sy < g.h && sx >= 0 && sx < g.w
						if inside {
							sum += float64(plane[sy*g.w+sx])
						}
						if inside || includePad && sy >= -g.ph0 && sy < hEnd && sx >= -g.pw0 && sx < wEnd {
							count++
						}
					}
				}
				if count > 0 {
					out[y*g.ow+xo] = float32(sum / float64(count))
				}
			}
		}
	}
	return one(t)
}
