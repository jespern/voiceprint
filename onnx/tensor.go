package onnx

import "fmt"

// Kind is a tensor's element type: floats, or integers (int64, int32 and
// booleans are all held as int64).
type Kind int

const (
	Float Kind = iota
	Int
	Bool
)

// Tensor is a dense row-major tensor. Exactly one of F and I holds its
// values, by Kind.
type Tensor struct {
	Kind  Kind
	Shape []int
	F     []float32
	I     []int64
}

// Len is the number of elements.
func (t *Tensor) Len() int {
	if t.Kind == Float {
		return len(t.F)
	}
	return len(t.I)
}

func size(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

func strides(shape []int) []int {
	s := make([]int, len(shape))
	n := 1
	for i := len(shape) - 1; i >= 0; i-- {
		s[i] = n
		n *= shape[i]
	}
	return s
}

// NewFloat makes a float tensor of the given shape over data, which it
// keeps.
func NewFloat(shape []int, data []float32) *Tensor {
	return &Tensor{Kind: Float, Shape: append([]int(nil), shape...), F: data}
}

func newFloat(shape []int) *Tensor {
	return &Tensor{Kind: Float, Shape: append([]int(nil), shape...), F: make([]float32, size(shape))}
}

func newInt(kind Kind, shape []int) *Tensor {
	return &Tensor{Kind: kind, Shape: append([]int(nil), shape...), I: make([]int64, size(shape))}
}

// ints reads an integer tensor as Go ints, for shapes, axes and indices.
func (t *Tensor) ints() ([]int, error) {
	if t.Kind == Float {
		return nil, fmt.Errorf("want an integer tensor, have floats %v", t.Shape)
	}
	out := make([]int, len(t.I))
	for i, v := range t.I {
		out[i] = int(v)
	}
	return out, nil
}

// at reads element i as float64, whatever the kind.
func (t *Tensor) at(i int) float64 {
	if t.Kind == Float {
		return float64(t.F[i])
	}
	return float64(t.I[i])
}

func (t *Tensor) String() string { return fmt.Sprintf("tensor(%v %v)", t.Kind, t.Shape) }
