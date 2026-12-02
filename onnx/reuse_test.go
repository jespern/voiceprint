package onnx

import (
	"slices"
	"testing"
)

// An op writes over an input only when nothing else holds its buffer: a
// weight seen through a reshape, the caller's input, and a value another
// node still reads all stay as they were, run after run.
func TestRunWritesOverOnlyFreeBuffers(t *testing.T) {
	w := &Tensor{Kind: Float, Shape: []int{2, 2}, F: []float32{-1, 2, -3, 4}}
	shape := &Tensor{Kind: Int, Shape: []int{1}, I: []int64{4}}
	m := &Model{
		Inputs: []string{"x"}, Outputs: []string{"a", "c", "d"},
		weights: map[string]*Tensor{"w": w, "shape": shape},
		nodes: []*node{
			{op: "Reshape", inputs: []string{"w", "shape"}, outputs: []string{"wv"}}, // a view of the weight
			{op: "Relu", inputs: []string{"wv"}, outputs: []string{"a"}},             // must not write over w
			{op: "Relu", inputs: []string{"x"}, outputs: []string{"b"}},              // must not write over the caller's x
			{op: "Reshape", inputs: []string{"b", "shape"}, outputs: []string{"bv"}}, // b's buffer, held twice
			{op: "Sigmoid", inputs: []string{"b"}, outputs: []string{"c"}},           // b dies, but bv holds it
			{op: "Relu", inputs: []string{"bv"}, outputs: []string{"d"}},             // bv is free here
		},
		lastUse: map[string]int{},
	}
	for i, n := range m.nodes {
		for _, in := range n.inputs {
			m.lastUse[in] = i
		}
	}
	for _, o := range m.Outputs {
		m.lastUse[o] = len(m.nodes)
	}
	m.fixed = map[*float32]bool{base(w.F): true}
	for range 2 {
		x := &Tensor{Kind: Float, Shape: []int{4}, F: []float32{5, -6, 7, -8}}
		out, err := m.Run(map[string]*Tensor{"x": x})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(w.F, []float32{-1, 2, -3, 4}) {
			t.Fatalf("the weight was written over: %v", w.F)
		}
		if !slices.Equal(x.F, []float32{5, -6, 7, -8}) {
			t.Fatalf("the caller's input was written over: %v", x.F)
		}
		if !slices.Equal(out["a"].F, []float32{0, 2, 0, 4}) || !slices.Equal(out["c"].F, []float32{sigmoid(5), sigmoid(0), sigmoid(7), sigmoid(0)}) || !slices.Equal(out["d"].F, []float32{5, 0, 7, 0}) {
			t.Fatalf("a %v c %v d %v", out["a"].F, out["c"].F, out["d"].F)
		}
	}
}

func TestReuseTakesOnlyAFreeTensorOfTheShape(t *testing.T) {
	a := &Tensor{Kind: Float, Shape: []int{2}, F: []float32{1, 2}}
	b := &Tensor{Kind: Float, Shape: []int{3}, F: []float32{1, 2, 3}}
	r := &reuse{free: []*Tensor{a, b}}
	if got := r.float([]int{2}, b, a); &got.F[0] != &a.F[0] {
		t.Fatal("a free tensor of the shape was not reused")
	}
	if got := r.float([]int{2}, a); &got.F[0] == &a.F[0] {
		t.Fatal("a buffer was handed out twice")
	}
	var none *reuse
	if got := none.float([]int{2}, a); &got.F[0] == &a.F[0] {
		t.Fatal("no reuse handed one out")
	}
}
