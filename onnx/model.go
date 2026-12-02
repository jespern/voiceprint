package onnx

import (
	"fmt"
	"io"
)

// Model is a loaded ONNX graph, ready to run. It is safe for concurrent use:
// Run keeps its intermediate values per call.
type Model struct {
	Metadata map[string]string
	Inputs   []string
	Outputs  []string
	opset    int64
	nodes    []*node
	weights  map[string]*Tensor
	lastUse  map[string]int // value name -> index of the last node reading it
}

// Load reads an ONNX model (opset 13 or later in the default domain) and
// checks that every operator in it is supported.
func Load(r io.Reader) (*Model, error) {
	b, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	m := &Model{Metadata: map[string]string{}, weights: map[string]*Tensor{}, lastUse: map[string]int{}}
	var graph []byte
	err = fields(b, func(fd field) error {
		switch fd.num {
		case 7:
			graph = fd.b
		case 8:
			var domain string
			var version int64
			err := fields(fd.b, func(f field) error {
				switch f.num {
				case 1:
					domain = string(f.b)
				case 2:
					version = int64(f.v)
				}
				return nil
			})
			if err == nil && (domain == "" || domain == "ai.onnx") {
				m.opset = version
			}
			return err
		case 14:
			var k, v string
			err := fields(fd.b, func(f field) error {
				switch f.num {
				case 1:
					k = string(f.b)
				case 2:
					v = string(f.b)
				}
				return nil
			})
			m.Metadata[k] = v
			return err
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if graph == nil {
		return nil, fmt.Errorf("onnx: no graph")
	}
	if m.opset < 13 {
		return nil, fmt.Errorf("onnx: opset %d is not supported (13 or later)", m.opset)
	}
	err = fields(graph, func(fd field) error {
		switch fd.num {
		case 1:
			n, err := decodeNode(fd.b)
			if err != nil {
				return err
			}
			m.nodes = append(m.nodes, n)
		case 5:
			t, name, err := decodeTensor(fd.b)
			if err != nil {
				return err
			}
			m.weights[name] = t
		case 11, 12:
			var name string
			err := fields(fd.b, func(f field) error {
				if f.num == 1 {
					name = string(f.b)
				}
				return nil
			})
			if fd.num == 11 {
				m.Inputs = append(m.Inputs, name)
			} else {
				m.Outputs = append(m.Outputs, name)
			}
			return err
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	// Inputs listed with a weight are weights (older exporters list both).
	var ins []string
	for _, in := range m.Inputs {
		if _, ok := m.weights[in]; !ok {
			ins = append(ins, in)
		}
	}
	m.Inputs = ins
	for i, n := range m.nodes {
		if ops[n.op] == nil {
			return nil, fmt.Errorf("onnx: operator %s (node %q) is not supported", n.op, n.name)
		}
		for _, in := range n.inputs {
			m.lastUse[in] = i
		}
	}
	for _, out := range m.Outputs {
		m.lastUse[out] = len(m.nodes)
	}
	return m, nil
}

// Run evaluates the graph on the named inputs and returns its outputs.
// Nodes run in file order, which ONNX requires to be topological.
func (m *Model) Run(inputs map[string]*Tensor) (map[string]*Tensor, error) {
	vals := make(map[string]*Tensor, len(inputs))
	for _, name := range m.Inputs {
		t, ok := inputs[name]
		if !ok {
			return nil, fmt.Errorf("onnx: input %q missing", name)
		}
		vals[name] = t
	}
	get := func(name string) *Tensor {
		if name == "" {
			return nil
		}
		if t, ok := vals[name]; ok {
			return t
		}
		return m.weights[name]
	}
	for i, n := range m.nodes {
		in := make([]*Tensor, len(n.inputs))
		for j, name := range n.inputs {
			in[j] = get(name)
			if in[j] == nil && name != "" {
				return nil, fmt.Errorf("onnx: %s (node %q): input %q has no value", n.op, n.name, name)
			}
		}
		out, err := ops[n.op](n, in)
		if err != nil {
			return nil, fmt.Errorf("onnx: %s (node %q): %w", n.op, n.name, err)
		}
		if len(out) < len(n.outputs) {
			return nil, fmt.Errorf("onnx: %s (node %q): %d outputs, want %d", n.op, n.name, len(out), len(n.outputs))
		}
		for j, name := range n.outputs {
			vals[name] = out[j]
		}
		// Free what no later node reads.
		for _, name := range n.inputs {
			if m.lastUse[name] == i {
				delete(vals, name)
			}
		}
	}
	res := make(map[string]*Tensor, len(m.Outputs))
	for _, name := range m.Outputs {
		t := get(name)
		if t == nil {
			return nil, fmt.Errorf("onnx: output %q has no value", name)
		}
		res[name] = t
	}
	return res, nil
}
