// Package onnx reads ONNX models and runs the small set of operators that
// speaker-embedding networks use, in pure Go, without cgo or dependencies.
package onnx

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// The protobuf wire format, decoded by hand for the few ONNX messages read
// here (onnx.proto3: ModelProto, GraphProto, NodeProto, AttributeProto,
// TensorProto).

type field struct {
	num  int
	wire int
	v    uint64 // varint or fixed value
	b    []byte // length-delimited payload
}

var errTruncated = errors.New("onnx: truncated protobuf")

func uvarint(b []byte) (uint64, int, error) {
	v, n := binary.Uvarint(b)
	if n <= 0 {
		return 0, 0, errTruncated
	}
	return v, n, nil
}

// fields calls f for each field of the message in b.
func fields(b []byte, f func(field) error) error {
	for len(b) > 0 {
		key, n, err := uvarint(b)
		if err != nil {
			return err
		}
		b = b[n:]
		fd := field{num: int(key >> 3), wire: int(key & 7)}
		switch fd.wire {
		case 0:
			fd.v, n, err = uvarint(b)
			if err != nil {
				return err
			}
			b = b[n:]
		case 1:
			if len(b) < 8 {
				return errTruncated
			}
			fd.v, b = binary.LittleEndian.Uint64(b), b[8:]
		case 2:
			l, n, err := uvarint(b)
			if err != nil {
				return err
			}
			b = b[n:]
			if uint64(len(b)) < l {
				return errTruncated
			}
			fd.b, b = b[:l], b[l:]
		case 5:
			if len(b) < 4 {
				return errTruncated
			}
			fd.v, b = uint64(binary.LittleEndian.Uint32(b)), b[4:]
		default:
			return fmt.Errorf("onnx: unsupported wire type %d", fd.wire)
		}
		if err := f(fd); err != nil {
			return err
		}
	}
	return nil
}

// ints appends a repeated int64 field, packed or not.
func ints(dst []int64, fd field) ([]int64, error) {
	if fd.wire == 0 {
		return append(dst, int64(fd.v)), nil
	}
	b := fd.b
	for len(b) > 0 {
		v, n, err := uvarint(b)
		if err != nil {
			return nil, err
		}
		dst, b = append(dst, int64(v)), b[n:]
	}
	return dst, nil
}

// floats appends a repeated float field, packed or not.
func floats(dst []float32, fd field) ([]float32, error) {
	if fd.wire == 5 {
		return append(dst, math.Float32frombits(uint32(fd.v))), nil
	}
	if len(fd.b)%4 != 0 {
		return nil, errTruncated
	}
	for i := 0; i < len(fd.b); i += 4 {
		dst = append(dst, math.Float32frombits(binary.LittleEndian.Uint32(fd.b[i:])))
	}
	return dst, nil
}

// TensorProto data types used here.
const (
	dtFloat = 1
	dtInt32 = 6
	dtInt64 = 7
	dtBool  = 9
)

func decodeTensor(b []byte) (*Tensor, string, error) {
	var (
		dims    []int64
		dt      int
		fdata   []float32
		idata   []int64
		i32data []int64
		raw     []byte
		name    string
	)
	err := fields(b, func(fd field) error {
		var err error
		switch fd.num {
		case 1:
			dims, err = ints(dims, fd)
		case 2:
			dt = int(fd.v)
		case 4:
			fdata, err = floats(fdata, fd)
		case 5:
			i32data, err = ints(i32data, fd)
		case 7:
			idata, err = ints(idata, fd)
		case 8:
			name = string(fd.b)
		case 9:
			raw = fd.b
		case 13:
			return fmt.Errorf("onnx: tensor %q: external data is not supported", name)
		}
		return err
	})
	if err != nil {
		return nil, "", err
	}
	shape := make([]int, len(dims))
	n := 1
	for i, d := range dims {
		shape[i] = int(d)
		n *= int(d)
	}
	t := &Tensor{Shape: shape}
	switch dt {
	case dtFloat:
		t.Kind = Float
		if raw != nil {
			if len(raw) != 4*n {
				return nil, "", fmt.Errorf("onnx: tensor %q: %d raw bytes for %d floats", name, len(raw), n)
			}
			fdata = make([]float32, n)
			for i := range fdata {
				fdata[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
			}
		}
		t.F = fdata
	case dtInt64, dtInt32, dtBool:
		t.Kind = Int
		if dt == dtBool {
			t.Kind = Bool
		}
		width := map[int]int{dtInt64: 8, dtInt32: 4, dtBool: 1}[dt]
		if raw != nil {
			if len(raw) != width*n {
				return nil, "", fmt.Errorf("onnx: tensor %q: %d raw bytes for %d values", name, len(raw), n)
			}
			idata = make([]int64, n)
			for i := range idata {
				switch width {
				case 8:
					idata[i] = int64(binary.LittleEndian.Uint64(raw[8*i:]))
				case 4:
					idata[i] = int64(int32(binary.LittleEndian.Uint32(raw[4*i:])))
				default:
					idata[i] = int64(raw[i])
				}
			}
		} else if dt != dtInt64 {
			idata = i32data
		}
		t.I = idata
	default:
		return nil, "", fmt.Errorf("onnx: tensor %q: data type %d is not supported", name, dt)
	}
	if t.Len() != n {
		return nil, "", fmt.Errorf("onnx: tensor %q: %d values for shape %v", name, t.Len(), shape)
	}
	return t, name, nil
}

// attr is a node attribute: an int, float, ints, floats, string or tensor.
type attr struct {
	i  int64
	f  float32
	is []int64
	fs []float32
	s  string
	t  *Tensor
}

type node struct {
	op      string
	name    string
	inputs  []string
	outputs []string
	attrs   map[string]attr
}

func decodeNode(b []byte) (*node, error) {
	n := &node{attrs: map[string]attr{}}
	err := fields(b, func(fd field) error {
		switch fd.num {
		case 1:
			n.inputs = append(n.inputs, string(fd.b))
		case 2:
			n.outputs = append(n.outputs, string(fd.b))
		case 3:
			n.name = string(fd.b)
		case 4:
			n.op = string(fd.b)
		case 5:
			var (
				name string
				a    attr
			)
			err := fields(fd.b, func(af field) error {
				var err error
				switch af.num {
				case 1:
					name = string(af.b)
				case 2:
					a.f = math.Float32frombits(uint32(af.v))
				case 3:
					a.i = int64(af.v)
				case 4:
					a.s = string(af.b)
				case 5:
					a.t, _, err = decodeTensor(af.b)
				case 7:
					a.fs, err = floats(a.fs, af)
				case 8:
					a.is, err = ints(a.is, af)
				}
				return err
			})
			if err != nil {
				return fmt.Errorf("attribute %q: %w", name, err)
			}
			n.attrs[name] = a
		}
		return nil
	})
	return n, err
}
