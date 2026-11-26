package gguf

import (
	"fmt"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

// Magic is the 4-byte identifier at the beginning of a GGUF file ('G', 'G', 'U', 'F').
const Magic uint32 = 0x46554747 // Little-endian "GGUF"

// Supported GGUF versions.
const (
	Version2 uint32 = 2
	Version3 uint32 = 3
)

// ValueType represents the data type of a GGUF metadata value.
type ValueType uint32

const (
	TypeUint8   ValueType = 0
	TypeInt8    ValueType = 1
	TypeUint16  ValueType = 2
	TypeInt16   ValueType = 3
	TypeUint32  ValueType = 4
	TypeInt32   ValueType = 5
	TypeFloat32 ValueType = 6
	TypeBool    ValueType = 7
	TypeString  ValueType = 8
	TypeArray   ValueType = 9
	TypeUint64  ValueType = 10
	TypeInt64   ValueType = 11
	TypeFloat64 ValueType = 12
)

// String returns the name of the metadata value type.
func (vt ValueType) String() string {
	switch vt {
	case TypeUint8:
		return "uint8"
	case TypeInt8:
		return "int8"
	case TypeUint16:
		return "uint16"
	case TypeInt16:
		return "int16"
	case TypeUint32:
		return "uint32"
	case TypeInt32:
		return "int32"
	case TypeFloat32:
		return "float32"
	case TypeBool:
		return "bool"
	case TypeString:
		return "string"
	case TypeArray:
		return "array"
	case TypeUint64:
		return "uint64"
	case TypeInt64:
		return "int64"
	case TypeFloat64:
		return "float64"
	default:
		return fmt.Sprintf("ValueType(%d)", vt)
	}
}

// Header contains the fixed header fields of a GGUF file.
type Header struct {
	Magic           uint32
	Version         uint32
	TensorCount     uint64
	MetadataKVCount uint64
}

// TensorInfo describes a tensor stored within the GGUF file.
type TensorInfo struct {
	Name       string
	Dimensions []int64      // Raw dimensions as stored in GGUF [ne0, ne1, ...]
	Shape      []int        // Row-major shape [neN-1, ..., ne0] for standard tensor layout
	DType      tensor.DType // Tensor data type
	Offset     uint64       // Byte offset relative to the tensor data start boundary
	ByteSize   int64        // Total size in bytes of the tensor data
}

// Metadata holds all key-value pairs defined in the GGUF file.
type Metadata map[string]any

// Get returns the raw value for a key, or nil if not present.
func (m Metadata) Get(key string) (any, bool) {
	v, ok := m[key]
	return v, ok
}

// String retrieves a string metadata value.
func (m Metadata) String(key string) (string, bool) {
	v, ok := m[key]
	if !ok {
		return "", false
	}
	s, ok := v.(string)
	return s, ok
}

// Uint32 retrieves a uint32 metadata value, also converting from uint64/uint16/uint8 if safe.
func (m Metadata) Uint32(key string) (uint32, bool) {
	v, ok := m[key]
	if !ok {
		return 0, false
	}
	switch val := v.(type) {
	case uint32:
		return val, true
	case uint64:
		return uint32(val), true
	case uint16:
		return uint32(val), true
	case uint8:
		return uint32(val), true
	case int32:
		if val >= 0 {
			return uint32(val), true
		}
	case int64:
		if val >= 0 {
			return uint32(val), true
		}
	}
	return 0, false
}

// Uint64 retrieves a uint64 metadata value.
func (m Metadata) Uint64(key string) (uint64, bool) {
	v, ok := m[key]
	if !ok {
		return 0, false
	}
	switch val := v.(type) {
	case uint64:
		return val, true
	case uint32:
		return uint64(val), true
	case int64:
		if val >= 0 {
			return uint64(val), true
		}
	case int32:
		if val >= 0 {
			return uint64(val), true
		}
	}
	return 0, false
}

// Int32 retrieves an int32 metadata value.
func (m Metadata) Int32(key string) (int32, bool) {
	v, ok := m[key]
	if !ok {
		return 0, false
	}
	switch val := v.(type) {
	case int32:
		return val, true
	case int64:
		return int32(val), true
	case uint32:
		return int32(val), true
	}
	return 0, false
}

// Int64 retrieves an int64 metadata value.
func (m Metadata) Int64(key string) (int64, bool) {
	v, ok := m[key]
	if !ok {
		return 0, false
	}
	switch val := v.(type) {
	case int64:
		return val, true
	case int32:
		return int64(val), true
	case uint64:
		return int64(val), true
	case uint32:
		return int64(val), true
	}
	return 0, false
}

// Float32 retrieves a float32 metadata value.
func (m Metadata) Float32(key string) (float32, bool) {
	v, ok := m[key]
	if !ok {
		return 0, false
	}
	switch val := v.(type) {
	case float32:
		return val, true
	case float64:
		return float32(val), true
	}
	return 0, false
}

// Float64 retrieves a float64 metadata value.
func (m Metadata) Float64(key string) (float64, bool) {
	v, ok := m[key]
	if !ok {
		return 0, false
	}
	switch val := v.(type) {
	case float64:
		return val, true
	case float32:
		return float64(val), true
	}
	return 0, false
}

// Bool retrieves a boolean metadata value.
func (m Metadata) Bool(key string) (bool, bool) {
	v, ok := m[key]
	if !ok {
		return false, false
	}
	b, ok := v.(bool)
	return b, ok
}

// StringArray retrieves a []string metadata value.
func (m Metadata) StringArray(key string) ([]string, bool) {
	v, ok := m[key]
	if !ok {
		return nil, false
	}
	arr, ok := v.([]string)
	return arr, ok
}

// Int32Array retrieves an []int32 metadata value.
func (m Metadata) Int32Array(key string) ([]int32, bool) {
	v, ok := m[key]
	if !ok {
		return nil, false
	}
	arr, ok := v.([]int32)
	return arr, ok
}

// Uint32Array retrieves a []uint32 metadata value.
func (m Metadata) Uint32Array(key string) ([]uint32, bool) {
	v, ok := m[key]
	if !ok {
		return nil, false
	}
	arr, ok := v.([]uint32)
	return arr, ok
}

// Float32Array retrieves a []float32 metadata value.
func (m Metadata) Float32Array(key string) ([]float32, bool) {
	v, ok := m[key]
	if !ok {
		return nil, false
	}
	arr, ok := v.([]float32)
	return arr, ok
}

