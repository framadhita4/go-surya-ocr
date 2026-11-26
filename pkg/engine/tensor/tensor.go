package tensor

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"unsafe"
)

var (
	ErrInvalidShape      = errors.New("tensor: invalid shape")
	ErrDimensionMismatch = errors.New("tensor: dimension mismatch")
	ErrIndexOutOfBounds  = errors.New("tensor: index out of bounds")
	ErrBufferTooSmall    = errors.New("tensor: data buffer too small for shape and dtype")
	ErrTypeMismatch      = errors.New("tensor: operation not supported for this dtype")
)

// Tensor represents an multi-dimensional array with zero-copy backing memory.
type Tensor struct {
	Shape   []int
	Strides []int
	DType   DType
	Data    []byte
}

// ComputeContiguousStrides returns row-major contiguous strides in number of elements.
func ComputeContiguousStrides(shape []int) []int {
	if len(shape) == 0 {
		return []int{}
	}
	strides := make([]int, len(shape))
	stride := 1
	for i := len(shape) - 1; i >= 0; i-- {
		strides[i] = stride
		stride *= shape[i]
	}
	return strides
}

// NumElementsFromShape computes the total number of elements in a given shape.
func NumElementsFromShape(shape []int) int {
	if len(shape) == 0 {
		return 0
	}
	total := 1
	for _, dim := range shape {
		if dim <= 0 {
			return 0
		}
		total *= dim
	}
	return total
}

// NewTensor creates a tensor wrapping an existing byte buffer (e.g. from mmap).
func NewTensor(shape []int, dtype DType, data []byte) (*Tensor, error) {
	if len(shape) == 0 {
		return nil, ErrInvalidShape
	}
	for _, dim := range shape {
		if dim <= 0 {
			return nil, fmt.Errorf("%w: dimension must be positive, got %d", ErrInvalidShape, dim)
		}
	}

	numElems := NumElementsFromShape(shape)
	requiredBytes, err := dtype.ByteSizeForElements(numElems)
	if err != nil {
		return nil, err
	}

	if len(data) < requiredBytes {
		return nil, fmt.Errorf("%w: got %d bytes, need %d bytes", ErrBufferTooSmall, len(data), requiredBytes)
	}

	shapeCopy := make([]int, len(shape))
	copy(shapeCopy, shape)

	strides := ComputeContiguousStrides(shapeCopy)

	return &Tensor{
		Shape:   shapeCopy,
		Strides: strides,
		DType:   dtype,
		Data:    data[:requiredBytes],
	}, nil
}

// NewAllocatedTensor creates a contiguous tensor with freshly allocated memory on the heap.
func NewAllocatedTensor(shape []int, dtype DType) (*Tensor, error) {
	numElems := NumElementsFromShape(shape)
	requiredBytes, err := dtype.ByteSizeForElements(numElems)
	if err != nil {
		return nil, err
	}
	buf := make([]byte, requiredBytes)
	return NewTensor(shape, dtype, buf)
}

// Rank returns the number of dimensions of the tensor.
func (t *Tensor) Rank() int {
	return len(t.Shape)
}

// NumElements returns total number of elements.
func (t *Tensor) NumElements() int {
	return NumElementsFromShape(t.Shape)
}

// ByteSize returns the size of the backing data buffer in bytes.
func (t *Tensor) ByteSize() int {
	return len(t.Data)
}

// IsContiguous returns true if the memory layout is row-major contiguous.
func (t *Tensor) IsContiguous() bool {
	expected := ComputeContiguousStrides(t.Shape)
	if len(expected) != len(t.Strides) {
		return false
	}
	for i := range expected {
		if expected[i] != t.Strides[i] {
			return false
		}
	}
	return true
}

// Reshape returns a view of the tensor with a different shape of identical total element count.
// Reshaping is only valid on contiguous tensors.
func (t *Tensor) Reshape(newShape ...int) (*Tensor, error) {
	if !t.IsContiguous() {
		return nil, errors.New("tensor: cannot reshape non-contiguous tensor")
	}
	if NumElementsFromShape(newShape) != t.NumElements() {
		return nil, fmt.Errorf("%w: element count must match (%d != %d)",
			ErrInvalidShape, NumElementsFromShape(newShape), t.NumElements())
	}
	return NewTensor(newShape, t.DType, t.Data)
}

// LinearIndex computes the 1D element offset from multi-dimensional indices.
func (t *Tensor) LinearIndex(indices ...int) (int, error) {
	if len(indices) != len(t.Shape) {
		return 0, fmt.Errorf("%w: expected %d indices, got %d", ErrDimensionMismatch, len(t.Shape), len(indices))
	}
	offset := 0
	for i, idx := range indices {
		if idx < 0 || idx >= t.Shape[i] {
			return 0, fmt.Errorf("%w: dim %d index %d out of bounds [0, %d)", ErrIndexOutOfBounds, i, idx, t.Shape[i])
		}
		offset += idx * t.Strides[i]
	}
	return offset, nil
}

// Float32At reads a float32 value at the specified coordinate.
// Only valid for DTypeFP32 tensors.
func (t *Tensor) Float32At(indices ...int) (float32, error) {
	if t.DType != DTypeFP32 {
		return 0, fmt.Errorf("%w: Float32At requires FP32, got %s", ErrTypeMismatch, t.DType)
	}
	idx, err := t.LinearIndex(indices...)
	if err != nil {
		return 0, err
	}
	byteOffset := idx * 4
	bits := binary.LittleEndian.Uint32(t.Data[byteOffset : byteOffset+4])
	return math.Float32frombits(bits), nil
}

// SetFloat32At writes a float32 value at the specified coordinate.
// Only valid for DTypeFP32 tensors.
func (t *Tensor) SetFloat32At(val float32, indices ...int) error {
	if t.DType != DTypeFP32 {
		return fmt.Errorf("%w: SetFloat32At requires FP32, got %s", ErrTypeMismatch, t.DType)
	}
	idx, err := t.LinearIndex(indices...)
	if err != nil {
		return err
	}
	byteOffset := idx * 4
	binary.LittleEndian.PutUint32(t.Data[byteOffset:byteOffset+4], math.Float32bits(val))
	return nil
}

// Float32Data returns a float32 slice view directly over the tensor's backing memory.
// Only valid for contiguous DTypeFP32 tensors.
func (t *Tensor) Float32Data() ([]float32, error) {
	if t.DType != DTypeFP32 {
		return nil, fmt.Errorf("%w: Float32Data requires FP32, got %s", ErrTypeMismatch, t.DType)
	}
	if !t.IsContiguous() {
		return nil, errors.New("tensor: Float32Data requires contiguous layout")
	}
	numElems := t.NumElements()
	if numElems == 0 {
		return nil, nil
	}
	if len(t.Data) < numElems*4 {
		return nil, ErrBufferTooSmall
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&t.Data[0])), numElems), nil
}

// Uint16Data returns a uint16 slice view directly over the tensor's backing memory.
// Valid for contiguous DTypeFP16 and DTypeBF16 tensors.
func (t *Tensor) Uint16Data() ([]uint16, error) {
	if t.DType != DTypeFP16 && t.DType != DTypeBF16 {
		return nil, fmt.Errorf("%w: Uint16Data requires FP16 or BF16, got %s", ErrTypeMismatch, t.DType)
	}
	if !t.IsContiguous() {
		return nil, errors.New("tensor: Uint16Data requires contiguous layout")
	}
	numElems := t.NumElements()
	if numElems == 0 {
		return nil, nil
	}
	if len(t.Data) < numElems*2 {
		return nil, ErrBufferTooSmall
	}
	return unsafe.Slice((*uint16)(unsafe.Pointer(&t.Data[0])), numElems), nil
}

// Slice returns a slice view along dimension 0 for contiguous tensors.
// For zero-copy layer or batch slicing.
func (t *Tensor) Slice(start, end int) (*Tensor, error) {
	if len(t.Shape) == 0 {
		return nil, ErrInvalidShape
	}
	if start < 0 || end > t.Shape[0] || start >= end {
		return nil, fmt.Errorf("%w: invalid slice range [%d, %d) for dim 0 size %d",
			ErrIndexOutOfBounds, start, end, t.Shape[0])
	}
	if !t.IsContiguous() {
		return nil, errors.New("tensor: slicing currently supported for contiguous tensors")
	}

	newShape := make([]int, len(t.Shape))
	copy(newShape, t.Shape)
	newShape[0] = end - start

	numPerSlice := t.Strides[0]
	startByte, err := t.DType.ByteSizeForElements(start * numPerSlice)
	if err != nil {
		return nil, err
	}
	sliceBytes, err := t.DType.ByteSizeForElements(newShape[0] * numPerSlice)
	if err != nil {
		return nil, err
	}

	slicedData := t.Data[startByte : startByte+sliceBytes]
	return NewTensor(newShape, t.DType, slicedData)
}
