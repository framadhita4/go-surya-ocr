package tensor

import (
	"fmt"
)

// DType represents the numeric data type of tensor elements.
// Values align with GGML / GGUF standard type enumerations.
type DType uint32

const (
	DTypeFP32 DType = 0
	DTypeFP16 DType = 1
	DTypeQ4_0 DType = 2
	DTypeQ4_1 DType = 3
	DTypeQ5_0 DType = 6
	DTypeQ5_1 DType = 7
	DTypeQ8_0 DType = 8
	DTypeQ8_1 DType = 9
	DTypeQ2_K DType = 10
	DTypeQ3_K DType = 11
	DTypeQ4_K DType = 12
	DTypeQ5_K DType = 13
	DTypeQ6_K DType = 14
	DTypeQ8_K DType = 15
	DTypeBF16 DType = 30
)

// String returns a human-readable identifier for the data type.
func (d DType) String() string {
	switch d {
	case DTypeFP32:
		return "FP32"
	case DTypeFP16:
		return "FP16"
	case DTypeBF16:
		return "BF16"
	case DTypeQ4_0:
		return "Q4_0"
	case DTypeQ4_1:
		return "Q4_1"
	case DTypeQ5_0:
		return "Q5_0"
	case DTypeQ5_1:
		return "Q5_1"
	case DTypeQ8_0:
		return "Q8_0"
	case DTypeQ8_1:
		return "Q8_1"
	case DTypeQ2_K:
		return "Q2_K"
	case DTypeQ3_K:
		return "Q3_K"
	case DTypeQ4_K:
		return "Q4_K"
	case DTypeQ5_K:
		return "Q5_K"
	case DTypeQ6_K:
		return "Q6_K"
	case DTypeQ8_K:
		return "Q8_K"
	default:
		return fmt.Sprintf("DType(%d)", d)
	}
}

// BlockSize returns the number of elements packaged into each quantization block.
// For unquantized scalar types (FP32, FP16, BF16), BlockSize is 1.
func (d DType) BlockSize() int {
	switch d {
	case DTypeFP32, DTypeFP16, DTypeBF16:
		return 1
	case DTypeQ8_0, DTypeQ8_1, DTypeQ4_0, DTypeQ4_1, DTypeQ5_0, DTypeQ5_1:
		return 32
	case DTypeQ2_K, DTypeQ3_K, DTypeQ4_K, DTypeQ5_K, DTypeQ6_K, DTypeQ8_K:
		return 256
	default:
		return 1
	}
}

// BlockByteSize returns the storage requirement in bytes for one block of the given type.
func (d DType) BlockByteSize() int {
	switch d {
	case DTypeFP32:
		return 4
	case DTypeFP16, DTypeBF16:
		return 2
	case DTypeQ8_0:
		// 2 bytes (fp16 scale) + 32 bytes (int8 quants)
		return 34
	case DTypeQ8_1:
		return 36
	case DTypeQ4_0:
		return 18
	case DTypeQ4_1:
		return 20
	case DTypeQ5_0:
		return 22
	case DTypeQ5_1:
		return 24
	case DTypeQ4_K:
		// 256 elements encoded into 144 bytes
		return 144
	case DTypeQ6_K:
		// 256 elements encoded into 210 bytes
		return 210
	case DTypeQ2_K:
		return 84
	case DTypeQ3_K:
		return 110
	case DTypeQ5_K:
		return 176
	default:
		return 4
	}
}

// IsQuantized returns true if the type is a block-quantized format.
func (d DType) IsQuantized() bool {
	return d.BlockSize() > 1
}

// ByteSizeForElements computes the exact byte size needed to hold the given number of elements.
// Returns an error if the element count is not aligned with the block size for quantized types.
func (d DType) ByteSizeForElements(numElements int) (int, error) {
	if numElements <= 0 {
		return 0, nil
	}
	blockSize := d.BlockSize()
	if d.IsQuantized() && numElements%blockSize != 0 {
		return 0, fmt.Errorf("numElements (%d) must be a multiple of blockSize (%d) for %s", numElements, blockSize, d)
	}
	blocks := (numElements + blockSize - 1) / blockSize
	return blocks * d.BlockByteSize(), nil
}
