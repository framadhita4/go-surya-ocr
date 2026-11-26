package tensor

import (
	"math"
	"testing"
)

func TestDTypeProperties(t *testing.T) {
	tests := []struct {
		dtype         DType
		name          string
		isQuant       bool
		blockSize     int
		blockByteSize int
		expected1024B int
	}{
		{DTypeFP32, "FP32", false, 1, 4, 4096},
		{DTypeFP16, "FP16", false, 1, 2, 2048},
		{DTypeBF16, "BF16", false, 1, 2, 2048},
		{DTypeQ8_0, "Q8_0", true, 32, 34, (1024 / 32) * 34},
		{DTypeQ4_K, "Q4_K", true, 256, 144, (1024 / 256) * 144},
		{DTypeQ6_K, "Q6_K", true, 256, 210, (1024 / 256) * 210},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.dtype.String() != tt.name {
				t.Errorf("expected name %s, got %s", tt.name, tt.dtype.String())
			}
			if tt.dtype.IsQuantized() != tt.isQuant {
				t.Errorf("expected isQuantized %v, got %v", tt.isQuant, tt.dtype.IsQuantized())
			}
			if tt.dtype.BlockSize() != tt.blockSize {
				t.Errorf("expected blockSize %d, got %d", tt.blockSize, tt.dtype.BlockSize())
			}
			if tt.dtype.BlockByteSize() != tt.blockByteSize {
				t.Errorf("expected blockByteSize %d, got %d", tt.blockByteSize, tt.dtype.BlockByteSize())
			}
			bytes, err := tt.dtype.ByteSizeForElements(1024)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if bytes != tt.expected1024B {
				t.Errorf("expected byte size %d, got %d", tt.expected1024B, bytes)
			}
		})
	}
}

func TestQuantizedAlignmentCheck(t *testing.T) {
	// Q8_0 requires multiples of 32
	_, err := DTypeQ8_0.ByteSizeForElements(33)
	if err == nil {
		t.Errorf("expected error for unaligned element count in Q8_0")
	}

	// Q4_K requires multiples of 256
	_, err = DTypeQ4_K.ByteSizeForElements(100)
	if err == nil {
		t.Errorf("expected error for unaligned element count in Q4_K")
	}
}

func TestTensorCreationAndAccess(t *testing.T) {
	shape := []int{2, 3}
	tensor, err := NewAllocatedTensor(shape, DTypeFP32)
	if err != nil {
		t.Fatalf("failed to create tensor: %v", err)
	}

	if tensor.Rank() != 2 {
		t.Errorf("expected rank 2, got %d", tensor.Rank())
	}
	if tensor.NumElements() != 6 {
		t.Errorf("expected 6 elements, got %d", tensor.NumElements())
	}
	if tensor.ByteSize() != 24 {
		t.Errorf("expected 24 bytes, got %d", tensor.ByteSize())
	}
	if !tensor.IsContiguous() {
		t.Errorf("expected contiguous layout")
	}

	// Write and read float32 values
	if err := tensor.SetFloat32At(3.1415, 1, 2); err != nil {
		t.Fatalf("failed to set float: %v", err)
	}
	val, err := tensor.Float32At(1, 2)
	if err != nil {
		t.Fatalf("failed to get float: %v", err)
	}
	if math.Abs(float64(val)-3.1415) > 1e-4 {
		t.Errorf("expected 3.1415, got %f", val)
	}

	// Bounds checks
	if _, err := tensor.Float32At(2, 0); err == nil {
		t.Errorf("expected out of bounds error for index (2, 0)")
	}
	if _, err := tensor.Float32At(0, 3); err == nil {
		t.Errorf("expected out of bounds error for index (0, 3)")
	}
}

func TestTensorReshape(t *testing.T) {
	tensor, _ := NewAllocatedTensor([]int{2, 6}, DTypeFP32)
	reshaped, err := tensor.Reshape(3, 4)
	if err != nil {
		t.Fatalf("failed to reshape: %v", err)
	}
	if reshaped.Shape[0] != 3 || reshaped.Shape[1] != 4 {
		t.Errorf("unexpected shape: %+v", reshaped.Shape)
	}

	// Incompatible element count
	if _, err := tensor.Reshape(5, 5); err == nil {
		t.Errorf("expected error for mismatched reshape elements")
	}
}

func TestTensorSlicing(t *testing.T) {
	// 4 layers of 256 elements each in FP32
	tensor, _ := NewAllocatedTensor([]int{4, 256}, DTypeFP32)
	_ = tensor.SetFloat32At(42.0, 2, 0)

	sliced, err := tensor.Slice(1, 3) // layers 1 and 2
	if err != nil {
		t.Fatalf("failed to slice: %v", err)
	}
	if sliced.Shape[0] != 2 || sliced.Shape[1] != 256 {
		t.Errorf("unexpected sliced shape: %+v", sliced.Shape)
	}

	// The previous layer 2 is now layer 1 in the sliced tensor
	val, err := sliced.Float32At(1, 0)
	if err != nil {
		t.Fatalf("failed to read from sliced tensor: %v", err)
	}
	if val != 42.0 {
		t.Errorf("expected 42.0, got %f", val)
	}
}
