package quant_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/engine/quant"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

func TestDequantizeQ4_0(t *testing.T) {
	// Build a single block of Q4_0 (18 bytes = 32 elements)
	// d = 2.0 (FP16 = 0x4000)
	// Let lower nibble be 10 (10 - 8 = +2) -> +4.0
	// Let upper nibble be 6 (6 - 8 = -2) -> -4.0
	// Packed byte = 10 | (6 << 4) = 0x6A
	block := make([]byte, 18)
	binary.LittleEndian.PutUint16(block[0:2], 0x4000)
	for i := 0; i < 16; i++ {
		block[2+i] = 0x6A
	}

	dst := make([]float32, 32)
	err := quant.DequantizeQ4_0(block, dst)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	for i := 0; i < 16; i++ {
		if math.Abs(float64(dst[i]-4.0)) > 1e-5 {
			t.Errorf("at index %d: expected 4.0, got %f", i, dst[i])
		}
		if math.Abs(float64(dst[i+16]-(-4.0))) > 1e-5 {
			t.Errorf("at index %d: expected -4.0, got %f", i+16, dst[i+16])
		}
	}
}

func TestDequantizeQ8_0(t *testing.T) {
	// Build a single block of Q8_0 (34 bytes)
	// d = 0.5 (FP16 = 0x3800)
	// qs = [0, 1, 2, ..., 31]
	block := make([]byte, 34)
	binary.LittleEndian.PutUint16(block[0:2], 0x3800)
	for i := 0; i < 32; i++ {
		block[2+i] = byte(int8(i - 16)) // range -16 to 15
	}

	dst := make([]float32, 32)
	err := quant.DequantizeQ8_0(block, dst)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	for i := 0; i < 32; i++ {
		expected := 0.5 * float32(i-16)
		if math.Abs(float64(dst[i]-expected)) > 1e-5 {
			t.Errorf("at index %d: expected %f, got %f", i, expected, dst[i])
		}
	}
}

func TestDequantizeQ4_K(t *testing.T) {
	// Block of 144 bytes = 256 elements
	block := make([]byte, 144)
	// d = 1.0 (0x3C00)
	binary.LittleEndian.PutUint16(block[0:2], 0x3C00)
	// dmin = 0.5 (0x3800)
	binary.LittleEndian.PutUint16(block[2:4], 0x3800)

	// scales: 12 bytes
	// For simplicity, set scale=1, min=0 for all sub-blocks
	// j < 4: scales[j] & 63 = 1, scales[j+4] & 63 = 0
	for j := 0; j < 4; j++ {
		block[4+j] = 1
		block[4+j+4] = 0
	}
	// j in 4..7:
	for j := 4; j < 8; j++ {
		block[4+j+4] = 0x01 // d = 1, m = 0
	}

	// Set quants to known values:
	// low nibble 2, high nibble 3 -> 0x32
	for i := 16; i < 144; i++ {
		block[i] = 0x32
	}

	dst := make([]float32, 256)
	err := quant.DequantizeQ4_K(block, dst)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// For first 32 elements: scale = 1, min = 0 -> value = 1.0 * 1 * 2 = 2.0
	// For next 32 elements: scale = 1, min = 0 -> value = 1.0 * 1 * 3 = 3.0
	for i := 0; i < 32; i++ {
		if math.Abs(float64(dst[i]-2.0)) > 1e-5 {
			t.Errorf("at index %d: expected 2.0, got %f", i, dst[i])
		}
		if math.Abs(float64(dst[32+i]-3.0)) > 1e-5 {
			t.Errorf("at index %d: expected 3.0, got %f", 32+i, dst[32+i])
		}
	}
}

func TestDequantizeQ6_K(t *testing.T) {
	// Block of 210 bytes = 256 elements
	block := make([]byte, 210)
	// d = 2.0 (FP16 = 0x4000)
	binary.LittleEndian.PutUint16(block[208:210], 0x4000)

	// Set scales to 1
	for i := 192; i < 208; i++ {
		block[i] = 1
	}

	// Set ql to 0x11 (low nibble 1, high nibble 1)
	for i := 0; i < 128; i++ {
		block[i] = 0x11
	}

	// Set qh to 0xAA (bits 10101010)
	for i := 128; i < 192; i++ {
		block[i] = 0xAA
	}

	dst := make([]float32, 256)
	err := quant.DequantizeQ6_K(block, dst)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Expected: d (2.0) * scale (1) * (33 - 32 = 1) = 2.0
	for i := 0; i < 256; i++ {
		if math.Abs(float64(dst[i]-2.0)) > 1e-4 {
			t.Errorf("at index %d: expected 2.0, got %f", i, dst[i])
		}
	}
}

func TestDequantizeTensor(t *testing.T) {
	// Test dequantizing an FP16 tensor into an FP32 tensor
	shape := []int{4}
	raw := make([]byte, 8)
	binary.LittleEndian.PutUint16(raw[0:2], 0x3C00) // 1.0
	binary.LittleEndian.PutUint16(raw[2:4], 0x4000) // 2.0
	binary.LittleEndian.PutUint16(raw[4:6], 0x4200) // 3.0
	binary.LittleEndian.PutUint16(raw[6:8], 0x4400) // 4.0

	src, err := tensor.NewTensor(shape, tensor.DTypeFP16, raw)
	if err != nil {
		t.Fatalf("failed to create src: %v", err)
	}

	dst, err := tensor.NewAllocatedTensor(shape, tensor.DTypeFP32)
	if err != nil {
		t.Fatalf("failed to create dst: %v", err)
	}

	err = quant.DequantizeTensor(src, dst)
	if err != nil {
		t.Fatalf("DequantizeTensor failed: %v", err)
	}

	dstData, _ := dst.Float32Data()
	expected := []float32{1.0, 2.0, 3.0, 4.0}
	for i, v := range expected {
		if dstData[i] != v {
			t.Errorf("at index %d: expected %f, got %f", i, v, dstData[i])
		}
	}
}
