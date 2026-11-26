package compute

import (
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
	"encoding/binary"
	"math"
	"testing"
)

func TestMatMulVecFP32(t *testing.T) {
	// W: [2, 3]
	// [1, 2, 3]
	// [4, 5, 6]
	// x: [3]
	// [1, 2, 3]
	// out: [2]
	// row 0: 1*1 + 2*2 + 3*3 = 1 + 4 + 9 = 14
	// row 1: 4*1 + 5*2 + 6*3 = 4 + 10 + 18 = 32
	w, _ := tensor.NewAllocatedTensor([]int{2, 3}, tensor.DTypeFP32)
	x, _ := tensor.NewAllocatedTensor([]int{3}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{2}, tensor.DTypeFP32)

	wFloats, _ := w.Float32Data()
	wFloats[0] = 1; wFloats[1] = 2; wFloats[2] = 3
	wFloats[3] = 4; wFloats[4] = 5; wFloats[5] = 6

	xFloats, _ := x.Float32Data()
	xFloats[0] = 1; xFloats[1] = 2; xFloats[2] = 3

	if err := MatMulVecFP32(w, x, out); err != nil {
		t.Fatalf("MatMulVecFP32 failed: %v", err)
	}

	outFloats, _ := out.Float32Data()
	if outFloats[0] != 14.0 || outFloats[1] != 32.0 {
		t.Errorf("expected [14, 32], got %v", outFloats)
	}
}

func TestMatMulVecFP16(t *testing.T) {
	// W: [2, 3] in FP16
	// [1, 2, 3]
	// [4, 5, 6]
	rawW := make([]byte, 2*3*2)
	vals := []float32{1, 2, 3, 4, 5, 6}
	for i, v := range vals {
		binary.LittleEndian.PutUint16(rawW[i*2:i*2+2], tensor.FP32ToFP16(v))
	}
	w, _ := tensor.NewTensor([]int{2, 3}, tensor.DTypeFP16, rawW)

	x, _ := tensor.NewAllocatedTensor([]int{3}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{2}, tensor.DTypeFP32)

	xFloats, _ := x.Float32Data()
	xFloats[0] = 1; xFloats[1] = 2; xFloats[2] = 3

	if err := MatMulVec(w, x, out); err != nil {
		t.Fatalf("MatMulVec on FP16 failed: %v", err)
	}

	outFloats, _ := out.Float32Data()
	if outFloats[0] != 14.0 || outFloats[1] != 32.0 {
		t.Errorf("expected [14, 32], got %v", outFloats)
	}
}

func TestMatMulVecQ8_0(t *testing.T) {
	// W: [1, 32] in Q8_0
	// 1 block of 34 bytes
	// d = 0.5 (0x3800)
	// qs = all 2s
	// weight values are all 0.5 * 2 = 1.0
	// x: [32] with all 1s
	// result should be 32 * 1.0 = 32.0
	raw := make([]byte, 34)
	binary.LittleEndian.PutUint16(raw[0:2], 0x3800)
	for i := 0; i < 32; i++ {
		raw[2+i] = 2
	}

	w, _ := tensor.NewTensor([]int{1, 32}, tensor.DTypeQ8_0, raw)
	x, _ := tensor.NewAllocatedTensor([]int{32}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{1}, tensor.DTypeFP32)

	xFloats, _ := x.Float32Data()
	for i := range xFloats {
		xFloats[i] = 1.0
	}

	if err := MatMulVec(w, x, out); err != nil {
		t.Fatalf("MatMulVec Q8_0 failed: %v", err)
	}

	outFloats, _ := out.Float32Data()
	if math.Abs(float64(outFloats[0]-32.0)) > 1e-4 {
		t.Errorf("expected 32.0, got %f", outFloats[0])
	}
}

func TestMatMulVecQ4_0(t *testing.T) {
	// W: [1, 32] in Q4_0
	// 1 block of 18 bytes
	// d = 0.5 (0x3800)
	// qs = 0xAA (low=10 -> +2, high=10 -> +2)
	// each unpacked weight is 0.5 * 2 = 1.0
	// x: [32] with all 1.0s
	// output should be 32 * 1.0 = 32.0
	raw := make([]byte, 18)
	binary.LittleEndian.PutUint16(raw[0:2], 0x3800)
	for i := 0; i < 16; i++ {
		raw[2+i] = 0xAA
	}

	w, _ := tensor.NewTensor([]int{1, 32}, tensor.DTypeQ4_0, raw)
	x, _ := tensor.NewAllocatedTensor([]int{32}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{1}, tensor.DTypeFP32)

	xFloats, _ := x.Float32Data()
	for i := range xFloats {
		xFloats[i] = 1.0
	}

	if err := MatMulVec(w, x, out); err != nil {
		t.Fatalf("MatMulVec Q4_0 failed: %v", err)
	}

	outFloats, _ := out.Float32Data()
	if math.Abs(float64(outFloats[0]-32.0)) > 1e-4 {
		t.Errorf("expected 32.0, got %f", outFloats[0])
	}
}

func TestMatMulVecQ4_K(t *testing.T) {
	// W: [1, 256] in Q4_K
	// 1 block of 144 bytes
	// d = 1.0 (0x3C00), dmin = 0 (0x0000)
	// scales = all 1s
	// qs = 0x11 (low=1, high=1)
	// each unpacked weight is 1.0 * 1 * 1 = 1.0
	// x: [256] with all 1.0s
	// output should be 256 * 1.0 = 256.0
	raw := make([]byte, 144)
	binary.LittleEndian.PutUint16(raw[0:2], 0x3C00)
	binary.LittleEndian.PutUint16(raw[2:4], 0x0000)
	// Set scales to 1
	for j := 0; j < 4; j++ {
		raw[4+j] = 1
		raw[4+j+4] = 0
	}
	for j := 4; j < 8; j++ {
		raw[4+j+4] = 0x01
	}
	for i := 16; i < 144; i++ {
		raw[i] = 0x11 // low=1, high=1
	}

	w, _ := tensor.NewTensor([]int{1, 256}, tensor.DTypeQ4_K, raw)
	x, _ := tensor.NewAllocatedTensor([]int{256}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{1}, tensor.DTypeFP32)

	xFloats, _ := x.Float32Data()
	for i := range xFloats {
		xFloats[i] = 1.0
	}

	if err := MatMulVec(w, x, out); err != nil {
		t.Fatalf("MatMulVec Q4_K failed: %v", err)
	}

	outFloats, _ := out.Float32Data()
	if math.Abs(float64(outFloats[0]-256.0)) > 1e-3 {
		t.Errorf("expected 256.0, got %f", outFloats[0])
	}
}

