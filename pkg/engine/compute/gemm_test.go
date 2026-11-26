package compute

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

func TestMatMulSmall(t *testing.T) {
	// A: [2, 3]
	// [1, 2, 3]
	// [4, 5, 6]
	// B: [3, 2]
	// [7,  8]
	// [9,  1]
	// [2,  3]
	// Expected C: [2, 2]
	// row 0: [1*7 + 2*9 + 3*2 = 7+18+6 = 31, 1*8 + 2*1 + 3*3 = 8+2+9 = 19]
	// row 1: [4*7 + 5*9 + 6*2 = 28+45+12 = 85, 4*8 + 5*1 + 6*3 = 32+5+18 = 55]
	a, _ := tensor.NewAllocatedTensor([]int{2, 3}, tensor.DTypeFP32)
	b, _ := tensor.NewAllocatedTensor([]int{3, 2}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{2, 2}, tensor.DTypeFP32)

	aFloats, _ := a.Float32Data()
	aFloats[0] = 1; aFloats[1] = 2; aFloats[2] = 3
	aFloats[3] = 4; aFloats[4] = 5; aFloats[5] = 6

	bFloats, _ := b.Float32Data()
	bFloats[0] = 7; bFloats[1] = 8
	bFloats[2] = 9; bFloats[3] = 1
	bFloats[4] = 2; bFloats[5] = 3

	if err := MatMul(a, b, out); err != nil {
		t.Fatalf("MatMul failed: %v", err)
	}

	outFloats, _ := out.Float32Data()
	expected := []float32{31, 19, 85, 55}
	for i, exp := range expected {
		if outFloats[i] != exp {
			t.Errorf("at %d: expected %f, got %f", i, exp, outFloats[i])
		}
	}
}

func TestMatMulTiled(t *testing.T) {
	// Size 128x128 crosses tile boundary (tile size 64)
	size := 128
	a, _ := tensor.NewAllocatedTensor([]int{size, size}, tensor.DTypeFP32)
	b, _ := tensor.NewAllocatedTensor([]int{size, size}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{size, size}, tensor.DTypeFP32)

	aFloats, _ := a.Float32Data()
	bFloats, _ := b.Float32Data()
	// A is identity matrix, B is matrix of 2.0s
	for i := 0; i < size; i++ {
		aFloats[i*size+i] = 1.0
	}
	for i := range bFloats {
		bFloats[i] = 2.0
	}

	if err := MatMul(a, b, out); err != nil {
		t.Fatalf("MatMul tiled failed: %v", err)
	}

	// Identity * B = B
	outFloats, _ := out.Float32Data()
	for i := range outFloats {
		if outFloats[i] != 2.0 {
			t.Fatalf("at %d: expected 2.0, got %f", i, outFloats[i])
		}
	}
}

func TestMatMulTransposeB(t *testing.T) {
	// A: [2, 3]
	// [1, 2, 3]
	// [4, 5, 6]
	// B: [2, 3] (where B^T is [3, 2])
	// row 0: [7, 9, 2]
	// row 1: [8, 1, 3]
	// Expected A * B^T: [2, 2]
	// row 0, col 0: 1*7 + 2*9 + 3*2 = 31
	// row 0, col 1: 1*8 + 2*1 + 3*3 = 19
	// row 1, col 0: 4*7 + 5*9 + 6*2 = 85
	// row 1, col 1: 4*8 + 5*1 + 6*3 = 55
	a, _ := tensor.NewAllocatedTensor([]int{2, 3}, tensor.DTypeFP32)
	b, _ := tensor.NewAllocatedTensor([]int{2, 3}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{2, 2}, tensor.DTypeFP32)

	aFloats, _ := a.Float32Data()
	aFloats[0] = 1; aFloats[1] = 2; aFloats[2] = 3
	aFloats[3] = 4; aFloats[4] = 5; aFloats[5] = 6

	bFloats, _ := b.Float32Data()
	bFloats[0] = 7; bFloats[1] = 9; bFloats[2] = 2
	bFloats[3] = 8; bFloats[4] = 1; bFloats[5] = 3

	if err := MatMulTransposeB(a, b, out); err != nil {
		t.Fatalf("MatMulTransposeB failed: %v", err)
	}

	outFloats, _ := out.Float32Data()
	expected := []float32{31, 19, 85, 55}
	for i, exp := range expected {
		if outFloats[i] != exp {
			t.Errorf("at %d: expected %f, got %f", i, exp, outFloats[i])
		}
	}
}

func TestBatchMatMul(t *testing.T) {
	// Batch of 2: [2, 2, 3] * [2, 3, 2] -> [2, 2, 2]
	a, _ := tensor.NewAllocatedTensor([]int{2, 2, 3}, tensor.DTypeFP32)
	b, _ := tensor.NewAllocatedTensor([]int{2, 3, 2}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{2, 2, 2}, tensor.DTypeFP32)

	aFloats, _ := a.Float32Data()
	bFloats, _ := b.Float32Data()

	// Fill both batches with same values as TestMatMulSmall
	subA := []float32{1, 2, 3, 4, 5, 6}
	subB := []float32{7, 8, 9, 1, 2, 3}

	copy(aFloats[0:6], subA)
	copy(aFloats[6:12], subA)
	copy(bFloats[0:6], subB)
	copy(bFloats[6:12], subB)

	if err := BatchMatMul(a, b, out); err != nil {
		t.Fatalf("BatchMatMul failed: %v", err)
	}

	outFloats, _ := out.Float32Data()
	expected := []float32{31, 19, 85, 55, 31, 19, 85, 55}
	for i, exp := range expected {
		if math.Abs(float64(outFloats[i]-exp)) > 1e-5 {
			t.Errorf("at %d: expected %f, got %f", i, exp, outFloats[i])
		}
	}
}

func TestMatMulTransposeB_FP16(t *testing.T) {
	// A: [2, 8] FP32
	// B: [4, 8] FP16
	// Out: [2, 4] FP32
	m, k, n := 2, 8, 4
	a, _ := tensor.NewAllocatedTensor([]int{m, k}, tensor.DTypeFP32)
	b, _ := tensor.NewAllocatedTensor([]int{n, k}, tensor.DTypeFP16)
	out, _ := tensor.NewAllocatedTensor([]int{m, n}, tensor.DTypeFP32)

	aData, _ := a.Float32Data()
	for i := range aData {
		aData[i] = float32(i + 1)
	}

	// Quantize float values into B's FP16 raw bytes
	bFloats := make([]float32, n*k)
	for i := range bFloats {
		bFloats[i] = float32((i % 5) - 2)
		binary.LittleEndian.PutUint16(b.Data[i*2:i*2+2], tensor.FP32ToFP16(bFloats[i]))
	}

	if err := MatMulTransposeB(a, b, out); err != nil {
		t.Fatalf("MatMulTransposeB FP16 failed: %v", err)
	}

	outData, _ := out.Float32Data()
	// Compute expected with FP32
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var exp float32
			for p := 0; p < k; p++ {
				exp += aData[i*k+p] * bFloats[j*k+p]
			}
			got := outData[i*n+j]
			if math.Abs(float64(got-exp)) > 1e-2 {
				t.Errorf("at [%d, %d]: expected %f, got %f", i, j, exp, got)
			}
		}
	}
}

func TestMatMulTransposeB_Q4_0(t *testing.T) {
	m, k, n := 4, 64, 8
	a, _ := tensor.NewAllocatedTensor([]int{m, k}, tensor.DTypeFP32)
	aData, _ := a.Float32Data()
	for i := range aData {
		aData[i] = float32((i % 7) - 3)
	}

	blocksPerRow := k / 32
	rowBytes := blocksPerRow * 18
	bRaw := make([]byte, n*rowBytes)
	bFloats := make([]float32, n*k)

	// Fill B with known Q4_0 blocks and record unquantized floats
	for j := 0; j < n; j++ {
		for b := 0; b < blocksPerRow; b++ {
			offset := j*rowBytes + b*18
			d := float32(0.5)
			binary.LittleEndian.PutUint16(bRaw[offset:offset+2], tensor.FP32ToFP16(d))
			for l := 0; l < 16; l++ {
				q0 := uint8((l % 7) + 5) // e.g. 5..11 -> -3..+3
				q1 := uint8(((l + 3) % 7) + 5)
				bRaw[offset+2+l] = q0 | (q1 << 4)

				bFloats[j*k+b*32+l] = float32(int(q0)-8) * d
				bFloats[j*k+b*32+l+16] = float32(int(q1)-8) * d
			}
		}
	}

	b, err := tensor.NewTensor([]int{n, k}, tensor.DTypeQ4_0, bRaw)
	if err != nil {
		t.Fatalf("failed to create B: %v", err)
	}
	out, _ := tensor.NewAllocatedTensor([]int{m, n}, tensor.DTypeFP32)

	if err := MatMulTransposeB(a, b, out); err != nil {
		t.Fatalf("MatMulTransposeB Q4_0 failed: %v", err)
	}

	outData, _ := out.Float32Data()
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var exp float32
			for p := 0; p < k; p++ {
				exp += aData[i*k+p] * bFloats[j*k+p]
			}
			got := outData[i*n+j]
			if math.Abs(float64(got-exp)) > 1e-4 {
				t.Errorf("at [%d, %d]: expected %f, got %f", i, j, exp, got)
			}
		}
	}
}

func TestMatMulTransposeB_Parallel(t *testing.T) {
	// M=32 tokens, K=128 features, N=256 rows -> M*N = 8192 (> 4096 threshold)
	m, k, n := 32, 128, 256
	a, _ := tensor.NewAllocatedTensor([]int{m, k}, tensor.DTypeFP32)
	bFP32, _ := tensor.NewAllocatedTensor([]int{n, k}, tensor.DTypeFP32)
	bFP16, _ := tensor.NewAllocatedTensor([]int{n, k}, tensor.DTypeFP16)
	outFP32, _ := tensor.NewAllocatedTensor([]int{m, n}, tensor.DTypeFP32)
	outFP16, _ := tensor.NewAllocatedTensor([]int{m, n}, tensor.DTypeFP32)

	aData, _ := a.Float32Data()
	for i := range aData {
		aData[i] = float32((i % 7) - 3) * 0.1
	}

	bData, _ := bFP32.Float32Data()
	for i := range bData {
		val := float32((i % 5) - 2) * 0.1
		bData[i] = val
		binary.LittleEndian.PutUint16(bFP16.Data[i*2:i*2+2], tensor.FP32ToFP16(val))
	}

	if err := MatMulTransposeB(a, bFP32, outFP32); err != nil {
		t.Fatalf("MatMulTransposeB FP32 failed: %v", err)
	}
	if err := MatMulTransposeB(a, bFP16, outFP16); err != nil {
		t.Fatalf("MatMulTransposeB FP16 failed: %v", err)
	}

	out32, _ := outFP32.Float32Data()
	out16, _ := outFP16.Float32Data()

	for i := range out32 {
		diff := math.Abs(float64(out32[i] - out16[i]))
		if diff > 1e-2 {
			t.Fatalf("at %d: FP32=%f vs FP16=%f (diff=%f)", i, out32[i], out16[i], diff)
		}
	}
}

func BenchmarkMatMulTransposeB_FP16_PrefillShape(b *testing.B) {
	m, k, n := 697, 1024, 3584
	a, _ := tensor.NewAllocatedTensor([]int{m, k}, tensor.DTypeFP32)
	bFP16, _ := tensor.NewAllocatedTensor([]int{n, k}, tensor.DTypeFP16)
	out, _ := tensor.NewAllocatedTensor([]int{m, n}, tensor.DTypeFP32)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = MatMulTransposeB(a, bFP16, out)
	}
}

