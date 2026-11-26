package compute

import (
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
	"math"
	"testing"
)

func TestSiLU(t *testing.T) {
	x, _ := tensor.NewAllocatedTensor([]int{5}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{5}, tensor.DTypeFP32)
	xFloats, _ := x.Float32Data()

	xFloats[0] = 0.0
	xFloats[1] = 1.0
	xFloats[2] = -1.0
	xFloats[3] = 100.0  // large positive
	xFloats[4] = -100.0 // large negative

	if err := SiLU(x, out); err != nil {
		t.Fatalf("SiLU failed: %v", err)
	}

	outFloats, _ := out.Float32Data()
	// SiLU(0) = 0 * 0.5 = 0
	if outFloats[0] != 0.0 {
		t.Errorf("SiLU(0) expected 0.0, got %f", outFloats[0])
	}
	// SiLU(1) = 1 / (1 + e^-1) = 1 / (1 + 0.367879) = ~0.7310586
	exp1 := float32(1.0 / (1.0 + math.Exp(-1.0)))
	if math.Abs(float64(outFloats[1]-exp1)) > 1e-5 {
		t.Errorf("SiLU(1) expected %f, got %f", exp1, outFloats[1])
	}
	// SiLU(100) -> 100
	if outFloats[3] != 100.0 {
		t.Errorf("SiLU(100) expected 100.0, got %f", outFloats[3])
	}
	// SiLU(-100) -> 0
	if outFloats[4] != 0.0 {
		t.Errorf("SiLU(-100) expected 0.0, got %f", outFloats[4])
	}

	// In-place
	if err := SiLUInPlace(x); err != nil {
		t.Fatalf("SiLUInPlace failed: %v", err)
	}
	if xFloats[0] != 0.0 || math.Abs(float64(xFloats[1]-exp1)) > 1e-5 {
		t.Errorf("SiLU in-place values mismatch")
	}
}

func TestGELU(t *testing.T) {
	x, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)
	xFloats, _ := x.Float32Data()

	xFloats[0] = 0.0
	xFloats[1] = 1.0
	xFloats[2] = -1.0
	xFloats[3] = 2.0

	if err := GELU(x, out); err != nil {
		t.Fatalf("GELU failed: %v", err)
	}

	outFloats, _ := out.Float32Data()
	// GELU(0) = 0
	if outFloats[0] != 0.0 {
		t.Errorf("GELU(0) expected 0.0, got %f", outFloats[0])
	}
	// Standard GELU(1.0) approx 0.8413
	if math.Abs(float64(outFloats[1]-0.8413)) > 1e-3 {
		t.Errorf("GELU(1) expected ~0.8413, got %f", outFloats[1])
	}
	// GELU(-1.0) approx -0.1587
	if math.Abs(float64(outFloats[2]-(-0.1587))) > 1e-3 {
		t.Errorf("GELU(-1) expected ~-0.1587, got %f", outFloats[2])
	}

	// Exact GELU comparison
	outExact, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)
	if err := GELUExact(x, outExact); err != nil {
		t.Fatalf("GELUExact failed: %v", err)
	}
	outExactFloats, _ := outExact.Float32Data()
	for i := range outFloats {
		// Tanh approximation and exact erf should differ by less than 0.001
		if math.Abs(float64(outFloats[i]-outExactFloats[i])) > 1e-3 {
			t.Errorf("at %d: tanh %f vs erf %f differ too much", i, outFloats[i], outExactFloats[i])
		}
	}
}

func TestSoftmax(t *testing.T) {
	// 2D tensor: [2, 3]
	x, _ := tensor.NewAllocatedTensor([]int{2, 3}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{2, 3}, tensor.DTypeFP32)
	xFloats, _ := x.Float32Data()

	// Row 0: [1.0, 2.0, 3.0]
	xFloats[0] = 1.0
	xFloats[1] = 2.0
	xFloats[2] = 3.0
	// Row 1: Huge numbers to test numerical stability without overflow: [1000.0, 1001.0, 1002.0]
	xFloats[3] = 1000.0
	xFloats[4] = 1001.0
	xFloats[5] = 1002.0

	if err := Softmax(x, out, -1); err != nil {
		t.Fatalf("Softmax failed: %v", err)
	}

	outFloats, _ := out.Float32Data()

	// Check row sums are equal to 1.0
	sum0 := outFloats[0] + outFloats[1] + outFloats[2]
	if math.Abs(float64(sum0-1.0)) > 1e-5 {
		t.Errorf("row 0 sum expected 1.0, got %f", sum0)
	}

	sum1 := outFloats[3] + outFloats[4] + outFloats[5]
	if math.Abs(float64(sum1-1.0)) > 1e-5 {
		t.Errorf("row 1 sum expected 1.0, got %f", sum1)
	}

	// Since row 1 is shifted by 1000, the softmax outputs for row 0 and row 1 should be identical!
	for i := 0; i < 3; i++ {
		if math.Abs(float64(outFloats[i]-outFloats[3+i])) > 1e-5 {
			t.Errorf("shift invariance failed at %d: row0=%f, row1=%f", i, outFloats[i], outFloats[3+i])
		}
	}

	// In-place
	if err := SoftmaxInPlace(x, -1); err != nil {
		t.Fatalf("SoftmaxInPlace failed: %v", err)
	}
	for i := 0; i < 6; i++ {
		if math.Abs(float64(xFloats[i]-outFloats[i])) > 1e-5 {
			t.Errorf("in-place mismatch at %d: got %f, expected %f", i, xFloats[i], outFloats[i])
		}
	}
}

