package compute

import (
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
	"math"
	"testing"
)

func TestRMSNorm(t *testing.T) {
	// Vector: [1.0, 2.0, 3.0, 4.0]
	// mean(x^2) = (1 + 4 + 9 + 16)/4 = 30/4 = 7.5
	// rms = sqrt(7.5 + 0) = 2.7386127875
	// weight: [1.0, 1.0, 1.0, 1.0]
	// out: [1/rms, 2/rms, 3/rms, 4/rms]
	x, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)
	w, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)

	xFloats, _ := x.Float32Data()
	wFloats, _ := w.Float32Data()
	xFloats[0] = 1.0
	xFloats[1] = 2.0
	xFloats[2] = 3.0
	xFloats[3] = 4.0
	wFloats[0] = 1.0
	wFloats[1] = 1.0
	wFloats[2] = 1.0
	wFloats[3] = 1.0

	err := RMSNorm(x, w, 1e-6, out)
	if err != nil {
		t.Fatalf("RMSNorm failed: %v", err)
	}

	rms := float32(math.Sqrt(7.5 + 1e-6))
	outFloats, _ := out.Float32Data()
	for i := 0; i < 4; i++ {
		exp := xFloats[i] / rms
		if math.Abs(float64(outFloats[i]-exp)) > 1e-5 {
			t.Errorf("at %d: expected %f, got %f", i, exp, outFloats[i])
		}
	}

	// Test multi-dimensional x: [2, 4]
	x2D, _ := tensor.NewAllocatedTensor([]int{2, 4}, tensor.DTypeFP32)
	out2D, _ := tensor.NewAllocatedTensor([]int{2, 4}, tensor.DTypeFP32)
	x2DFloats, _ := x2D.Float32Data()
	// Row 0
	copy(x2DFloats[0:4], xFloats)
	// Row 1
	x2DFloats[4] = 2.0
	x2DFloats[5] = 4.0
	x2DFloats[6] = 6.0
	x2DFloats[7] = 8.0

	err = RMSNorm(x2D, w, 1e-6, out2D)
	if err != nil {
		t.Fatalf("RMSNorm 2D failed: %v", err)
	}
	out2DFloats, _ := out2D.Float32Data()
	// Row 0 should match earlier result
	for i := 0; i < 4; i++ {
		exp := xFloats[i] / rms
		if math.Abs(float64(out2DFloats[i]-exp)) > 1e-5 {
			t.Errorf("2D row 0 at %d: expected %f, got %f", i, exp, out2DFloats[i])
		}
	}
	// Row 1 has elements 2x of row 0, so mean(x^2) is 4x, rms is 2x, normalized output is IDENTICAL!
	for i := 0; i < 4; i++ {
		exp := xFloats[i] / rms
		if math.Abs(float64(out2DFloats[4+i]-exp)) > 1e-5 {
			t.Errorf("2D row 1 at %d: expected %f, got %f", i, exp, out2DFloats[4+i])
		}
	}

	// Test in-place
	err = RMSNormInPlace(x, w, 1e-6)
	if err != nil {
		t.Fatalf("RMSNormInPlace failed: %v", err)
	}
	for i := 0; i < 4; i++ {
		exp := (float32(i + 1)) / rms
		if math.Abs(float64(xFloats[i]-exp)) > 1e-5 {
			t.Errorf("in-place at %d: expected %f, got %f", i, exp, xFloats[i])
		}
	}
}

func TestLayerNorm(t *testing.T) {
	// Vector: [2.0, 4.0, 6.0, 8.0]
	// mean = 5.0
	// var = ((2-5)^2 + (4-5)^2 + (6-5)^2 + (8-5)^2)/4 = (9 + 1 + 1 + 9)/4 = 5.0
	// std = sqrt(5.0)
	x, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)
	w, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)
	b, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)

	xFloats, _ := x.Float32Data()
	wFloats, _ := w.Float32Data()
	bFloats, _ := b.Float32Data()
	xFloats[0] = 2.0
	xFloats[1] = 4.0
	xFloats[2] = 6.0
	xFloats[3] = 8.0
	for i := 0; i < 4; i++ {
		wFloats[i] = 2.0 // scale by 2
		bFloats[i] = 1.0 // shift by 1
	}

	err := LayerNorm(x, w, b, 1e-6, out)
	if err != nil {
		t.Fatalf("LayerNorm failed: %v", err)
	}

	outFloats, _ := out.Float32Data()
	std := float32(math.Sqrt(5.0 + 1e-6))
	for i := 0; i < 4; i++ {
		exp := ((xFloats[i] - 5.0) / std) * 2.0 + 1.0
		if math.Abs(float64(outFloats[i]-exp)) > 1e-5 {
			t.Errorf("at %d: expected %f, got %f", i, exp, outFloats[i])
		}
	}
}

