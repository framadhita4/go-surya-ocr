package compute

import (
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
	"math"
	"testing"
)

func TestAdd(t *testing.T) {
	// 1. Identical shapes
	a, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)
	b, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)

	aFloats, _ := a.Float32Data()
	bFloats, _ := b.Float32Data()
	for i := 0; i < 4; i++ {
		aFloats[i] = float32(i + 1)
		bFloats[i] = 10.0
	}

	if err := Add(a, b, out); err != nil {
		t.Fatalf("Add failed: %v", err)
	}

	outFloats, _ := out.Float32Data()
	expected := []float32{11.0, 12.0, 13.0, 14.0}
	for i, exp := range expected {
		if outFloats[i] != exp {
			t.Errorf("at %d: expected %f, got %f", i, exp, outFloats[i])
		}
	}

	// 2. In-place addition
	if err := AddInPlace(a, b); err != nil {
		t.Fatalf("AddInPlace failed: %v", err)
	}
	for i, exp := range expected {
		if aFloats[i] != exp {
			t.Errorf("in-place at %d: expected %f, got %f", i, exp, aFloats[i])
		}
	}

	// 3. Row broadcast [2, 3] + [3]
	mat, _ := tensor.NewAllocatedTensor([]int{2, 3}, tensor.DTypeFP32)
	row, _ := tensor.NewAllocatedTensor([]int{3}, tensor.DTypeFP32)
	matOut, _ := tensor.NewAllocatedTensor([]int{2, 3}, tensor.DTypeFP32)

	mFloats, _ := mat.Float32Data()
	rFloats, _ := row.Float32Data()
	for i := range mFloats {
		mFloats[i] = float32(i)
	}
	rFloats[0] = 100.0
	rFloats[1] = 200.0
	rFloats[2] = 300.0

	if err := Add(mat, row, matOut); err != nil {
		t.Fatalf("row broadcast Add failed: %v", err)
	}

	matOutFloats, _ := matOut.Float32Data()
	// Row 0: 0+100=100, 1+200=201, 2+300=302
	// Row 1: 3+100=103, 4+200=204, 5+300=305
	expectedMat := []float32{100, 201, 302, 103, 204, 305}
	for i, exp := range expectedMat {
		if matOutFloats[i] != exp {
			t.Errorf("broadcast at %d: expected %f, got %f", i, exp, matOutFloats[i])
		}
	}

	// 4. Scalar broadcast [4] + [1]
	scalar, _ := tensor.NewAllocatedTensor([]int{1}, tensor.DTypeFP32)
	sFloats, _ := scalar.Float32Data()
	sFloats[0] = 5.0
	if err := Add(b, scalar, out); err != nil {
		t.Fatalf("scalar broadcast Add failed: %v", err)
	}
	for i := 0; i < 4; i++ {
		if outFloats[i] != 15.0 {
			t.Errorf("scalar add at %d: expected 15.0, got %f", i, outFloats[i])
		}
	}
}

func TestMul(t *testing.T) {
	a, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)
	b, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)

	aFloats, _ := a.Float32Data()
	bFloats, _ := b.Float32Data()
	for i := 0; i < 4; i++ {
		aFloats[i] = float32(i + 1)
		bFloats[i] = 2.0
	}

	if err := Mul(a, b, out); err != nil {
		t.Fatalf("Mul failed: %v", err)
	}
	outFloats, _ := out.Float32Data()
	expected := []float32{2.0, 4.0, 6.0, 8.0}
	for i, exp := range expected {
		if outFloats[i] != exp {
			t.Errorf("at %d: expected %f, got %f", i, exp, outFloats[i])
		}
	}
}

func TestScale(t *testing.T) {
	a, _ := tensor.NewAllocatedTensor([]int{9}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{9}, tensor.DTypeFP32)
	aFloats, _ := a.Float32Data()
	for i := range aFloats {
		aFloats[i] = float32(i + 1)
	}

	if err := Scale(a, 0.5, out); err != nil {
		t.Fatalf("Scale failed: %v", err)
	}
	outFloats, _ := out.Float32Data()
	for i := range outFloats {
		exp := float32(i+1) * 0.5
		if math.Abs(float64(outFloats[i]-exp)) > 1e-6 {
			t.Errorf("at %d: expected %f, got %f", i, exp, outFloats[i])
		}
	}

	// In-place
	if err := ScaleInPlace(a, 2.0); err != nil {
		t.Fatalf("ScaleInPlace failed: %v", err)
	}
	for i := range aFloats {
		exp := float32(i+1) * 2.0
		if math.Abs(float64(aFloats[i]-exp)) > 1e-6 {
			t.Errorf("in-place at %d: expected %f, got %f", i, exp, aFloats[i])
		}
	}
}

