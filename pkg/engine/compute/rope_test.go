package compute

import (
	"math"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

func TestRoPEIdentityAtZero(t *testing.T) {
	cfg := DefaultRoPEConfig()
	x, _ := tensor.NewAllocatedTensor([]int{cfg.DimensionCount}, tensor.DTypeFP32)
	xFloats, _ := x.Float32Data()
	for i := range xFloats {
		xFloats[i] = float32(i + 1)
	}

	orig := make([]float32, len(xFloats))
	copy(orig, xFloats)

	// RoPE at pos = 0 should be identity: angle = 0, cos = 1, sin = 0
	err := RoPE(x, 0, cfg)
	if err != nil {
		t.Fatalf("RoPE failed: %v", err)
	}

	for i := range xFloats {
		if math.Abs(float64(xFloats[i]-orig[i])) > 1e-6 {
			t.Errorf("at %d: expected %f, got %f", i, orig[i], xFloats[i])
		}
	}
}

func TestRoPENormPreservation(t *testing.T) {
	cfg := DefaultRoPEConfig()
	x, _ := tensor.NewAllocatedTensor([]int{cfg.DimensionCount}, tensor.DTypeFP32)
	xFloats, _ := x.Float32Data()
	for i := range xFloats {
		xFloats[i] = float32(i + 1)
	}

	var normBefore float64
	for _, v := range xFloats {
		normBefore += float64(v * v)
	}

	// Apply RoPE at pos = 42
	err := RoPE(x, 42, cfg)
	if err != nil {
		t.Fatalf("RoPE failed: %v", err)
	}

	var normAfter float64
	for _, v := range xFloats {
		normAfter += float64(v * v)
	}

	if math.Abs(normBefore-normAfter) > 1e-3 {
		t.Errorf("RoPE did not preserve vector norm: before %f, after %f", normBefore, normAfter)
	}
}

func TestMROPEEquivalenceWith1D(t *testing.T) {
	cfg := DefaultRoPEConfig()

	// Create two identical tensors
	x1, _ := tensor.NewAllocatedTensor([]int{cfg.DimensionCount}, tensor.DTypeFP32)
	x2, _ := tensor.NewAllocatedTensor([]int{cfg.DimensionCount}, tensor.DTypeFP32)

	f1, _ := x1.Float32Data()
	f2, _ := x2.Float32Data()
	for i := range f1 {
		f1[i] = float32(i*2 + 1)
		f2[i] = float32(i*2 + 1)
	}

	pos := 17
	if err := RoPE(x1, pos, cfg); err != nil {
		t.Fatalf("RoPE failed: %v", err)
	}

	// When t == h == w == pos, MROPE must yield identical output to 1D RoPE
	if err := MROPE(x2, [3]int{pos, pos, pos}, cfg); err != nil {
		t.Fatalf("MROPE failed: %v", err)
	}

	for i := range f1 {
		if math.Abs(float64(f1[i]-f2[i])) > 1e-5 {
			t.Errorf("at %d: 1D RoPE %f != MROPE %f", i, f1[i], f2[i])
		}
	}
}

func TestMROPESpatialCoordinates(t *testing.T) {
	cfg := DefaultRoPEConfig()
	x1, _ := tensor.NewAllocatedTensor([]int{cfg.DimensionCount}, tensor.DTypeFP32)
	x2, _ := tensor.NewAllocatedTensor([]int{cfg.DimensionCount}, tensor.DTypeFP32)

	f1, _ := x1.Float32Data()
	f2, _ := x2.Float32Data()
	for i := range f1 {
		f1[i] = float32(i + 1)
		f2[i] = float32(i + 1)
	}

	// Token 1 at patch (t=0, h=1, w=2)
	_ = MROPE(x1, [3]int{0, 1, 2}, cfg)
	// Token 2 at patch (t=0, h=2, w=1)
	_ = MROPE(x2, [3]int{0, 2, 1}, cfg)

	// Since h and w are swapped, they must produce different embeddings!
	identical := true
	for i := range f1 {
		if math.Abs(float64(f1[i]-f2[i])) > 1e-4 {
			identical = false
			break
		}
	}
	if identical {
		t.Errorf("MROPE did not differentiate spatial coordinates (0,1,2) vs (0,2,1)")
	}
}

func TestMROPENumericalParityWithQwen2VL(t *testing.T) {
	// Qwen2-VL / Qwen3.5-VL M-RoPE specification with [11, 11, 10, 0] sections
	cfg := RoPEConfig{
		DimensionCount:    64,
		FreqBase:          10000000.0,
		DimensionSections: []int32{11, 11, 10, 0},
		Mode:              RoPEModeSplitHalf,
	}

	x, err := tensor.NewAllocatedTensor([]int{64}, tensor.DTypeFP32)
	if err != nil {
		t.Fatal(err)
	}
	data, _ := x.Float32Data()
	for i := range data {
		data[i] = float32(i)*0.1 - 3.2
	}

	// Make a copy for independent reference
	orig := make([]float32, 64)
	copy(orig, data)

	gridPos := [3]int{5, 12, 19}
	if err := MROPE(x, gridPos, cfg); err != nil {
		t.Fatalf("MROPE failed: %v", err)
	}

	// Reference calculation:
	// In Hugging Face / Qwen2.5-VL / Surya 2 (Qwen3.5-VL) interleaved M-RoPE:
	// dimension_sections = [11, 11, 10] pairs -> cuts at [22, 44, 64]
	// Dims 0..21: T (axis 0)
	// Dims 22..43: H (axis 1)
	// Dims 44..63: W (axis 2)
	thetas := make([]float32, 32)
	ComputeRoPEThetasSlice(64, cfg.FreqBase, thetas)

	refCos := make([]float32, 64)
	refSin := make([]float32, 64)
	for k := 0; k < 64; k++ {
		var pos float32
		if k < 22 {
			pos = float32(gridPos[0])
		} else if k < 44 {
			pos = float32(gridPos[1])
		} else {
			pos = float32(gridPos[2])
		}
		freqIdx := k % 32
		angle := float64(pos * thetas[freqIdx])
		refCos[k] = float32(math.Cos(angle))
		refSin[k] = float32(math.Sin(angle))
	}

	for j := 0; j < 32; j++ {
		x0 := orig[j]
		x1 := orig[j+32]

		c0 := refCos[j]
		s0 := refSin[j]
		c1 := refCos[j+32]
		s1 := refSin[j+32]

		expected0 := x0*c0 - x1*s0
		expected1 := x1*c1 + x0*s1

		if math.Abs(float64(data[j]-expected0)) > 1e-6 {
			t.Fatalf("Mismatch at %d: got %f, want %f", j, data[j], expected0)
		}
		if math.Abs(float64(data[j+32]-expected1)) > 1e-6 {
			t.Fatalf("Mismatch at %d: got %f, want %f", j+32, data[j+32], expected1)
		}
	}
}
