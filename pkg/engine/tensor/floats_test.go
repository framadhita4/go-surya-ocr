package tensor

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestFP16Conversion(t *testing.T) {
	cases := []struct {
		name     string
		rawFP16  uint16
		expected float32
		isInf    bool
		isNaN    bool
	}{
		{"Zero", 0x0000, 0.0, false, false},
		{"NegativeZero", 0x8000, float32(math.Copysign(0, -1)), false, false},
		{"One", 0x3C00, 1.0, false, false},
		{"NegativeOne", 0xBC00, -1.0, false, false},
		{"Two", 0x4000, 2.0, false, false},
		{"Half", 0x3800, 0.5, false, false},
		{"MaxFP16", 0x7BFF, 65504.0, false, false},
		{"MinPositiveNormal", 0x0400, 0.00006103515625, false, false}, // 2^-14
		{"MinPositiveSubnormal", 0x0001, 5.960464477539063e-8, false, false}, // 2^-24
		{"PositiveInfinity", 0x7C00, 0.0, true, false},
		{"NegativeInfinity", 0xFC00, 0.0, true, false},
		{"NaN", 0x7E00, 0.0, false, true},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := FP16ToFP32(c.rawFP16)
			if c.isNaN {
				if !math.IsNaN(float64(got)) {
					t.Errorf("expected NaN, got %f", got)
				}
				return
			}
			if c.isInf {
				if !math.IsInf(float64(got), 0) {
					t.Errorf("expected Inf, got %f", got)
				}
				return
			}
			if math.Float32bits(got) != math.Float32bits(c.expected) {
				t.Errorf("expected %f (bits 0x%08X), got %f (bits 0x%08X)",
					c.expected, math.Float32bits(c.expected), got, math.Float32bits(got))
			}
		})
	}
}

func TestFP32ToFP16Roundtrip(t *testing.T) {
	testValues := []float32{
		0.0, -0.0, 1.0, -1.0, 2.0, 0.5, 0.25, 1.5, 3.140625,
		100.0, -100.0, 65504.0, -65504.0,
	}

	for _, val := range testValues {
		h := FP32ToFP16(val)
		back := FP16ToFP32(h)
		if math.Float32bits(val) != math.Float32bits(back) {
			t.Errorf("roundtrip failed for %f: got %f (h=0x%04X)", val, back, h)
		}
	}
}

func TestBF16Conversion(t *testing.T) {
	testValues := []float32{0.0, 1.0, -1.0, 2.5, 100.0, 1e-4, 1e4}
	for _, val := range testValues {
		bf := FP32ToBF16(val)
		back := BF16ToFP32(bf)
		// BF16 has 7 bits of mantissa, relative error should be < 1%
		if val != 0.0 {
			diff := math.Abs(float64(val - back))
			rel := diff / math.Abs(float64(val))
			if rel > 0.01 {
				t.Errorf("BF16 error too high for %f: got %f (rel=%f)", val, back, rel)
			}
		} else if back != 0.0 {
			t.Errorf("expected 0, got %f", back)
		}
	}
}

func TestDequantizeFP16(t *testing.T) {
	raw := make([]byte, 8)
	// 4 FP16 values: [1.0 (0x3C00), 2.0 (0x4000), -1.0 (0xBC00), 0.5 (0x3800)]
	binary.LittleEndian.PutUint16(raw[0:2], 0x3C00)
	binary.LittleEndian.PutUint16(raw[2:4], 0x4000)
	binary.LittleEndian.PutUint16(raw[4:6], 0xBC00)
	binary.LittleEndian.PutUint16(raw[6:8], 0x3800)

	dst := make([]float32, 4)
	err := DequantizeFP16(raw, dst)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	expected := []float32{1.0, 2.0, -1.0, 0.5}
	for i := range expected {
		if dst[i] != expected[i] {
			t.Errorf("at index %d: expected %f, got %f", i, expected[i], dst[i])
		}
	}
}

