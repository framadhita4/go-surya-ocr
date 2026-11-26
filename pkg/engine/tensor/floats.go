package tensor

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

var (
	ErrLengthMismatch = errors.New("tensor: destination slice length mismatch")
)

var fp16LUT [65536]float32

func init() {
	for i := 0; i < 65536; i++ {
		fp16LUT[i] = computeFP16ToFP32(uint16(i))
	}
}

// FP16ToFP32 converts an IEEE 754 half-precision (16-bit) float into a single-precision (32-bit) float via fast LUT.
func FP16ToFP32(h uint16) float32 {
	return fp16LUT[h]
}

func computeFP16ToFP32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h&0x7c00) >> 10
	mant := uint32(h & 0x03ff)

	var bits uint32
	switch {
	case exp == 0:
		if mant == 0 {
			// Zero (+0.0 or -0.0)
			bits = sign
		} else {
			// Subnormal number: normalize mantissa
			mantShift := mant
			expAdjust := int32(113) // 127 - 15 + 1
			for (mantShift & 0x0400) == 0 {
				mantShift <<= 1
				expAdjust--
			}
			mantShift &= 0x03ff // remove implicit leading 1
			bits = sign | (uint32(expAdjust) << 23) | (mantShift << 13)
		}
	case exp == 0x1f:
		if mant == 0 {
			// Infinity
			bits = sign | 0x7f800000
		} else {
			// NaN (preserve quiet bit and payload)
			bits = sign | 0x7f800000 | (mant << 13) | 0x00400000
		}
	default:
		// Normalized number: re-bias exponent (127 - 15 = 112)
		newExp := exp + 112
		bits = sign | (newExp << 23) | (mant << 13)
	}

	return math.Float32frombits(bits)
}

// FP32ToFP16 converts a single-precision (32-bit) float into an IEEE 754 half-precision (16-bit) float.
// Uses round-to-nearest-even.
func FP32ToFP16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := (bits >> 16) & 0x8000
	exp := int32((bits>>23)&0xff) - 127 + 15
	mant := bits & 0x007fffff

	if exp >= 31 {
		// Overflow or Infinity/NaN
		if (bits & 0x7f800000) == 0x7f800000 {
			if mant != 0 {
				// NaN
				return uint16(sign | 0x7e00 | ((mant >> 13) & 0x03ff) | 0x0200)
			}
			// Infinity
			return uint16(sign | 0x7c00)
		}
		// Clamp overflow to infinity
		return uint16(sign | 0x7c00)
	}

	if exp <= 0 {
		// Subnormal or Zero
		if exp < -10 {
			// Underflow to zero
			return uint16(sign)
		}
		// Make implicit leading bit explicit
		mant = mant | 0x00800000
		shift := uint32(14 - exp)
		roundBit := uint32(1) << (shift - 1)
		roundMask := (uint32(1) << shift) - 1

		subnormalMant := mant >> shift
		if (mant & roundBit) != 0 {
			if (mant&roundMask) != roundBit || (subnormalMant&1) != 0 {
				subnormalMant++
			}
		}
		return uint16(sign | subnormalMant)
	}

	// Normal numbers
	roundBit := uint32(1 << 12)
	roundMask := uint32(0x1fff)
	hMant := mant >> 13
	if (mant & roundBit) != 0 {
		if (mant&roundMask) != roundBit || (hMant&1) != 0 {
			hMant++
			if hMant >= 0x0400 {
				hMant = 0
				exp++
				if exp >= 31 {
					return uint16(sign | 0x7c00)
				}
			}
		}
	}

	return uint16(sign | (uint32(exp) << 10) | hMant)
}

// BF16ToFP32 converts a bfloat16 (Brain Floating Point) into a single-precision (32-bit) float.
func BF16ToFP32(u uint16) float32 {
	return math.Float32frombits(uint32(u) << 16)
}

// FP32ToBF16 converts a single-precision (32-bit) float into a bfloat16.
// Uses round-to-nearest-even with NaN preservation.
func FP32ToBF16(f float32) uint16 {
	bits := math.Float32bits(f)
	if math.IsNaN(float64(f)) {
		// Preserve quiet NaN bit
		return uint16((bits >> 16) | 0x0040)
	}
	// Round to nearest even: add 0x7fff + lsb
	rounding := uint32(0x7fff) + ((bits >> 16) & 1)
	return uint16((bits + rounding) >> 16)
}

// DequantizeFP16 converts a contiguous byte buffer of little-endian FP16 floats into a slice of float32s.
func DequantizeFP16(src []byte, dst []float32) error {
	if len(src)%2 != 0 {
		return errors.New("tensor: FP16 source buffer length must be even")
	}
	numElems := len(src) / 2
	if len(dst) < numElems {
		return fmt.Errorf("%w: dst has %d elements, need %d", ErrLengthMismatch, len(dst), numElems)
	}

	for i := 0; i < numElems; i++ {
		u := binary.LittleEndian.Uint16(src[i*2 : i*2+2])
		dst[i] = FP16ToFP32(u)
	}
	return nil
}

// DequantizeBF16 converts a contiguous byte buffer of little-endian BF16 floats into a slice of float32s.
func DequantizeBF16(src []byte, dst []float32) error {
	if len(src)%2 != 0 {
		return errors.New("tensor: BF16 source buffer length must be even")
	}
	numElems := len(src) / 2
	if len(dst) < numElems {
		return fmt.Errorf("%w: dst has %d elements, need %d", ErrLengthMismatch, len(dst), numElems)
	}

	for i := 0; i < numElems; i++ {
		u := binary.LittleEndian.Uint16(src[i*2 : i*2+2])
		dst[i] = BF16ToFP32(u)
	}
	return nil
}

