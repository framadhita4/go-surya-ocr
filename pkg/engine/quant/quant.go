package quant

import (
	"encoding/binary"
	"errors"
	"fmt"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

var (
	ErrInvalidQuantBuffer = errors.New("quant: invalid quantized buffer length")
	ErrUnsupportedQuant   = errors.New("quant: unsupported quantization format")
)

// DequantizeQ4_0 dequantizes standard 4-bit quantized GGML blocks into 32-bit floats.
// Each block encodes 32 elements in 18 bytes (2 bytes FP16 scale + 16 bytes packed 4-bit quants).
func DequantizeQ4_0(src []byte, dst []float32) error {
	const blockSize = 32
	const blockBytes = 18

	if len(src)%blockBytes != 0 {
		return fmt.Errorf("%w: source len %d not multiple of %d", ErrInvalidQuantBuffer, len(src), blockBytes)
	}

	numBlocks := len(src) / blockBytes
	numElements := numBlocks * blockSize
	if len(dst) < numElements {
		return fmt.Errorf("%w: dst has %d elements, need %d", tensor.ErrLengthMismatch, len(dst), numElements)
	}

	for b := 0; b < numBlocks; b++ {
		offset := b * blockBytes
		dRaw := binary.LittleEndian.Uint16(src[offset : offset+2])
		d := tensor.FP16ToFP32(dRaw)

		qs := src[offset+2 : offset+blockBytes]
		dstOffset := b * blockSize

		for j := 0; j < 16; j++ {
			q0 := int(qs[j]&0x0F) - 8
			q1 := int(qs[j]>>4) - 8
			dst[dstOffset+j] = float32(q0) * d
			dst[dstOffset+j+16] = float32(q1) * d
		}
	}

	return nil
}

// DequantizeQ8_0 dequantizes standard 8-bit quantized GGML blocks into 32-bit floats.
// Each block encodes 32 elements in 34 bytes (2 bytes FP16 scale + 32 bytes int8 quants).
func DequantizeQ8_0(src []byte, dst []float32) error {
	const blockSize = 32
	const blockBytes = 34

	if len(src)%blockBytes != 0 {
		return fmt.Errorf("%w: source len %d not multiple of %d", ErrInvalidQuantBuffer, len(src), blockBytes)
	}

	numBlocks := len(src) / blockBytes
	numElements := numBlocks * blockSize
	if len(dst) < numElements {
		return fmt.Errorf("%w: dst has %d elements, need %d", tensor.ErrLengthMismatch, len(dst), numElements)
	}

	for b := 0; b < numBlocks; b++ {
		offset := b * blockBytes
		dRaw := binary.LittleEndian.Uint16(src[offset : offset+2])
		d := tensor.FP16ToFP32(dRaw)

		qs := src[offset+2 : offset+blockBytes]
		dstOffset := b * blockSize

		// Unroll 8 elements per iteration for fast dequantization
		for j := 0; j < 32; j += 8 {
			dst[dstOffset+j+0] = d * float32(int8(qs[j+0]))
			dst[dstOffset+j+1] = d * float32(int8(qs[j+1]))
			dst[dstOffset+j+2] = d * float32(int8(qs[j+2]))
			dst[dstOffset+j+3] = d * float32(int8(qs[j+3]))
			dst[dstOffset+j+4] = d * float32(int8(qs[j+4]))
			dst[dstOffset+j+5] = d * float32(int8(qs[j+5]))
			dst[dstOffset+j+6] = d * float32(int8(qs[j+6]))
			dst[dstOffset+j+7] = d * float32(int8(qs[j+7]))
		}
	}

	return nil
}

// getScaleMinK4 extracts 6-bit scale and min factors from the packed 12-byte scales array in Q4_K.
func getScaleMinK4(j int, q []byte) (sc uint8, m uint8) {
	if j < 4 {
		sc = q[j] & 63
		m = q[j+4] & 63
	} else {
		sc = (q[j+4] & 0x0F) | ((q[j-4] >> 6) << 4)
		m = (q[j+4] >> 4) | ((q[j] >> 6) << 4)
	}
	return sc, m
}

// DequantizeQ4_K dequantizes 4-bit k-quant GGML blocks into 32-bit floats.
// Each block encodes 256 elements in 144 bytes:
// - d (2 bytes FP16)
// - dmin (2 bytes FP16)
// - scales (12 bytes, encoding 8 6-bit scales and mins)
// - qs (128 bytes, 256 4-bit elements)
func DequantizeQ4_K(src []byte, dst []float32) error {
	const blockSize = 256
	const blockBytes = 144

	if len(src)%blockBytes != 0 {
		return fmt.Errorf("%w: source len %d not multiple of %d", ErrInvalidQuantBuffer, len(src), blockBytes)
	}

	numBlocks := len(src) / blockBytes
	numElements := numBlocks * blockSize
	if len(dst) < numElements {
		return fmt.Errorf("%w: dst has %d elements, need %d", tensor.ErrLengthMismatch, len(dst), numElements)
	}

	for b := 0; b < numBlocks; b++ {
		offset := b * blockBytes
		d := tensor.FP16ToFP32(binary.LittleEndian.Uint16(src[offset : offset+2]))
		dmin := tensor.FP16ToFP32(binary.LittleEndian.Uint16(src[offset+2 : offset+4]))

		scales := src[offset+4 : offset+16]
		qs := src[offset+16 : offset+144]
		dstBase := b * blockSize

		// 8 sub-blocks of 32 elements = 4 pairs of 64 elements
		for chunk := 0; chunk < 4; chunk++ {
			// Sub-block 2*chunk
			sc0, m0 := getScaleMinK4(2*chunk, scales)
			d0 := d * float32(sc0)
			min0 := dmin * float32(m0)

			// Sub-block 2*chunk + 1
			sc1, m1 := getScaleMinK4(2*chunk+1, scales)
			d1 := d * float32(sc1)
			min1 := dmin * float32(m1)

			qsChunk := qs[chunk*32 : (chunk+1)*32]
			outChunk := dstBase + chunk*64

			for l := 0; l < 32; l++ {
				bVal := qsChunk[l]
				q0 := bVal & 0x0F
				q1 := bVal >> 4

				dst[outChunk+l] = d0*float32(q0) - min0
				dst[outChunk+32+l] = d1*float32(q1) - min1
			}
		}
	}

	return nil
}

// DequantizeQ6_K dequantizes 6-bit k-quant GGML blocks into 32-bit floats.
// Each block encodes 256 elements in 210 bytes:
// - ql (128 bytes, low 4 bits)
// - qh (64 bytes, high 2 bits)
// - scales (16 bytes int8 scales)
// - d (2 bytes FP16 super-scale factor)
func DequantizeQ6_K(src []byte, dst []float32) error {
	const blockSize = 256
	const blockBytes = 210

	if len(src)%blockBytes != 0 {
		return fmt.Errorf("%w: source len %d not multiple of %d", ErrInvalidQuantBuffer, len(src), blockBytes)
	}

	numBlocks := len(src) / blockBytes
	numElements := numBlocks * blockSize
	if len(dst) < numElements {
		return fmt.Errorf("%w: dst has %d elements, need %d", tensor.ErrLengthMismatch, len(dst), numElements)
	}

	for b := 0; b < numBlocks; b++ {
		offset := b * blockBytes
		ql := src[offset : offset+128]
		qh := src[offset+128 : offset+192]
		scBytes := src[offset+192 : offset+208]
		d := tensor.FP16ToFP32(binary.LittleEndian.Uint16(src[offset+208 : offset+210]))

		dstBase := b * blockSize

		// Each block is divided into two 128-element halves
		for half := 0; half < 2; half++ {
			qlHalf := ql[half*64 : (half+1)*64]
			qhHalf := qh[half*32 : (half+1)*32]
			scHalf := scBytes[half*8 : (half+1)*8]
			yOffset := dstBase + half*128

			for l := 0; l < 32; l++ {
				is := l / 16

				q1 := int8((qlHalf[l+0]&0xF)|(((qhHalf[l]>>0)&3)<<4)) - 32
				q2 := int8((qlHalf[l+32]&0xF)|(((qhHalf[l]>>2)&3)<<4)) - 32
				q3 := int8((qlHalf[l+0]>>4)|(((qhHalf[l]>>4)&3)<<4)) - 32
				q4 := int8((qlHalf[l+32]>>4)|(((qhHalf[l]>>6)&3)<<4)) - 32

				dst[yOffset+l+0] = d * float32(int8(scHalf[is+0])) * float32(q1)
				dst[yOffset+l+32] = d * float32(int8(scHalf[is+2])) * float32(q2)
				dst[yOffset+l+64] = d * float32(int8(scHalf[is+4])) * float32(q3)
				dst[yOffset+l+96] = d * float32(int8(scHalf[is+6])) * float32(q4)
			}
		}
	}

	return nil
}

// DequantizeTensor dequantizes an entire tensor of any supported dtype into a contiguous FP32 tensor.
func DequantizeTensor(src *tensor.Tensor, dst *tensor.Tensor) error {
	if src == nil || dst == nil {
		return errors.New("quant: nil tensor passed to DequantizeTensor")
	}
	if dst.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: destination tensor must be FP32, got %s", tensor.ErrTypeMismatch, dst.DType)
	}
	if src.NumElements() != dst.NumElements() {
		return fmt.Errorf("%w: element count mismatch (%d != %d)",
			tensor.ErrDimensionMismatch, src.NumElements(), dst.NumElements())
	}

	dstFloats, err := dst.Float32Data()
	if err != nil {
		return err
	}

	switch src.DType {
	case tensor.DTypeFP32:
		srcFloats, err := src.Float32Data()
		if err != nil {
			return err
		}
		copy(dstFloats, srcFloats)
		return nil

	case tensor.DTypeFP16:
		return tensor.DequantizeFP16(src.Data, dstFloats)

	case tensor.DTypeBF16:
		return tensor.DequantizeBF16(src.Data, dstFloats)

	case tensor.DTypeQ8_0:
		return DequantizeQ8_0(src.Data, dstFloats)

	case tensor.DTypeQ4_0:
		return DequantizeQ4_0(src.Data, dstFloats)

	case tensor.DTypeQ4_K:
		return DequantizeQ4_K(src.Data, dstFloats)

	case tensor.DTypeQ6_K:
		return DequantizeQ6_K(src.Data, dstFloats)

	default:
		return fmt.Errorf("%w: %s", ErrUnsupportedQuant, src.DType)
	}
}
