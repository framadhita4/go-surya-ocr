package compute

import (
	"encoding/binary"
	"errors"
	"fmt"

	"github.com/framadhita/go-surya-ocr/pkg/engine/pool"
	"github.com/framadhita/go-surya-ocr/pkg/engine/simd"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

// parallelFor chunks range [0, n) across worker goroutines via the shared persistent worker pool.
func parallelFor(n, minPerWorker int, fn func(start, end int)) {
	pool.ParallelFor(n, minPerWorker, fn)
}

// MatMulVecFP32 computes matrix-vector multiplication y = W * x for FP32 tensors:
// W is [M, K], x is [K] (or [1, K]), and out is [M] (or [1, M]).
// Uses 4x independent accumulators to break CPU instruction dependency chains.
func MatMulVecFP32(w, x, out *tensor.Tensor) error {
	if w == nil || x == nil || out == nil {
		return errors.New("tensor: nil tensor passed to MatMulVecFP32")
	}
	if w.DType != tensor.DTypeFP32 || x.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: MatMulVecFP32 requires FP32", tensor.ErrTypeMismatch)
	}

	wShape := w.Shape
	if len(wShape) != 2 {
		return fmt.Errorf("%w: weight matrix must be 2D, got shape %v", tensor.ErrInvalidShape, wShape)
	}
	m, k := wShape[0], wShape[1]

	if x.NumElements() != k {
		return fmt.Errorf("%w: vector x length (%d) must match matrix cols (%d)",
			tensor.ErrDimensionMismatch, x.NumElements(), k)
	}
	if out.NumElements() != m {
		return fmt.Errorf("%w: out vector length (%d) must match matrix rows (%d)",
			tensor.ErrDimensionMismatch, out.NumElements(), m)
	}

	wData, err := w.Float32Data()
	if err != nil {
		return err
	}
	xData, err := x.Float32Data()
	if err != nil {
		return err
	}
	outData, err := out.Float32Data()
	if err != nil {
		return err
	}

	if m <= 1024 {
		for i := 0; i < m; i++ {
			row := wData[i*k : (i+1)*k]
			outData[i] = simd.DotProductFP32(row, xData)
		}
		return nil
	}

	parallelFor(m, 512, func(startRow, endRow int) {
		for i := startRow; i < endRow; i++ {
			row := wData[i*k : (i+1)*k]
			outData[i] = simd.DotProductFP32(row, xData)
		}
	})

	return nil
}

// MatMulVecFP16 computes matrix-vector multiplication y = W * x where W is FP16 and x, out are FP32.
// Performs on-the-fly conversion of weight elements without allocating temporary memory.
func MatMulVecFP16(w, x, out *tensor.Tensor) error {
	if w == nil || x == nil || out == nil {
		return errors.New("tensor: nil tensor passed to MatMulVecFP16")
	}
	if w.DType != tensor.DTypeFP16 || x.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: MatMulVecFP16 requires FP16 for W and FP32 for x, out", tensor.ErrTypeMismatch)
	}

	wShape := w.Shape
	if len(wShape) != 2 {
		return fmt.Errorf("%w: weight matrix must be 2D, got shape %v", tensor.ErrInvalidShape, wShape)
	}
	m, k := wShape[0], wShape[1]

	if x.NumElements() != k {
		return fmt.Errorf("%w: vector x length (%d) must match matrix cols (%d)",
			tensor.ErrDimensionMismatch, x.NumElements(), k)
	}
	if out.NumElements() != m {
		return fmt.Errorf("%w: out vector length (%d) must match matrix rows (%d)",
			tensor.ErrDimensionMismatch, out.NumElements(), m)
	}

	wRaw := w.Data
	xData, err := x.Float32Data()
	if err != nil {
		return err
	}
	outData, err := out.Float32Data()
	if err != nil {
		return err
	}

	rowBytes := k * 2
	if m <= 1024 {
		if simd.UseF16C && k%8 == 0 {
			for i := 0; i < m; i++ {
				rowRaw := wRaw[i*rowBytes : (i+1)*rowBytes]
				outData[i] = simd.DotProductFP16(rowRaw, xData)
			}
			return nil
		}
		for i := 0; i < m; i++ {
			rowRaw := wRaw[i*rowBytes : (i+1)*rowBytes]
			var s0, s1, s2, s3, s4, s5, s6, s7 float32
			j := 0
			for ; j <= k-8; j += 8 {
				w0 := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[(j+0)*2 : (j+0)*2+2]))
				w1 := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[(j+1)*2 : (j+1)*2+2]))
				w2 := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[(j+2)*2 : (j+2)*2+2]))
				w3 := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[(j+3)*2 : (j+3)*2+2]))
				w4 := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[(j+4)*2 : (j+4)*2+2]))
				w5 := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[(j+5)*2 : (j+5)*2+2]))
				w6 := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[(j+6)*2 : (j+6)*2+2]))
				w7 := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[(j+7)*2 : (j+7)*2+2]))

				s0 += w0 * xData[j+0]
				s1 += w1 * xData[j+1]
				s2 += w2 * xData[j+2]
				s3 += w3 * xData[j+3]
				s4 += w4 * xData[j+4]
				s5 += w5 * xData[j+5]
				s6 += w6 * xData[j+6]
				s7 += w7 * xData[j+7]
			}
			sum := (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7)
			for ; j < k; j++ {
				wVal := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[j*2 : j*2+2]))
				sum += wVal * xData[j]
			}
			outData[i] = sum
		}
		return nil
	}

	parallelFor(m, 512, func(startRow, endRow int) {
		if simd.UseF16C && k%8 == 0 {
			for i := startRow; i < endRow; i++ {
				rowRaw := wRaw[i*rowBytes : (i+1)*rowBytes]
				outData[i] = simd.DotProductFP16(rowRaw, xData)
			}
			return
		}

		for i := startRow; i < endRow; i++ {
			rowRaw := wRaw[i*rowBytes : (i+1)*rowBytes]
			var s0, s1, s2, s3, s4, s5, s6, s7 float32
			j := 0
			for ; j <= k-8; j += 8 {
				w0 := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[(j+0)*2 : (j+0)*2+2]))
				w1 := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[(j+1)*2 : (j+1)*2+2]))
				w2 := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[(j+2)*2 : (j+2)*2+2]))
				w3 := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[(j+3)*2 : (j+3)*2+2]))
				w4 := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[(j+4)*2 : (j+4)*2+2]))
				w5 := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[(j+5)*2 : (j+5)*2+2]))
				w6 := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[(j+6)*2 : (j+6)*2+2]))
				w7 := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[(j+7)*2 : (j+7)*2+2]))

				s0 += w0 * xData[j+0]
				s1 += w1 * xData[j+1]
				s2 += w2 * xData[j+2]
				s3 += w3 * xData[j+3]
				s4 += w4 * xData[j+4]
				s5 += w5 * xData[j+5]
				s6 += w6 * xData[j+6]
				s7 += w7 * xData[j+7]
			}
			sum := (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7)
			for ; j < k; j++ {
				wVal := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowRaw[j*2 : j*2+2]))
				sum += wVal * xData[j]
			}
			outData[i] = sum
		}
	})

	return nil
}

// MatMulVecBF16 computes matrix-vector multiplication y = W * x where W is BF16 and x, out are FP32.
func MatMulVecBF16(w, x, out *tensor.Tensor) error {
	if w == nil || x == nil || out == nil {
		return errors.New("tensor: nil tensor passed to MatMulVecBF16")
	}
	if w.DType != tensor.DTypeBF16 || x.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: MatMulVecBF16 requires BF16 for W and FP32 for x, out", tensor.ErrTypeMismatch)
	}

	wShape := w.Shape
	if len(wShape) != 2 {
		return fmt.Errorf("%w: weight matrix must be 2D, got shape %v", tensor.ErrInvalidShape, wShape)
	}
	m, k := wShape[0], wShape[1]

	if x.NumElements() != k {
		return fmt.Errorf("%w: vector x length (%d) must match matrix cols (%d)",
			tensor.ErrDimensionMismatch, x.NumElements(), k)
	}
	if out.NumElements() != m {
		return fmt.Errorf("%w: out vector length (%d) must match matrix rows (%d)",
			tensor.ErrDimensionMismatch, out.NumElements(), m)
	}

	wRaw := w.Data
	xData, err := x.Float32Data()
	if err != nil {
		return err
	}
	outData, err := out.Float32Data()
	if err != nil {
		return err
	}

	rowBytes := k * 2
	parallelFor(m, 64, func(startRow, endRow int) {
		for i := startRow; i < endRow; i++ {
			rowRaw := wRaw[i*rowBytes : (i+1)*rowBytes]
			var sum float32
			for j := 0; j < k; j++ {
				wVal := tensor.BF16ToFP32(binary.LittleEndian.Uint16(rowRaw[j*2 : j*2+2]))
				sum += wVal * xData[j]
			}
			outData[i] = sum
		}
	})

	return nil
}

// MatMulVecQ8_0 computes matrix-vector multiplication y = W * x for Q8_0 weights with fused dot product.
func MatMulVecQ8_0(w, x, out *tensor.Tensor) error {
	if w == nil || x == nil || out == nil {
		return errors.New("tensor: nil tensor passed to MatMulVecQ8_0")
	}
	if w.DType != tensor.DTypeQ8_0 || x.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: MatMulVecQ8_0 requires Q8_0 for W and FP32 for x, out", tensor.ErrTypeMismatch)
	}

	wShape := w.Shape
	if len(wShape) != 2 {
		return fmt.Errorf("%w: weight matrix must be 2D, got shape %v", tensor.ErrInvalidShape, wShape)
	}
	m, k := wShape[0], wShape[1]

	if k%32 != 0 {
		return fmt.Errorf("tensor: matrix cols %d must be multiple of 32 for Q8_0", k)
	}
	if x.NumElements() != k {
		return fmt.Errorf("%w: vector x length (%d) must match matrix cols (%d)",
			tensor.ErrDimensionMismatch, x.NumElements(), k)
	}
	if out.NumElements() != m {
		return fmt.Errorf("%w: out vector length (%d) must match matrix rows (%d)",
			tensor.ErrDimensionMismatch, out.NumElements(), m)
	}

	xData, err := x.Float32Data()
	if err != nil {
		return err
	}
	outData, err := out.Float32Data()
	if err != nil {
		return err
	}

	blocksPerRow := k / 32
	rowBytes := blocksPerRow * 34
	wRaw := w.Data

	parallelFor(m, 64, func(startRow, endRow int) {
		for i := startRow; i < endRow; i++ {
			rowBytesSlice := wRaw[i*rowBytes : (i+1)*rowBytes]
			var rowTotal float32 = 0

			for b := 0; b < blocksPerRow; b++ {
				bOffset := b * 34
				dRaw := binary.LittleEndian.Uint16(rowBytesSlice[bOffset : bOffset+2])
				d := tensor.FP16ToFP32(dRaw)
				qs := rowBytesSlice[bOffset+2 : bOffset+34]
				xSlice := xData[b*32 : (b+1)*32]

				var dot0, dot1, dot2, dot3 float32
				for j := 0; j < 32; j += 8 {
					dot0 += float32(int8(qs[j+0])) * xSlice[j+0]
					dot1 += float32(int8(qs[j+1])) * xSlice[j+1]
					dot2 += float32(int8(qs[j+2])) * xSlice[j+2]
					dot3 += float32(int8(qs[j+3])) * xSlice[j+3]
					dot0 += float32(int8(qs[j+4])) * xSlice[j+4]
					dot1 += float32(int8(qs[j+5])) * xSlice[j+5]
					dot2 += float32(int8(qs[j+6])) * xSlice[j+6]
					dot3 += float32(int8(qs[j+7])) * xSlice[j+7]
				}
				rowTotal += d * (dot0 + dot1 + dot2 + dot3)
			}
			outData[i] = rowTotal
		}
	})

	return nil
}

// MatMulVecQ4_0 computes matrix-vector multiplication y = W * x for Q4_0 weights with fused dot product.
func MatMulVecQ4_0(w, x, out *tensor.Tensor) error {
	if w == nil || x == nil || out == nil {
		return errors.New("tensor: nil tensor passed to MatMulVecQ4_0")
	}
	if w.DType != tensor.DTypeQ4_0 || x.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: MatMulVecQ4_0 requires Q4_0 for W and FP32 for x, out", tensor.ErrTypeMismatch)
	}

	wShape := w.Shape
	if len(wShape) != 2 {
		return fmt.Errorf("%w: weight matrix must be 2D, got shape %v", tensor.ErrInvalidShape, wShape)
	}
	m, k := wShape[0], wShape[1]

	if k%32 != 0 {
		return fmt.Errorf("tensor: matrix cols %d must be multiple of 32 for Q4_0", k)
	}
	if x.NumElements() != k {
		return fmt.Errorf("%w: vector x length (%d) must match matrix cols (%d)",
			tensor.ErrDimensionMismatch, x.NumElements(), k)
	}
	if out.NumElements() != m {
		return fmt.Errorf("%w: out vector length (%d) must match matrix rows (%d)",
			tensor.ErrDimensionMismatch, out.NumElements(), m)
	}

	xData, err := x.Float32Data()
	if err != nil {
		return err
	}
	outData, err := out.Float32Data()
	if err != nil {
		return err
	}

	blocksPerRow := k / 32
	rowBytes := blocksPerRow * 18
	wRaw := w.Data

	if simd.UseAVX2 && simd.UseF16C {
		if m <= 128 {
			for i := 0; i < m; i++ {
				rowBytesSlice := wRaw[i*rowBytes : (i+1)*rowBytes]
				outData[i] = simd.DotProductQ4_0(rowBytesSlice, xData)
			}
			return nil
		}
		parallelFor(m, 32, func(startRow, endRow int) {
			for i := startRow; i < endRow; i++ {
				rowBytesSlice := wRaw[i*rowBytes : (i+1)*rowBytes]
				outData[i] = simd.DotProductQ4_0(rowBytesSlice, xData)
			}
		})
		return nil
	}

	parallelFor(m, 64, func(startRow, endRow int) {
		for i := startRow; i < endRow; i++ {
			rowBytesSlice := wRaw[i*rowBytes : (i+1)*rowBytes]
			var rowTotal float32 = 0

			for b := 0; b < blocksPerRow; b++ {
				bOffset := b * 18
				dRaw := binary.LittleEndian.Uint16(rowBytesSlice[bOffset : bOffset+2])
				d := tensor.FP16ToFP32(dRaw)
				qs := rowBytesSlice[bOffset+2 : bOffset+18]
				xSlice := xData[b*32 : (b+1)*32]

				var dot0, dot1 float32
				for j := 0; j < 16; j += 4 {
					q0_0 := float32(int(qs[j+0]&0x0F) - 8)
					q1_0 := float32(int(qs[j+0]>>4) - 8)
					q0_1 := float32(int(qs[j+1]&0x0F) - 8)
					q1_1 := float32(int(qs[j+1]>>4) - 8)
					q0_2 := float32(int(qs[j+2]&0x0F) - 8)
					q1_2 := float32(int(qs[j+2]>>4) - 8)
					q0_3 := float32(int(qs[j+3]&0x0F) - 8)
					q1_3 := float32(int(qs[j+3]>>4) - 8)

					dot0 += q0_0*xSlice[j+0] + q0_1*xSlice[j+1] + q0_2*xSlice[j+2] + q0_3*xSlice[j+3]
					dot1 += q1_0*xSlice[j+0+16] + q1_1*xSlice[j+1+16] + q1_2*xSlice[j+2+16] + q1_3*xSlice[j+3+16]
				}
				rowTotal += d * (dot0 + dot1)
			}
			outData[i] = rowTotal
		}
	})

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

// MatMulVecQ4_K computes matrix-vector multiplication y = W * x for Q4_K weights with fused dot product.
func MatMulVecQ4_K(w, x, out *tensor.Tensor) error {
	if w == nil || x == nil || out == nil {
		return errors.New("tensor: nil tensor passed to MatMulVecQ4_K")
	}
	if w.DType != tensor.DTypeQ4_K || x.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: MatMulVecQ4_K requires Q4_K for W and FP32 for x, out", tensor.ErrTypeMismatch)
	}

	wShape := w.Shape
	if len(wShape) != 2 {
		return fmt.Errorf("%w: weight matrix must be 2D, got shape %v", tensor.ErrInvalidShape, wShape)
	}
	m, k := wShape[0], wShape[1]

	if k%256 != 0 {
		return fmt.Errorf("tensor: matrix cols %d must be multiple of 256 for Q4_K", k)
	}
	if x.NumElements() != k {
		return fmt.Errorf("%w: vector x length (%d) must match matrix cols (%d)",
			tensor.ErrDimensionMismatch, x.NumElements(), k)
	}
	if out.NumElements() != m {
		return fmt.Errorf("%w: out vector length (%d) must match matrix rows (%d)",
			tensor.ErrDimensionMismatch, out.NumElements(), m)
	}

	xData, err := x.Float32Data()
	if err != nil {
		return err
	}
	outData, err := out.Float32Data()
	if err != nil {
		return err
	}

	blocksPerRow := k / 256
	rowBytes := blocksPerRow * 144
	wRaw := w.Data

	parallelFor(m, 64, func(startRow, endRow int) {
		for i := startRow; i < endRow; i++ {
			rowBytesSlice := wRaw[i*rowBytes : (i+1)*rowBytes]
			var rowTotal float32 = 0

			for b := 0; b < blocksPerRow; b++ {
				bOffset := b * 144
				d := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowBytesSlice[bOffset : bOffset+2]))
				dmin := tensor.FP16ToFP32(binary.LittleEndian.Uint16(rowBytesSlice[bOffset+2 : bOffset+4]))
				scales := rowBytesSlice[bOffset+4 : bOffset+16]
				qs := rowBytesSlice[bOffset+16 : bOffset+144]
				xBase := xData[b*256 : (b+1)*256]

				for chunk := 0; chunk < 4; chunk++ {
					sc0, m0 := getScaleMinK4(2*chunk, scales)
					d0 := d * float32(sc0)
					min0 := dmin * float32(m0)

					sc1, m1 := getScaleMinK4(2*chunk+1, scales)
					d1 := d * float32(sc1)
					min1 := dmin * float32(m1)

					qsChunk := qs[chunk*32 : (chunk+1)*32]
					x0 := xBase[chunk*64 : chunk*64+32]
					x1 := xBase[chunk*64+32 : chunk*64+64]

					for l := 0; l < 32; l++ {
						bVal := qsChunk[l]
						q0 := float32(bVal & 0x0F)
						q1 := float32(bVal >> 4)

						rowTotal += (d0*q0 - min0) * x0[l]
						rowTotal += (d1*q1 - min1) * x1[l]
					}
				}
			}
			outData[i] = rowTotal
		}
	})

	return nil
}

// MatMulVec automatically dispatches matrix-vector multiplication based on W's data type.
// Supports FP32, FP16, BF16, Q8_0, and Q4_K.
func MatMulVec(w, x, out *tensor.Tensor) error {
	if w == nil {
		return errors.New("tensor: nil weight passed to MatMulVec")
	}
	switch w.DType {
	case tensor.DTypeFP32:
		return MatMulVecFP32(w, x, out)
	case tensor.DTypeFP16:
		return MatMulVecFP16(w, x, out)
	case tensor.DTypeBF16:
		return MatMulVecBF16(w, x, out)
	case tensor.DTypeQ8_0:
		return MatMulVecQ8_0(w, x, out)
	case tensor.DTypeQ4_K:
		return MatMulVecQ4_K(w, x, out)
	case tensor.DTypeQ4_0:
		return MatMulVecQ4_0(w, x, out)
	default:
		// Fallback: dequantize row or weight
		return fmt.Errorf("%w: MatMulVec not implemented for %s", tensor.ErrTypeMismatch, w.DType)
	}
}
