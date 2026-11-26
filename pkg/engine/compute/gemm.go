package compute

import (
	"encoding/binary"
	"errors"
	"fmt"

	"github.com/framadhita/go-surya-ocr/pkg/engine/simd"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

const gemmTileSize = 64

// MatMul performs general matrix-matrix multiplication: out = A * B.
// A has shape [M, K], B has shape [K, N], and out has shape [M, N].
// Uses cache-blocked (tiled) loop ordering (i-k-j) for optimal L1/L2 cache locality.
func MatMul(a, b, out *tensor.Tensor) error {
	if a == nil || b == nil || out == nil {
		return errors.New("tensor: nil tensor passed to MatMul")
	}
	if a.DType != tensor.DTypeFP32 || b.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: MatMul currently requires FP32", tensor.ErrTypeMismatch)
	}

	aShape := a.Shape
	bShape := b.Shape
	outShape := out.Shape

	if len(aShape) != 2 || len(bShape) != 2 || len(outShape) != 2 {
		return fmt.Errorf("%w: MatMul requires 2D tensors, got A:%v B:%v out:%v",
			tensor.ErrInvalidShape, aShape, bShape, outShape)
	}

	m, kA := aShape[0], aShape[1]
	kB, n := bShape[0], bShape[1]

	if kA != kB {
		return fmt.Errorf("%w: matrix inner dimensions mismatch (A:%d != B:%d)", tensor.ErrDimensionMismatch, kA, kB)
	}
	if outShape[0] != m || outShape[1] != n {
		return fmt.Errorf("%w: out shape [%d, %d] does not match expected [%d, %d]",
			tensor.ErrDimensionMismatch, outShape[0], outShape[1], m, n)
	}

	aData, err := a.Float32Data()
	if err != nil {
		return err
	}
	bData, err := b.Float32Data()
	if err != nil {
		return err
	}
	outData, err := out.Float32Data()
	if err != nil {
		return err
	}

	// Zero out destination buffer
	clear(outData)

	k := kA
	// Cache-tiled GEMM (outer tiles over M, K, N; inner kernel over tile)
	for ii := 0; ii < m; ii += gemmTileSize {
		iMax := ii + gemmTileSize
		if iMax > m {
			iMax = m
		}

		for kk := 0; kk < k; kk += gemmTileSize {
			kMax := kk + gemmTileSize
			if kMax > k {
				kMax = k
			}

			for jj := 0; jj < n; jj += gemmTileSize {
				jMax := jj + gemmTileSize
				if jMax > n {
					jMax = n
				}

				for i := ii; i < iMax; i++ {
					outRow := outData[i*n:]
					aRow := aData[i*k:]

					for p := kk; p < kMax; p++ {
						aElem := aRow[p]
						bRow := bData[p*n:]

						j := jj
						for ; j <= jMax-4; j += 4 {
							outRow[j+0] += aElem * bRow[j+0]
							outRow[j+1] += aElem * bRow[j+1]
							outRow[j+2] += aElem * bRow[j+2]
							outRow[j+3] += aElem * bRow[j+3]
						}
						for ; j < jMax; j++ {
							outRow[j] += aElem * bRow[j]
						}
					}
				}
			}
		}
	}

	return nil
}

// MatMulTransposeB computes out = A * B^T where A is [M, K], B is [N, K], and out is [M, N].
// This is the primary projection kernel in transformers when weights are stored as [out_features, in_features].
// Supports B with DType FP32, FP16, and Q4_0. Automatically multi-threaded across CPU cores via persistent worker pool.
func MatMulTransposeB(a, b, out *tensor.Tensor) error {
	if a == nil || b == nil || out == nil {
		return errors.New("tensor: nil tensor passed to MatMulTransposeB")
	}
	if a.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: MatMulTransposeB requires FP32 for A and out", tensor.ErrTypeMismatch)
	}
	if b.DType != tensor.DTypeFP32 && b.DType != tensor.DTypeFP16 && b.DType != tensor.DTypeQ4_0 {
		return fmt.Errorf("%w: MatMulTransposeB requires FP32, FP16, or Q4_0 for B (got %s)", tensor.ErrTypeMismatch, b.DType)
	}

	aShape := a.Shape
	bShape := b.Shape
	outShape := out.Shape

	if len(aShape) != 2 || len(bShape) != 2 || len(outShape) != 2 {
		return fmt.Errorf("%w: MatMulTransposeB requires 2D tensors", tensor.ErrInvalidShape)
	}

	m, kA := aShape[0], aShape[1]
	n, kB := bShape[0], bShape[1]

	if kA != kB {
		return fmt.Errorf("%w: inner dimensions mismatch (A:%d != B:%d)", tensor.ErrDimensionMismatch, kA, kB)
	}
	if outShape[0] != m || outShape[1] != n {
		return fmt.Errorf("%w: out shape [%d, %d] does not match expected [%d, %d]",
			tensor.ErrDimensionMismatch, outShape[0], outShape[1], m, n)
	}

	aData, err := a.Float32Data()
	if err != nil {
		return err
	}
	outData, err := out.Float32Data()
	if err != nil {
		return err
	}

	k := kA

	if b.DType == tensor.DTypeFP32 {
		bData, err := b.Float32Data()
		if err != nil {
			return err
		}

		if m*n <= 4096 {
			for j := 0; j < n; j++ {
				bRow := bData[j*k : (j+1)*k]
				for i := 0; i < m; i++ {
					aRow := aData[i*k : (i+1)*k]
					outData[i*n+j] = simd.DotProductFP32(bRow, aRow)
				}
			}
			return nil
		}

		if m >= 8 {
			parallelFor(m, 4, func(startRowA, endRowA int) {
				for i := startRowA; i < endRowA; i++ {
					aRow := aData[i*k : (i+1)*k]
					outRow := outData[i*n : (i+1)*n]
					for j := 0; j < n; j++ {
						bRow := bData[j*k : (j+1)*k]
						outRow[j] = simd.DotProductFP32(bRow, aRow)
					}
				}
			})
			return nil
		}

		parallelFor(n, 32, func(startRow, endRow int) {
			for j := startRow; j < endRow; j++ {
				bRow := bData[j*k : (j+1)*k]
				for i := 0; i < m; i++ {
					aRow := aData[i*k : (i+1)*k]
					outData[i*n+j] = simd.DotProductFP32(bRow, aRow)
				}
			}
		})
		return nil
	}

	if b.DType == tensor.DTypeFP16 {
		bRaw := b.Data
		rowBytes := k * 2

		if m*n <= 4096 {
			if simd.UseF16C && k%8 == 0 {
				for i := 0; i < m; i++ {
					aRow := aData[i*k : (i+1)*k]
					outRow := outData[i*n : (i+1)*n]
					for j := 0; j < n; j++ {
						bRowRaw := bRaw[j*rowBytes : (j+1)*rowBytes]
						outRow[j] = simd.DotProductFP16(bRowRaw, aRow)
					}
				}
				return nil
			}
			for i := 0; i < m; i++ {
				aRow := aData[i*k : (i+1)*k]
				outRow := outData[i*n : (i+1)*n]
				for j := 0; j < n; j++ {
					bRowRaw := bRaw[j*rowBytes : (j+1)*rowBytes]
					var sum float32
					for p := 0; p < k; p++ {
						wVal := tensor.FP16ToFP32(binary.LittleEndian.Uint16(bRowRaw[p*2 : p*2+2]))
						sum += wVal * aRow[p]
					}
					outRow[j] = sum
				}
			}
			return nil
		}

		if m >= 8 {
			parallelFor(m, 4, func(startRowA, endRowA int) {
				if simd.UseF16C && k%8 == 0 {
					for i := startRowA; i < endRowA; i++ {
						aRow := aData[i*k : (i+1)*k]
						outRow := outData[i*n : (i+1)*n]
						for j := 0; j < n; j++ {
							bRowRaw := bRaw[j*rowBytes : (j+1)*rowBytes]
							outRow[j] = simd.DotProductFP16(bRowRaw, aRow)
						}
					}
					return
				}
				for i := startRowA; i < endRowA; i++ {
					aRow := aData[i*k : (i+1)*k]
					outRow := outData[i*n : (i+1)*n]
					for j := 0; j < n; j++ {
						bRowRaw := bRaw[j*rowBytes : (j+1)*rowBytes]
						var sum float32
						for p := 0; p < k; p++ {
							wVal := tensor.FP16ToFP32(binary.LittleEndian.Uint16(bRowRaw[p*2 : p*2+2]))
							sum += wVal * aRow[p]
						}
						outRow[j] = sum
					}
				}
			})
			return nil
		}

		parallelFor(n, 32, func(startRow, endRow int) {
			if simd.UseF16C && k%8 == 0 {
				for j := startRow; j < endRow; j++ {
					bRowRaw := bRaw[j*rowBytes : (j+1)*rowBytes]
					for i := 0; i < m; i++ {
						aRow := aData[i*k : (i+1)*k]
						outData[i*n+j] = simd.DotProductFP16(bRowRaw, aRow)
					}
				}
				return
			}
			for j := startRow; j < endRow; j++ {
				bRowRaw := bRaw[j*rowBytes : (j+1)*rowBytes]
				for i := 0; i < m; i++ {
					aRow := aData[i*k : (i+1)*k]
					var sum float32
					for p := 0; p < k; p++ {
						wVal := tensor.FP16ToFP32(binary.LittleEndian.Uint16(bRowRaw[p*2 : p*2+2]))
						sum += wVal * aRow[p]
					}
					outData[i*n+j] = sum
				}
			}
		})
		return nil
	}

	if b.DType == tensor.DTypeQ4_0 {
		if k%32 != 0 {
			return fmt.Errorf("tensor: inner dimension %d must be multiple of 32 for Q4_0", k)
		}
		blocksPerRow := k / 32
		rowBytes := blocksPerRow * 18
		bRaw := b.Data

		if m >= 8 {
			parallelFor(n, 32, func(startCol, endCol int) {
				wRowFloats := make([]float32, k)
				for j := startCol; j < endCol; j++ {
					wRowBytes := bRaw[j*rowBytes : (j+1)*rowBytes]
					for bIdx := 0; bIdx < blocksPerRow; bIdx++ {
						bOffset := bIdx * 18
						dRaw := binary.LittleEndian.Uint16(wRowBytes[bOffset : bOffset+2])
						d := tensor.FP16ToFP32(dRaw)
						qs := wRowBytes[bOffset+2 : bOffset+18]
						dstBase := bIdx * 32
						for l := 0; l < 16; l++ {
							q0 := int(qs[l]&0x0F) - 8
							q1 := int(qs[l]>>4) - 8
							wRowFloats[dstBase+l] = float32(q0) * d
							wRowFloats[dstBase+l+16] = float32(q1) * d
						}
					}
					for i := 0; i < m; i++ {
						aRow := aData[i*k : (i+1)*k]
						outData[i*n+j] = simd.DotProductFP32(wRowFloats, aRow)
					}
				}
			})
			return nil
		}

		parallelFor(n, 32, func(startRow, endRow int) {
			for j := startRow; j < endRow; j++ {
				wRow := bRaw[j*rowBytes : (j+1)*rowBytes]
				for i := 0; i < m; i++ {
					aRow := aData[i*k : (i+1)*k]
					var rowTotal float32 = 0
					for bIdx := 0; bIdx < blocksPerRow; bIdx++ {
						bOffset := bIdx * 18
						dRaw := binary.LittleEndian.Uint16(wRow[bOffset : bOffset+2])
						d := tensor.FP16ToFP32(dRaw)
						qs := wRow[bOffset+2 : bOffset+18]
						xSlice := aRow[bIdx*32 : (bIdx+1)*32]

						var dot0, dot1 float32
						for l := 0; l < 16; l += 4 {
							q0_0 := float32(int(qs[l+0]&0x0F) - 8)
							q1_0 := float32(int(qs[l+0]>>4) - 8)
							q0_1 := float32(int(qs[l+1]&0x0F) - 8)
							q1_1 := float32(int(qs[l+1]>>4) - 8)
							q0_2 := float32(int(qs[l+2]&0x0F) - 8)
							q1_2 := float32(int(qs[l+2]>>4) - 8)
							q0_3 := float32(int(qs[l+3]&0x0F) - 8)
							q1_3 := float32(int(qs[l+3]>>4) - 8)

							dot0 += q0_0*xSlice[l+0] + q0_1*xSlice[l+1] + q0_2*xSlice[l+2] + q0_3*xSlice[l+3]
							dot1 += q1_0*xSlice[l+0+16] + q1_1*xSlice[l+1+16] + q1_2*xSlice[l+2+16] + q1_3*xSlice[l+3+16]
						}
						rowTotal += d * (dot0 + dot1)
					}
					outData[i*n+j] = rowTotal
				}
			}
		})
		return nil
	}

	return nil
}

// BatchMatMul computes batched matrix-matrix multiplication:
// A is [B, M, K], B is [B, K, N], and out is [B, M, N].
// Supports arbitrary leading batch dimensions.
func BatchMatMul(a, b, out *tensor.Tensor) error {
	if a == nil || b == nil || out == nil {
		return errors.New("tensor: nil tensor passed to BatchMatMul")
	}
	if a.DType != tensor.DTypeFP32 || b.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: BatchMatMul requires FP32", tensor.ErrTypeMismatch)
	}

	aRank := len(a.Shape)
	bRank := len(b.Shape)
	outRank := len(out.Shape)

	if aRank < 3 || bRank < 3 || outRank < 3 {
		return fmt.Errorf("%w: BatchMatMul requires tensors of rank >= 3", tensor.ErrInvalidShape)
	}

	m := a.Shape[aRank-2]
	kA := a.Shape[aRank-1]
	kB := b.Shape[bRank-2]
	n := b.Shape[bRank-1]

	if kA != kB {
		return fmt.Errorf("%w: inner dimensions mismatch (A:%d != B:%d)", tensor.ErrDimensionMismatch, kA, kB)
	}

	numBatchesA := a.NumElements() / (m * kA)
	numBatchesB := b.NumElements() / (kB * n)
	numBatchesOut := out.NumElements() / (m * n)

	if numBatchesA != numBatchesB || numBatchesA != numBatchesOut {
		return fmt.Errorf("%w: batch counts mismatch (A:%d, B:%d, out:%d)",
			tensor.ErrDimensionMismatch, numBatchesA, numBatchesB, numBatchesOut)
	}

	aMatElems := m * kA
	bMatElems := kB * n
	outMatElems := m * n

	for batch := 0; batch < numBatchesA; batch++ {
		aSub := a.Data[batch*aMatElems*4 : (batch+1)*aMatElems*4]
		bSub := b.Data[batch*bMatElems*4 : (batch+1)*bMatElems*4]
		outSub := out.Data[batch*outMatElems*4 : (batch+1)*outMatElems*4]

		aMat, err := tensor.NewTensor([]int{m, kA}, tensor.DTypeFP32, aSub)
		if err != nil {
			return err
		}
		bMat, err := tensor.NewTensor([]int{kB, n}, tensor.DTypeFP32, bSub)
		if err != nil {
			return err
		}
		outMat, err := tensor.NewTensor([]int{m, n}, tensor.DTypeFP32, outSub)
		if err != nil {
			return err
		}

		if err := MatMul(aMat, bMat, outMat); err != nil {
			return err
		}
	}

	return nil
}
