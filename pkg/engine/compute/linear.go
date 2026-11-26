package compute

import (
	"errors"
	"fmt"

	"github.com/framadhita/go-surya-ocr/pkg/engine/simd"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

// Linear computes affine projection: out = x * W^T + bias
// x is [M, K] or [K] in FP32.
// w is [N, K] in FP32 or FP16.
// bias is [N] in FP32 (can be nil for no bias).
// out is [M, N] or [N] in FP32.
func Linear(x, w, bias, out *tensor.Tensor) error {
	if x == nil || w == nil || out == nil {
		return errors.New("tensor: nil tensor passed to Linear")
	}
	if x.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: Linear requires FP32 for x and out", tensor.ErrTypeMismatch)
	}
	if w.DType != tensor.DTypeFP32 && w.DType != tensor.DTypeFP16 && w.DType != tensor.DTypeQ4_0 {
		return fmt.Errorf("%w: Linear currently supports FP32, FP16, and Q4_0 weights, got %s", tensor.ErrTypeMismatch, w.DType)
	}

	wShape := w.Shape
	if len(wShape) != 2 {
		return fmt.Errorf("%w: weight matrix must be 2D [N, K], got shape %v", tensor.ErrInvalidShape, wShape)
	}
	n, k := wShape[0], wShape[1]

	numX := x.NumElements()
	if numX%k != 0 {
		return fmt.Errorf("%w: input elements %d not divisible by weight in_features %d", tensor.ErrDimensionMismatch, numX, k)
	}
	m := numX / k

	if out.NumElements() != m*n {
		return fmt.Errorf("%w: out elements %d must equal %d (M=%d, N=%d)", tensor.ErrDimensionMismatch, out.NumElements(), m*n, m, n)
	}

	var biasData []float32
	if bias != nil {
		if bias.NumElements() != n {
			return fmt.Errorf("%w: bias elements %d must match N %d", tensor.ErrDimensionMismatch, bias.NumElements(), n)
		}
		if bias.DType != tensor.DTypeFP32 {
			return fmt.Errorf("%w: bias must be FP32, got %s", tensor.ErrTypeMismatch, bias.DType)
		}
		var err error
		biasData, err = bias.Float32Data()
		if err != nil {
			return err
		}
	}

	xData, err := x.Float32Data()
	if err != nil {
		return err
	}
	outData, err := out.Float32Data()
	if err != nil {
		return err
	}

	if w.DType == tensor.DTypeQ4_0 {
		var x2D, out2D *tensor.Tensor
		if len(x.Shape) == 1 {
			x2D, _ = tensor.NewTensor([]int{1, k}, tensor.DTypeFP32, x.Data)
		} else {
			x2D = x
		}
		if len(out.Shape) == 1 {
			out2D, _ = tensor.NewTensor([]int{1, n}, tensor.DTypeFP32, out.Data)
		} else {
			out2D = out
		}
		if err := MatMulTransposeB(x2D, w, out2D); err != nil {
			return err
		}
		if biasData != nil {
			for r := 0; r < m; r++ {
				outRow := outData[r*n : (r+1)*n]
				for j := 0; j < n; j++ {
					outRow[j] += biasData[j]
				}
			}
		}
		return nil
	}

	isFP32 := w.DType == tensor.DTypeFP32
	rowBytes := k * 2
	useFP16SIMD := w.DType == tensor.DTypeFP16 && simd.UseF16C && k%8 == 0
	var wRaw []byte
	if w.DType == tensor.DTypeFP16 {
		wRaw = w.Data
	}

	var wFloats []float32
	if isFP32 {
		wFloats, err = w.Float32Data()
		if err != nil {
			return err
		}
	} else if w.DType == tensor.DTypeFP16 && !useFP16SIMD {
		wFloats = make([]float32, n*k)
		if err := tensor.DequantizeFP16(w.Data, wFloats); err != nil {
			return err
		}
	}

	if m >= 32 && n >= 64 {
		parallelFor(n, 64, func(jStart, jEnd int) {
			for j := jStart; j < jEnd; j++ {
				var bVal float32
				if biasData != nil {
					bVal = biasData[j]
				}
				if isFP32 {
					wRow := wFloats[j*k : (j+1)*k]
					for r := 0; r < m; r++ {
						xRow := xData[r*k : (r+1)*k]
						outData[r*n+j] = simd.DotProductFP32(wRow, xRow) + bVal
					}
				} else if useFP16SIMD {
					wRowBytes := wRaw[j*rowBytes : (j+1)*rowBytes]
					for r := 0; r < m; r++ {
						xRow := xData[r*k : (r+1)*k]
						outData[r*n+j] = simd.DotProductFP16(wRowBytes, xRow) + bVal
					}
				} else {
					wRow := wFloats[j*k : (j+1)*k]
					for r := 0; r < m; r++ {
						xRow := xData[r*k : (r+1)*k]
						outData[r*n+j] = simd.DotProductFP32(wRow, xRow) + bVal
					}
				}
			}
		})
		return nil
	}

	parallelFor(m, 16, func(rowStart, rowEnd int) {
		for r := rowStart; r < rowEnd; r++ {
			xRow := xData[r*k : (r+1)*k]
			outRow := outData[r*n : (r+1)*n]

			for j := 0; j < n; j++ {
				var sum float32
				if isFP32 {
					wRow := wFloats[j*k : (j+1)*k]
					sum = simd.DotProductFP32(wRow, xRow)
				} else if useFP16SIMD {
					wRowBytes := wRaw[j*rowBytes : (j+1)*rowBytes]
					sum = simd.DotProductFP16(wRowBytes, xRow)
				} else {
					wRow := wFloats[j*k : (j+1)*k]
					sum = simd.DotProductFP32(wRow, xRow)
				}
				if biasData != nil {
					sum += biasData[j]
				}
				outRow[j] = sum
			}
		}
	})

	return nil
}
