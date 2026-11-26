package compute

import (
	"errors"
	"fmt"
	"math"

	"github.com/framadhita/go-surya-ocr/pkg/engine/simd"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

const (
	sqrt2OverPi = 0.7978845608028654 // sqrt(2 / pi)
	geluCoeff   = 0.044715
)

// SiLU computes the Sigmoid Linear Unit (Swish) activation function:
//
//	SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
//
// In-place activation (out == x) is safe and supported.
func SiLU(x, out *tensor.Tensor) error {
	if x == nil || out == nil {
		return errors.New("tensor: nil tensor passed to SiLU")
	}
	if x.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: SiLU requires FP32", tensor.ErrTypeMismatch)
	}

	xData, err := x.Float32Data()
	if err != nil {
		return err
	}
	outData, err := out.Float32Data()
	if err != nil {
		return err
	}
	if len(outData) != len(xData) {
		return fmt.Errorf("%w: out count (%d) must match x (%d)", tensor.ErrDimensionMismatch, len(outData), len(xData))
	}

	n := len(xData)
	if n <= 4096 {
		for i := 0; i < n; i++ {
			outData[i] = simd.FastSiLU(xData[i])
		}
		return nil
	}
	parallelFor(n, 4096, func(start, end int) {
		for i := start; i < end; i++ {
			outData[i] = simd.FastSiLU(xData[i])
		}
	})
	return nil
}

// SiLUInPlace computes the SiLU activation in-place on tensor x.
func SiLUInPlace(x *tensor.Tensor) error {
	return SiLU(x, x)
}

// GELU computes the Gaussian Error Linear Unit activation using the standard tanh approximation:
//
//	GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
//
// In-place activation (out == x) is safe and supported.
func GELU(x, out *tensor.Tensor) error {
	if x == nil || out == nil {
		return errors.New("tensor: nil tensor passed to GELU")
	}
	if x.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: GELU requires FP32", tensor.ErrTypeMismatch)
	}

	xData, err := x.Float32Data()
	if err != nil {
		return err
	}
	outData, err := out.Float32Data()
	if err != nil {
		return err
	}
	if len(outData) != len(xData) {
		return fmt.Errorf("%w: out count (%d) must match x (%d)", tensor.ErrDimensionMismatch, len(outData), len(xData))
	}

	n := len(xData)
	if n <= 4096 {
		for i := 0; i < n; i++ {
			outData[i] = simd.FastGELU(xData[i])
		}
		return nil
	}
	parallelFor(n, 4096, func(start, end int) {
		for i := start; i < end; i++ {
			outData[i] = simd.FastGELU(xData[i])
		}
	})
	return nil
}

// GELUInPlace computes GELU in-place on tensor x.
func GELUInPlace(x *tensor.Tensor) error {
	return GELU(x, x)
}

// GELUExact computes the exact GELU activation using the error function:
//
//	GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
func GELUExact(x, out *tensor.Tensor) error {
	if x == nil || out == nil {
		return errors.New("tensor: nil tensor passed to GELUExact")
	}
	if x.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: GELUExact requires FP32", tensor.ErrTypeMismatch)
	}

	xData, err := x.Float32Data()
	if err != nil {
		return err
	}
	outData, err := out.Float32Data()
	if err != nil {
		return err
	}
	if len(outData) != len(xData) {
		return fmt.Errorf("%w: out count (%d) must match x (%d)", tensor.ErrDimensionMismatch, len(outData), len(xData))
	}

	invSqrt2 := 1.0 / math.Sqrt2
	n := len(xData)
	for i := 0; i < n; i++ {
		v := float64(xData[i])
		outData[i] = float32(0.5 * v * (1.0 + math.Erf(v*invSqrt2)))
	}
	return nil
}

// Softmax computes numerically stable softmax across the specified dimension (typically dim = -1):
//
//	Softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
//
// Currently supports normalizing along the last dimension (dim == -1 or dim == len(Shape)-1).
// In-place normalization (out == x) is safe and supported.
func Softmax(x, out *tensor.Tensor, dim int) error {
	if x == nil || out == nil {
		return errors.New("tensor: nil tensor passed to Softmax")
	}
	if x.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: Softmax requires FP32", tensor.ErrTypeMismatch)
	}

	rank := len(x.Shape)
	if rank == 0 {
		return tensor.ErrInvalidShape
	}

	// Normalize negative dimension index
	if dim < 0 {
		dim = rank + dim
	}
	if dim != rank-1 {
		return fmt.Errorf("tensor: Softmax along dim %d not currently supported (only last dimension)", dim)
	}

	xData, err := x.Float32Data()
	if err != nil {
		return err
	}
	outData, err := out.Float32Data()
	if err != nil {
		return err
	}
	if len(outData) != len(xData) {
		return fmt.Errorf("%w: out count (%d) must match x (%d)", tensor.ErrDimensionMismatch, len(outData), len(xData))
	}

	lastDim := x.Shape[rank-1]
	numRows := len(xData) / lastDim

	for r := 0; r < numRows; r++ {
		offset := r * lastDim
		row := xData[offset : offset+lastDim]
		outRow := outData[offset : offset+lastDim]

		// 1. Find max for numerical stability
		maxVal := row[0]
		for i := 1; i < lastDim; i++ {
			if row[i] > maxVal {
				maxVal = row[i]
			}
		}

		// 2. Compute exp(x - max) and sum
		var sumExp float32 = 0
		for i := 0; i < lastDim; i++ {
			expVal := float32(math.Exp(float64(row[i] - maxVal)))
			outRow[i] = expVal
			sumExp += expVal
		}

		// 3. Normalize by sum
		invSum := float32(1.0) / sumExp
		for i := 0; i < lastDim; i++ {
			outRow[i] *= invSum
		}
	}

	return nil
}

// SoftmaxInPlace computes Softmax in-place on tensor x across the specified dimension.
func SoftmaxInPlace(x *tensor.Tensor, dim int) error {
	return Softmax(x, x, dim)
}
