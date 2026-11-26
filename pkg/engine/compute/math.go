package compute

import (
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
	"errors"
	"fmt"
)

var (
	ErrShapeIncompatible = errors.New("tensor: shapes are incompatible for broadcasting")
)

// Add computes elementwise addition: out = a + b.
// Supports:
// 1. Identical shapes.
// 2. Row broadcast: a is [..., M], b is [M].
// 3. Scalar broadcast: b is [1] (or 1 element).
// In-place operations (out == a or out == b) are safe.
func Add(a, b, out *tensor.Tensor) error {
	if a == nil || b == nil || out == nil {
		return errors.New("tensor: nil tensor passed to Add")
	}
	if a.DType != tensor.DTypeFP32 || b.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: Add currently requires FP32 tensors", tensor.ErrTypeMismatch)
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

	if len(outData) != len(aData) {
		return fmt.Errorf("%w: out elements (%d) must match a (%d)", tensor.ErrDimensionMismatch, len(outData), len(aData))
	}

	// Case 1: Identical shapes / element counts
	if len(aData) == len(bData) {
		n := len(aData)
		i := 0
		for ; i <= n-8; i += 8 {
			outData[i+0] = aData[i+0] + bData[i+0]
			outData[i+1] = aData[i+1] + bData[i+1]
			outData[i+2] = aData[i+2] + bData[i+2]
			outData[i+3] = aData[i+3] + bData[i+3]
			outData[i+4] = aData[i+4] + bData[i+4]
			outData[i+5] = aData[i+5] + bData[i+5]
			outData[i+6] = aData[i+6] + bData[i+6]
			outData[i+7] = aData[i+7] + bData[i+7]
		}
		for ; i < n; i++ {
			outData[i] = aData[i] + bData[i]
		}
		return nil
	}

	// Case 2: Scalar broadcast (b has 1 element)
	if len(bData) == 1 {
		scalar := bData[0]
		n := len(aData)
		i := 0
		for ; i <= n-8; i += 8 {
			outData[i+0] = aData[i+0] + scalar
			outData[i+1] = aData[i+1] + scalar
			outData[i+2] = aData[i+2] + scalar
			outData[i+3] = aData[i+3] + scalar
			outData[i+4] = aData[i+4] + scalar
			outData[i+5] = aData[i+5] + scalar
			outData[i+6] = aData[i+6] + scalar
			outData[i+7] = aData[i+7] + scalar
		}
		for ; i < n; i++ {
			outData[i] = aData[i] + scalar
		}
		return nil
	}

	// Case 3: Row broadcast: b matches the trailing dimension of a
	m := b.Shape[len(b.Shape)-1]
	if len(bData) == m && len(aData)%m == 0 {
		rows := len(aData) / m
		for r := 0; r < rows; r++ {
			rowOffset := r * m
			j := 0
			for ; j <= m-8; j += 8 {
				outData[rowOffset+j+0] = aData[rowOffset+j+0] + bData[j+0]
				outData[rowOffset+j+1] = aData[rowOffset+j+1] + bData[j+1]
				outData[rowOffset+j+2] = aData[rowOffset+j+2] + bData[j+2]
				outData[rowOffset+j+3] = aData[rowOffset+j+3] + bData[j+3]
				outData[rowOffset+j+4] = aData[rowOffset+j+4] + bData[j+4]
				outData[rowOffset+j+5] = aData[rowOffset+j+5] + bData[j+5]
				outData[rowOffset+j+6] = aData[rowOffset+j+6] + bData[j+6]
				outData[rowOffset+j+7] = aData[rowOffset+j+7] + bData[j+7]
			}
			for ; j < m; j++ {
				outData[rowOffset+j] = aData[rowOffset+j] + bData[j]
			}
		}
		return nil
	}

	return fmt.Errorf("%w: cannot broadcast shape %v with %v", ErrShapeIncompatible, a.Shape, b.Shape)
}

// AddInPlace computes a += b in-place.
func AddInPlace(a, b *tensor.Tensor) error {
	return Add(a, b, a)
}

// Mul computes elementwise multiplication (Hadamard product): out = a * b.
// Supports identical shapes, row broadcast, and scalar broadcast.
// In-place operations (out == a or out == b) are safe.
func Mul(a, b, out *tensor.Tensor) error {
	if a == nil || b == nil || out == nil {
		return errors.New("tensor: nil tensor passed to Mul")
	}
	if a.DType != tensor.DTypeFP32 || b.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: Mul currently requires FP32 tensors", tensor.ErrTypeMismatch)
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

	if len(outData) != len(aData) {
		return fmt.Errorf("%w: out elements (%d) must match a (%d)", tensor.ErrDimensionMismatch, len(outData), len(aData))
	}

	// Case 1: Identical element counts
	if len(aData) == len(bData) {
		n := len(aData)
		i := 0
		for ; i <= n-8; i += 8 {
			outData[i+0] = aData[i+0] * bData[i+0]
			outData[i+1] = aData[i+1] * bData[i+1]
			outData[i+2] = aData[i+2] * bData[i+2]
			outData[i+3] = aData[i+3] * bData[i+3]
			outData[i+4] = aData[i+4] * bData[i+4]
			outData[i+5] = aData[i+5] * bData[i+5]
			outData[i+6] = aData[i+6] * bData[i+6]
			outData[i+7] = aData[i+7] * bData[i+7]
		}
		for ; i < n; i++ {
			outData[i] = aData[i] * bData[i]
		}
		return nil
	}

	// Case 2: Scalar broadcast
	if len(bData) == 1 {
		scalar := bData[0]
		n := len(aData)
		i := 0
		for ; i <= n-8; i += 8 {
			outData[i+0] = aData[i+0] * scalar
			outData[i+1] = aData[i+1] * scalar
			outData[i+2] = aData[i+2] * scalar
			outData[i+3] = aData[i+3] * scalar
			outData[i+4] = aData[i+4] * scalar
			outData[i+5] = aData[i+5] * scalar
			outData[i+6] = aData[i+6] * scalar
			outData[i+7] = aData[i+7] * scalar
		}
		for ; i < n; i++ {
			outData[i] = aData[i] * scalar
		}
		return nil
	}

	// Case 3: Row broadcast
	m := b.Shape[len(b.Shape)-1]
	if len(bData) == m && len(aData)%m == 0 {
		rows := len(aData) / m
		for r := 0; r < rows; r++ {
			rowOffset := r * m
			j := 0
			for ; j <= m-8; j += 8 {
				outData[rowOffset+j+0] = aData[rowOffset+j+0] * bData[j+0]
				outData[rowOffset+j+1] = aData[rowOffset+j+1] * bData[j+1]
				outData[rowOffset+j+2] = aData[rowOffset+j+2] * bData[j+2]
				outData[rowOffset+j+3] = aData[rowOffset+j+3] * bData[j+3]
				outData[rowOffset+j+4] = aData[rowOffset+j+4] * bData[j+4]
				outData[rowOffset+j+5] = aData[rowOffset+j+5] * bData[j+5]
				outData[rowOffset+j+6] = aData[rowOffset+j+6] * bData[j+6]
				outData[rowOffset+j+7] = aData[rowOffset+j+7] * bData[j+7]
			}
			for ; j < m; j++ {
				outData[rowOffset+j] = aData[rowOffset+j] * bData[j]
			}
		}
		return nil
	}

	return fmt.Errorf("%w: cannot broadcast shape %v with %v", ErrShapeIncompatible, a.Shape, b.Shape)
}

// MulInPlace computes a *= b in-place.
func MulInPlace(a, b *tensor.Tensor) error {
	return Mul(a, b, a)
}

// Scale multiplies all elements of tensor a by a scalar factor: out = a * factor.
// In-place is safe when out == a.
func Scale(a *tensor.Tensor, factor float32, out *tensor.Tensor) error {
	if a == nil || out == nil {
		return errors.New("tensor: nil tensor passed to Scale")
	}
	if a.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: Scale currently requires FP32 tensors", tensor.ErrTypeMismatch)
	}

	aData, err := a.Float32Data()
	if err != nil {
		return err
	}
	outData, err := out.Float32Data()
	if err != nil {
		return err
	}

	if len(outData) != len(aData) {
		return fmt.Errorf("%w: out elements (%d) must match a (%d)", tensor.ErrDimensionMismatch, len(outData), len(aData))
	}

	n := len(aData)
	i := 0
	for ; i <= n-8; i += 8 {
		outData[i+0] = aData[i+0] * factor
		outData[i+1] = aData[i+1] * factor
		outData[i+2] = aData[i+2] * factor
		outData[i+3] = aData[i+3] * factor
		outData[i+4] = aData[i+4] * factor
		outData[i+5] = aData[i+5] * factor
		outData[i+6] = aData[i+6] * factor
		outData[i+7] = aData[i+7] * factor
	}
	for ; i < n; i++ {
		outData[i] = aData[i] * factor
	}

	return nil
}

// ScaleInPlace multiplies all elements of tensor a by factor in-place.
func ScaleInPlace(a *tensor.Tensor, factor float32) error {
	return Scale(a, factor, a)
}

