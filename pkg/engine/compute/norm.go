package compute

import (
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
	"errors"
	"fmt"
	"math"
)

// RMSNorm computes Root Mean Square Normalization with learnable weights:
//
//	out = (x / sqrt(mean(x^2) + eps)) * weight
//
// x can have any rank >= 1, e.g. [D], [S, D], [B, S, D].
// weight must have shape [D] where D is the last dimension of x.
// In-place normalization (out == x) is safe and supported.
func RMSNorm(x, weight *tensor.Tensor, eps float32, out *tensor.Tensor) error {
	if x == nil || weight == nil || out == nil {
		return errors.New("tensor: nil tensor passed to RMSNorm")
	}
	if x.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: RMSNorm requires FP32 for x and out", tensor.ErrTypeMismatch)
	}

	xShape := x.Shape
	if len(xShape) == 0 {
		return tensor.ErrInvalidShape
	}
	d := xShape[len(xShape)-1]

	if weight.NumElements() != d {
		return fmt.Errorf("%w: weight elements (%d) must match last dim of x (%d)",
			tensor.ErrDimensionMismatch, weight.NumElements(), d)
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
		return fmt.Errorf("%w: out element count (%d) must match x (%d)",
			tensor.ErrDimensionMismatch, len(outData), len(xData))
	}

	// Prepare weight float32 slice
	var wData []float32
	if weight.DType == tensor.DTypeFP32 {
		wData, err = weight.Float32Data()
		if err != nil {
			return err
		}
	} else if weight.DType == tensor.DTypeFP16 {
		wData = make([]float32, d)
		if err := tensor.DequantizeFP16(weight.Data, wData); err != nil {
			return err
		}
	} else {
		return fmt.Errorf("%w: weight must be FP32 or FP16, got %s", tensor.ErrTypeMismatch, weight.DType)
	}

	numVectors := len(xData) / d
	invD := float32(1.0) / float32(d)

	for v := 0; v < numVectors; v++ {
		offset := v * d
		vec := xData[offset : offset+d]
		outVec := outData[offset : offset+d]

		// 1. Compute sum of squares: sum(x_i^2)
		var sumSq float32 = 0
		i := 0
		for ; i <= d-8; i += 8 {
			sumSq += vec[i+0]*vec[i+0] +
				vec[i+1]*vec[i+1] +
				vec[i+2]*vec[i+2] +
				vec[i+3]*vec[i+3] +
				vec[i+4]*vec[i+4] +
				vec[i+5]*vec[i+5] +
				vec[i+6]*vec[i+6] +
				vec[i+7]*vec[i+7]
		}
		for ; i < d; i++ {
			sumSq += vec[i] * vec[i]
		}

		// 2. Compute scale = 1 / sqrt(mean(x^2) + eps)
		meanSq := sumSq * invD
		scale := float32(1.0 / math.Sqrt(float64(meanSq+eps)))

		// 3. Normalize and scale by weight
		j := 0
		for ; j <= d-8; j += 8 {
			outVec[j+0] = vec[j+0] * scale * wData[j+0]
			outVec[j+1] = vec[j+1] * scale * wData[j+1]
			outVec[j+2] = vec[j+2] * scale * wData[j+2]
			outVec[j+3] = vec[j+3] * scale * wData[j+3]
			outVec[j+4] = vec[j+4] * scale * wData[j+4]
			outVec[j+5] = vec[j+5] * scale * wData[j+5]
			outVec[j+6] = vec[j+6] * scale * wData[j+6]
			outVec[j+7] = vec[j+7] * scale * wData[j+7]
		}
		for ; j < d; j++ {
			outVec[j] = vec[j] * scale * wData[j]
		}
	}

	return nil
}

// RMSNormInPlace performs in-place RMSNorm on tensor x: x = RMSNorm(x, weight, eps).
func RMSNormInPlace(x, weight *tensor.Tensor, eps float32) error {
	return RMSNorm(x, weight, eps, x)
}

// LayerNorm computes standard Layer Normalization:
//
//	out = ((x - mean) / sqrt(var + eps)) * weight + bias
//
// weight is required [D]. bias is optional [D] (can be nil).
// In-place normalization (out == x) is safe and supported.
func LayerNorm(x, weight, bias *tensor.Tensor, eps float32, out *tensor.Tensor) error {
	if x == nil || weight == nil || out == nil {
		return errors.New("tensor: nil tensor passed to LayerNorm")
	}
	if x.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: LayerNorm requires FP32 for x and out", tensor.ErrTypeMismatch)
	}

	xShape := x.Shape
	if len(xShape) == 0 {
		return tensor.ErrInvalidShape
	}
	d := xShape[len(xShape)-1]

	if weight.NumElements() != d {
		return fmt.Errorf("%w: weight elements (%d) must match last dim of x (%d)",
			tensor.ErrDimensionMismatch, weight.NumElements(), d)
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
		return fmt.Errorf("%w: out element count (%d) must match x (%d)",
			tensor.ErrDimensionMismatch, len(outData), len(xData))
	}

	var wData []float32
	if weight.DType == tensor.DTypeFP32 {
		wData, err = weight.Float32Data()
		if err != nil {
			return err
		}
	} else if weight.DType == tensor.DTypeFP16 {
		wData = make([]float32, d)
		if err := tensor.DequantizeFP16(weight.Data, wData); err != nil {
			return err
		}
	} else {
		return fmt.Errorf("%w: weight must be FP32 or FP16", tensor.ErrTypeMismatch)
	}

	var bData []float32
	if bias != nil {
		if bias.NumElements() != d {
			return fmt.Errorf("%w: bias elements (%d) must match last dim of x (%d)",
				tensor.ErrDimensionMismatch, bias.NumElements(), d)
		}
		if bias.DType == tensor.DTypeFP32 {
			bData, err = bias.Float32Data()
			if err != nil {
				return err
			}
		} else if bias.DType == tensor.DTypeFP16 {
			bData = make([]float32, d)
			if err := tensor.DequantizeFP16(bias.Data, bData); err != nil {
				return err
			}
		} else {
			return fmt.Errorf("%w: bias must be FP32 or FP16", tensor.ErrTypeMismatch)
		}
	}

	numVectors := len(xData) / d
	invD := float32(1.0) / float32(d)

	for v := 0; v < numVectors; v++ {
		offset := v * d
		vec := xData[offset : offset+d]
		outVec := outData[offset : offset+d]

		// 1. Mean
		var sum float32 = 0
		for i := 0; i < d; i++ {
			sum += vec[i]
		}
		mean := sum * invD

		// 2. Variance
		var sumVar float32 = 0
		for i := 0; i < d; i++ {
			diff := vec[i] - mean
			sumVar += diff * diff
		}
		variance := sumVar * invD
		invStd := float32(1.0 / math.Sqrt(float64(variance+eps)))

		// 3. Normalize, weight and bias
		if bData != nil {
			for j := 0; j < d; j++ {
				outVec[j] = (vec[j]-mean)*invStd*wData[j] + bData[j]
			}
		} else {
			for j := 0; j < d; j++ {
				outVec[j] = (vec[j] - mean) * invStd * wData[j]
			}
		}
	}

	return nil
}

// LayerNormInPlace performs in-place LayerNorm on tensor x: x = LayerNorm(x, weight, bias, eps).
func LayerNormInPlace(x, weight, bias *tensor.Tensor, eps float32) error {
	return LayerNorm(x, weight, bias, eps, x)
}

