package decoder

import (
	"github.com/framadhita/go-surya-ocr/pkg/engine/compute"
	"github.com/framadhita/go-surya-ocr/pkg/engine/simd"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

// StepSwiGLU computes the SwiGLU feed-forward network forward pass for a single token:
//
//	FFN(x) = W_down( SiLU(W_gate * x) * (W_up * x) )
//
// x has shape [1024]
// wGate has shape [3584, 1024]
// wUp has shape [3584, 1024]
// wDown has shape [1024, 3584]
// out has shape [1024]
func StepSwiGLU(x *tensor.Tensor, wGate, wUp, wDown *tensor.Tensor, ffnDim int, out *tensor.Tensor, scratchOpt ...*DecoderScratch) error {
	var scratch *DecoderScratch
	if len(scratchOpt) > 0 {
		scratch = scratchOpt[0]
	}

	var gateBuf, upBuf *tensor.Tensor
	if scratch != nil && scratch.FFNGate != nil && scratch.FFNUp != nil {
		gateBuf = scratch.FFNGate
		upBuf = scratch.FFNUp
	} else {
		var err error
		gateBuf, err = tensor.NewAllocatedTensor([]int{ffnDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		upBuf, err = tensor.NewAllocatedTensor([]int{ffnDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
	}
	if err := compute.MatMulVec(wGate, x, gateBuf); err != nil {
		return err
	}

	if err := compute.MatMulVec(wUp, x, upBuf); err != nil {
		return err
	}

	gateData, _ := gateBuf.Float32Data()
	upData, _ := upBuf.Float32Data()
	simd.SwiGLUInPlace(gateData[:ffnDim], upData[:ffnDim])

	return compute.MatMulVec(wDown, gateBuf, out)
}

// ForwardBatchedSwiGLU computes the SwiGLU feed-forward network forward pass for N tokens:
//
//	FFN(x) = W_down( SiLU(W_gate * x) * (W_up * x) )
//
// x has shape [N, 1024]
// wGate has shape [3584, 1024]
// wUp has shape [3584, 1024]
// wDown has shape [1024, 3584]
// out has shape [N, 1024]
func ForwardBatchedSwiGLU(x *tensor.Tensor, wGate, wUp, wDown *tensor.Tensor, ffnDim int, out *tensor.Tensor, gateBufOpt, upBufOpt *tensor.Tensor) error {
	n := x.Shape[0]
	gateBuf := gateBufOpt
	upBuf := upBufOpt

	if gateBuf == nil {
		var err error
		gateBuf, err = tensor.NewAllocatedTensor([]int{n, ffnDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
	}
	if upBuf == nil {
		var err error
		upBuf, err = tensor.NewAllocatedTensor([]int{n, ffnDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
	}

	// 1. gate = x * wGate^T [N, 3584]
	if err := compute.MatMulTransposeB(x, wGate, gateBuf); err != nil {
		return err
	}
	// 2. up = x * wUp^T [N, 3584]
	if err := compute.MatMulTransposeB(x, wUp, upBuf); err != nil {
		return err
	}

	// 3. gate = silu(gate) * up (in-place)
	gateData, _ := gateBuf.Float32Data()
	upData, _ := upBuf.Float32Data()
	simd.SwiGLUInPlace(gateData, upData)

	// 4. out = gate * wDown^T [N, 1024]
	return compute.MatMulTransposeB(gateBuf, wDown, out)
}

