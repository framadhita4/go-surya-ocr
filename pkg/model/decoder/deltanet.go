package decoder

import (
	"math"

	"github.com/framadhita/go-surya-ocr/pkg/engine/compute"
	"github.com/framadhita/go-surya-ocr/pkg/engine/pool"
	"github.com/framadhita/go-surya-ocr/pkg/engine/simd"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

func softplus(x float32) float32 {
	if x > 20.0 {
		return x
	}
	if x < -20.0 {
		return float32(math.Exp(float64(x)))
	}
	return float32(math.Log(1.0 + math.Exp(float64(x))))
}

func sigmoid(x float32) float32 {
	if x > 20.0 {
		return 1.0
	}
	if x < -20.0 {
		return 0.0
	}
	return float32(1.0 / (1.0 + math.Exp(float64(-x))))
}

func silu(x float32) float32 {
	return x * sigmoid(x)
}

// StepGatedDeltaNet executes one autoregressive step of the Gated DeltaNet layer for a single token:
//
// 1. RMSNorm on input x
// 2. Linear projections: qkv [6144], z [2048], a [16], b [16]
// 3. Causal 1D Depthwise Convolution on qkv with SiLU activation
// 4. Per-head associative matrix state update via Gated Delta Rule
// 5. Query memory readout + RMSNorm + Gate modulation with z
// 6. Linear output projection [2048] -> [1024]
func StepGatedDeltaNet(x *tensor.Tensor, w *SSMLayerWeights, state *SSMState, cfg *DecoderConfig, out *tensor.Tensor, scratchOpt ...*DecoderScratch) error {
	embDim := cfg.EmbeddingLength
	innerDim := cfg.SSMInnerSize  // 2048
	convDim := 3 * innerDim       // 6144
	numHeads := cfg.SSMGroupCount // 16
	stateDim := cfg.SSMStateSize  // 128

	var scratch *DecoderScratch
	if len(scratchOpt) > 0 {
		scratch = scratchOpt[0]
	}

	var xNormBuf, qkvBuf, zBuf, aBuf, bBuf, yTensor *tensor.Tensor
	var yConcat, qkvConv, yHead []float32

	if scratch != nil && scratch.SSMXNorm != nil {
		xNormBuf = scratch.SSMXNorm
		qkvBuf = scratch.SSMQKV
		zBuf = scratch.SSMZ
		aBuf = scratch.SSMA
		bBuf = scratch.SSMB
		yTensor = scratch.SSMY
		yConcat = scratch.YConcat
		qkvConv = scratch.QKVConv
		yHead = scratch.YHead
	} else {
		var err error
		xNormBuf, err = tensor.NewAllocatedTensor([]int{embDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		qkvBuf, err = tensor.NewAllocatedTensor([]int{convDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		zBuf, err = tensor.NewAllocatedTensor([]int{innerDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		aBuf, err = tensor.NewAllocatedTensor([]int{numHeads}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		bBuf, err = tensor.NewAllocatedTensor([]int{numHeads}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		yTensor, err = tensor.NewAllocatedTensor([]int{innerDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		yConcat = make([]float32, innerDim)
		qkvConv = make([]float32, convDim)
		yHead = make([]float32, stateDim)
	}

	if err := compute.RMSNorm(x, w.AttnNormWeight, cfg.RMSEpsilon, xNormBuf); err != nil {
		return err
	}

	// 2. Projections
	if err := compute.MatMulVec(w.AttnQKVWeight, xNormBuf, qkvBuf); err != nil {
		return err
	}
	if err := compute.MatMulVec(w.AttnGateWeight, xNormBuf, zBuf); err != nil {
		return err
	}
	if err := compute.MatMulVec(w.SSMAlphaWeight, xNormBuf, aBuf); err != nil {
		return err
	}
	if err := compute.MatMulVec(w.SSMBetaWeight, xNormBuf, bBuf); err != nil {
		return err
	}

	qkvData, _ := qkvBuf.Float32Data()
	zData, _ := zBuf.Float32Data()
	aData, _ := aBuf.Float32Data()
	bData, _ := bBuf.Float32Data()

	aLogData, _ := w.SSMALog.Float32Data()
	dtBiasData, _ := w.SSMDTBias.Float32Data()
	convWeights, _ := w.SSMConv1DWeight.Float32Data()

	// 3. Causal 1D Depthwise Convolution
	// convBuf has 3 history steps: h0 (t-3), h1 (t-2), h2 (t-1). Current token is h3 (t).
	h0 := state.ConvBuf[0*convDim : 1*convDim]
	h1 := state.ConvBuf[1*convDim : 2*convDim]
	h2 := state.ConvBuf[2*convDim : 3*convDim]

	for c := 0; c < convDim; c++ {
		wOffset := c * 4
		val := convWeights[wOffset+0]*h0[c] +
			convWeights[wOffset+1]*h1[c] +
			convWeights[wOffset+2]*h2[c] +
			convWeights[wOffset+3]*qkvData[c]

		// Update history buffer
		h0[c] = h1[c]
		h1[c] = h2[c]
		h2[c] = qkvData[c]

		qkvConv[c] = simd.FastSiLU(val)
	}

	// 4. Unpack Q, K, V
	qRaw := qkvConv[0*innerDim : 1*innerDim]
	kRaw := qkvConv[1*innerDim : 2*innerDim]
	vRaw := qkvConv[2*innerDim : 3*innerDim]

	// 5. Recurrent Delta Rule per head
	normWeight, _ := w.SSMNormWeight.Float32Data()
	matrixSize := stateDim * stateDim

	for h := 0; h < numHeads; h++ {
		// Gate computations: in GGUF, ssm_a is pre-transformed to -exp(A_log) <= 0.
		dt := simd.FastSoftplus(aData[h] + dtBiasData[h])
		decay := aLogData[h] * dt
		if decay > 0 {
			decay = 0
		}
		alpha := simd.FastExp(decay)
		beta := simd.FastSigmoid(bData[h])

		hOffset := h * stateDim
		sOffset := h * matrixSize
		headState := state.State[sOffset : sOffset+matrixSize]

		qH := qRaw[hOffset : hOffset+stateDim]
		kH := kRaw[hOffset : hOffset+stateDim]
		vH := vRaw[hOffset : hOffset+stateDim]

		// L2 normalization of Q and K
		var sumSqQ float32 = 0
		var sumSqK float32 = 0
		for d := 0; d < stateDim; d++ {
			sumSqQ += qH[d] * qH[d]
			sumSqK += kH[d] * kH[d]
		}
		invNormQ := float32(1.0 / math.Sqrt(float64(sumSqQ)+1e-6))
		invNormK := float32(1.0 / math.Sqrt(float64(sumSqK)+1e-6))
		scale := float32(1.0 / math.Sqrt(float64(stateDim)))

		var qNorm [128]float32
		var kNorm [128]float32
		for d := 0; d < stateDim; d++ {
			qNorm[d] = qH[d] * invNormQ * scale
			kNorm[d] = kH[d] * invNormK
		}

		// Recurrent Gated Delta Rule per row:
		// 1. Decay the state matrix: S = alpha * S
		// 2. Memory prediction from decayed state: v_hat = S * k
		// 3. State update via outer product: S = S + beta * (v - v_hat) (x) k
		// 4. Memory readout: y = S * q
		for i := 0; i < stateDim; i++ {
			sRow := headState[i*stateDim : (i+1)*stateDim]
			for j := 0; j < stateDim; j++ {
				sRow[j] *= alpha
			}

			vPred := simd.DotProductFP32(sRow, kNorm[:])

			betaErr := beta * (vH[i] - vPred)
			for j := 0; j < stateDim; j++ {
				sRow[j] += betaErr * kNorm[j]
			}

			yHead[i] = simd.DotProductFP32(sRow, qNorm[:])
		}

		// D. Head RMSNorm
		var sumSq float32 = 0
		for i := 0; i < stateDim; i++ {
			sumSq += yHead[i] * yHead[i]
		}
		rmsScale := float32(1.0 / math.Sqrt(float64(sumSq/float32(stateDim)+cfg.RMSEpsilon)))

		yHeadNorm := yConcat[hOffset : hOffset+stateDim]
		for i := 0; i < stateDim; i++ {
			yHeadNorm[i] = yHead[i] * rmsScale * normWeight[i]
		}
	}

	// 6. Gate modulation with z
	simd.SiLUMultiplyInPlace(yConcat, zData)

	// 7. Output linear projection [2048] -> [1024]
	yData, _ := yTensor.Float32Data()
	copy(yData, yConcat)

	return compute.MatMulVec(w.SSMOutWeight, yTensor, out)
}

// ForwardBatchedDeltaNet executes Gated DeltaNet for a batch of N tokens during prefill.
// Projections and final output are computed in parallel via batched GEMM (MatMulTransposeB),
// and the recurrent state update is evaluated sequentially across the tokens.
func ForwardBatchedDeltaNet(
	x *tensor.Tensor,
	w *SSMLayerWeights,
	state *SSMState,
	cfg *DecoderConfig,
	out *tensor.Tensor,
	scratch *DecoderBatchedScratch,
) error {
	n := x.Shape[0]
	embDim := cfg.EmbeddingLength
	innerDim := cfg.SSMInnerSize  // 2048
	convDim := 3 * innerDim       // 6144
	numHeads := cfg.SSMGroupCount // 16
	stateDim := cfg.SSMStateSize  // 128
	matrixSize := stateDim * stateDim

	var xNormBuf, qkvBuf, zBuf, aBuf, bBuf, yTensor *tensor.Tensor
	if scratch != nil && scratch.MaxTokens >= n {
		xNormBuf = scratch.XNorm
		qkvBuf = scratch.SSMQKV
		zBuf = scratch.SSMZ
		aBuf = scratch.SSMA
		bBuf = scratch.SSMB
		yTensor = scratch.SSMY
	} else {
		var err error
		xNormBuf, err = tensor.NewAllocatedTensor([]int{n, embDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		qkvBuf, err = tensor.NewAllocatedTensor([]int{n, convDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		zBuf, err = tensor.NewAllocatedTensor([]int{n, innerDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		aBuf, err = tensor.NewAllocatedTensor([]int{n, numHeads}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		bBuf, err = tensor.NewAllocatedTensor([]int{n, numHeads}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		yTensor, err = tensor.NewAllocatedTensor([]int{n, innerDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
	}

	// 1. RMSNorm on all N input tokens
	if err := compute.RMSNorm(x, w.AttnNormWeight, cfg.RMSEpsilon, xNormBuf); err != nil {
		return err
	}

	// 2. Batched Projections via MatMulTransposeB (GEMM)
	if err := compute.MatMulTransposeB(xNormBuf, w.AttnQKVWeight, qkvBuf); err != nil {
		return err
	}
	if err := compute.MatMulTransposeB(xNormBuf, w.AttnGateWeight, zBuf); err != nil {
		return err
	}
	if err := compute.MatMulTransposeB(xNormBuf, w.SSMAlphaWeight, aBuf); err != nil {
		return err
	}
	if err := compute.MatMulTransposeB(xNormBuf, w.SSMBetaWeight, bBuf); err != nil {
		return err
	}

	qkvData, _ := qkvBuf.Float32Data()
	zData, _ := zBuf.Float32Data()
	aData, _ := aBuf.Float32Data()
	bData, _ := bBuf.Float32Data()
	yData, _ := yTensor.Float32Data()

	aLogData, _ := w.SSMALog.Float32Data()
	dtBiasData, _ := w.SSMDTBias.Float32Data()
	convWeights, _ := w.SSMConv1DWeight.Float32Data()
	normWeight, _ := w.SSMNormWeight.Float32Data()

	h0 := state.ConvBuf[0*convDim : 1*convDim]
	h1 := state.ConvBuf[1*convDim : 2*convDim]
	h2 := state.ConvBuf[2*convDim : 3*convDim]

	// 3a. Causal 1D Convolution over all N tokens
	var qkvConvAll []float32
	if scratch != nil && len(scratch.QKVConvAll) >= n*convDim {
		qkvConvAll = scratch.QKVConvAll[:n*convDim]
	} else {
		qkvConvAll = make([]float32, n*convDim)
	}
	for t := 0; t < n; t++ {
		qkvT := qkvData[t*convDim : (t+1)*convDim]
		convT := qkvConvAll[t*convDim : (t+1)*convDim]

		for c := 0; c < convDim; c++ {
			wOffset := c * 4
			val := convWeights[wOffset+0]*h0[c] +
				convWeights[wOffset+1]*h1[c] +
				convWeights[wOffset+2]*h2[c] +
				convWeights[wOffset+3]*qkvT[c]

			h0[c] = h1[c]
			h1[c] = h2[c]
			h2[c] = qkvT[c]

			convT[c] = simd.FastSiLU(val)
		}
	}

	// 3b. Parallel per-head recurrence across the 16 independent heads
	pool.ParallelFor(numHeads, 1, func(startHead, endHead int) {
		var yHead [128]float32
		var qNorm, kNorm [128]float32

		for h := startHead; h < endHead; h++ {
			hOffset := h * stateDim
			sOffset := h * matrixSize
			headState := state.State[sOffset : sOffset+matrixSize]

			for t := 0; t < n; t++ {
				qRaw := qkvConvAll[t*convDim : t*convDim+innerDim]
				kRaw := qkvConvAll[t*convDim+innerDim : t*convDim+2*innerDim]
				vRaw := qkvConvAll[t*convDim+2*innerDim : t*convDim+3*innerDim]

				qH := qRaw[hOffset : hOffset+stateDim]
				kH := kRaw[hOffset : hOffset+stateDim]
				vH := vRaw[hOffset : hOffset+stateDim]

				aTH := aData[t*numHeads+h]
				bTH := bData[t*numHeads+h]

				dt := simd.FastSoftplus(aTH + dtBiasData[h])
				decay := aLogData[h] * dt
				if decay > 0 {
					decay = 0
				}
				alpha := simd.FastExp(decay)
				beta := simd.FastSigmoid(bTH)

				var sumSqQ, sumSqK float32
				for d := 0; d < stateDim; d++ {
					sumSqQ += qH[d] * qH[d]
					sumSqK += kH[d] * kH[d]
				}
				invNormQ := float32(1.0 / math.Sqrt(float64(sumSqQ)+1e-6))
				invNormK := float32(1.0 / math.Sqrt(float64(sumSqK)+1e-6))
				scale := float32(1.0 / math.Sqrt(float64(stateDim)))

				for d := 0; d < stateDim; d++ {
					qNorm[d] = qH[d] * invNormQ * scale
					kNorm[d] = kH[d] * invNormK
				}

				for i := 0; i < stateDim; i++ {
					sRow := headState[i*stateDim : (i+1)*stateDim]
					for j := 0; j < stateDim; j++ {
						sRow[j] *= alpha
					}

					vPred := simd.DotProductFP32(sRow, kNorm[:])

					betaErr := beta * (vH[i] - vPred)
					for j := 0; j < stateDim; j++ {
						sRow[j] += betaErr * kNorm[j]
					}

					yHead[i] = simd.DotProductFP32(sRow, qNorm[:])
				}

				// Head RMSNorm
				var sumSq float32
				for i := 0; i < stateDim; i++ {
					sumSq += yHead[i] * yHead[i]
				}
				rmsScale := float32(1.0 / math.Sqrt(float64(sumSq/float32(stateDim)+cfg.RMSEpsilon)))

				yHeadNorm := yData[t*innerDim+hOffset : t*innerDim+hOffset+stateDim]
				for i := 0; i < stateDim; i++ {
					yHeadNorm[i] = yHead[i] * rmsScale * normWeight[i]
				}
			}
		}
	})

	// 3c. Gate modulation with z
	totalElements := n * innerDim
	simd.SiLUMultiplyInPlace(yData[:totalElements], zData[:totalElements])

	// 4. Batched output linear projection [N, 2048] -> [N, 1024]
	return compute.MatMulTransposeB(yTensor, w.SSMOutWeight, out)
}
