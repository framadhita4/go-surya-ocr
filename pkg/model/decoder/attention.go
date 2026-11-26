package decoder

import (
	"github.com/framadhita/go-surya-ocr/pkg/engine/compute"
	"github.com/framadhita/go-surya-ocr/pkg/engine/memory"
	"github.com/framadhita/go-surya-ocr/pkg/engine/pool"
	"github.com/framadhita/go-surya-ocr/pkg/engine/simd"
	"math"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

// StepFullAttention executes one autoregressive step of the Full Attention layer for a single token:
//
// 1. RMSNorm on input x
// 2. Linear projections: Q_gate [4096] (Q: 2048, Gate: 2048), K [512], V [512]
// 3. Head-wise RMSNorm on Q and K
// 4. RoPE / MROPE on Q and K
// 5. Append K and V to KV Cache
// 6. Grouped-Query Attention (GQA) over cached history [0 ... pos]
// 7. Modulate attention output with sigmoid(Gate)
// 8. Linear output projection [2048] -> [1024]
func StepFullAttention(
	x *tensor.Tensor,
	w *FullAttentionLayerWeights,
	pos int,
	gridPos [3]int,
	kvCache *memory.KVCache,
	kvLayerIdx int,
	cfg *DecoderConfig,
	out *tensor.Tensor,
	scratchOpt ...*DecoderScratch,
) error {
	embDim := cfg.EmbeddingLength
	numHeads := cfg.HeadCount     // 8
	numHeadsKV := cfg.HeadCountKV // 2
	headDim := cfg.HeadDim        // 256
	qDim := numHeads * headDim    // 2048
	kvDim := numHeadsKV * headDim // 512
	qGateDim := 2 * qDim          // 4096
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	var scratch *DecoderScratch
	if len(scratchOpt) > 0 {
		scratch = scratchOpt[0]
	}

	var xNorm, qGateBuf, kBuf, vBuf, qBuf, oTensor *tensor.Tensor
	var gateData, oConcat, scores []float32

	seqLenHistory := pos + 1

	if scratch != nil && scratch.AttnXNorm != nil {
		xNorm = scratch.AttnXNorm
		qGateBuf = scratch.AttnQGate
		kBuf = scratch.AttnK
		vBuf = scratch.AttnV
		qBuf = scratch.AttnQ
		oTensor = scratch.AttnOutT
		gateData = scratch.GateData
		oConcat = scratch.OConcat
		if len(scratch.Scores) >= seqLenHistory {
			scores = scratch.Scores[:seqLenHistory]
		} else {
			scores = make([]float32, seqLenHistory)
		}
	} else {
		var err error
		xNorm, err = tensor.NewAllocatedTensor([]int{embDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		qGateBuf, err = tensor.NewAllocatedTensor([]int{qGateDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		kBuf, err = tensor.NewAllocatedTensor([]int{kvDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		vBuf, err = tensor.NewAllocatedTensor([]int{kvDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		qBuf, err = tensor.NewAllocatedTensor([]int{numHeads, headDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		oTensor, err = tensor.NewAllocatedTensor([]int{qDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		gateData = make([]float32, qDim)
		oConcat = make([]float32, qDim)
		scores = make([]float32, seqLenHistory)
	}

	// 1. Input RMSNorm
	if err := compute.RMSNorm(x, w.AttnNormWeight, cfg.RMSEpsilon, xNorm); err != nil {
		return err
	}

	// 2. Q_gate, K, V Projections
	if err := compute.MatMulVec(w.AttnQWeight, xNorm, qGateBuf); err != nil {
		return err
	}
	if err := compute.MatMulVec(w.AttnKWeight, xNorm, kBuf); err != nil {
		return err
	}
	if err := compute.MatMulVec(w.AttnVWeight, xNorm, vBuf); err != nil {
		return err
	}

	qGateData, _ := qGateBuf.Float32Data()
	qData, _ := qBuf.Float32Data()

	for h := 0; h < numHeads; h++ {
		srcOffset := h * 2 * headDim
		dstOffset := h * headDim
		copy(qData[dstOffset:dstOffset+headDim], qGateData[srcOffset:srcOffset+headDim])
		copy(gateData[dstOffset:dstOffset+headDim], qGateData[srcOffset+headDim:srcOffset+2*headDim])
	}

	kData, _ := kBuf.Float32Data()
	vData, _ := vBuf.Float32Data()

	// 3. Head-wise RMSNorm on Q and K
	qNormW, _ := w.AttnQNormWeight.Float32Data()
	for h := 0; h < numHeads; h++ {
		head := qData[h*headDim : (h+1)*headDim]
		var sumSq float32 = 0
		for d := 0; d < headDim; d++ {
			sumSq += head[d] * head[d]
		}
		rmsScale := float32(1.0 / math.Sqrt(float64(sumSq/float32(headDim)+cfg.RMSEpsilon)))
		for d := 0; d < headDim; d++ {
			head[d] = head[d] * rmsScale * qNormW[d]
		}
	}

	kNormW, _ := w.AttnKNormWeight.Float32Data()
	for k := 0; k < numHeadsKV; k++ {
		head := kData[k*headDim : (k+1)*headDim]
		var sumSq float32 = 0
		for d := 0; d < headDim; d++ {
			sumSq += head[d] * head[d]
		}
		rmsScale := float32(1.0 / math.Sqrt(float64(sumSq/float32(headDim)+cfg.RMSEpsilon)))
		for d := 0; d < headDim; d++ {
			head[d] = head[d] * rmsScale * kNormW[d]
		}
	}

	// 4. RoPE / MROPE rotation on Q and K
	qTensor := qBuf
	kTensor, err := tensor.NewTensor([]int{numHeadsKV, headDim}, tensor.DTypeFP32, kBuf.Data[:kvDim*4])
	if err != nil {
		return err
	}
	vTensor, err := tensor.NewTensor([]int{numHeadsKV, headDim}, tensor.DTypeFP32, vBuf.Data[:kvDim*4])
	if err != nil {
		return err
	}

	if gridPos[0] == 0 && gridPos[1] == 0 && gridPos[2] == 0 {
		_ = compute.RoPE(qTensor, pos, cfg.RoPEConfig)
		_ = compute.RoPE(kTensor, pos, cfg.RoPEConfig)
	} else {
		_ = compute.MROPE(qTensor, gridPos, cfg.RoPEConfig)
		_ = compute.MROPE(kTensor, gridPos, cfg.RoPEConfig)
	}

	// 5. Append K and V to KV Cache
	if kvCache != nil {
		if err := kvCache.Append(kvLayerIdx, kTensor, vTensor); err != nil {
			return err
		}
	}

	// 6. Grouped-Query Attention (GQA) over tokens [0 ... pos]
	headsPerKV := numHeads / numHeadsKV // 8 / 2 = 4

	var allCachedKeys, allCachedVals []float32
	if kvCache != nil {
		allCachedKeys, _ = kvCache.LayerKeysFloats(kvLayerIdx)
		allCachedVals, _ = kvCache.LayerValsFloats(kvLayerIdx)
	}

	for h := 0; h < numHeads; h++ {
		kvHead := h / headsPerKV
		qHead := qData[h*headDim : (h+1)*headDim]

		maxScore := float32(-math.MaxFloat32)

		// A. Compute dot product Q . K_j * scale
		for j := 0; j < seqLenHistory; j++ {
			var kCached []float32
			if j == pos {
				kCached = kData[kvHead*headDim : (kvHead+1)*headDim]
			} else if allCachedKeys != nil {
				offset := (j*numHeadsKV + kvHead) * headDim
				kCached = allCachedKeys[offset : offset+headDim]
			} else {
				kCached = kData[kvHead*headDim : (kvHead+1)*headDim]
			}

			dot := simd.DotProductFP32(qHead, kCached)
			s := dot * scale
			scores[j] = s
			if s > maxScore {
				maxScore = s
			}
		}

		// B. Softmax
		var sumExp float32 = 0
		for j := 0; j < seqLenHistory; j++ {
			e := simd.FastExp(scores[j] - maxScore)
			scores[j] = e
			sumExp += e
		}
		invSum := float32(1.0) / sumExp
		for j := 0; j < seqLenHistory; j++ {
			scores[j] *= invSum
		}

		// C. Weighted sum of V_j
		oHead := oConcat[h*headDim : (h+1)*headDim]
		for d := 0; d < headDim; d++ {
			oHead[d] = 0
		}

		for j := 0; j < seqLenHistory; j++ {
			pj := scores[j]
			if pj == 0 {
				continue
			}

			var vCached []float32
			if j == pos {
				vCached = vData[kvHead*headDim : (kvHead+1)*headDim]
			} else if allCachedVals != nil {
				offset := (j*numHeadsKV + kvHead) * headDim
				vCached = allCachedVals[offset : offset+headDim]
			} else {
				vCached = vData[kvHead*headDim : (kvHead+1)*headDim]
			}

			d := 0
			for ; d <= headDim-8; d += 8 {
				oHead[d+0] += pj * vCached[d+0]
				oHead[d+1] += pj * vCached[d+1]
				oHead[d+2] += pj * vCached[d+2]
				oHead[d+3] += pj * vCached[d+3]
				oHead[d+4] += pj * vCached[d+4]
				oHead[d+5] += pj * vCached[d+5]
				oHead[d+6] += pj * vCached[d+6]
				oHead[d+7] += pj * vCached[d+7]
			}
			for ; d < headDim; d++ {
				oHead[d] += pj * vCached[d]
			}
		}
	}

	// 7. Modulate with sigmoid(Gate)
	for i := 0; i < qDim; i++ {
		oConcat[i] *= simd.FastSigmoid(gateData[i])
	}

	// 8. Output linear projection [2048] -> [1024]
	od, _ := oTensor.Float32Data()
	copy(od, oConcat)

	return compute.MatMulVec(w.AttnOutputWeight, oTensor, out)
}

// ForwardBatchedAttention executes Full Attention for a batch of N tokens during prefill.
// Projections (Q_gate, K, V) and final output projection are computed via batched GEMM (MatMulTransposeB).
// Head RMSNorm, RoPE/M-RoPE, KV Cache append, and Grouped-Query Attention are evaluated across the batch.
func ForwardBatchedAttention(
	x *tensor.Tensor,
	w *FullAttentionLayerWeights,
	startPos int,
	gridPositions [][3]int,
	kvCache *memory.KVCache,
	kvLayerIdx int,
	cfg *DecoderConfig,
	out *tensor.Tensor,
	scratch *DecoderBatchedScratch,
) error {
	n := x.Shape[0]
	embDim := cfg.EmbeddingLength
	numHeads := cfg.HeadCount     // 8
	numHeadsKV := cfg.HeadCountKV // 2
	headDim := cfg.HeadDim        // 256
	qDim := numHeads * headDim    // 2048
	kvDim := numHeadsKV * headDim // 512
	qGateDim := 2 * qDim          // 4096
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	headsPerKV := numHeads / numHeadsKV // 4

	var xNormBuf, qGateBuf, kBuf, vBuf, oTensor *tensor.Tensor
	if scratch != nil && scratch.MaxTokens >= n {
		xNormBuf = scratch.XNorm
		qGateBuf = scratch.AttnQGate
		kBuf = scratch.AttnK
		vBuf = scratch.AttnV
		oTensor = scratch.AttnO
	} else {
		var err error
		xNormBuf, err = tensor.NewAllocatedTensor([]int{n, embDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		qGateBuf, err = tensor.NewAllocatedTensor([]int{n, qGateDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		kBuf, err = tensor.NewAllocatedTensor([]int{n, kvDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		vBuf, err = tensor.NewAllocatedTensor([]int{n, kvDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		oTensor, err = tensor.NewAllocatedTensor([]int{n, qDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
	}

	// 1. RMSNorm on all N input tokens
	if err := compute.RMSNorm(x, w.AttnNormWeight, cfg.RMSEpsilon, xNormBuf); err != nil {
		return err
	}

	// 2. Batched Q_gate, K, V Projections via MatMulTransposeB (GEMM)
	if err := compute.MatMulTransposeB(xNormBuf, w.AttnQWeight, qGateBuf); err != nil {
		return err
	}
	if err := compute.MatMulTransposeB(xNormBuf, w.AttnKWeight, kBuf); err != nil {
		return err
	}
	if err := compute.MatMulTransposeB(xNormBuf, w.AttnVWeight, vBuf); err != nil {
		return err
	}

	qGateData, _ := qGateBuf.Float32Data()
	kData, _ := kBuf.Float32Data()
	vData, _ := vBuf.Float32Data()
	oData, _ := oTensor.Float32Data()

	qNormW, _ := w.AttnQNormWeight.Float32Data()
	kNormW, _ := w.AttnKNormWeight.Float32Data()

	var qAll, gateAll []float32
	if scratch != nil && len(scratch.AttnQAll) >= n*qDim && len(scratch.AttnGateAll) >= n*qDim {
		qAll = scratch.AttnQAll[:n*qDim]
		gateAll = scratch.AttnGateAll[:n*qDim]
	} else {
		qAll = make([]float32, n*qDim)
		gateAll = make([]float32, n*qDim)
	}

	// 3. Parallel Unpack Q/Gate, apply Head-wise RMSNorm, RoPE/M-RoPE across tokens
	pool.ParallelFor(n, 16, func(startTok, endTok int) {
		qTensor, _ := tensor.NewAllocatedTensor([]int{numHeads, headDim}, tensor.DTypeFP32)
		qTensorData, _ := qTensor.Float32Data()

		for i := startTok; i < endTok; i++ {
			pos := startPos + i
			gridPos := gridPositions[i]

			qGateRow := qGateData[i*qGateDim : (i+1)*qGateDim]
			qRow := qAll[i*qDim : (i+1)*qDim]
			gateRow := gateAll[i*qDim : (i+1)*qDim]

			for h := 0; h < numHeads; h++ {
				srcOffset := h * 2 * headDim
				dstOffset := h * headDim
				copy(qRow[dstOffset:dstOffset+headDim], qGateRow[srcOffset:srcOffset+headDim])
				copy(gateRow[dstOffset:dstOffset+headDim], qGateRow[srcOffset+headDim:srcOffset+2*headDim])
			}

			// Head RMSNorm on Q
			for h := 0; h < numHeads; h++ {
				head := qRow[h*headDim : (h+1)*headDim]
				var sumSq float32
				for d := 0; d < headDim; d++ {
					sumSq += head[d] * head[d]
				}
				rmsScale := float32(1.0 / math.Sqrt(float64(sumSq/float32(headDim)+cfg.RMSEpsilon)))
				for d := 0; d < headDim; d++ {
					head[d] = head[d] * rmsScale * qNormW[d]
				}
			}

			// Head RMSNorm on K
			kRow := kData[i*kvDim : (i+1)*kvDim]
			for k := 0; k < numHeadsKV; k++ {
				head := kRow[k*headDim : (k+1)*headDim]
				var sumSq float32
				for d := 0; d < headDim; d++ {
					sumSq += head[d] * head[d]
				}
				rmsScale := float32(1.0 / math.Sqrt(float64(sumSq/float32(headDim)+cfg.RMSEpsilon)))
				for d := 0; d < headDim; d++ {
					head[d] = head[d] * rmsScale * kNormW[d]
				}
			}

			// RoPE / M-RoPE
			copy(qTensorData, qRow)
			kTensor, _ := tensor.NewTensor([]int{numHeadsKV, headDim}, tensor.DTypeFP32, kBuf.Data[i*kvDim*4:(i+1)*kvDim*4])

			if gridPos[0] == 0 && gridPos[1] == 0 && gridPos[2] == 0 {
				_ = compute.RoPE(qTensor, pos, cfg.RoPEConfig)
				_ = compute.RoPE(kTensor, pos, cfg.RoPEConfig)
			} else {
				_ = compute.MROPE(qTensor, gridPos, cfg.RoPEConfig)
				_ = compute.MROPE(kTensor, gridPos, cfg.RoPEConfig)
			}

			copy(qRow, qTensorData)
		}
	})

	// Append all N tokens to KV cache for this layer
	if kvCache != nil {
		kTensor3D, _ := tensor.NewTensor([]int{n, numHeadsKV, headDim}, tensor.DTypeFP32, kBuf.Data[:n*kvDim*4])
		vTensor3D, _ := tensor.NewTensor([]int{n, numHeadsKV, headDim}, tensor.DTypeFP32, vBuf.Data[:n*kvDim*4])
		if err := kvCache.Append(kvLayerIdx, kTensor3D, vTensor3D); err != nil {
			return err
		}
	}

	// 4. Parallel Grouped-Query Attention (GQA) over cached history
	pool.ParallelFor(n, 8, func(startTok, endTok int) {
		scores := make([]float32, n)
		for i := startTok; i < endTok; i++ {
			seqLenHistory := i + 1
			qRow := qAll[i*qDim : (i+1)*qDim]
			oRow := oData[i*qDim : (i+1)*qDim]
			gateRow := gateAll[i*qDim : (i+1)*qDim]

			for h := 0; h < numHeads; h++ {
				kvHead := h / headsPerKV
				qHead := qRow[h*headDim : (h+1)*headDim]

				maxScore := float32(-math.MaxFloat32)
				for j := 0; j < seqLenHistory; j++ {
					kJ := kData[j*kvDim+kvHead*headDim : j*kvDim+(kvHead+1)*headDim]
					dot := simd.DotProductFP32(qHead, kJ)
					s := dot * scale
					scores[j] = s
					if s > maxScore {
						maxScore = s
					}
				}

				// Softmax
				var sumExp float32
				for j := 0; j < seqLenHistory; j++ {
					e := simd.FastExp(scores[j] - maxScore)
					scores[j] = e
					sumExp += e
				}
				invSum := float32(1.0) / sumExp
				for j := 0; j < seqLenHistory; j++ {
					scores[j] *= invSum
				}

				// Weighted sum of V_j
				oHead := oRow[h*headDim : (h+1)*headDim]
				for d := 0; d < headDim; d++ {
					oHead[d] = 0
				}
				for j := 0; j < seqLenHistory; j++ {
					pj := scores[j]
					if pj == 0 {
						continue
					}
					vJ := vData[j*kvDim+kvHead*headDim : j*kvDim+(kvHead+1)*headDim]
					d := 0
					for ; d <= headDim-8; d += 8 {
						oHead[d+0] += pj * vJ[d+0]
						oHead[d+1] += pj * vJ[d+1]
						oHead[d+2] += pj * vJ[d+2]
						oHead[d+3] += pj * vJ[d+3]
						oHead[d+4] += pj * vJ[d+4]
						oHead[d+5] += pj * vJ[d+5]
						oHead[d+6] += pj * vJ[d+6]
						oHead[d+7] += pj * vJ[d+7]
					}
					for ; d < headDim; d++ {
						oHead[d] += pj * vJ[d]
					}
				}
			}

			// Modulate with sigmoid(Gate)
			for d := 0; d < qDim; d++ {
				oRow[d] *= simd.FastSigmoid(gateRow[d])
			}
		}
	})

	// 5. Output linear projection [N, 2048] -> [N, 1024]
	return compute.MatMulTransposeB(oTensor, w.AttnOutputWeight, out)
}
