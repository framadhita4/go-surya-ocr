package compute

import (
	"errors"
	"fmt"
	"math"

	"github.com/framadhita/go-surya-ocr/pkg/engine/simd"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

var ErrAttentionShapeMismatch = errors.New("tensor: attention shape mismatch")

// AttentionConfig holds hyperparameter configuration for scaled dot-product attention.
type AttentionConfig struct {
	NumHeads   int
	NumHeadsKV int
	HeadDim    int
	Scale      float32 // If 0, defaults to 1.0 / sqrt(HeadDim)
	IsCausal   bool
}

// ScaledDotProductAttention computes Multi-Head Attention (MHA) or Grouped-Query Attention (GQA):
//
//	Attention(Q, K, V) = Softmax(Q * K^T * scale + mask) * V
//
// Q is expected to have shape [SeqLenQ, NumHeads * HeadDim]
// K is expected to have shape [SeqLenK, NumHeadsKV * HeadDim]
// V is expected to have shape [SeqLenK, NumHeadsKV * HeadDim]
// out is expected to have shape [SeqLenQ, NumHeads * HeadDim]
// All tensors must have tensor.DTypeFP32.
func ScaledDotProductAttention(q, k, v *tensor.Tensor, cfg AttentionConfig, out *tensor.Tensor) error {
	if q == nil || k == nil || v == nil || out == nil {
		return errors.New("tensor: nil tensor passed to ScaledDotProductAttention")
	}
	if q.DType != tensor.DTypeFP32 || k.DType != tensor.DTypeFP32 || v.DType != tensor.DTypeFP32 || out.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: ScaledDotProductAttention requires FP32", tensor.ErrTypeMismatch)
	}

	if cfg.NumHeads <= 0 || cfg.HeadDim <= 0 {
		return fmt.Errorf("%w: invalid numHeads (%d) or headDim (%d)", ErrAttentionShapeMismatch, cfg.NumHeads, cfg.HeadDim)
	}
	if cfg.NumHeadsKV <= 0 {
		cfg.NumHeadsKV = cfg.NumHeads
	}
	if cfg.NumHeads%cfg.NumHeadsKV != 0 {
		return fmt.Errorf("%w: NumHeads (%d) must be divisible by NumHeadsKV (%d)",
			ErrAttentionShapeMismatch, cfg.NumHeads, cfg.NumHeadsKV)
	}

	qDim := cfg.NumHeads * cfg.HeadDim
	kvDim := cfg.NumHeadsKV * cfg.HeadDim

	if q.NumElements()%qDim != 0 {
		return fmt.Errorf("%w: Q element count %d not divisible by %d", tensor.ErrDimensionMismatch, q.NumElements(), qDim)
	}
	if k.NumElements()%kvDim != 0 {
		return fmt.Errorf("%w: K element count %d not divisible by %d", tensor.ErrDimensionMismatch, k.NumElements(), kvDim)
	}
	if v.NumElements()%kvDim != 0 {
		return fmt.Errorf("%w: V element count %d not divisible by %d", tensor.ErrDimensionMismatch, v.NumElements(), kvDim)
	}

	seqLenQ := q.NumElements() / qDim
	seqLenK := k.NumElements() / kvDim
	if v.NumElements()/kvDim != seqLenK {
		return fmt.Errorf("%w: V seqLen (%d) must match K seqLen (%d)",
			tensor.ErrDimensionMismatch, v.NumElements()/kvDim, seqLenK)
	}
	if out.NumElements() != q.NumElements() {
		return fmt.Errorf("%w: out element count %d must match Q %d",
			tensor.ErrDimensionMismatch, out.NumElements(), q.NumElements())
	}

	scale := cfg.Scale
	if scale == 0 {
		scale = float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))
	}

	qData, err := q.Float32Data()
	if err != nil {
		return err
	}
	kData, err := k.Float32Data()
	if err != nil {
		return err
	}
	vData, err := v.Float32Data()
	if err != nil {
		return err
	}
	outData, err := out.Float32Data()
	if err != nil {
		return err
	}

	headsPerKV := cfg.NumHeads / cfg.NumHeadsKV
	headDim := cfg.HeadDim

	// Pre-transpose K and V into head-contiguous layout [NumHeadsKV, SeqLenK, HeadDim]
	// so that key and value vectors for a head are strictly contiguous in memory,
	// enabling hardware prefetching and cache-line locality.
	kTransposed := make([]float32, seqLenK*kvDim)
	vTransposed := make([]float32, seqLenK*kvDim)
	for j := 0; j < seqLenK; j++ {
		for kvh := 0; kvh < cfg.NumHeadsKV; kvh++ {
			srcOffset := j*kvDim + kvh*headDim
			dstOffset := (kvh*seqLenK + j) * headDim
			copy(kTransposed[dstOffset:dstOffset+headDim], kData[srcOffset:srcOffset+headDim])
			copy(vTransposed[dstOffset:dstOffset+headDim], vData[srcOffset:srcOffset+headDim])
		}
	}

	// If headDim == 64 and MHA (NumHeads == NumHeadsKV), parallelize across heads for maximum cache locality
	if headDim == 64 && cfg.NumHeads == cfg.NumHeadsKV {
		parallelFor(cfg.NumHeads, 1, func(hStart, hEnd int) {
			scores := make([]float32, seqLenK)
			for h := hStart; h < hEnd; h++ {
				kHeadStart := (h * seqLenK) * headDim
				vHeadStart := (h * seqLenK) * headDim

				for i := 0; i < seqLenQ; i++ {
					qHeadOffset := i*qDim + h*headDim
					qVec := qData[qHeadOffset : qHeadOffset+headDim]
					outHeadOffset := i*qDim + h*headDim
					outVec := outData[outHeadOffset : outHeadOffset+headDim]

					limit := seqLenK
					if cfg.IsCausal && i < seqLenK {
						limit = i + 1
					}

					simd.AttentionQKT64(scores, qVec, kTransposed[kHeadStart:], scale, seqLenK, limit)

					maxScore := float32(-math.MaxFloat32)
					for j := 0; j < limit; j++ {
						if scores[j] > maxScore {
							maxScore = scores[j]
						}
					}
					var sumExp float32
					for j := 0; j < limit; j++ {
						e := simd.FastExp(scores[j] - maxScore)
						scores[j] = e
						sumExp += e
					}
					invSum := float32(1.0) / sumExp
					for j := 0; j < limit; j++ {
						scores[j] *= invSum
					}

					simd.AttentionPV64(outVec, scores, vTransposed[vHeadStart:], limit)
				}
			}
		})
		return nil
	}

	// Parallelize across query tokens using persistent worker pool.
	// Use chunk size of 16 to minimize scheduling overhead and avoid per-token heap allocations.
	parallelFor(seqLenQ, 16, func(qStart, qEnd int) {
		scores := make([]float32, seqLenK)

		for i := qStart; i < qEnd; i++ {
			qRowOffset := i * qDim
			outRowOffset := i * qDim

			for h := 0; h < cfg.NumHeads; h++ {
				kvHead := h / headsPerKV
				qHeadOffset := qRowOffset + h*headDim
				qVec := qData[qHeadOffset : qHeadOffset+headDim]

				kHeadStart := (kvHead * seqLenK) * headDim
				vHeadStart := (kvHead * seqLenK) * headDim
				outHeadOffset := outRowOffset + h*headDim
				outVec := outData[outHeadOffset : outHeadOffset+headDim]

				limit := seqLenK
				if cfg.IsCausal && i < seqLenK {
					limit = i + 1
				}

				if headDim == 64 {
					// Optimized AVX2 path for headDim == 64 (ViT standard)
					simd.AttentionQKT64(scores, qVec, kTransposed[kHeadStart:], scale, seqLenK, limit)

					maxScore := float32(-math.MaxFloat32)
					for j := 0; j < limit; j++ {
						if scores[j] > maxScore {
							maxScore = scores[j]
						}
					}
					var sumExp float32
					for j := 0; j < limit; j++ {
						e := simd.FastExp(scores[j] - maxScore)
						scores[j] = e
						sumExp += e
					}
					invSum := float32(1.0) / sumExp
					for j := 0; j < limit; j++ {
						scores[j] *= invSum
					}

					simd.AttentionPV64(outVec, scores, vTransposed[vHeadStart:], limit)
					continue
				}

				maxScore := float32(-math.MaxFloat32)
				validCount := 0

				// 1. Compute dot product Q[i, h] . K[j, kvHead] * scale
				for j := 0; j < seqLenK; j++ {
					if cfg.IsCausal && j > i {
						scores[j] = float32(-1e9)
						continue
					}

					kVec := kTransposed[kHeadStart+j*headDim : kHeadStart+(j+1)*headDim]
					dot := simd.DotProductFP32(qVec, kVec)
					score := dot * scale
					scores[j] = score
					if score > maxScore {
						maxScore = score
					}
					validCount++
				}

				// 2. Softmax over scores
				var sumExp float32 = 0
				if validCount > 0 {
					for j := 0; j < seqLenK; j++ {
						if cfg.IsCausal && j > i {
							scores[j] = 0
							continue
						}
						e := simd.FastExp(scores[j] - maxScore)
						scores[j] = e
						sumExp += e
					}
					invSum := float32(1.0) / sumExp
					for j := 0; j < seqLenK; j++ {
						if cfg.IsCausal && j > i {
							scores[j] = 0
							continue
						}
						scores[j] *= invSum
					}
				}

				// 3. Accumulate weighted values: sum_j (probs[j] * V[j, kvHead])
				// Clear output head
				for d := 0; d < headDim; d++ {
					outVec[d] = 0
				}

				for j := 0; j < seqLenK; j++ {
					pj := scores[j]
					if pj == 0 {
						continue
					}
					vVec := vTransposed[vHeadStart+j*headDim : vHeadStart+(j+1)*headDim]

					d := 0
					for ; d <= headDim-8; d += 8 {
						outVec[d+0] += pj * vVec[d+0]
						outVec[d+1] += pj * vVec[d+1]
						outVec[d+2] += pj * vVec[d+2]
						outVec[d+3] += pj * vVec[d+3]
						outVec[d+4] += pj * vVec[d+4]
						outVec[d+5] += pj * vVec[d+5]
						outVec[d+6] += pj * vVec[d+6]
						outVec[d+7] += pj * vVec[d+7]
					}
					for ; d < headDim; d++ {
						outVec[d] += pj * vVec[d]
					}
				}
				}
			}
		})

	return nil
}
