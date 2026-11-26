//go:build amd64

package simd

// AttentionQKT64 computes Q . K^T * scale for headDim 64.
func AttentionQKT64(scores []float32, q []float32, k []float32, scale float32, n int, limit int) {
	if UseAVX2 && len(q) >= 64 && len(k) >= n*64 && len(scores) >= n {
		attentionQKT64AVX2(scores, q, k, scale, n, limit)
		return
	}
	AttentionQKT64Generic(scores, q, k, scale, n, limit)
}

// AttentionPV64 computes sum(scores[j] * V[j]) for headDim 64.
func AttentionPV64(out []float32, scores []float32, v []float32, limit int) {
	if UseAVX2 && len(out) >= 64 && len(scores) >= limit && len(v) >= limit*64 {
		attentionPV64AVX2(out, scores, v, limit)
		return
	}
	AttentionPV64Generic(out, scores, v, limit)
}

func attentionQKT64AVX2(scores []float32, q []float32, k []float32, scale float32, n int, limit int)
func attentionPV64AVX2(out []float32, scores []float32, v []float32, limit int)
