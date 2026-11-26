//go:build !amd64

package simd

func AttentionQKT64(scores []float32, q []float32, k []float32, scale float32, n int, limit int) {
	AttentionQKT64Generic(scores, q, k, scale, n, limit)
}

func AttentionPV64(out []float32, scores []float32, v []float32, limit int) {
	AttentionPV64Generic(out, scores, v, limit)
}
