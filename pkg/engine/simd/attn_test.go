package simd

import (
	"math"
	"math/rand"
	"testing"
)

func TestAttentionQKT64_Parity(t *testing.T) {
	n := 128
	limit := 100
	scale := float32(0.125)

	q := make([]float32, 64)
	k := make([]float32, n*64)
	scoresGeneric := make([]float32, n)
	scoresAVX2 := make([]float32, n)

	r := rand.New(rand.NewSource(42))
	for i := range q {
		q[i] = r.Float32() - 0.5
	}
	for i := range k {
		k[i] = r.Float32() - 0.5
	}

	AttentionQKT64Generic(scoresGeneric, q, k, scale, n, limit)
	AttentionQKT64(scoresAVX2, q, k, scale, n, limit)

	for j := 0; j < n; j++ {
		diff := math.Abs(float64(scoresGeneric[j] - scoresAVX2[j]))
		if diff > 1e-4 {
			t.Fatalf("QKT64 mismatch at %d: generic=%f, avx2=%f (diff=%e)", j, scoresGeneric[j], scoresAVX2[j], diff)
		}
	}
}

func TestAttentionPV64_Parity(t *testing.T) {
	limit := 100
	scores := make([]float32, limit)
	v := make([]float32, limit*64)
	outGeneric := make([]float32, 64)
	outAVX2 := make([]float32, 64)

	r := rand.New(rand.NewSource(43))
	for i := range scores {
		scores[i] = r.Float32()
	}
	for i := range v {
		v[i] = r.Float32() - 0.5
	}

	AttentionPV64Generic(outGeneric, scores, v, limit)
	AttentionPV64(outAVX2, scores, v, limit)

	for d := 0; d < 64; d++ {
		diff := math.Abs(float64(outGeneric[d] - outAVX2[d]))
		if diff > 1e-4 {
			t.Fatalf("PV64 mismatch at %d: generic=%f, avx2=%f (diff=%e)", d, outGeneric[d], outAVX2[d], diff)
		}
	}
}

func BenchmarkAttentionQKT64_ViT(b *testing.B) {
	n := 2304
	q := make([]float32, 64)
	k := make([]float32, n*64)
	scores := make([]float32, n)
	scale := float32(0.125)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		AttentionQKT64(scores, q, k, scale, n, n)
	}
}

func BenchmarkAttentionPV64_ViT(b *testing.B) {
	n := 2304
	scores := make([]float32, n)
	v := make([]float32, n*64)
	out := make([]float32, 64)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		AttentionPV64(out, scores, v, n)
	}
}
