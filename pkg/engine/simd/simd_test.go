package simd

import (
	"math"
	"math/rand"
	"testing"
)

func TestDotProductSIMD_ParityWithGeneric(t *testing.T) {
	rng := rand.New(rand.NewSource(777))
	lengths := []int{1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 127, 128, 256, 1024, 4096}

	for _, n := range lengths {
		a := make([]float32, n)
		b := make([]float32, n)
		for i := 0; i < n; i++ {
			a[i] = float32(rng.NormFloat64())
			b[i] = float32(rng.NormFloat64())
		}

		gen := dotProductGeneric(a, b)
		avx := DotProductFP32(a, b)

		diff := math.Abs(float64(gen - avx))
		// Tolerance: floating point accumulation order differs slightly between AVX FMA and scalar sums
		if diff > 1e-4 {
			t.Fatalf("length %d: AVX2 (%f) differs from Generic (%f) by %e", n, avx, gen, diff)
		}
	}
}

func BenchmarkDotProductFP32_Generic(b *testing.B) {
	n := 1024
	a := make([]float32, n)
	bVec := make([]float32, n)
	for i := 0; i < n; i++ {
		a[i] = 1.0
		bVec[i] = 2.0
	}

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = dotProductGeneric(a, bVec)
	}
}

func BenchmarkDotProductQ4_0_SIMD(b *testing.B) {
	n := 1024
	numBlocks := n / 32
	rawBytes := make([]byte, numBlocks*18)
	bVec := make([]float32, n)
	for i := 0; i < n; i++ {
		bVec[i] = 2.0
	}
	for bIdx := 0; bIdx < numBlocks; bIdx++ {
		rawBytes[bIdx*18] = 0x00
		rawBytes[bIdx*18+1] = 0x3C
	}

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = DotProductQ4_0(rawBytes, bVec)
	}
}

func BenchmarkDotProductFP16_SIMD(b *testing.B) {
	n := 1024
	bVec := make([]float32, n)
	aRaw := make([]byte, n*2)
	for i := 0; i < n; i++ {
		bVec[i] = 2.0
		aRaw[i*2] = 0x00
		aRaw[i*2+1] = 0x3C
	}

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = DotProductFP16(aRaw, bVec)
	}
}

func TestDotProductQ4_0_Parity(t *testing.T) {
	rng := rand.New(rand.NewSource(999))
	lengths := []int{32, 64, 128, 256, 1024, 2048}

	for _, n := range lengths {
		numBlocks := n / 32
		rawBytes := make([]byte, numBlocks*18)
		bVec := make([]float32, n)

		for i := 0; i < n; i++ {
			bVec[i] = float32(rng.NormFloat64())
		}

		var expected float32
		for b := 0; b < numBlocks; b++ {
			bOff := b * 18
			// Scale d = 0.5 (FP16 = 0x3800)
			rawBytes[bOff] = 0x00
			rawBytes[bOff+1] = 0x38
			d := float32(0.5)

			for l := 0; l < 16; l++ {
				q0 := uint8((l % 7) + 5) // 5..11 -> -3..+3
				q1 := uint8(((l + 3) % 7) + 5)
				rawBytes[bOff+2+l] = q0 | (q1 << 4)

				v0 := float32(int(q0)-8) * d
				v1 := float32(int(q1)-8) * d

				expected += v0 * bVec[b*32+l]
				expected += v1 * bVec[b*32+l+16]
			}
		}

		got := DotProductQ4_0(rawBytes, bVec)
		diff := math.Abs(float64(got - expected))
		if diff > 1e-3 {
			t.Fatalf("length %d: AVX2 (%f) differs from expected (%f) by %e", n, got, expected, diff)
		}
	}
}

func TestDotProductFP16_Parity(t *testing.T) {
	rng := rand.New(rand.NewSource(1234))
	lengths := []int{8, 16, 24, 32, 64, 128, 256, 1024, 2048, 4096}

	for _, n := range lengths {
		// Create n float32 numbers in b
		b := make([]float32, n)
		aRaw := make([]byte, n*2)
		var expectedSum float32

		for i := 0; i < n; i++ {
			b[i] = float32(rng.Float32()*2 - 1)
			// 0x3C00 in little endian is [0x00, 0x3C] (1.0 in FP16)
			aRaw[i*2] = 0x00
			aRaw[i*2+1] = 0x3C
			expectedSum += 1.0 * b[i]
		}

		result := DotProductFP16(aRaw, b)
		diff := math.Abs(float64(result - expectedSum))
		if diff > 1e-3 {
			t.Fatalf("length %d: FP16 SIMD result (%f) differs from expected (%f) by %e", n, result, expectedSum, diff)
		}
	}
}

