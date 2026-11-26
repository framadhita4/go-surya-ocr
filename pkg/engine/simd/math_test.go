package simd

import (
	"math"
	"math/rand"
	"testing"
)

func TestFastExp_Accuracy(t *testing.T) {
	rng := rand.New(rand.NewSource(42))

	// Test boundary values
	specials := []float32{0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 10.0, -10.0, 20.0, -20.0, -50.0, -80.0}
	for _, x := range specials {
		expected := float32(math.Exp(float64(x)))
		got := FastExp(x)
		diff := float64(math.Abs(float64(got - expected)))
		relErr := diff / (math.Abs(float64(expected)) + 1e-12)
		if relErr > 1e-4 {
			t.Errorf("FastExp(%f) = %f, expected %f (relErr=%e)", x, got, expected, relErr)
		}
	}

	// Test 100,000 random points in [-50, +50]
	maxRelErr := 0.0
	for i := 0; i < 100000; i++ {
		x := float32(rng.Float64()*100.0 - 50.0)
		expected := float32(math.Exp(float64(x)))
		got := FastExp(x)

		diff := float64(math.Abs(float64(got - expected)))
		relErr := diff / (math.Abs(float64(expected)) + 1e-12)
		if relErr > maxRelErr {
			maxRelErr = relErr
		}
		if relErr > 1e-4 {
			t.Fatalf("FastExp(%f) = %f, expected %f (relErr=%e)", x, got, expected, relErr)
		}
	}
	t.Logf("Maximum relative error over 100k points in [-50, +50]: %e", maxRelErr)
}

func TestFastSigmoid_Accuracy(t *testing.T) {
	rng := rand.New(rand.NewSource(101))
	for i := 0; i < 10000; i++ {
		x := float32(rng.Float64()*40.0 - 20.0)
		expected := float32(1.0 / (1.0 + math.Exp(float64(-x))))
		got := FastSigmoid(x)

		diff := math.Abs(float64(got - expected))
		if diff > 1e-4 {
			t.Fatalf("FastSigmoid(%f) = %f, expected %f (diff=%e)", x, got, expected, diff)
		}
	}
}

func TestFastSiLU_Accuracy(t *testing.T) {
	rng := rand.New(rand.NewSource(202))
	for i := 0; i < 10000; i++ {
		x := float32(rng.Float64()*40.0 - 20.0)
		expected := float32(float64(x) / (1.0 + math.Exp(float64(-x))))
		got := FastSiLU(x)

		diff := math.Abs(float64(got - expected))
		if diff > 1e-4 {
			t.Fatalf("FastSiLU(%f) = %f, expected %f (diff=%e)", x, got, expected, diff)
		}
	}
}

func BenchmarkFastExp(b *testing.B) {
	x := float32(-1.5)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = FastExp(x)
	}
}

func BenchmarkStdMathExp(b *testing.B) {
	x := float32(-1.5)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = float32(math.Exp(float64(x)))
	}
}

func BenchmarkSwiGLUInPlace(b *testing.B) {
	n := 3584 * 697 // shape of single prefill layer SwiGLU: ~2.5 million floats
	gate := make([]float32, n)
	up := make([]float32, n)
	for i := range gate {
		gate[i] = float32(i%10 - 5) * 0.2
		up[i] = 1.0
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		SwiGLUInPlace(gate, up)
	}
}
