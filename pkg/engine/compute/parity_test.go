package compute

import (
	"math"
	"math/rand"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

func f32Data(t *testing.T, ts *tensor.Tensor) []float32 {
	t.Helper()
	data, err := ts.Float32Data()
	if err != nil {
		t.Fatalf("Float32Data failed: %v", err)
	}
	return data
}

// refRMSNorm computes reference PyTorch-equivalent RMSNorm in float64.
// PyTorch formula: y = x / sqrt(mean(x^2) + eps) * weight
func refRMSNorm(x, weight []float32, eps float32) []float32 {
	d := len(x)
	var sumSq float64
	for _, v := range x {
		sumSq += float64(v) * float64(v)
	}
	meanSq := sumSq / float64(d)
	invRms := 1.0 / math.Sqrt(meanSq+float64(eps))

	out := make([]float32, d)
	for i := 0; i < d; i++ {
		out[i] = float32(float64(x[i]) * invRms * float64(weight[i]))
	}
	return out
}

// refLayerNorm computes reference PyTorch-equivalent LayerNorm in float64.
// PyTorch formula: y = (x - mean) / sqrt(var + eps) * weight + bias
func refLayerNorm(x, weight, bias []float32, eps float32) []float32 {
	d := len(x)
	var sum float64
	for _, v := range x {
		sum += float64(v)
	}
	mean := sum / float64(d)

	var varSum float64
	for _, v := range x {
		diff := float64(v) - mean
		varSum += diff * diff
	}
	variance := varSum / float64(d)
	invStd := 1.0 / math.Sqrt(variance+float64(eps))

	out := make([]float32, d)
	for i := 0; i < d; i++ {
		val := (float64(x[i]) - mean) * invStd * float64(weight[i])
		if bias != nil {
			val += float64(bias[i])
		}
		out[i] = float32(val)
	}
	return out
}

// refSoftmax computes reference PyTorch-equivalent Softmax in float64.
// PyTorch formula: y = exp(x - max(x)) / sum(exp(x - max(x)))
func refSoftmax(x []float32) []float32 {
	d := len(x)
	maxVal := -math.MaxFloat64
	for _, v := range x {
		if float64(v) > maxVal {
			maxVal = float64(v)
		}
	}

	var sumExp float64
	exps := make([]float64, d)
	for i, v := range x {
		exps[i] = math.Exp(float64(v) - maxVal)
		sumExp += exps[i]
	}

	out := make([]float32, d)
	for i := 0; i < d; i++ {
		out[i] = float32(exps[i] / sumExp)
	}
	return out
}

// refSiLU computes reference PyTorch-equivalent SiLU(x) = x * sigmoid(x).
func refSiLU(x []float32) []float32 {
	out := make([]float32, len(x))
	for i, v := range x {
		sig := 1.0 / (1.0 + math.Exp(-float64(v)))
		out[i] = float32(float64(v) * sig)
	}
	return out
}

// refGELU computes reference PyTorch-equivalent exact GELU:
// PyTorch formula: 0.5 * x * (1 + erf(x / sqrt(2)))
func refGELU(x []float32) []float32 {
	out := make([]float32, len(x))
	for i, v := range x {
		val := float64(v)
		out[i] = float32(0.5 * val * (1.0 + math.Erf(val/math.Sqrt2)))
	}
	return out
}

// refMatMul computes reference PyTorch-equivalent matrix multiplication C = A * B.
func refMatMul(a []float32, m, k int, b []float32, n int) []float32 {
	out := make([]float32, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var sum float64
			for p := 0; p < k; p++ {
				sum += float64(a[i*k+p]) * float64(b[p*n+j])
			}
			out[i*n+j] = float32(sum)
		}
	}
	return out
}

func TestNumericalParity_RMSNorm(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	dims := []int{64, 128, 512, 1024}
	epsilons := []float32{1e-5, 1e-6}

	for _, d := range dims {
		for _, eps := range epsilons {
			xRaw := make([]float32, d)
			wRaw := make([]float32, d)
			for i := 0; i < d; i++ {
				xRaw[i] = float32(rng.NormFloat64())
				wRaw[i] = float32(rng.Float64()*1.5 + 0.5)
			}

			expected := refRMSNorm(xRaw, wRaw, eps)

			x, _ := tensor.NewAllocatedTensor([]int{d}, tensor.DTypeFP32)
			w, _ := tensor.NewAllocatedTensor([]int{d}, tensor.DTypeFP32)
			out, _ := tensor.NewAllocatedTensor([]int{d}, tensor.DTypeFP32)

			copy(f32Data(t, x), xRaw)
			copy(f32Data(t, w), wRaw)

			if err := RMSNorm(x, w, eps, out); err != nil {
				t.Fatalf("RMSNorm failed for dim %d: %v", d, err)
			}

			outFloats := f32Data(t, out)
			for i := 0; i < d; i++ {
				diff := math.Abs(float64(outFloats[i] - expected[i]))
				if diff > 1e-5 {
					t.Fatalf("RMSNorm mismatch at dim=%d, idx=%d: got %f, want %f, diff=%e",
						d, i, outFloats[i], expected[i], diff)
				}
			}
		}
	}
}

func TestNumericalParity_LayerNorm(t *testing.T) {
	rng := rand.New(rand.NewSource(123))
	d := 256
	eps := float32(1e-5)

	xRaw := make([]float32, d)
	wRaw := make([]float32, d)
	bRaw := make([]float32, d)
	for i := 0; i < d; i++ {
		xRaw[i] = float32(rng.NormFloat64() * 2.0)
		wRaw[i] = float32(rng.Float64() + 0.5)
		bRaw[i] = float32(rng.NormFloat64() * 0.1)
	}

	expected := refLayerNorm(xRaw, wRaw, bRaw, eps)

	x, _ := tensor.NewAllocatedTensor([]int{d}, tensor.DTypeFP32)
	w, _ := tensor.NewAllocatedTensor([]int{d}, tensor.DTypeFP32)
	b, _ := tensor.NewAllocatedTensor([]int{d}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{d}, tensor.DTypeFP32)

	copy(f32Data(t, x), xRaw)
	copy(f32Data(t, w), wRaw)
	copy(f32Data(t, b), bRaw)

	if err := LayerNorm(x, w, b, eps, out); err != nil {
		t.Fatalf("LayerNorm failed: %v", err)
	}

	outFloats := f32Data(t, out)
	for i := 0; i < d; i++ {
		diff := math.Abs(float64(outFloats[i] - expected[i]))
		if diff > 1e-5 {
			t.Fatalf("LayerNorm parity mismatch at idx=%d: got %f, want %f, diff=%e",
				i, outFloats[i], expected[i], diff)
		}
	}
}

func TestNumericalParity_Softmax(t *testing.T) {
	testVectors := [][]float32{
		{1.0, 2.0, 3.0, 4.0, 5.0},
		{-10.0, 0.0, 10.0, 20.0},
		{1000.0, 1001.0, 1002.0}, // tests numerical stability (large values)
		{-500.0, -500.0, -500.0}, // tests numerical underflow stability
	}

	for _, v := range testVectors {
		expected := refSoftmax(v)

		x, _ := tensor.NewAllocatedTensor([]int{len(v)}, tensor.DTypeFP32)
		out, _ := tensor.NewAllocatedTensor([]int{len(v)}, tensor.DTypeFP32)
		copy(f32Data(t, x), v)

		if err := Softmax(x, out, -1); err != nil {
			t.Fatalf("Softmax failed: %v", err)
		}

		outFloats := f32Data(t, out)
		var sum float64
		for i := range v {
			diff := math.Abs(float64(outFloats[i] - expected[i]))
			if diff > 1e-5 {
				t.Fatalf("Softmax parity mismatch at idx=%d: got %f, want %f", i, outFloats[i], expected[i])
			}
			sum += float64(outFloats[i])
		}

		if math.Abs(sum-1.0) > 1e-5 {
			t.Errorf("Softmax probabilities sum to %f, expected 1.0", sum)
		}
	}
}

func TestNumericalParity_SiLU_And_GELU(t *testing.T) {
	testValues := []float32{-5.0, -2.5, -1.0, 0.0, 0.5, 1.0, 2.5, 5.0, 10.0}

	// 1. SiLU
	siluExp := refSiLU(testValues)
	x, _ := tensor.NewAllocatedTensor([]int{len(testValues)}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{len(testValues)}, tensor.DTypeFP32)
	copy(f32Data(t, x), testValues)

	if err := SiLU(x, out); err != nil {
		t.Fatalf("SiLU failed: %v", err)
	}
	outFloats := f32Data(t, out)
	for i := range testValues {
		diff := math.Abs(float64(outFloats[i] - siluExp[i]))
		if diff > 1e-5 {
			t.Errorf("SiLU parity mismatch at idx=%d (val=%f): got %f, want %f",
				i, testValues[i], outFloats[i], siluExp[i])
		}
	}

	// 2. GELU
	geluExp := refGELU(testValues)
	if err := GELU(x, out); err != nil {
		t.Fatalf("GELU failed: %v", err)
	}
	outFloats = f32Data(t, out)
	for i := range testValues {
		diff := math.Abs(float64(outFloats[i] - geluExp[i]))
		// Tanh approximation or exact GELU within 1e-3
		if diff > 1e-3 {
			t.Errorf("GELU parity mismatch at idx=%d (val=%f): got %f, want %f",
				i, testValues[i], outFloats[i], geluExp[i])
		}
	}
}

func TestNumericalParity_MatMul(t *testing.T) {
	m, k, n := 16, 32, 24
	rng := rand.New(rand.NewSource(999))

	aRaw := make([]float32, m*k)
	bRaw := make([]float32, k*n)
	for i := range aRaw {
		aRaw[i] = float32(rng.NormFloat64())
	}
	for i := range bRaw {
		bRaw[i] = float32(rng.NormFloat64())
	}

	expected := refMatMul(aRaw, m, k, bRaw, n)

	a, _ := tensor.NewAllocatedTensor([]int{m, k}, tensor.DTypeFP32)
	b, _ := tensor.NewAllocatedTensor([]int{k, n}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{m, n}, tensor.DTypeFP32)

	copy(f32Data(t, a), aRaw)
	copy(f32Data(t, b), bRaw)

	if err := MatMul(a, b, out); err != nil {
		t.Fatalf("MatMul failed: %v", err)
	}

	outFloats := f32Data(t, out)
	for i := range expected {
		diff := math.Abs(float64(outFloats[i] - expected[i]))
		if diff > 1e-4 {
			t.Fatalf("MatMul parity mismatch at idx=%d: got %f, want %f, diff=%e",
				i, outFloats[i], expected[i], diff)
		}
	}
}

func TestNumericalParity_RoPE(t *testing.T) {
	cfg := DefaultRoPEConfig()
	dim := cfg.DimensionCount
	halfDim := dim / 2
	pos := 42

	// Reference PyTorch Split-Half RoPE calculation
	refOut := make([]float32, dim)
	xRaw := make([]float32, dim)
	for i := 0; i < dim; i++ {
		xRaw[i] = float32(i + 1)
	}

	for i := 0; i < halfDim; i++ {
		theta := float32(1.0 / math.Pow(float64(cfg.FreqBase), float64(2*i)/float64(dim)))
		angle := float64(pos) * float64(theta)
		cosA := math.Cos(angle)
		sinA := math.Sin(angle)

		x1 := float64(xRaw[i])
		x2 := float64(xRaw[i+halfDim])

		refOut[i] = float32(x1*cosA - x2*sinA)
		refOut[i+halfDim] = float32(x1*sinA + x2*cosA)
	}

	x, _ := tensor.NewAllocatedTensor([]int{dim}, tensor.DTypeFP32)
	copy(f32Data(t, x), xRaw)

	if err := RoPE(x, pos, cfg); err != nil {
		t.Fatalf("RoPE failed: %v", err)
	}

	got := f32Data(t, x)
	for i := 0; i < dim; i++ {
		diff := math.Abs(float64(got[i] - refOut[i]))
		if diff > 1e-4 {
			t.Fatalf("RoPE parity mismatch at idx=%d: got %f, want %f, diff=%e",
				i, got[i], refOut[i], diff)
		}
	}
}
