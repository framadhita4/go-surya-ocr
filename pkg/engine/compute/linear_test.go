package compute

import (
	"math"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

func TestLinear_FP32AndFP16(t *testing.T) {
	// X: [2, 3]
	// W: [2, 3] (N=2, K=3)
	// Bias: [2]
	// Out: [2, 2]
	m, n, k := 2, 2, 3

	x, _ := tensor.NewAllocatedTensor([]int{m, k}, tensor.DTypeFP32)
	wFP32, _ := tensor.NewAllocatedTensor([]int{n, k}, tensor.DTypeFP32)
	wFP16, _ := tensor.NewAllocatedTensor([]int{n, k}, tensor.DTypeFP16)
	bias, _ := tensor.NewAllocatedTensor([]int{n}, tensor.DTypeFP32)
	out32, _ := tensor.NewAllocatedTensor([]int{m, n}, tensor.DTypeFP32)
	out16, _ := tensor.NewAllocatedTensor([]int{m, n}, tensor.DTypeFP32)

	xData, _ := x.Float32Data()
	wData, _ := wFP32.Float32Data()
	bData, _ := bias.Float32Data()

	// Fill X
	xData[0] = 1; xData[1] = 2; xData[2] = 3
	xData[3] = 4; xData[4] = 5; xData[5] = 6

	// Fill W
	wData[0] = 0.5; wData[1] = -1.0; wData[2] = 2.0 // row 0: 0.5*1 - 1*2 + 2*3 = 0.5 - 2 + 6 = 4.5
	wData[3] = 1.0; wData[4] = 0.0;  wData[5] = -0.5 // row 1: 1*1 + 0*2 - 0.5*3 = 1 - 1.5 = -0.5

	// Fill W FP16
	for i, v := range wData {
		h := tensor.FP32ToFP16(v)
		wFP16.Data[i*2] = byte(h)
		wFP16.Data[i*2+1] = byte(h >> 8)
	}

	// Fill Bias
	bData[0] = 10.0
	bData[1] = 20.0

	// Run Linear FP32
	if err := Linear(x, wFP32, bias, out32); err != nil {
		t.Fatalf("Linear FP32 failed: %v", err)
	}

	// Run Linear FP16
	if err := Linear(x, wFP16, bias, out16); err != nil {
		t.Fatalf("Linear FP16 failed: %v", err)
	}

	out32Data, _ := out32.Float32Data()
	out16Data, _ := out16.Float32Data()

	// Expected row 0: [4.5 + 10 = 14.5, -0.5 + 20 = 19.5]
	// Expected row 1: [0.5*4 - 1*5 + 2*6 + 10 = 2 - 5 + 12 + 10 = 19, 1*4 + 0 - 0.5*6 + 20 = 4 - 3 + 20 = 21]
	expected := []float32{14.5, 19.5, 19.0, 21.0}

	for i := range expected {
		if math.Abs(float64(out32Data[i]-expected[i])) > 1e-4 {
			t.Errorf("out32[%d] = %f, expected %f", i, out32Data[i], expected[i])
		}
		if math.Abs(float64(out16Data[i]-expected[i])) > 1e-3 {
			t.Errorf("out16[%d] = %f, expected %f", i, out16Data[i], expected[i])
		}
	}
}

func BenchmarkLinear_ViTQKV(b *testing.B) {
	m, n, k := 2304, 3456, 768
	x, _ := tensor.NewAllocatedTensor([]int{m, k}, tensor.DTypeFP32)
	w, _ := tensor.NewAllocatedTensor([]int{n, k}, tensor.DTypeFP32)
	bias, _ := tensor.NewAllocatedTensor([]int{n}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{m, n}, tensor.DTypeFP32)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := Linear(x, w, bias, out); err != nil {
			b.Fatal(err)
		}
	}
}


