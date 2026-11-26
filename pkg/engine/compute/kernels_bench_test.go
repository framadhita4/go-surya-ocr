package compute

import (
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
	"testing"
)

func BenchmarkRMSNorm(b *testing.B) {
	d := 1024
	x, _ := tensor.NewAllocatedTensor([]int{d}, tensor.DTypeFP32)
	w, _ := tensor.NewAllocatedTensor([]int{d}, tensor.DTypeFP32)
	xFloats, _ := x.Float32Data()
	wFloats, _ := w.Float32Data()
	for i := 0; i < d; i++ {
		xFloats[i] = float32(i + 1)
		wFloats[i] = 1.0
	}

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = RMSNormInPlace(x, w, 1e-6)
	}
}

func BenchmarkRoPE(b *testing.B) {
	cfg := DefaultRoPEConfig()
	x, _ := tensor.NewAllocatedTensor([]int{cfg.DimensionCount}, tensor.DTypeFP32)
	xFloats, _ := x.Float32Data()
	for i := range xFloats {
		xFloats[i] = float32(i + 1)
	}

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = RoPE(x, i%2048, cfg)
	}
}

func BenchmarkRoPETable(b *testing.B) {
	cfg := DefaultRoPEConfig()
	table, _ := NewRoPETable(cfg)
	x, _ := tensor.NewAllocatedTensor([]int{cfg.DimensionCount}, tensor.DTypeFP32)
	xFloats, _ := x.Float32Data()
	for i := range xFloats {
		xFloats[i] = float32(i + 1)
	}

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = table.Apply(x, i%2048)
	}
}

func BenchmarkMROPE(b *testing.B) {
	cfg := DefaultRoPEConfig()
	x, _ := tensor.NewAllocatedTensor([]int{cfg.DimensionCount}, tensor.DTypeFP32)
	xFloats, _ := x.Float32Data()
	for i := range xFloats {
		xFloats[i] = float32(i + 1)
	}

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = MROPE(x, [3]int{i % 100, i % 32, (i * 2) % 32}, cfg)
	}
}

func BenchmarkMROPETable(b *testing.B) {
	cfg := DefaultRoPEConfig()
	table, _ := NewRoPETable(cfg)
	x, _ := tensor.NewAllocatedTensor([]int{cfg.DimensionCount}, tensor.DTypeFP32)
	xFloats, _ := x.Float32Data()
	for i := range xFloats {
		xFloats[i] = float32(i + 1)
	}

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = table.ApplyMROPE(x, [3]int{i % 100, i % 32, (i * 2) % 32})
	}
}

func BenchmarkMatMulVecFP32(b *testing.B) {
	m, k := 1024, 1024
	w, _ := tensor.NewAllocatedTensor([]int{m, k}, tensor.DTypeFP32)
	x, _ := tensor.NewAllocatedTensor([]int{k}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{m}, tensor.DTypeFP32)

	wFloats, _ := w.Float32Data()
	xFloats, _ := x.Float32Data()
	for i := range wFloats {
		wFloats[i] = 0.01
	}
	for i := range xFloats {
		xFloats[i] = 1.0
	}

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = MatMulVecFP32(w, x, out)
	}
}

func BenchmarkMatMulVecFP16(b *testing.B) {
	m, k := 1024, 1024
	rawW := make([]byte, m*k*2)
	h := tensor.FP32ToFP16(0.01)
	for i := 0; i < m*k; i++ {
		rawW[i*2] = byte(h)
		rawW[i*2+1] = byte(h >> 8)
	}
	w, _ := tensor.NewTensor([]int{m, k}, tensor.DTypeFP16, rawW)
	x, _ := tensor.NewAllocatedTensor([]int{k}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{m}, tensor.DTypeFP32)

	xFloats, _ := x.Float32Data()
	for i := range xFloats {
		xFloats[i] = 1.0
	}

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = MatMulVecFP16(w, x, out)
	}
}

func BenchmarkMatMulVecQ8_0(b *testing.B) {
	m, k := 1024, 1024
	blocksPerRow := k / 32
	raw := make([]byte, m*blocksPerRow*34)
	h := tensor.FP32ToFP16(0.01)
	for row := 0; row < m; row++ {
		for blk := 0; blk < blocksPerRow; blk++ {
			off := (row*blocksPerRow + blk) * 34
			raw[off] = byte(h)
			raw[off+1] = byte(h >> 8)
			for j := 0; j < 32; j++ {
				raw[off+2+j] = 1
			}
		}
	}
	w, _ := tensor.NewTensor([]int{m, k}, tensor.DTypeQ8_0, raw)
	x, _ := tensor.NewAllocatedTensor([]int{k}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{m}, tensor.DTypeFP32)

	xFloats, _ := x.Float32Data()
	for i := range xFloats {
		xFloats[i] = 1.0
	}

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = MatMulVecQ8_0(w, x, out)
	}
}

func BenchmarkMatMulTiled(b *testing.B) {
	// Attention projection matrix size (e.g. 128 tokens x 1024 dim)
	a, _ := tensor.NewAllocatedTensor([]int{128, 1024}, tensor.DTypeFP32)
	w, _ := tensor.NewAllocatedTensor([]int{1024, 256}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{128, 256}, tensor.DTypeFP32)

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = MatMul(a, w, out)
	}
}
