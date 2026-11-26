package compute

import (
	"runtime"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/engine/memory"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

// TestZeroAllocInferenceLoop verifies that the hot forward pass inner loops
// produce strictly 0 heap memory allocations per iteration.
func TestZeroAllocInferenceLoop(t *testing.T) {
	d := 1024

	// 1. Pre-allocate weights and static activations
	wNorm, err := tensor.NewAllocatedTensor([]int{d}, tensor.DTypeFP32)
	if err != nil {
		t.Fatalf("allocate wNorm: %v", err)
	}
	f32Data(t, wNorm)[0] = 1.0

	wProj, err := tensor.NewAllocatedTensor([]int{d, d}, tensor.DTypeFP32)
	if err != nil {
		t.Fatalf("allocate wProj: %v", err)
	}
	f32Data(t, wProj)[0] = 0.05

	x, err := tensor.NewAllocatedTensor([]int{d}, tensor.DTypeFP32)
	if err != nil {
		t.Fatalf("allocate x: %v", err)
	}
	f32Data(t, x)[0] = 2.0

	out, err := tensor.NewAllocatedTensor([]int{d}, tensor.DTypeFP32)
	if err != nil {
		t.Fatalf("allocate out: %v", err)
	}

	// 2. Precompute RoPE Table
	cfg := DefaultRoPEConfig()
	ropeTable, err := NewRoPETable(cfg)
	if err != nil {
		t.Fatalf("NewRoPETable: %v", err)
	}
	ropeVec, err := tensor.NewAllocatedTensor([]int{cfg.DimensionCount}, tensor.DTypeFP32)
	if err != nil {
		t.Fatalf("allocate ropeVec: %v", err)
	}

	// 3. Pre-allocate Arena
	arena, err := memory.NewArena(1024 * 1024)
	if err != nil {
		t.Fatalf("NewArena: %v", err)
	}
	defer arena.Close()

	// 4. Verify 0 allocs using testing.AllocsPerRun
	step := 0
	allocs := testing.AllocsPerRun(500, func() {
		_ = RMSNormInPlace(x, wNorm, 1e-6)
		_ = ropeTable.ApplyMROPE(ropeVec, [3]int{step % 100, 2, 3})
		_ = MatMulVec(wProj, x, out)
		_ = SiLU(out, x)
		_, _ = arena.Alloc(256)
		arena.Reset()
		step++
	})

	if allocs != 0 {
		t.Errorf("FAIL: Expected 0 heap allocations per run, got %f allocs/run", allocs)
	}

	// Also verify using runtime.ReadMemStats over a tight loop
	runtime.GC()
	var m1, m2 runtime.MemStats
	runtime.ReadMemStats(&m1)
	for i := 0; i < 100; i++ {
		_ = RMSNormInPlace(x, wNorm, 1e-6)
		_ = ropeTable.ApplyMROPE(ropeVec, [3]int{i % 100, 2, 3})
		_ = MatMulVec(wProj, x, out)
		_ = SiLU(out, x)
		_, _ = arena.Alloc(256)
		arena.Reset()
	}
	runtime.ReadMemStats(&m2)
	mallocs := m2.Mallocs - m1.Mallocs
	// If any malloc occurred, it must be less than 2 (background runtime scavenger) and strictly 0 per op
	if mallocs > 2 {
		t.Errorf("FAIL: Expected near-zero runtime mallocs, got %d", mallocs)
	}
}

// BenchmarkZeroAllocInferenceLoop benchmarks the complete inner loop with b.ReportAllocs().
func BenchmarkZeroAllocInferenceLoop(b *testing.B) {
	d := 1024
	wNorm, _ := tensor.NewAllocatedTensor([]int{d}, tensor.DTypeFP32)
	wProj, _ := tensor.NewAllocatedTensor([]int{d, d}, tensor.DTypeFP32)
	x, _ := tensor.NewAllocatedTensor([]int{d}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{d}, tensor.DTypeFP32)

	cfg := DefaultRoPEConfig()
	ropeTable, _ := NewRoPETable(cfg)
	ropeVec, _ := tensor.NewAllocatedTensor([]int{cfg.DimensionCount}, tensor.DTypeFP32)

	arena, _ := memory.NewArena(512 * 1024)
	defer arena.Close()

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		_ = RMSNormInPlace(x, wNorm, 1e-6)
		_ = ropeTable.ApplyMROPE(ropeVec, [3]int{i % 100, 2, 3})
		_ = MatMulVec(wProj, x, out)
		_ = SiLU(out, x)
		_, _ = arena.Alloc(256)
		arena.Reset()
	}
}
