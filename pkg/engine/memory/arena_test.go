package memory

import (
	"sync"
	"testing"
	"unsafe"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

func TestArenaAllocationAndAlignment(t *testing.T) {
	// Allocate a 64KB arena
	arena, err := NewArena(64 * 1024)
	if err != nil {
		t.Fatalf("failed to create arena: %v", err)
	}
	defer arena.Close()

	if arena.Cap() < 64*1024 {
		t.Errorf("expected cap >= 65536, got %d", arena.Cap())
	}
	if arena.Used() != 0 {
		t.Errorf("expected initial used 0, got %d", arena.Used())
	}

	// Test multiple allocations of varied sizes to test 64-byte alignment
	sizes := []int{1, 7, 63, 64, 65, 127, 128, 255, 256, 1000}
	for i, sz := range sizes {
		buf, err := arena.Alloc(sz)
		if err != nil {
			t.Fatalf("alloc %d (size %d) failed: %v", i, sz, err)
		}
		if len(buf) != sz {
			t.Errorf("alloc %d: expected len %d, got %d", i, sz, len(buf))
		}

		// Verify 64-byte pointer alignment
		addr := uintptr(unsafe.Pointer(&buf[0]))
		if addr%Alignment != 0 {
			t.Errorf("alloc %d (size %d): address %x is not %d-byte aligned (rem %d)",
				i, sz, addr, Alignment, addr%Alignment)
		}

		// Write to verify memory is writable
		buf[0] = 0xAA
		buf[len(buf)-1] = 0xBB
	}
}

func TestArenaAllocTensor(t *testing.T) {
	arena, err := NewArena(32 * 1024)
	if err != nil {
		t.Fatalf("failed to create arena: %v", err)
	}
	defer arena.Close()

	shape := []int{2, 4}
	tensor, err := arena.AllocTensor(shape, tensor.DTypeFP32)
	if err != nil {
		t.Fatalf("AllocTensor failed: %v", err)
	}

	if tensor.NumElements() != 8 {
		t.Errorf("expected 8 elements, got %d", tensor.NumElements())
	}
	if tensor.ByteSize() != 32 {
		t.Errorf("expected 32 bytes, got %d", tensor.ByteSize())
	}

	// Test write and read through tensor
	if err := tensor.SetFloat32At(2.718, 1, 3); err != nil {
		t.Fatalf("SetFloat32At failed: %v", err)
	}
	val, err := tensor.Float32At(1, 3)
	if err != nil {
		t.Fatalf("Float32At failed: %v", err)
	}
	if val != 2.718 {
		t.Errorf("expected 2.718, got %f", val)
	}
}

func TestArenaOutOfMemory(t *testing.T) {
	arena, err := NewArena(4096)
	if err != nil {
		t.Fatalf("failed to create arena: %v", err)
	}
	defer arena.Close()

	// Try allocating more than capacity
	_, err = arena.Alloc(arena.Cap() + 1)
	if err == nil {
		t.Errorf("expected out of memory error, got nil")
	}

	// Allocate exact capacity
	buf, err := arena.Alloc(arena.Cap())
	if err != nil {
		t.Fatalf("failed to allocate full capacity: %v", err)
	}
	if len(buf) != arena.Cap() {
		t.Errorf("expected %d bytes, got %d", arena.Cap(), len(buf))
	}

	// Next alloc should fail
	_, err = arena.Alloc(1)
	if err == nil {
		t.Errorf("expected OOM on subsequent alloc")
	}
}

func TestArenaResetAndReuse(t *testing.T) {
	arena, err := NewArena(4096)
	if err != nil {
		t.Fatalf("failed to create arena: %v", err)
	}
	defer arena.Close()

	buf1, err := arena.Alloc(1024)
	if err != nil {
		t.Fatalf("alloc failed: %v", err)
	}
	buf1[0] = 42

	usedBefore := arena.Used()
	if usedBefore < 1024 {
		t.Errorf("expected used >= 1024, got %d", usedBefore)
	}

	arena.Reset()
	if arena.Used() != 0 {
		t.Errorf("expected used 0 after reset, got %d", arena.Used())
	}

	// Allocate again
	buf2, err := arena.Alloc(1024)
	if err != nil {
		t.Fatalf("alloc after reset failed: %v", err)
	}
	if &buf1[0] != &buf2[0] {
		t.Errorf("expected buf2 to reuse starting address of buf1")
	}
}

func TestArenaResetAndZero(t *testing.T) {
	arena, err := NewArena(4096)
	if err != nil {
		t.Fatalf("failed to create arena: %v", err)
	}
	defer arena.Close()

	buf1, _ := arena.Alloc(512)
	for i := range buf1 {
		buf1[i] = 0xFF
	}

	arena.ResetAndZero()

	buf2, _ := arena.Alloc(512)
	for i, b := range buf2 {
		if b != 0 {
			t.Fatalf("byte at %d is %d, expected 0", i, b)
		}
	}
}

func TestArenaMarkAndRewind(t *testing.T) {
	arena, err := NewArena(8192)
	if err != nil {
		t.Fatalf("failed to create arena: %v", err)
	}
	defer arena.Close()

	// Base allocation
	_, err = arena.Alloc(256)
	if err != nil {
		t.Fatalf("alloc failed: %v", err)
	}

	mark := arena.Mark()
	if mark < 256 {
		t.Errorf("expected mark >= 256, got %d", mark)
	}

	// Temporary allocations
	_, _ = arena.Alloc(512)
	_, _ = arena.Alloc(512)

	if arena.Used() <= mark {
		t.Errorf("expected used > mark")
	}

	// Rewind back to mark
	if err := arena.RewindTo(mark); err != nil {
		t.Fatalf("RewindTo failed: %v", err)
	}
	if arena.Used() != mark {
		t.Errorf("expected used %d after rewind, got %d", mark, arena.Used())
	}

	// Invalid rewind
	if err := arena.RewindTo(-1); err == nil {
		t.Errorf("expected error for negative mark")
	}
	if err := arena.RewindTo(mark + 1000); err == nil {
		t.Errorf("expected error for mark > current offset")
	}
}

func TestArenaConcurrency(t *testing.T) {
	arena, err := NewArena(1024 * 1024)
	if err != nil {
		t.Fatalf("failed to create arena: %v", err)
	}
	defer arena.Close()

	var wg sync.WaitGroup
	workers := 10
	allocsPerWorker := 50

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < allocsPerWorker; i++ {
				buf, err := arena.Alloc(64)
				if err != nil {
					t.Errorf("concurrent alloc failed: %v", err)
					return
				}
				addr := uintptr(unsafe.Pointer(&buf[0]))
				if addr%Alignment != 0 {
					t.Errorf("unaligned concurrent alloc: %x", addr)
				}
			}
		}()
	}
	wg.Wait()
}

func TestArenaClose(t *testing.T) {
	arena, err := NewArena(4096)
	if err != nil {
		t.Fatalf("failed to create arena: %v", err)
	}

	if err := arena.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}

	// Double close should succeed cleanly
	if err := arena.Close(); err != nil {
		t.Errorf("expected double close to succeed, got %v", err)
	}

	// Alloc after close should fail
	if _, err := arena.Alloc(64); err != ErrArenaClosed {
		t.Errorf("expected ErrArenaClosed, got %v", err)
	}
}

func BenchmarkArenaAllocVsMakeSlice(b *testing.B) {
	b.Run("MakeSliceHeap", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			_ = make([]byte, 1024)
		}
	})

	b.Run("ArenaAllocOffHeap", func(b *testing.B) {
		arena, err := NewArena(1024 * 1024)
		if err != nil {
			b.Fatalf("failed to create arena: %v", err)
		}
		defer arena.Close()

		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if arena.Available() < 1024+Alignment {
				arena.Reset()
			}
			_, _ = arena.Alloc(1024)
		}
	})
}
