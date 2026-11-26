package pool_test

import (
	"sync/atomic"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/engine/pool"
)

func TestParallelFor(t *testing.T) {
	n := 1000
	vals := make([]int32, n)

	pool.ParallelFor(n, 50, func(start, end int) {
		for i := start; i < end; i++ {
			vals[i] = int32(i * 2)
		}
	})

	for i := 0; i < n; i++ {
		if vals[i] != int32(i*2) {
			t.Fatalf("expected vals[%d] = %d, got %d", i, i*2, vals[i])
		}
	}
}

func TestParallelFor_SmallN(t *testing.T) {
	var count int32
	pool.ParallelFor(5, 10, func(start, end int) {
		atomic.AddInt32(&count, int32(end-start))
	})
	if count != 5 {
		t.Fatalf("expected count=5, got %d", count)
	}
}
