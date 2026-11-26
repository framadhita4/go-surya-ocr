package memory

import (
	"errors"
	"fmt"
	"os"
	"sync"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
	"golang.org/x/sys/unix"
)

// Alignment defines the required byte boundary alignment for all arena allocations.
// 64-byte alignment satisfies cache line alignment and SIMD operations (AVX-512, AVX2, ARM NEON).
const Alignment = 64

var (
	ErrArenaOutOfMemory = errors.New("arena: out of memory")
	ErrArenaClosed      = errors.New("arena: allocator is closed")
	ErrInvalidMark      = errors.New("arena: invalid mark offset")
	ErrInvalidSize      = errors.New("arena: size must be positive")
)

// Arena is an off-heap linear bump allocator backed by anonymous virtual memory (mmap).
// Memory is managed outside the Go runtime garbage collector, avoiding GC pauses during inference.
type Arena struct {
	mu       sync.Mutex
	data     []byte
	offset   int
	capacity int
	closed   bool
}

// NewArena creates an off-heap arena with at least the requested byte capacity using mmap(MAP_ANON).
// The allocated virtual memory is rounded up to the system page size.
func NewArena(size int) (*Arena, error) {
	if size <= 0 {
		return nil, ErrInvalidSize
	}

	pageSize := os.Getpagesize()
	if pageSize <= 0 {
		pageSize = 4096
	}
	// Round up capacity to the nearest page size boundary
	alignedCap := (size + pageSize - 1) &^ (pageSize - 1)

	data, err := unix.Mmap(-1, 0, alignedCap, unix.PROT_READ|unix.PROT_WRITE, unix.MAP_ANON|unix.MAP_PRIVATE)
	if err != nil {
		return nil, fmt.Errorf("arena: failed to mmap anonymous memory: %w", err)
	}

	return &Arena{
		data:     data,
		offset:   0,
		capacity: alignedCap,
		closed:   false,
	}, nil
}

// Alloc allocates a contiguous byte slice of the requested size with strict 64-byte alignment.
func (a *Arena) Alloc(bytes int) ([]byte, error) {
	if bytes < 0 {
		return nil, ErrInvalidSize
	}
	if bytes == 0 {
		return nil, nil
	}

	a.mu.Lock()
	defer a.mu.Unlock()

	if a.closed {
		return nil, ErrArenaClosed
	}

	// 64-byte alignment bump: (offset + 63) &^ 63
	alignedOffset := (a.offset + Alignment - 1) &^ (Alignment - 1)
	if alignedOffset+bytes > a.capacity {
		return nil, fmt.Errorf("%w: requested %d bytes (aligned offset %d), available %d of %d",
			ErrArenaOutOfMemory, bytes, alignedOffset, a.capacity-alignedOffset, a.capacity)
	}

	res := a.data[alignedOffset : alignedOffset+bytes]
	a.offset = alignedOffset + bytes
	return res, nil
}

// AllocTensor allocates a Tensor backed directly by memory from the off-heap arena.
// Guarantees zero Go runtime heap allocations for the tensor data buffer.
func (a *Arena) AllocTensor(shape []int, dtype tensor.DType) (*tensor.Tensor, error) {
	numElems := tensor.NumElementsFromShape(shape)
	byteSize, err := dtype.ByteSizeForElements(numElems)
	if err != nil {
		return nil, err
	}

	buf, err := a.Alloc(byteSize)
	if err != nil {
		return nil, err
	}

	return tensor.NewTensor(shape, dtype, buf)
}

// Reset resets the bump allocation offset back to 0, recycling all memory instantly without Go GC overhead.
func (a *Arena) Reset() {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.offset = 0
}

// ResetAndZero resets the bump offset to 0 and clears the allocated memory slice with zeroes.
func (a *Arena) ResetAndZero() {
	a.mu.Lock()
	defer a.mu.Unlock()
	clear(a.data[:a.offset])
	a.offset = 0
}

// Mark returns the current allocation offset, enabling scoped rewinds.
func (a *Arena) Mark() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.offset
}

// RewindTo rolls back the allocation offset to a previously recorded mark point.
// Useful for temporary layer or token allocations without resetting earlier persistent buffers.
func (a *Arena) RewindTo(mark int) error {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.closed {
		return ErrArenaClosed
	}
	if mark < 0 || mark > a.offset {
		return fmt.Errorf("%w: mark %d out of valid range [0, %d]", ErrInvalidMark, mark, a.offset)
	}
	a.offset = mark
	return nil
}

// Used returns the current number of allocated bytes including alignment padding.
func (a *Arena) Used() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.offset
}

// Available returns the number of remaining bytes that can be allocated before resizing or resetting.
func (a *Arena) Available() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.capacity - a.offset
}

// Cap returns the total capacity of the arena in bytes.
func (a *Arena) Cap() int {
	return a.capacity
}

// Close unmaps the anonymous virtual memory and invalidates the arena.
func (a *Arena) Close() error {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.closed {
		return nil
	}
	a.closed = true

	var err error
	if a.data != nil {
		err = unix.Munmap(a.data)
		a.data = nil
	}
	return err
}
