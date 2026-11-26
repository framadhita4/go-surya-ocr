package memory

import (
	"errors"
	"fmt"
	"sync"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

var (
	ErrWorkspaceClosed     = errors.New("workspace: closed")
	ErrBufferExceeded      = errors.New("workspace: requested tensor size exceeds buffer capacity")
	ErrInvalidBufferSize  = errors.New("workspace: buffer size must be positive")
)

// Workspace implements a static double-buffering (ping-pong) scratch memory manager.
// Intermediate layer activations alternate between BufferA and BufferB during forward passes,
// guaranteeing zero GC allocations across all transformer decoder layers.
type Workspace struct {
	mu      sync.Mutex
	arena   *Arena
	bufferA []byte
	bufferB []byte
	size    int
	step    int
	owned   bool
	closed  bool
}

// NewWorkspace creates a double-buffering workspace with two independent buffers of the given size.
// Both buffers are allocated off-heap using anonymous mmap with strict 64-byte alignment.
func NewWorkspace(bufferSize int) (*Workspace, error) {
	if bufferSize <= 0 {
		return nil, ErrInvalidBufferSize
	}

	// Allocate arena large enough for 2 buffers plus 64-byte alignment overhead
	arenaSize := bufferSize*2 + Alignment*4
	arena, err := NewArena(arenaSize)
	if err != nil {
		return nil, fmt.Errorf("workspace: failed to create backing arena: %w", err)
	}

	ws, err := NewWorkspaceFromArena(arena, bufferSize)
	if err != nil {
		_ = arena.Close()
		return nil, err
	}
	ws.owned = true
	return ws, nil
}

// NewWorkspaceFromArena carves out double-buffering scratch buffers from an existing Arena.
func NewWorkspaceFromArena(arena *Arena, bufferSize int) (*Workspace, error) {
	if arena == nil {
		return nil, errors.New("workspace: arena cannot be nil")
	}
	if bufferSize <= 0 {
		return nil, ErrInvalidBufferSize
	}

	bufA, err := arena.Alloc(bufferSize)
	if err != nil {
		return nil, fmt.Errorf("workspace: failed to allocate buffer A: %w", err)
	}

	bufB, err := arena.Alloc(bufferSize)
	if err != nil {
		return nil, fmt.Errorf("workspace: failed to allocate buffer B: %w", err)
	}

	return &Workspace{
		arena:   arena,
		bufferA: bufA,
		bufferB: bufB,
		size:    bufferSize,
		step:    0,
		owned:   false,
		closed:  false,
	}, nil
}

// InputBuffer returns the buffer designated as the current input for this step.
// Even steps use BufferA, odd steps use BufferB.
func (w *Workspace) InputBuffer() []byte {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.step%2 == 0 {
		return w.bufferA
	}
	return w.bufferB
}

// OutputBuffer returns the buffer designated as the current output for this step.
// Even steps use BufferB, odd steps use BufferA.
func (w *Workspace) OutputBuffer() []byte {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.step%2 == 0 {
		return w.bufferB
	}
	return w.bufferA
}

// Swap toggles the input and output buffer roles by advancing the step counter.
// After Swap, the previous output buffer becomes the input for the next layer.
func (w *Workspace) Swap() {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.step++
}

// Step returns the current forward pass step count.
func (w *Workspace) Step() int {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.step
}

// Reset resets the ping-pong step counter back to 0.
func (w *Workspace) Reset() {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.step = 0
}

// Clear zeroes out both ping-pong buffers.
func (w *Workspace) Clear() {
	w.mu.Lock()
	defer w.mu.Unlock()
	clear(w.bufferA)
	clear(w.bufferB)
}

// BufferSize returns the capacity of each individual buffer in bytes.
func (w *Workspace) BufferSize() int {
	return w.size
}

// InputTensor returns a Tensor view over the current input buffer.
func (w *Workspace) InputTensor(shape []int, dtype tensor.DType) (*tensor.Tensor, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.closed {
		return nil, ErrWorkspaceClosed
	}

	numElems := tensor.NumElementsFromShape(shape)
	reqBytes, err := dtype.ByteSizeForElements(numElems)
	if err != nil {
		return nil, err
	}
	if reqBytes > w.size {
		return nil, fmt.Errorf("%w: needed %d bytes, buffer size %d", ErrBufferExceeded, reqBytes, w.size)
	}

	var buf []byte
	if w.step%2 == 0 {
		buf = w.bufferA[:reqBytes]
	} else {
		buf = w.bufferB[:reqBytes]
	}

	return tensor.NewTensor(shape, dtype, buf)
}

// OutputTensor returns a Tensor view over the current output buffer.
func (w *Workspace) OutputTensor(shape []int, dtype tensor.DType) (*tensor.Tensor, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.closed {
		return nil, ErrWorkspaceClosed
	}

	numElems := tensor.NumElementsFromShape(shape)
	reqBytes, err := dtype.ByteSizeForElements(numElems)
	if err != nil {
		return nil, err
	}
	if reqBytes > w.size {
		return nil, fmt.Errorf("%w: needed %d bytes, buffer size %d", ErrBufferExceeded, reqBytes, w.size)
	}

	var buf []byte
	if w.step%2 == 0 {
		buf = w.bufferB[:reqBytes]
	} else {
		buf = w.bufferA[:reqBytes]
	}

	return tensor.NewTensor(shape, dtype, buf)
}

// Close releases the underlying arena if owned by this workspace.
func (w *Workspace) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.closed {
		return nil
	}
	w.closed = true

	if w.owned && w.arena != nil {
		return w.arena.Close()
	}
	return nil
}

