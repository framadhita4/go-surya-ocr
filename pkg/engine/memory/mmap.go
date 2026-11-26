package memory

import (
	"errors"
	"fmt"
	"os"
	"sync"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
	"golang.org/x/sys/unix"
)

var (
	ErrMmapClosed      = errors.New("mmap: file is closed")
	ErrMmapOutOfBounds = errors.New("mmap: offset and length exceed file size")
	ErrEmptyFile       = errors.New("mmap: cannot mmap empty file")
)

// MmapFile wraps a read-only memory-mapped file for zero-copy model weight access.
// Allows tens of gigabytes of GGUF weights to be accessed directly from page cache
// without loading them into the Go garbage-collected heap.
type MmapFile struct {
	mu     sync.RWMutex
	file   *os.File
	data   []byte
	size   int64
	closed bool
}

// OpenMmapFile opens the target file in read-only mode and maps its virtual address space.
func OpenMmapFile(path string) (*MmapFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("mmap: open failed: %w", err)
	}

	fi, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("mmap: stat failed: %w", err)
	}

	size := fi.Size()
	if size == 0 {
		_ = f.Close()
		return nil, ErrEmptyFile
	}

	data, err := unix.Mmap(int(f.Fd()), 0, int(size), unix.PROT_READ, unix.MAP_SHARED)
	if err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("mmap: failed to mmap file %s: %w", path, err)
	}

	return &MmapFile{
		file:   f,
		data:   data,
		size:   size,
		closed: false,
	}, nil
}

// Data returns the underlying byte slice of the mapped file.
func (m *MmapFile) Data() []byte {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.data
}

// Len returns the total size in bytes of the mapped file.
func (m *MmapFile) Len() int64 {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.size
}

// Slice returns a zero-copy byte slice view into the mapped file at [offset, offset+length).
func (m *MmapFile) Slice(offset, length int64) ([]byte, error) {
	if offset < 0 || length < 0 {
		return nil, ErrMmapOutOfBounds
	}

	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.closed {
		return nil, ErrMmapClosed
	}

	if offset+length > m.size {
		return nil, fmt.Errorf("%w: requested [offset %d, len %d] > file size %d",
			ErrMmapOutOfBounds, offset, length, m.size)
	}

	return m.data[offset : offset+length], nil
}

// TensorAt creates a Tensor view directly referencing mapped file bytes at the given offset.
// This is completely zero-copy: tensor weights are accessed directly from the kernel page cache.
func (m *MmapFile) TensorAt(offset int64, shape []int, dtype tensor.DType) (*tensor.Tensor, error) {
	numElems := tensor.NumElementsFromShape(shape)
	reqBytes, err := dtype.ByteSizeForElements(numElems)
	if err != nil {
		return nil, err
	}

	buf, err := m.Slice(offset, int64(reqBytes))
	if err != nil {
		return nil, err
	}

	return tensor.NewTensor(shape, dtype, buf)
}

// Madvise sends kernel page-cache hints regarding expected memory access patterns.
// Common advice values include unix.MADV_RANDOM, unix.MADV_WILLNEED, and unix.MADV_DONTNEED.
func (m *MmapFile) Madvise(advice int) error {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.closed {
		return ErrMmapClosed
	}
	return unix.Madvise(m.data, advice)
}

// Close unmaps the virtual memory region and closes the file descriptor.
func (m *MmapFile) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.closed {
		return nil
	}
	m.closed = true

	var errs []error
	if m.data != nil {
		if err := unix.Munmap(m.data); err != nil {
			errs = append(errs, err)
		}
		m.data = nil
	}
	if m.file != nil {
		if err := m.file.Close(); err != nil {
			errs = append(errs, err)
		}
		m.file = nil
	}
	return errors.Join(errs...)
}

