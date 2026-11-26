package memory

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
	"golang.org/x/sys/unix"
)

func TestMmapFileBasic(t *testing.T) {
	// Create a temporary file with sample binary data
	tmpDir := t.TempDir()
	filePath := filepath.Join(tmpDir, "test_weights.bin")

	// 100 float32s = 400 bytes
	numFloats := 100
	rawBytes := make([]byte, numFloats*4)
	for i := 0; i < numFloats; i++ {
		val := float32(i) * 1.5
		binary.LittleEndian.PutUint32(rawBytes[i*4:(i+1)*4], math.Float32bits(val))
	}

	if err := os.WriteFile(filePath, rawBytes, 0644); err != nil {
		t.Fatalf("failed to write temp file: %v", err)
	}

	mmapFile, err := OpenMmapFile(filePath)
	if err != nil {
		t.Fatalf("OpenMmapFile failed: %v", err)
	}
	defer mmapFile.Close()

	if mmapFile.Len() != int64(len(rawBytes)) {
		t.Errorf("expected size %d, got %d", len(rawBytes), mmapFile.Len())
	}
	if len(mmapFile.Data()) != len(rawBytes) {
		t.Errorf("expected data len %d, got %d", len(rawBytes), len(mmapFile.Data()))
	}

	// Test sub-slice
	slice, err := mmapFile.Slice(16, 32)
	if err != nil {
		t.Fatalf("Slice failed: %v", err)
	}
	if len(slice) != 32 {
		t.Errorf("expected slice len 32, got %d", len(slice))
	}

	// Test zero-copy TensorAt
	tensor, err := mmapFile.TensorAt(16, []int{8}, tensor.DTypeFP32)
	if err != nil {
		t.Fatalf("TensorAt failed: %v", err)
	}
	if tensor.NumElements() != 8 {
		t.Errorf("expected 8 elements, got %d", tensor.NumElements())
	}

	// Verify values: index 4 was originally float32(4) * 1.5 = 6.0
	val, err := tensor.Float32At(0)
	if err != nil {
		t.Fatalf("Float32At(0) failed: %v", err)
	}
	expected := float32(4) * 1.5
	if val != expected {
		t.Errorf("expected %f, got %f", expected, val)
	}

	// Test Madvise
	if err := mmapFile.Madvise(unix.MADV_WILLNEED); err != nil {
		t.Errorf("Madvise failed: %v", err)
	}

	// Out of bounds tests
	if _, err := mmapFile.Slice(100, 500); err == nil {
		t.Errorf("expected error for slice exceeding file size")
	}
	if _, err := mmapFile.Slice(-1, 10); err == nil {
		t.Errorf("expected error for negative offset")
	}
}

func TestMmapEmptyFile(t *testing.T) {
	tmpDir := t.TempDir()
	filePath := filepath.Join(tmpDir, "empty.bin")
	if err := os.WriteFile(filePath, []byte{}, 0644); err != nil {
		t.Fatalf("failed to write empty file: %v", err)
	}

	_, err := OpenMmapFile(filePath)
	if err != ErrEmptyFile {
		t.Errorf("expected ErrEmptyFile, got %v", err)
	}
}

func TestMmapNonExistentFile(t *testing.T) {
	_, err := OpenMmapFile("/path/does/not/exist/surya_model.gguf")
	if err == nil {
		t.Errorf("expected error opening non-existent file, got nil")
	}
}

func TestMmapRealModelIfPresent(t *testing.T) {
	modelPath := "../../models/surya-2.gguf"
	if _, err := os.Stat(modelPath); os.IsNotExist(err) {
		t.Skip("real model file not present, skipping")
	}

	mf, err := OpenMmapFile(modelPath)
	if err != nil {
		t.Fatalf("failed to mmap real model file: %v", err)
	}
	defer mf.Close()

	if mf.Len() < 1024*1024 {
		t.Errorf("expected model file > 1MB, got %d bytes", mf.Len())
	}

	// Check GGUF magic bytes (0x46554747 = "GGUF")
	header, err := mf.Slice(0, 4)
	if err != nil {
		t.Fatalf("failed to read magic bytes: %v", err)
	}
	magic := string(header)
	if magic != "GGUF" {
		t.Errorf("expected GGUF magic bytes, got %s", magic)
	}

	// Check GGUF version (uint32)
	versionBytes, err := mf.Slice(4, 4)
	if err != nil {
		t.Fatalf("failed to read version: %v", err)
	}
	version := binary.LittleEndian.Uint32(versionBytes)
	if version < 2 || version > 3 {
		t.Errorf("unexpected GGUF version: %d", version)
	}
}

func TestMmapCloseAndDoubleClose(t *testing.T) {
	tmpDir := t.TempDir()
	filePath := filepath.Join(tmpDir, "dummy.bin")
	_ = os.WriteFile(filePath, []byte("helloworld"), 0644)

	mf, err := OpenMmapFile(filePath)
	if err != nil {
		t.Fatalf("failed to open mmap: %v", err)
	}

	if err := mf.Close(); err != nil {
		t.Fatalf("first close failed: %v", err)
	}
	if err := mf.Close(); err != nil {
		t.Fatalf("double close failed: %v", err)
	}

	if _, err := mf.Slice(0, 5); err != ErrMmapClosed {
		t.Errorf("expected ErrMmapClosed, got %v", err)
	}
}

