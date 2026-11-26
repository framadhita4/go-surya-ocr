package memory

import (
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

func TestWorkspacePingPong(t *testing.T) {
	ws, err := NewWorkspace(1024)
	if err != nil {
		t.Fatalf("failed to create workspace: %v", err)
	}
	defer ws.Close()

	if ws.BufferSize() != 1024 {
		t.Errorf("expected buffer size 1024, got %d", ws.BufferSize())
	}
	if ws.Step() != 0 {
		t.Errorf("expected initial step 0, got %d", ws.Step())
	}

	bufIn0 := ws.InputBuffer()
	bufOut0 := ws.OutputBuffer()

	// Initial step: In is A, Out is B
	if &bufIn0[0] == &bufOut0[0] {
		t.Fatalf("Input and Output buffers should be distinct")
	}

	// Write data to output buffer
	bufOut0[0] = 0x42

	// Ping-pong swap
	ws.Swap()
	if ws.Step() != 1 {
		t.Errorf("expected step 1 after swap, got %d", ws.Step())
	}

	bufIn1 := ws.InputBuffer()
	bufOut1 := ws.OutputBuffer()

	// In1 should be previous Out0
	if &bufIn1[0] != &bufOut0[0] {
		t.Errorf("expected InputBuffer to be previous OutputBuffer after Swap")
	}
	if bufIn1[0] != 0x42 {
		t.Errorf("expected byte 0x42 in swapped input buffer, got %x", bufIn1[0])
	}
	// Out1 should be previous In0
	if &bufOut1[0] != &bufIn0[0] {
		t.Errorf("expected OutputBuffer to be previous InputBuffer after Swap")
	}

	// Another swap: returns to original arrangement
	ws.Swap()
	if ws.Step() != 2 {
		t.Errorf("expected step 2, got %d", ws.Step())
	}
	if &ws.InputBuffer()[0] != &bufIn0[0] {
		t.Errorf("expected input buffer to be bufIn0 again")
	}

	// Reset
	ws.Reset()
	if ws.Step() != 0 {
		t.Errorf("expected step 0 after reset, got %d", ws.Step())
	}
}

func TestWorkspaceTensorFlow(t *testing.T) {
	// Simulate multi-layer activation passing
	ws, err := NewWorkspace(4096)
	if err != nil {
		t.Fatalf("failed to create workspace: %v", err)
	}
	defer ws.Close()

	shape := []int{4, 16} // 64 float32 = 256 bytes

	// Layer 0: write to OutputTensor
	outT0, err := ws.OutputTensor(shape, tensor.DTypeFP32)
	if err != nil {
		t.Fatalf("failed to create output tensor: %v", err)
	}
	if err := outT0.SetFloat32At(99.5, 2, 5); err != nil {
		t.Fatalf("SetFloat32At failed: %v", err)
	}

	// Swap workspace for next layer
	ws.Swap()

	// Layer 1: read from InputTensor
	inT1, err := ws.InputTensor(shape, tensor.DTypeFP32)
	if err != nil {
		t.Fatalf("failed to get input tensor: %v", err)
	}
	val, err := inT1.Float32At(2, 5)
	if err != nil {
		t.Fatalf("Float32At failed: %v", err)
	}
	if val != 99.5 {
		t.Errorf("expected 99.5 from previous layer, got %f", val)
	}
}

func TestWorkspaceBufferOverflow(t *testing.T) {
	ws, err := NewWorkspace(128)
	if err != nil {
		t.Fatalf("failed to create workspace: %v", err)
	}
	defer ws.Close()

	// 100 float32 = 400 bytes > 128 bytes
	_, err = ws.OutputTensor([]int{100}, tensor.DTypeFP32)
	if err == nil {
		t.Errorf("expected error for tensor exceeding buffer capacity")
	}
}

func TestWorkspaceClear(t *testing.T) {
	ws, err := NewWorkspace(256)
	if err != nil {
		t.Fatalf("failed to create workspace: %v", err)
	}
	defer ws.Close()

	bufA := ws.InputBuffer()
	bufB := ws.OutputBuffer()
	bufA[0] = 0xAA
	bufB[0] = 0xBB

	ws.Clear()

	if bufA[0] != 0 || bufB[0] != 0 {
		t.Errorf("expected zeroes after Clear, got %x, %x", bufA[0], bufB[0])
	}
}

func BenchmarkWorkspaceSwap(b *testing.B) {
	ws, err := NewWorkspace(16 * 1024)
	if err != nil {
		b.Fatalf("failed to create workspace: %v", err)
	}
	defer ws.Close()

	shape := []int{256, 16}

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = ws.OutputTensor(shape, tensor.DTypeFP32)
		ws.Swap()
		_, _ = ws.InputTensor(shape, tensor.DTypeFP32)
	}
}

