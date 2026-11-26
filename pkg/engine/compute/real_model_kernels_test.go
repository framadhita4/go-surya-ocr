package compute

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
	"github.com/framadhita/go-surya-ocr/pkg/format/gguf"
)

func findComputeModelFile(name string) string {
	candidates := []string{
		filepath.Join("../../../models", name),
		filepath.Join("../../models", name),
		filepath.Join("../models", name),
		filepath.Join("models", name),
		filepath.Join("/home/framadhita/Documents/Projects/personal/go-surya-ocr/models", name),
	}
	for _, c := range candidates {
		if _, err := os.Stat(c); err == nil {
			return c
		}
	}
	return ""
}

func TestRealModelComputeKernels(t *testing.T) {
	modelPath := findComputeModelFile("surya-2.gguf")
	if modelPath == "" {
		t.Skip("skipping real model test: surya-2.gguf not found")
	}

	gf, err := gguf.OpenFile(modelPath)
	if err != nil {
		t.Fatalf("failed to open %s: %v", modelPath, err)
	}
	defer gf.Close()

	// 1. Test RMSNorm with real output_norm.weight
	normWeight, err := gf.Tensor("output_norm.weight")
	if err != nil {
		t.Fatalf("failed to get output_norm.weight: %v", err)
	}
	if normWeight.DType != tensor.DTypeFP32 {
		t.Errorf("expected FP32 output_norm, got %s", normWeight.DType)
	}

	embLen := normWeight.Shape[0] // 1024
	x, err := tensor.NewAllocatedTensor([]int{embLen}, tensor.DTypeFP32)
	if err != nil {
		t.Fatalf("failed to allocate x: %v", err)
	}
	xFloats, _ := x.Float32Data()
	for i := range xFloats {
		xFloats[i] = 0.1 * float32(i%10)
	}

	out, err := tensor.NewAllocatedTensor([]int{embLen}, tensor.DTypeFP32)
	if err != nil {
		t.Fatalf("failed to allocate out: %v", err)
	}

	if err := RMSNorm(x, normWeight, 1e-6, out); err != nil {
		t.Fatalf("RMSNorm failed with real weight: %v", err)
	}
	outFloats, _ := out.Float32Data()
	if outFloats[0] == 0.0 && outFloats[1] == 0.0 && outFloats[2] == 0.0 {
		t.Errorf("RMSNorm output suspiciously zero")
	}

	// 2. Test MatMulVecFP16 on real token_embd.weight slice
	embWeight, err := gf.Tensor("token_embd.weight")
	if err != nil {
		t.Fatalf("failed to get token_embd.weight: %v", err)
	}
	// token_embd is [65425, 1024] in FP16

	// Slice first 10 token embeddings: [10, 1024]
	subWeight, err := embWeight.Slice(0, 10)
	if err != nil {
		t.Fatalf("failed to slice token_embd: %v", err)
	}

	vecOut, err := tensor.NewAllocatedTensor([]int{10}, tensor.DTypeFP32)
	if err != nil {
		t.Fatalf("failed to allocate vecOut: %v", err)
	}

	// x is [1024]
	if err := MatMulVec(subWeight, x, vecOut); err != nil {
		t.Fatalf("MatMulVec on real FP16 weight slice failed: %v", err)
	}

	vecOutFloats, _ := vecOut.Float32Data()
	hasNonZero := false
	for _, v := range vecOutFloats {
		if v != 0 {
			hasNonZero = true
			break
		}
	}
	if !hasNonZero {
		t.Errorf("MatMulVec result was all zeroes")
	}

	// 3. Test MROPE with model's actual dimension sections [11, 11, 10, 0]
	hp, err := gf.Hyperparameters()
	if err != nil {
		t.Fatalf("Hyperparameters failed: %v", err)
	}
	ropeCfg := RoPEConfig{
		DimensionCount:    int(hp.RoPEDimensionCount),
		FreqBase:          hp.RoPEFreqBase,
		DimensionSections: hp.RoPEDimensionSections,
		Mode:              RoPEModeSplitHalf,
	}

	table, err := NewRoPETable(ropeCfg)
	if err != nil {
		t.Fatalf("NewRoPETable failed: %v", err)
	}

	qTensor, err := tensor.NewAllocatedTensor([]int{int(hp.HeadCount), int(hp.KeyLength)}, tensor.DTypeFP32)
	if err != nil {
		t.Fatalf("failed to allocate qTensor: %v", err)
	}
	qFloats, _ := qTensor.Float32Data()
	for i := range qFloats {
		qFloats[i] = 0.5
	}

	// Apply MROPE for patch (t=0, h=3, w=5)
	if err := table.ApplyMROPE(qTensor, [3]int{0, 3, 5}); err != nil {
		t.Fatalf("ApplyMROPE failed: %v", err)
	}
}
