package gguf_test

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/format/gguf"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

func findModelFile(name string) string {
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

func TestRealSurya2Weights_DecoderGGUF(t *testing.T) {
	modelPath := findModelFile("surya-2.gguf")
	if modelPath == "" {
		t.Skip("skipping real model test: surya-2.gguf not found")
	}

	gf, err := gguf.OpenFile(modelPath)
	if err != nil {
		t.Fatalf("failed to open GGUF file %s: %v", modelPath, err)
	}
	defer gf.Close()

	// 1. Verify Header & Metadata
	if gf.Header.Magic != gguf.Magic {
		t.Errorf("expected GGUF magic 0x%X, got 0x%X", gguf.Magic, gf.Header.Magic)
	}
	if gf.Header.Version < 2 {
		t.Errorf("expected GGUF version >= 2, got %d", gf.Header.Version)
	}
	if len(gf.Metadata) == 0 {
		t.Fatalf("metadata key-value store is empty")
	}

	// 2. Verify Hyperparameters
	hp, err := gf.Hyperparameters()
	if err != nil {
		t.Fatalf("failed to parse hyperparameters: %v", err)
	}
	if hp.EmbeddingLength == 0 {
		t.Errorf("expected non-zero embedding length, got %d", hp.EmbeddingLength)
	}
	if hp.BlockCount == 0 {
		t.Errorf("expected non-zero block count, got %d", hp.BlockCount)
	}
	if hp.HeadCount == 0 {
		t.Errorf("expected non-zero head count, got %d", hp.HeadCount)
	}

	// 3. Verify Key Tensors Exist
	tensorsToVerify := []string{
		"token_embd.weight",
		"output_norm.weight",
	}
	for _, name := range tensorsToVerify {
		ts, err := gf.Tensor(name)
		if err != nil {
			t.Errorf("missing essential tensor %q: %v", name, err)
			continue
		}
		if ts == nil {
			t.Errorf("tensor %q returned nil", name)
			continue
		}
		if ts.NumElements() <= 0 {
			t.Errorf("tensor %q has invalid element count %d", name, ts.NumElements())
		}
		if len(ts.Data) == 0 {
			t.Errorf("tensor %q has empty data slice", name)
		}
	}

	// 4. Test Zero-Copy Tensor Slicing on Real Weights
	emb, err := gf.Tensor("token_embd.weight")
	if err != nil {
		t.Fatalf("failed to get token_embd.weight: %v", err)
	}

	// token_embd is typically [vocab_size, embedding_length]
	if len(emb.Shape) != 2 {
		t.Fatalf("expected 2D token embedding tensor, got shape %v", emb.Shape)
	}
	vocabSize := emb.Shape[0]
	embDim := emb.Shape[1]

	if vocabSize < 100 || embDim < 64 {
		t.Fatalf("unexpected token embedding dimensions: [%d, %d]", vocabSize, embDim)
	}

	// Slice first 16 token embeddings [16, embDim]
	sub1, err := emb.Slice(0, 16)
	if err != nil {
		t.Fatalf("failed to slice rows 0..16: %v", err)
	}
	if len(sub1.Shape) != 2 || sub1.Shape[0] != 16 || sub1.Shape[1] != embDim {
		t.Errorf("expected slice shape [16, %d], got %v", embDim, sub1.Shape)
	}

	// Slice arbitrary range in the middle [100..120]
	sub2, err := emb.Slice(100, 120)
	if err != nil {
		t.Fatalf("failed to slice rows 100..120: %v", err)
	}
	if len(sub2.Shape) != 2 || sub2.Shape[0] != 20 || sub2.Shape[1] != embDim {
		t.Errorf("expected slice shape [20, %d], got %v", embDim, sub2.Shape)
	}

	// Verify that slices point to disjoint sub-ranges within the same mapped memory
	sub1Ptr := &sub1.Data[0]
	sub2Ptr := &sub2.Data[0]
	if sub1Ptr == sub2Ptr {
		t.Errorf("expected sub-slices to have different base memory pointers")
	}
}

func TestRealSurya2Weights_VisionGGUF(t *testing.T) {
	modelPath := findModelFile("surya-2-mmproj.gguf")
	if modelPath == "" {
		t.Skip("skipping real model test: surya-2-mmproj.gguf not found")
	}

	gf, err := gguf.OpenFile(modelPath)
	if err != nil {
		t.Fatalf("failed to open vision GGUF %s: %v", modelPath, err)
	}
	defer gf.Close()

	if gf.Header.Magic != gguf.Magic {
		t.Errorf("expected GGUF magic, got 0x%X", gf.Header.Magic)
	}
	if len(gf.TensorInfos) == 0 {
		t.Fatalf("vision projector GGUF contains no tensors")
	}

	// Look up at least one known vision tensor
	var foundTensor *tensor.Tensor
	for _, ti := range gf.TensorInfos {
		if ts, err := gf.Tensor(ti.Name); err == nil && ts != nil {
			foundTensor = ts
			break
		}
	}

	if foundTensor == nil {
		t.Fatalf("could not locate any tensor in vision GGUF")
	}

	// Verify slicing on vision tensor
	if len(foundTensor.Shape) >= 2 && foundTensor.Shape[0] > 2 {
		sliced, err := foundTensor.Slice(0, 2)
		if err != nil {
			t.Fatalf("failed to slice vision tensor: %v", err)
		}
		if sliced.Shape[0] != 2 {
			t.Errorf("expected sliced shape[0] == 2, got %d", sliced.Shape[0])
		}
	}
}
