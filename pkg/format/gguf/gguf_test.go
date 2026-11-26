package gguf

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

// buildSyntheticGGUF writes a valid GGUF binary buffer for unit testing.
func buildSyntheticGGUF(alignment uint32) []byte {
	var buf bytes.Buffer

	// 1. Header
	_ = binary.Write(&buf, binary.LittleEndian, Magic)
	_ = binary.Write(&buf, binary.LittleEndian, Version3)
	_ = binary.Write(&buf, binary.LittleEndian, uint64(2)) // 2 tensors
	_ = binary.Write(&buf, binary.LittleEndian, uint64(7)) // 7 metadata kv pairs

	writeStr := func(s string) {
		_ = binary.Write(&buf, binary.LittleEndian, uint64(len(s)))
		buf.WriteString(s)
	}

	// KV 0: general.architecture (string)
	writeStr("general.architecture")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeString))
	writeStr("qwen35")

	// KV 1: general.alignment (uint32)
	writeStr("general.alignment")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeUint32))
	_ = binary.Write(&buf, binary.LittleEndian, alignment)

	// KV 2: qwen35.block_count (uint32)
	writeStr("qwen35.block_count")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeUint32))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(14))

	// KV 3: qwen35.embedding_length (uint32)
	writeStr("qwen35.embedding_length")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeUint32))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(1024))

	// KV 4: qwen35.rope.freq_base (float32)
	writeStr("qwen35.rope.freq_base")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeFloat32))
	_ = binary.Write(&buf, binary.LittleEndian, float32(1000000.0))

	// KV 5: general.tags (array of string)
	writeStr("general.tags")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeArray))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeString))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(2))
	writeStr("ocr")
	writeStr("surya")

	// KV 6: qwen35.rope.dimension_sections (array of int32)
	writeStr("qwen35.rope.dimension_sections")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeArray))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeInt32))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(4))
	_ = binary.Write(&buf, binary.LittleEndian, int32(16))
	_ = binary.Write(&buf, binary.LittleEndian, int32(16))
	_ = binary.Write(&buf, binary.LittleEndian, int32(16))
	_ = binary.Write(&buf, binary.LittleEndian, int32(16))

	// Tensor 0: "model.norm.weight", dims=[4], type=FP32 (16 bytes), offset=0
	writeStr("model.norm.weight")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(1)) // 1 dim
	_ = binary.Write(&buf, binary.LittleEndian, uint64(4)) // 4 elements
	_ = binary.Write(&buf, binary.LittleEndian, uint32(tensor.DTypeFP32))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(0)) // offset 0

	// Tensor 1: "model.embed.weight", dims=[4, 2], type=FP32 (32 bytes), offset=32
	writeStr("model.embed.weight")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(2)) // 2 dims: ne0=4, ne1=2
	_ = binary.Write(&buf, binary.LittleEndian, uint64(4))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(2))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(tensor.DTypeFP32))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(32)) // offset 32

	// Padding up to tensor data alignment boundary
	curLen := buf.Len()
	alignMask := int(alignment) - 1
	alignedLen := (curLen + alignMask) &^ alignMask
	padding := alignedLen - curLen
	buf.Write(make([]byte, padding))

	// Tensor 0 data: 4 float32s: [1.0, 2.0, 3.0, 4.0] (16 bytes)
	for i := 1; i <= 4; i++ {
		_ = binary.Write(&buf, binary.LittleEndian, math.Float32bits(float32(i)))
	}
	// Pad 16 bytes to offset 32
	buf.Write(make([]byte, 16))

	// Tensor 1 data: 8 float32s: [10.0, 20.0, ..., 80.0] (32 bytes)
	for i := 1; i <= 8; i++ {
		_ = binary.Write(&buf, binary.LittleEndian, math.Float32bits(float32(i*10)))
	}

	return buf.Bytes()
}

func TestGGUFSynthetic(t *testing.T) {
	alignments := []uint32{32, 64}

	for _, align := range alignments {
		raw := buildSyntheticGGUF(align)

		gf, err := ParseBytes(raw)
		if err != nil {
			t.Fatalf("ParseBytes failed for align=%d: %v", align, err)
		}

		if gf.Header.Magic != Magic {
			t.Errorf("expected magic 0x%08X, got 0x%08X", Magic, gf.Header.Magic)
		}
		if gf.Header.Version != Version3 {
			t.Errorf("expected version 3, got %d", gf.Header.Version)
		}
		if gf.Header.TensorCount != 2 {
			t.Errorf("expected 2 tensors, got %d", gf.Header.TensorCount)
		}
		if gf.Header.MetadataKVCount != 7 {
			t.Errorf("expected 7 metadata kvs, got %d", gf.Header.MetadataKVCount)
		}
		if gf.Alignment != align {
			t.Errorf("expected alignment %d, got %d", align, gf.Alignment)
		}

		// Metadata checks
		arch, ok := gf.Metadata.String("general.architecture")
		if !ok || arch != "qwen35" {
			t.Errorf("expected arch qwen35, got %s", arch)
		}

		blkCount, ok := gf.Metadata.Uint32("qwen35.block_count")
		if !ok || blkCount != 14 {
			t.Errorf("expected block_count 14, got %d", blkCount)
		}

		freqBase, ok := gf.Metadata.Float32("qwen35.rope.freq_base")
		if !ok || freqBase != 1000000.0 {
			t.Errorf("expected freq_base 1000000, got %f", freqBase)
		}

		tags, ok := gf.Metadata.StringArray("general.tags")
		if !ok || len(tags) != 2 || tags[0] != "ocr" || tags[1] != "surya" {
			t.Errorf("unexpected tags: %v", tags)
		}

		sections, ok := gf.Metadata.Int32Array("qwen35.rope.dimension_sections")
		if !ok || len(sections) != 4 || sections[0] != 16 {
			t.Errorf("unexpected sections: %v", sections)
		}

		// Hyperparameters check
		hp, err := gf.Hyperparameters()
		if err != nil {
			t.Fatalf("Hyperparameters failed: %v", err)
		}
		if hp.BlockCount != 14 || hp.EmbeddingLength != 1024 || hp.Architecture != "qwen35" {
			t.Errorf("unexpected hyperparameters: %+v", hp)
		}

		// Tensor checks
		names := gf.TensorNames()
		if len(names) != 2 || names[0] != "model.norm.weight" || names[1] != "model.embed.weight" {
			t.Errorf("unexpected tensor names: %v", names)
		}

		// Tensor 0: shape should be [4]
		t0, err := gf.Tensor("model.norm.weight")
		if err != nil {
			t.Fatalf("failed to get tensor 0: %v", err)
		}
		if len(t0.Shape) != 1 || t0.Shape[0] != 4 {
			t.Errorf("unexpected t0 shape: %v", t0.Shape)
		}
		v0, err := t0.Float32At(0)
		if err != nil || v0 != 1.0 {
			t.Errorf("expected t0[0]=1.0, got %f", v0)
		}
		v3, err := t0.Float32At(3)
		if err != nil || v3 != 4.0 {
			t.Errorf("expected t0[3]=4.0, got %f", v3)
		}

		// Tensor 1: raw dims were [4, 2] (ne0=4, ne1=2).
		// Standard row-major shape should be reversed: [2, 4]
		t1, err := gf.Tensor("model.embed.weight")
		if err != nil {
			t.Fatalf("failed to get tensor 1: %v", err)
		}
		if len(t1.Shape) != 2 || t1.Shape[0] != 2 || t1.Shape[1] != 4 {
			t.Errorf("expected t1 shape [2, 4], got %v", t1.Shape)
		}
		// Index 0 in row-major is row 0, col 0 = 10.0
		v1_0, err := t1.Float32At(0, 0)
		if err != nil || v1_0 != 10.0 {
			t.Errorf("expected t1[0,0]=10.0, got %f", v1_0)
		}
		// Row 1, col 3 = 80.0
		v1_7, err := t1.Float32At(1, 3)
		if err != nil || v1_7 != 80.0 {
			t.Errorf("expected t1[1,3]=80.0, got %f", v1_7)
		}
	}
}

func TestGGUFInvalidHeader(t *testing.T) {
	// Wrong magic
	badMagic := make([]byte, 32)
	badMagic[0] = 'B'
	badMagic[1] = 'A'
	badMagic[2] = 'D'
	badMagic[3] = '!'
	if _, err := ParseBytes(badMagic); err == nil {
		t.Errorf("expected error for bad magic")
	}

	// Short header
	if _, err := ParseBytes([]byte("GGUF")); err == nil {
		t.Errorf("expected error for truncated header")
	}
}

func TestGGUFRealModels(t *testing.T) {
	// Test surya-2.gguf if present
	modelPath := "../../models/surya-2.gguf"
	if _, err := os.Stat(modelPath); err == nil {
		gf, err := OpenFile(modelPath)
		if err != nil {
			t.Fatalf("OpenFile(%s) failed: %v", modelPath, err)
		}
		defer gf.Close()

		if gf.Header.Magic != Magic {
			t.Errorf("invalid magic in %s", modelPath)
		}
		if gf.Header.TensorCount != 321 {
			t.Errorf("expected 321 tensors, got %d", gf.Header.TensorCount)
		}
		if gf.Header.MetadataKVCount != 35 {
			t.Errorf("expected 35 metadata kvs, got %d", gf.Header.MetadataKVCount)
		}

		hp, err := gf.Hyperparameters()
		if err != nil {
			t.Fatalf("Hyperparameters failed: %v", err)
		}
		if hp.Architecture != "qwen35" {
			t.Errorf("expected arch qwen35, got %s", hp.Architecture)
		}
		if hp.BlockCount != 24 {
			t.Errorf("expected block_count 24, got %d", hp.BlockCount)
		}
		if hp.EmbeddingLength != 1024 {
			t.Errorf("expected embedding_length 1024, got %d", hp.EmbeddingLength)
		}
		if hp.FullAttentionInterval != 4 {
			t.Errorf("expected full_attention_interval 4, got %d", hp.FullAttentionInterval)
		}

		// Verify zero-copy tensor access for token embedding
		embTensor, err := gf.Tensor("token_embd.weight")
		if err != nil {
			t.Fatalf("failed to retrieve token_embd.weight: %v", err)
		}
		// Shape should be [65425, 1024]
		if len(embTensor.Shape) != 2 || embTensor.Shape[0] != 65425 || embTensor.Shape[1] != 1024 {
			t.Errorf("expected token_embd shape [65425, 1024], got %v", embTensor.Shape)
		}
		if embTensor.DType != tensor.DTypeFP16 {
			t.Errorf("expected FP16 dtype, got %s", embTensor.DType)
		}
		if len(embTensor.Data) != 65425*1024*2 {
			t.Errorf("expected data len %d, got %d", 65425*1024*2, len(embTensor.Data))
		}

		// Verify output_norm.weight (FP32)
		normTensor, err := gf.Tensor("output_norm.weight")
		if err != nil {
			t.Fatalf("failed to retrieve output_norm.weight: %v", err)
		}
		if len(normTensor.Shape) != 1 || normTensor.Shape[0] != 1024 {
			t.Errorf("expected output_norm shape [1024], got %v", normTensor.Shape)
		}
		if normTensor.DType != tensor.DTypeFP32 {
			t.Errorf("expected FP32 dtype, got %s", normTensor.DType)
		}
	}

	// Test surya-2-mmproj.gguf if present
	mmprojPath := "../../models/surya-2-mmproj.gguf"
	if _, err := os.Stat(mmprojPath); err == nil {
		gf, err := OpenFile(mmprojPath)
		if err != nil {
			t.Fatalf("OpenFile(%s) failed: %v", mmprojPath, err)
		}
		defer gf.Close()

		if gf.Header.TensorCount != 154 {
			t.Errorf("expected 154 tensors, got %d", gf.Header.TensorCount)
		}
		if gf.Header.MetadataKVCount != 23 {
			t.Errorf("expected 23 metadata kvs, got %d", gf.Header.MetadataKVCount)
		}

		hp, err := gf.Hyperparameters()
		if err != nil {
			t.Fatalf("Hyperparameters failed: %v", err)
		}
		if !hp.HasVisionEncoder {
			t.Errorf("expected HasVisionEncoder to be true")
		}
		if hp.VisionImageSize != 768 {
			t.Errorf("expected image size 768, got %d", hp.VisionImageSize)
		}
		if hp.VisionPatchSize != 16 {
			t.Errorf("expected patch size 16, got %d", hp.VisionPatchSize)
		}
		if hp.VisionEmbeddingLength != 768 {
			t.Errorf("expected vision embedding length 768, got %d", hp.VisionEmbeddingLength)
		}
		if hp.VisionProjectionDim != 1024 {
			t.Errorf("expected projection dim 1024, got %d", hp.VisionProjectionDim)
		}
	}
}
