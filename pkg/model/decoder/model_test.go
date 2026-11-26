package decoder_test

import (
	"github.com/framadhita/go-surya-ocr/pkg/engine/memory"
	"image"
	"image/color"
	"math"
	"math/rand"
	"os"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/model/decoder"
	"github.com/framadhita/go-surya-ocr/pkg/format/gguf"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
	"github.com/framadhita/go-surya-ocr/pkg/model/vision"
)

func createRandomFP32Tensor(shape []int, scale float32) *tensor.Tensor {
	t, _ := tensor.NewAllocatedTensor(shape, tensor.DTypeFP32)
	data, _ := t.Float32Data()
	for i := range data {
		data[i] = (rand.Float32()*2 - 1) * scale
	}
	return t
}

func createConstantFP32Tensor(shape []int, val float32) *tensor.Tensor {
	t, _ := tensor.NewAllocatedTensor(shape, tensor.DTypeFP32)
	data, _ := t.Float32Data()
	for i := range data {
		data[i] = val
	}
	return t
}

func TestSwiGLU_Synthetic(t *testing.T) {
	embDim := 8
	ffnDim := 16

	x := createRandomFP32Tensor([]int{embDim}, 1.0)
	wGate := createRandomFP32Tensor([]int{ffnDim, embDim}, 0.5)
	wUp := createRandomFP32Tensor([]int{ffnDim, embDim}, 0.5)
	wDown := createRandomFP32Tensor([]int{embDim, ffnDim}, 0.5)

	out, err := tensor.NewAllocatedTensor([]int{embDim}, tensor.DTypeFP32)
	if err != nil {
		t.Fatalf("failed to allocate out tensor: %v", err)
	}

	if err := decoder.StepSwiGLU(x, wGate, wUp, wDown, ffnDim, out); err != nil {
		t.Fatalf("SwiGLU failed: %v", err)
	}

	outData, err := out.Float32Data()
	if err != nil {
		t.Fatalf("failed to get out data: %v", err)
	}

	for i, v := range outData {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("SwiGLU output contains NaN/Inf at index %d: %v", i, v)
		}
	}
}

func TestGatedDeltaNet_Synthetic(t *testing.T) {
	cfg := decoder.DefaultDecoderConfig()
	cfg.EmbeddingLength = 16
	cfg.SSMInnerSize = 32
	cfg.SSMGroupCount = 2
	cfg.SSMStateSize = 16 // 2 * 16 = 32
	cfg.SSMConvKernel = 4

	w := &decoder.SSMLayerWeights{
		AttnNormWeight:  createConstantFP32Tensor([]int{cfg.EmbeddingLength}, 1.0),
		AttnQKVWeight:   createRandomFP32Tensor([]int{3 * cfg.SSMInnerSize, cfg.EmbeddingLength}, 0.1),
		AttnGateWeight:  createRandomFP32Tensor([]int{cfg.SSMInnerSize, cfg.EmbeddingLength}, 0.1),
		SSMConv1DWeight: createRandomFP32Tensor([]int{3 * cfg.SSMInnerSize, cfg.SSMConvKernel}, 0.1),
		SSMALog:         createConstantFP32Tensor([]int{cfg.SSMGroupCount}, -1.0),
		SSMAlphaWeight:  createRandomFP32Tensor([]int{cfg.SSMGroupCount, cfg.EmbeddingLength}, 0.1),
		SSMBetaWeight:   createRandomFP32Tensor([]int{cfg.SSMGroupCount, cfg.EmbeddingLength}, 0.1),
		SSMDTBias:       createConstantFP32Tensor([]int{cfg.SSMGroupCount}, 0.0),
		SSMNormWeight:   createConstantFP32Tensor([]int{cfg.SSMStateSize}, 1.0),
		SSMOutWeight:    createRandomFP32Tensor([]int{cfg.EmbeddingLength, cfg.SSMInnerSize}, 0.1),
	}

	state := decoder.NewSSMState(&cfg)
	out, _ := tensor.NewAllocatedTensor([]int{cfg.EmbeddingLength}, tensor.DTypeFP32)

	// Run multiple sequential steps
	for step := 0; step < 5; step++ {
		x := createRandomFP32Tensor([]int{cfg.EmbeddingLength}, 1.0)
		if err := decoder.StepGatedDeltaNet(x, w, state, &cfg, out); err != nil {
			t.Fatalf("step %d failed: %v", step, err)
		}

		outData, _ := out.Float32Data()
		for i, v := range outData {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("step %d produced NaN/Inf at index %d: %v", step, i, v)
			}
		}
	}

	// Test state reset
	state.Reset()
	for i, v := range state.ConvBuf {
		if v != 0 {
			t.Fatalf("ConvBuf not zeroed after reset at %d: %v", i, v)
		}
	}
	for i, v := range state.State {
		if v != 0 {
			t.Fatalf("State not zeroed after reset at %d: %v", i, v)
		}
	}
}

func TestFullAttention_Synthetic(t *testing.T) {
	cfg := decoder.DefaultDecoderConfig()
	cfg.EmbeddingLength = 16
	cfg.HeadCount = 4
	cfg.HeadCountKV = 2
	cfg.HeadDim = 8 // numHeads * headDim = 32; kvHeads * headDim = 16

	w := &decoder.FullAttentionLayerWeights{
		AttnNormWeight:   createConstantFP32Tensor([]int{cfg.EmbeddingLength}, 1.0),
		AttnQWeight:      createRandomFP32Tensor([]int{2 * cfg.HeadCount * cfg.HeadDim, cfg.EmbeddingLength}, 0.1),
		AttnKWeight:      createRandomFP32Tensor([]int{cfg.HeadCountKV * cfg.HeadDim, cfg.EmbeddingLength}, 0.1),
		AttnVWeight:      createRandomFP32Tensor([]int{cfg.HeadCountKV * cfg.HeadDim, cfg.EmbeddingLength}, 0.1),
		AttnQNormWeight:  createConstantFP32Tensor([]int{cfg.HeadDim}, 1.0),
		AttnKNormWeight:  createConstantFP32Tensor([]int{cfg.HeadDim}, 1.0),
		AttnOutputWeight: createRandomFP32Tensor([]int{cfg.EmbeddingLength, cfg.HeadCount * cfg.HeadDim}, 0.1),
	}

	kvCfg := memory.KVCacheConfig{
		NumLayers:  1,
		MaxSeqLen:  10,
		NumKVHeads: cfg.HeadCountKV,
		HeadDim:    cfg.HeadDim,
		DType:      tensor.DTypeFP32,
	}
	kvCache, err := memory.NewKVCache(kvCfg)
	if err != nil {
		t.Fatalf("failed to create kvcache: %v", err)
	}

	out, _ := tensor.NewAllocatedTensor([]int{cfg.EmbeddingLength}, tensor.DTypeFP32)

	for pos := 0; pos < 4; pos++ {
		x := createRandomFP32Tensor([]int{cfg.EmbeddingLength}, 1.0)
		gridPos := [3]int{pos, pos, pos}

		if err := decoder.StepFullAttention(x, w, pos, gridPos, kvCache, 0, &cfg, out); err != nil {
			t.Fatalf("StepFullAttention failed at pos %d: %v", pos, err)
		}

		if err := kvCache.Advance(1); err != nil {
			t.Fatalf("advance kvcache failed at pos %d: %v", pos, err)
		}

		outData, _ := out.Float32Data()
		for i, v := range outData {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("pos %d produced NaN/Inf at index %d: %v", pos, i, v)
			}
		}
	}

	if kvCache.SeqLen() != 4 {
		t.Fatalf("expected kvcache seqLen 4, got %d", kvCache.SeqLen())
	}
}

func TestHybridLayerRouting(t *testing.T) {
	cfg := decoder.DefaultDecoderConfig()
	cfg.BlockCount = 24
	cfg.FullAttentionInterval = 4

	expectedFullAttn := map[int]int{
		3:  0,
		7:  1,
		11: 2,
		15: 3,
		19: 4,
		23: 5,
	}

	for l := 0; l < 24; l++ {
		isFull := cfg.IsFullAttentionLayer(l)
		expectedKVIdx, shouldBeFull := expectedFullAttn[l]

		if isFull != shouldBeFull {
			t.Errorf("layer %d: expected isFull=%v, got %v", l, shouldBeFull, isFull)
		}

		if isFull {
			kvIdx := cfg.FullAttentionLayerIndex(l)
			if kvIdx != expectedKVIdx {
				t.Errorf("layer %d: expected kvIdx=%d, got %d", l, expectedKVIdx, kvIdx)
			}
		}
	}

	if cfg.NumFullAttentionLayers() != 6 {
		t.Errorf("expected 6 full attention layers, got %d", cfg.NumFullAttentionLayers())
	}
	if cfg.NumSSMLayers() != 18 {
		t.Errorf("expected 18 SSM layers, got %d", cfg.NumSSMLayers())
	}
}

func TestRealModelDecoder(t *testing.T) {
	modelPath := "../../../models/surya-2.gguf"
	if _, err := os.Stat(modelPath); os.IsNotExist(err) {
		t.Skipf("Model file not found at %s, skipping real model test", modelPath)
	}

	gf, err := gguf.OpenFile(modelPath)
	if err != nil {
		t.Fatalf("failed to parse GGUF file: %v", err)
	}
	defer gf.Close()

	dec, err := decoder.LoadDecoder(gf)
	if err != nil {
		t.Fatalf("failed to load decoder: %v", err)
	}

	t.Logf("Loaded %s", dec.Config.Summary())

	if dec.Config.BlockCount != 24 {
		t.Errorf("expected 24 blocks, got %d", dec.Config.BlockCount)
	}
	if dec.Config.EmbeddingLength != 1024 {
		t.Errorf("expected 1024 embedding dim, got %d", dec.Config.EmbeddingLength)
	}
	if dec.Config.VocabSize != 65425 {
		t.Errorf("expected 65425 vocab size, got %d", dec.Config.VocabSize)
	}

	// 1. Test token embedding retrieval
	tokVec := make([]float32, dec.Config.EmbeddingLength)
	testTokID := 1 // e.g. <|im_start|> or common token
	if err := dec.TokenEmbedding(testTokID, tokVec); err != nil {
		t.Fatalf("failed to get token %d embedding: %v", testTokID, err)
	}

	var sumSq float32
	for _, v := range tokVec {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("token embedding has NaN/Inf: %v", v)
		}
		sumSq += v * v
	}
	if sumSq == 0 {
		t.Fatalf("token embedding is all zeros")
	}

	// If in short mode, stop after architecture and embedding validation
	if testing.Short() {
		t.Log("Skipping full 24-layer forward pass in short mode")
		return
	}

	// 2. Run ForwardToken on pos 0
	logits, err := dec.ForwardToken(tokVec, 0, [3]int{0, 0, 0})
	if err != nil {
		t.Fatalf("ForwardToken pos 0 failed: %v", err)
	}

	if len(logits) != dec.Config.VocabSize {
		t.Fatalf("expected %d logits, got %d", dec.Config.VocabSize, len(logits))
	}

	bestTok := decoder.ArgMax(logits)
	t.Logf("Pos 0 predicted token: %d (logit=%f)", bestTok, logits[bestTok])

	if bestTok < 0 || bestTok >= dec.Config.VocabSize {
		t.Fatalf("predicted token %d out of vocab range", bestTok)
	}

	// 3. Run Decode for 2 steps
	genTokens, err := dec.Decode(logits, 2, []int{151645})
	if err != nil {
		t.Fatalf("Decode failed: %v", err)
	}
	t.Logf("Generated tokens: %v", genTokens)

	if len(genTokens) != 2 {
		t.Fatalf("expected 2 tokens generated, got %d", len(genTokens))
	}
}

func TestEndToEndVisionDecoderPrefill(t *testing.T) {
	if testing.Short() {
		t.Skip("Skipping end-to-end vision decoder test in short mode")
	}

	decoderPath := "../../../models/surya-2.gguf"
	mmprojPath := "../../../models/surya-2-mmproj.gguf"

	if _, err := os.Stat(decoderPath); os.IsNotExist(err) {
		t.Skipf("Decoder model not found: %s", decoderPath)
	}
	if _, err := os.Stat(mmprojPath); os.IsNotExist(err) {
		t.Skipf("Vision model not found: %s", mmprojPath)
	}

	// 1. Load Vision Model and encode synthetic image
	mmGf, err := gguf.OpenFile(mmprojPath)
	if err != nil {
		t.Fatalf("failed to open vision GGUF: %v", err)
	}
	defer mmGf.Close()

	visModel, err := vision.LoadVisionModel(mmGf)
	if err != nil {
		t.Fatalf("failed to load vision model: %v", err)
	}

	img := image.NewRGBA(image.Rect(0, 0, 336, 336))
	// Draw a simple pattern
	for y := 0; y < 336; y++ {
		for x := 0; x < 336; x++ {
			img.Set(x, y, color.RGBA{R: uint8(x % 256), G: uint8(y % 256), B: 128, A: 255})
		}
	}

	visTokens, err := visModel.EncodeImage(img)
	if err != nil {
		t.Fatalf("EncodeImage failed: %v", err)
	}
	t.Logf("Vision encoder produced %v tokens", visTokens.Shape)

	// 2. Load Decoder
	gf, err := gguf.OpenFile(decoderPath)
	if err != nil {
		t.Fatalf("failed to open decoder GGUF: %v", err)
	}
	defer gf.Close()

	dec, err := decoder.LoadDecoder(gf)
	if err != nil {
		t.Fatalf("failed to load decoder: %v", err)
	}

	// Test prefill with visual tokens
	// Prompt: [1 (im_start), 11 (image_pad), 2 (im_end)]
	promptTokens := []int{1, 11, 2}
	imagePadID := 11

	// For quick test, we can slice visual tokens to e.g. 4 tokens to keep CPU test fast:
	// But let's check: can we test with 4 visual tokens?
	// In Prefill, gridSize = sqrt(numVisTokens) = sqrt(4) = 2 (2x2 grid)
	smallVisTokens, err := visTokens.Slice(0, 4)
	if err != nil {
		t.Fatalf("failed to slice visual tokens: %v", err)
	}

	t.Logf("Running Prefill with 4 visual tokens + 2 text tokens...")
	lastLogits, err := dec.Prefill(promptTokens, smallVisTokens, imagePadID)
	if err != nil {
		t.Fatalf("Prefill failed: %v", err)
	}

	if len(lastLogits) != dec.Config.VocabSize {
		t.Fatalf("expected %d logits, got %d", dec.Config.VocabSize, len(lastLogits))
	}

	nextTok := decoder.ArgMax(lastLogits)
	t.Logf("Prefill predicted next token: %d (logit=%f)", nextTok, lastLogits[nextTok])

	// 3. Decode 1 step
	genTokens, err := dec.Decode(lastLogits, 1, []int{0, 2})
	if err != nil {
		t.Fatalf("Decode failed: %v", err)
	}
	t.Logf("Generated tokens: %v", genTokens)

	if len(genTokens) != 1 {
		t.Fatalf("expected 1 token generated, got %d", len(genTokens))
	}
}
