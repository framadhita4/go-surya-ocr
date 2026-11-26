package vision

import (
	"github.com/framadhita/go-surya-ocr/pkg/engine/quant"
	"github.com/framadhita/go-surya-ocr/pkg/engine/compute"
	"errors"
	"fmt"
	"image"

	"github.com/framadhita/go-surya-ocr/pkg/format/gguf"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

// MultimodalPrompt contains aligned token IDs and projected continuous embeddings for the LLM.
type MultimodalPrompt struct {
	VisualTokens *tensor.Tensor // [576, 1024]
	TokenCount   int            // 576
	StartToken   string         // <|vision_start|>
	EndToken     string         // <|vision_end|>
}

// VisionTower is the full end-to-end Vision Transformer and Multimodal Projector engine.
type VisionTower struct {
	Config           VisionConfig
	Weights          VisionWeights
	PreprocessConfig PreprocessConfig

	scratchViT  *ViTScratch
	scratchProj *ProjectorScratch

	tokensBuf *tensor.Tensor // [TotalPatches, EmbeddingLength]
	outBuf    *tensor.Tensor // [TotalVisualTokens, ProjectionDim]
}

// LoadVisionModel loads the VisionTower weights and architecture from a parsed GGUF mmproj file.
func LoadVisionModel(gf *gguf.File) (*VisionTower, error) {
	if gf == nil {
		return nil, errors.New("vision: nil GGUF file passed to LoadVisionModel")
	}

	hp, err := gf.Hyperparameters()
	if err != nil {
		return nil, fmt.Errorf("vision: failed to extract hyperparameters: %w", err)
	}

	cfg := ConfigFromHyperparameters(hp)
	weights := VisionWeights{
		Blocks: make([]ViTBlockWeights, cfg.BlockCount),
	}

	// 1. Load Patch Embedding weights
	// In Qwen2-VL mmproj, temporal patch size is 2, split into v.patch_embd.weight and v.patch_embd.weight.1.
	// For still images, the effective weight is W0 + W1.
	w0, err := gf.Tensor("v.patch_embd.weight")
	if err != nil {
		return nil, fmt.Errorf("vision: missing tensor v.patch_embd.weight: %w", err)
	}
	bias, err := gf.Tensor("v.patch_embd.bias")
	if err != nil {
		return nil, fmt.Errorf("vision: missing tensor v.patch_embd.bias: %w", err)
	}
	weights.PatchEmbedBias = bias

	// Flatten weight shape to [EmbeddingLength, 3 * PatchSize * PatchSize]
	patchInDim := 3 * cfg.PatchSize * cfg.PatchSize // 768
	embDim := cfg.EmbeddingLength                   // 768

	wEff, err := tensor.NewAllocatedTensor([]int{embDim, patchInDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	wEffFloats, _ := wEff.Float32Data()

	// Dequantize w0 into wEff
	w0Temp, err := tensor.NewAllocatedTensor([]int{embDim, patchInDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	if err := quant.DequantizeTensor(w0, w0Temp); err != nil {
		return nil, fmt.Errorf("vision: dequantize v.patch_embd.weight failed: %w", err)
	}
	w0Floats, _ := w0Temp.Float32Data()
	copy(wEffFloats, w0Floats)

	// If temporal slice 1 exists, add it: W_eff = W0 + W1
	if w1, err := gf.Tensor("v.patch_embd.weight.1"); err == nil {
		w1Temp, err := tensor.NewAllocatedTensor([]int{embDim, patchInDim}, tensor.DTypeFP32)
		if err != nil {
			return nil, err
		}
		if err := quant.DequantizeTensor(w1, w1Temp); err != nil {
			return nil, fmt.Errorf("vision: dequantize v.patch_embd.weight.1 failed: %w", err)
		}
		w1Floats, _ := w1Temp.Float32Data()
		for i := range wEffFloats {
			wEffFloats[i] += w1Floats[i]
		}
	}
	weights.PatchEmbedWeight = wEff

	// 2. Load Position Embeddings
	posEmb, err := gf.Tensor("v.position_embd.weight")
	if err != nil {
		return nil, fmt.Errorf("vision: missing tensor v.position_embd.weight: %w", err)
	}
	weights.PositionEmbed = posEmb

	// Helper to ensure weights are FP32 for zero-allocation high-speed inference
	getFP32 := func(name string) (*tensor.Tensor, error) {
		t, err := gf.Tensor(name)
		if err != nil {
			return nil, err
		}
		if t.DType == tensor.DTypeFP32 {
			return t, nil
		}
		f32Tensor, err := tensor.NewAllocatedTensor(t.Shape, tensor.DTypeFP32)
		if err != nil {
			return nil, err
		}
		if err := quant.DequantizeTensor(t, f32Tensor); err != nil {
			return nil, fmt.Errorf("dequantize %s: %w", name, err)
		}
		return f32Tensor, nil
	}

	// 3. Load 12 ViT Transformer Blocks
	for i := 0; i < cfg.BlockCount; i++ {
		prefix := fmt.Sprintf("v.blk.%d.", i)

		ln1W, err := getFP32(prefix + "ln1.weight")
		if err != nil {
			return nil, fmt.Errorf("vision: missing %sln1.weight: %w", prefix, err)
		}
		ln1B, err := getFP32(prefix + "ln1.bias")
		if err != nil {
			return nil, fmt.Errorf("vision: missing %sln1.bias: %w", prefix, err)
		}

		qkvW, err := getFP32(prefix + "attn_qkv.weight")
		if err != nil {
			return nil, fmt.Errorf("vision: missing %sattn_qkv.weight: %w", prefix, err)
		}
		qkvB, err := getFP32(prefix + "attn_qkv.bias")
		if err != nil {
			return nil, fmt.Errorf("vision: missing %sattn_qkv.bias: %w", prefix, err)
		}

		attnOutW, err := getFP32(prefix + "attn_out.weight")
		if err != nil {
			return nil, fmt.Errorf("vision: missing %sattn_out.weight: %w", prefix, err)
		}
		attnOutB, err := getFP32(prefix + "attn_out.bias")
		if err != nil {
			return nil, fmt.Errorf("vision: missing %sattn_out.bias: %w", prefix, err)
		}

		ln2W, err := getFP32(prefix + "ln2.weight")
		if err != nil {
			return nil, fmt.Errorf("vision: missing %sln2.weight: %w", prefix, err)
		}
		ln2B, err := getFP32(prefix + "ln2.bias")
		if err != nil {
			return nil, fmt.Errorf("vision: missing %sln2.bias: %w", prefix, err)
		}

		ffnUpW, err := getFP32(prefix + "ffn_up.weight")
		if err != nil {
			return nil, fmt.Errorf("vision: missing %sffn_up.weight: %w", prefix, err)
		}
		ffnUpB, err := getFP32(prefix + "ffn_up.bias")
		if err != nil {
			return nil, fmt.Errorf("vision: missing %sffn_up.bias: %w", prefix, err)
		}

		ffnDownW, err := getFP32(prefix + "ffn_down.weight")
		if err != nil {
			return nil, fmt.Errorf("vision: missing %sffn_down.weight: %w", prefix, err)
		}
		ffnDownB, err := getFP32(prefix + "ffn_down.bias")
		if err != nil {
			return nil, fmt.Errorf("vision: missing %sffn_down.bias: %w", prefix, err)
		}

		weights.Blocks[i] = ViTBlockWeights{
			LN1Weight:     ln1W,
			LN1Bias:       ln1B,
			AttnQKVWeight: qkvW,
			AttnQKVBias:   qkvB,
			AttnOutWeight: attnOutW,
			AttnOutBias:   attnOutB,
			LN2Weight:     ln2W,
			LN2Bias:       ln2B,
			FFNUpWeight:   ffnUpW,
			FFNUpBias:     ffnUpB,
			FFNDownWeight: ffnDownW,
			FFNDownBias:   ffnDownB,
		}
	}

	// 4. Load Multimodal Projector weights
	postLNW, err := getFP32("v.post_ln.weight")
	if err != nil {
		return nil, fmt.Errorf("vision: missing v.post_ln.weight: %w", err)
	}
	postLNB, err := getFP32("v.post_ln.bias")
	if err != nil {
		return nil, fmt.Errorf("vision: missing v.post_ln.bias: %w", err)
	}

	mm0W, err := getFP32("mm.0.weight")
	if err != nil {
		return nil, fmt.Errorf("vision: missing mm.0.weight: %w", err)
	}
	mm0B, err := getFP32("mm.0.bias")
	if err != nil {
		return nil, fmt.Errorf("vision: missing mm.0.bias: %w", err)
	}

	mm2W, err := getFP32("mm.2.weight")
	if err != nil {
		return nil, fmt.Errorf("vision: missing mm.2.weight: %w", err)
	}
	mm2B, err := getFP32("mm.2.bias")
	if err != nil {
		return nil, fmt.Errorf("vision: missing mm.2.bias: %w", err)
	}

	weights.Projector = ProjectorWeights{
		PostLNWeight: postLNW,
		PostLNBias:   postLNB,
		MM0Weight:    mm0W,
		MM0Bias:      mm0B,
		MM2Weight:    mm2W,
		MM2Bias:      mm2B,
	}

	// 5. Initialize scratch buffers
	scratchViT, err := NewViTScratch(cfg)
	if err != nil {
		return nil, err
	}
	scratchProj, err := NewProjectorScratch(cfg)
	if err != nil {
		return nil, err
	}

	tokensBuf, err := tensor.NewAllocatedTensor([]int{cfg.TotalPatches(), cfg.EmbeddingLength}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	outBuf, err := tensor.NewAllocatedTensor([]int{cfg.TotalVisualTokens(), cfg.ProjectionDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}

	prepCfg := DefaultPreprocessConfig()
	prepCfg.ImageSize = cfg.ImageSize
	prepCfg.PatchSize = cfg.PatchSize
	if len(hp.VisionImageMean) == 3 {
		copy(prepCfg.Mean[:], hp.VisionImageMean)
	}
	if len(hp.VisionImageStd) == 3 {
		copy(prepCfg.Std[:], hp.VisionImageStd)
	}

	return &VisionTower{
		Config:           cfg,
		Weights:          weights,
		PreprocessConfig: prepCfg,
		scratchViT:       scratchViT,
		scratchProj:      scratchProj,
		tokensBuf:        tokensBuf,
		outBuf:           outBuf,
	}, nil
}

// ForwardPatches takes preprocessed patch tokens [TotalPatches, 3*P*P] and performs the complete forward pass:
// 1. Patch projection + Learned positional embedding
// 2. ViT Transformer blocks (12 layers)
// 3. Post LayerNorm + 2x2 Spatial Merger + Multimodal Projector
// Returns visual embedding tensor [TotalVisualTokens, ProjectionDim] ([576, 1024]).
func (vt *VisionTower) ForwardPatches(patches *tensor.Tensor) (*tensor.Tensor, error) {
	if patches == nil {
		return nil, errors.New("vision: nil patches passed to ForwardPatches")
	}

	// 1. Linear patch embedding projection: [TotalPatches, 3*P*P] -> [TotalPatches, EmbeddingLength]
	if err := compute.Linear(patches, vt.Weights.PatchEmbedWeight, vt.Weights.PatchEmbedBias, vt.tokensBuf); err != nil {
		return nil, fmt.Errorf("vision: patch projection failed: %w", err)
	}

	// Add absolute spatial positional embeddings
	tokData, err := vt.tokensBuf.Float32Data()
	if err != nil {
		return nil, err
	}
	posData, err := vt.Weights.PositionEmbed.Float32Data()
	if err != nil {
		// Try dequantize if not FP32
		posTemp, err := tensor.NewAllocatedTensor(vt.Weights.PositionEmbed.Shape, tensor.DTypeFP32)
		if err != nil {
			return nil, err
		}
		if err := quant.DequantizeTensor(vt.Weights.PositionEmbed, posTemp); err != nil {
			return nil, fmt.Errorf("vision: position embed dequantize failed: %w", err)
		}
		posData, _ = posTemp.Float32Data()
	}

	if len(tokData) != len(posData) {
		return nil, fmt.Errorf("%w: tokens length %d != pos embeddings length %d",
			tensor.ErrDimensionMismatch, len(tokData), len(posData))
	}

	gridW := vt.Config.NumPatchesPerSide()
	mergeSize := vt.Config.SpatialMergeSize
	embDim := vt.Config.EmbeddingLength
	if mergeSize > 1 {
		numMacroX := gridW / mergeSize
		for p := 0; p < vt.Config.TotalPatches(); p++ {
			macroIdx := p / (mergeSize * mergeSize)
			subIdx := p % (mergeSize * mergeSize)
			macroR := macroIdx / numMacroX
			macroC := macroIdx % numMacroX
			subR := subIdx / mergeSize
			subC := subIdx % mergeSize
			y := macroR*mergeSize + subR
			x := macroC*mergeSize + subC
			posIdx := y*gridW + x

			pOffset := p * embDim
			posOffset := posIdx * embDim
			for i := 0; i < embDim; i++ {
				tokData[pOffset+i] += posData[posOffset+i]
			}
		}
	} else {
		for i := range tokData {
			tokData[i] += posData[i]
		}
	}

	// 2. Run all ViT Transformer blocks
	for b := 0; b < vt.Config.BlockCount; b++ {
		if err := ForwardViTBlock(vt.tokensBuf, vt.Config, &vt.Weights.Blocks[b], vt.scratchViT); err != nil {
			return nil, fmt.Errorf("vision: block %d forward failed: %w", b, err)
		}
	}

	// 3. Multimodal Projector & Spatial Merge
	if err := ForwardProjector(vt.tokensBuf, vt.Config, &vt.Weights.Projector, vt.scratchProj, vt.outBuf); err != nil {
		return nil, fmt.Errorf("vision: projector forward failed: %w", err)
	}

	return vt.outBuf, nil
}

// EncodeImage executes the complete pipeline directly from an image.Image:
// Image -> Preprocess -> SlicePatches -> ViT -> Projector -> [576, 1024] Visual Tokens.
func (vt *VisionTower) EncodeImage(img image.Image) (*tensor.Tensor, error) {
	imgTensor, _, err := PreprocessImage(img, vt.PreprocessConfig)
	if err != nil {
		return nil, fmt.Errorf("vision: preprocessing failed: %w", err)
	}

	patches, err := SlicePatches(imgTensor, vt.Config.PatchSize, vt.Config.SpatialMergeSize)
	if err != nil {
		return nil, fmt.Errorf("vision: patch slicing failed: %w", err)
	}

	return vt.ForwardPatches(patches)
}

// ConstructPromptVisualTokens formats the projected visual tokens into a MultimodalPrompt
// to insert between <|vision_start|> and <|vision_end|>.
func (vt *VisionTower) ConstructPromptVisualTokens(visualTokens *tensor.Tensor) (*MultimodalPrompt, error) {
	if visualTokens == nil {
		return nil, errors.New("vision: nil visual tokens")
	}
	numTokens := visualTokens.Shape[0]
	return &MultimodalPrompt{
		VisualTokens: visualTokens,
		TokenCount:   numTokens,
		StartToken:   "<|vision_start|>",
		EndToken:     "<|vision_end|>",
	}, nil
}
