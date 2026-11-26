package vision

import (
	"fmt"

	"github.com/framadhita/go-surya-ocr/pkg/format/gguf"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

// VisionConfig holds all hyperparameters for the Vision Tower (ViT) and Multimodal Projector.
type VisionConfig struct {
	ImageSize           int     // Image input dimension (e.g. 768)
	PatchSize           int     // Patch size (e.g. 16)
	EmbeddingLength     int     // ViT token hidden dimension (e.g. 768)
	FeedForwardLength   int     // ViT FFN hidden dimension (e.g. 3072)
	BlockCount          int     // Number of ViT transformer blocks (e.g. 12)
	HeadCount           int     // Number of ViT attention heads (e.g. 12)
	ProjectionDim       int     // LLM text embedding dimension (e.g. 1024)
	SpatialMergeSize    int     // Patch merger spatial pooling size (e.g. 2)
	LayerNormRMSEpsilon float32 // LayerNorm epsilon (e.g. 1e-6)
	ProjectorType       string  // Projector type (e.g. "qwen3vl_merger")
	UseGELU             bool    // Whether to use GELU activation
	VisionRoPEBase      float32 // Vision 2D RoPE base frequency (default 10000.0)
}

// ConfigFromHyperparameters creates a VisionConfig from parsed GGUF hyperparameters.
func ConfigFromHyperparameters(hp *gguf.Hyperparameters) VisionConfig {
	cfg := DefaultVisionConfig()
	if hp.VisionImageSize > 0 {
		cfg.ImageSize = int(hp.VisionImageSize)
	}
	if hp.VisionPatchSize > 0 {
		cfg.PatchSize = int(hp.VisionPatchSize)
	}
	if hp.VisionEmbeddingLength > 0 {
		cfg.EmbeddingLength = int(hp.VisionEmbeddingLength)
	}
	if hp.VisionFeedForwardLength > 0 {
		cfg.FeedForwardLength = int(hp.VisionFeedForwardLength)
	}
	if hp.VisionBlockCount > 0 {
		cfg.BlockCount = int(hp.VisionBlockCount)
	}
	if hp.VisionHeadCount > 0 {
		cfg.HeadCount = int(hp.VisionHeadCount)
	}
	if hp.VisionProjectionDim > 0 {
		cfg.ProjectionDim = int(hp.VisionProjectionDim)
	}
	if hp.VisionSpatialMergeSize > 0 {
		cfg.SpatialMergeSize = int(hp.VisionSpatialMergeSize)
	}
	if hp.VisionLayerNormEpsilon > 0 {
		cfg.LayerNormRMSEpsilon = hp.VisionLayerNormEpsilon
	}
	if hp.ProjectorType != "" {
		cfg.ProjectorType = hp.ProjectorType
	}
	cfg.UseGELU = hp.UseGELU
	return cfg
}

// DefaultVisionConfig returns the standard Surya 2 OCR vision tower configuration.
func DefaultVisionConfig() VisionConfig {
	return VisionConfig{
		ImageSize:           768,
		PatchSize:           16,
		EmbeddingLength:     768,
		FeedForwardLength:   3072,
		BlockCount:          12,
		HeadCount:           12,
		ProjectionDim:       1024,
		SpatialMergeSize:    2,
		LayerNormRMSEpsilon: 1e-6,
		ProjectorType:       "qwen3vl_merger",
		UseGELU:             true,
		VisionRoPEBase:      10000.0,
	}
}

// NumPatchesPerSide returns the number of patches along one dimension (e.g. 768 / 16 = 48).
func (c *VisionConfig) NumPatchesPerSide() int {
	return c.ImageSize / c.PatchSize
}

// TotalPatches returns the total number of raw patches (e.g. 48 * 48 = 2304).
func (c *VisionConfig) TotalPatches() int {
	p := c.NumPatchesPerSide()
	return p * p
}

// NumMergedPatchesPerSide returns the merged patch grid width/height (e.g. 48 / 2 = 24).
func (c *VisionConfig) NumMergedPatchesPerSide() int {
	return c.NumPatchesPerSide() / c.SpatialMergeSize
}

// TotalVisualTokens returns the final number of projected visual tokens (e.g. 24 * 24 = 576).
func (c *VisionConfig) TotalVisualTokens() int {
	m := c.NumMergedPatchesPerSide()
	return m * m
}

// MergedDimension returns the concatenated feature dimension entering mm.0 (e.g. 2*2 * 768 = 3072).
func (c *VisionConfig) MergedDimension() int {
	return (c.SpatialMergeSize * c.SpatialMergeSize) * c.EmbeddingLength
}

// ViTBlockWeights contains all weights for a single Vision Transformer block.
type ViTBlockWeights struct {
	LN1Weight     *tensor.Tensor // [EmbeddingLength] (FP32)
	LN1Bias       *tensor.Tensor // [EmbeddingLength] (FP32)
	AttnQKVWeight *tensor.Tensor // [3 * EmbeddingLength, EmbeddingLength] (FP16/FP32)
	AttnQKVBias   *tensor.Tensor // [3 * EmbeddingLength] (FP32)
	AttnOutWeight *tensor.Tensor // [EmbeddingLength, EmbeddingLength] (FP16/FP32)
	AttnOutBias   *tensor.Tensor // [EmbeddingLength] (FP32)

	LN2Weight     *tensor.Tensor // [EmbeddingLength] (FP32)
	LN2Bias       *tensor.Tensor // [EmbeddingLength] (FP32)
	FFNUpWeight   *tensor.Tensor // [FeedForwardLength, EmbeddingLength] (FP16/FP32)
	FFNUpBias     *tensor.Tensor // [FeedForwardLength] (FP32)
	FFNDownWeight *tensor.Tensor // [EmbeddingLength, FeedForwardLength] (FP16/FP32)
	FFNDownBias   *tensor.Tensor // [EmbeddingLength] (FP32)
}

// ProjectorWeights contains weights for the spatial patch merger and multimodal projection layers.
type ProjectorWeights struct {
	PostLNWeight *tensor.Tensor // [EmbeddingLength] (FP32)
	PostLNBias   *tensor.Tensor // [EmbeddingLength] (FP32)
	MM0Weight    *tensor.Tensor // [MergedDim, MergedDim] (FP16/FP32)
	MM0Bias      *tensor.Tensor // [MergedDim] (FP32)
	MM2Weight    *tensor.Tensor // [ProjectionDim, MergedDim] (FP16/FP32)
	MM2Bias      *tensor.Tensor // [ProjectionDim] (FP32)
}

// VisionWeights holds all parameters for the complete Vision Tower.
type VisionWeights struct {
	PatchEmbedWeight *tensor.Tensor // [EmbeddingLength, 3 * PatchSize * PatchSize] (FP32)
	PatchEmbedBias   *tensor.Tensor // [EmbeddingLength] (FP32)
	PositionEmbed    *tensor.Tensor // [TotalPatches, EmbeddingLength] (FP32)
	Blocks           []ViTBlockWeights
	Projector        ProjectorWeights
}

// Summary returns a human-readable description of the Vision Tower configuration.
func (c *VisionConfig) Summary() string {
	return fmt.Sprintf("VisionTower [img=%dx%d, patch=%d, rawPatches=%d, emb=%d, heads=%d, blocks=%d, mergedTokens=%d, projDim=%d]",
		c.ImageSize, c.ImageSize, c.PatchSize, c.TotalPatches(), c.EmbeddingLength,
		c.HeadCount, c.BlockCount, c.TotalVisualTokens(), c.ProjectionDim)
}

