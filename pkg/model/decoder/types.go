package decoder

import (
	"github.com/framadhita/go-surya-ocr/pkg/engine/compute"
	"fmt"

	"github.com/framadhita/go-surya-ocr/pkg/format/gguf"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

// DecoderConfig holds architecture hyperparameters for the Qwen3.5-VL hybrid decoder.
type DecoderConfig struct {
	BlockCount            int               // Total number of layers (e.g. 24)
	EmbeddingLength       int               // Model hidden dimension (e.g. 1024)
	FeedForwardLength     int               // SwiGLU FFN intermediate dimension (e.g. 3584)
	FullAttentionInterval int               // Full attention layer frequency (e.g. 4)
	HeadCount             int               // Query attention heads (e.g. 8)
	HeadCountKV           int               // Key/Value attention heads (e.g. 2)
	HeadDim               int               // Attention head dimension (e.g. 256)
	SSMConvKernel         int               // SSM causal 1D conv kernel (e.g. 4)
	SSMStateSize          int               // SSM state dimension per head (e.g. 128)
	SSMGroupCount         int               // SSM head count (e.g. 16)
	SSMInnerSize          int               // SSM inner dimension (e.g. 2048)
	VocabSize             int               // Vocabulary size (e.g. 65425)
	RMSEpsilon            float32           // RMSNorm epsilon (e.g. 1e-6)
	RoPEConfig            compute.RoPEConfig // Rotary embedding settings
}

// DefaultDecoderConfig returns the standard architecture parameters for Surya 2 (~650M Qwen3.5).
func DefaultDecoderConfig() DecoderConfig {
	return DecoderConfig{
		BlockCount:            24,
		EmbeddingLength:       1024,
		FeedForwardLength:     3584,
		FullAttentionInterval: 4,
		HeadCount:             8,
		HeadCountKV:           2,
		HeadDim:               256,
		SSMConvKernel:         4,
		SSMStateSize:          128,
		SSMGroupCount:         16,
		SSMInnerSize:          2048,
		VocabSize:             65425,
		RMSEpsilon:            1e-6,
		RoPEConfig: compute.RoPEConfig{
			DimensionCount:    64,
			FreqBase:          1e7,
			DimensionSections: []int32{11, 11, 10, 0},
			Mode:              compute.RoPEModeSplitHalf,
		},
	}
}

// ConfigFromHyperparameters constructs a DecoderConfig from parsed GGUF metadata.
func ConfigFromHyperparameters(hp *gguf.Hyperparameters) DecoderConfig {
	cfg := DefaultDecoderConfig()
	if hp.BlockCount > 0 {
		cfg.BlockCount = int(hp.BlockCount)
	}
	if hp.EmbeddingLength > 0 {
		cfg.EmbeddingLength = int(hp.EmbeddingLength)
	}
	if hp.FeedForwardLength > 0 {
		cfg.FeedForwardLength = int(hp.FeedForwardLength)
	}
	if hp.FullAttentionInterval > 0 {
		cfg.FullAttentionInterval = int(hp.FullAttentionInterval)
	}
	if hp.HeadCount > 0 {
		cfg.HeadCount = int(hp.HeadCount)
	}
	if hp.HeadCountKV > 0 {
		cfg.HeadCountKV = int(hp.HeadCountKV)
	}
	if hp.KeyLength > 0 {
		cfg.HeadDim = int(hp.KeyLength)
	}
	if hp.SSMConvKernel > 0 {
		cfg.SSMConvKernel = int(hp.SSMConvKernel)
	}
	if hp.SSMStateSize > 0 {
		cfg.SSMStateSize = int(hp.SSMStateSize)
	}
	if hp.SSMGroupCount > 0 {
		cfg.SSMGroupCount = int(hp.SSMGroupCount)
	}
	if hp.SSMInnerSize > 0 {
		cfg.SSMInnerSize = int(hp.SSMInnerSize)
	}
	if hp.LayerNormRMSEpsilon > 0 {
		cfg.RMSEpsilon = hp.LayerNormRMSEpsilon
	}
	if hp.RoPEDimensionCount > 0 {
		cfg.RoPEConfig.DimensionCount = int(hp.RoPEDimensionCount)
	}
	if hp.RoPEFreqBase > 0 {
		cfg.RoPEConfig.FreqBase = hp.RoPEFreqBase
	}
	if len(hp.RoPEDimensionSections) > 0 {
		cfg.RoPEConfig.DimensionSections = hp.RoPEDimensionSections
	}
	return cfg
}

// IsFullAttentionLayer returns true if the layer index corresponds to a full attention layer.
// In Qwen3.5 with interval 4: layers 3, 7, 11, 15, 19, 23 are full attention.
func (c *DecoderConfig) IsFullAttentionLayer(layerIdx int) bool {
	if c.FullAttentionInterval <= 0 {
		return true
	}
	return (layerIdx+1)%c.FullAttentionInterval == 0
}

// FullAttentionLayerIndex returns the index of this full attention layer among only full attention layers
// (e.g. layer 3 -> 0, layer 7 -> 1, layer 11 -> 2, etc.), used for KV cache indexing.
func (c *DecoderConfig) FullAttentionLayerIndex(layerIdx int) int {
	return (layerIdx + 1) / c.FullAttentionInterval - 1
}

// NumFullAttentionLayers returns the total count of full attention layers (e.g. 24 / 4 = 6).
func (c *DecoderConfig) NumFullAttentionLayers() int {
	if c.FullAttentionInterval <= 0 {
		return c.BlockCount
	}
	return c.BlockCount / c.FullAttentionInterval
}

// NumSSMLayers returns the total count of linear attention / SSM layers (e.g. 24 - 6 = 18).
func (c *DecoderConfig) NumSSMLayers() int {
	return c.BlockCount - c.NumFullAttentionLayers()
}

// SSMLayerWeights contains the parameter tensors for a single Gated DeltaNet (SSM) layer.
type SSMLayerWeights struct {
	AttnNormWeight          *tensor.Tensor // [EmbeddingLength] (FP32)
	AttnQKVWeight           *tensor.Tensor // [3 * SSMInnerSize, EmbeddingLength] = [6144, 1024]
	AttnGateWeight          *tensor.Tensor // [SSMInnerSize, EmbeddingLength] = [2048, 1024]
	SSMConv1DWeight         *tensor.Tensor // [3 * SSMInnerSize, SSMConvKernel] = [6144, 4] (FP32)
	SSMALog                 *tensor.Tensor // [SSMGroupCount] = [16] (FP32)
	SSMAlphaWeight          *tensor.Tensor // [SSMGroupCount, EmbeddingLength] = [16, 1024]
	SSMBetaWeight           *tensor.Tensor // [SSMGroupCount, EmbeddingLength] = [16, 1024]
	SSMDTBias               *tensor.Tensor // [SSMGroupCount] = [16] (FP32)
	SSMNormWeight           *tensor.Tensor // [SSMStateSize] = [128] (FP32)
	SSMOutWeight            *tensor.Tensor // [EmbeddingLength, SSMInnerSize] = [1024, 2048]
	PostAttentionNormWeight *tensor.Tensor // [EmbeddingLength] (FP32)
	FFNGateWeight           *tensor.Tensor // [FeedForwardLength, EmbeddingLength] = [3584, 1024]
	FFNUpWeight             *tensor.Tensor // [FeedForwardLength, EmbeddingLength] = [3584, 1024]
	FFNDownWeight           *tensor.Tensor // [EmbeddingLength, FeedForwardLength] = [1024, 3584]
}

// FullAttentionLayerWeights contains parameter tensors for a standard Multi-Head Attention layer.
type FullAttentionLayerWeights struct {
	AttnNormWeight          *tensor.Tensor // [EmbeddingLength] (FP32)
	AttnQWeight             *tensor.Tensor // [2 * HeadCount * HeadDim, EmbeddingLength] = [4096, 1024] (Q + Gate)
	AttnKWeight             *tensor.Tensor // [HeadCountKV * HeadDim, EmbeddingLength] = [512, 1024]
	AttnVWeight             *tensor.Tensor // [HeadCountKV * HeadDim, EmbeddingLength] = [512, 1024]
	AttnQNormWeight         *tensor.Tensor // [HeadDim] = [256] (FP32)
	AttnKNormWeight         *tensor.Tensor // [HeadDim] = [256] (FP32)
	AttnOutputWeight        *tensor.Tensor // [EmbeddingLength, HeadCount * HeadDim] = [1024, 2048]
	PostAttentionNormWeight *tensor.Tensor // [EmbeddingLength] (FP32)
	FFNGateWeight           *tensor.Tensor // [FeedForwardLength, EmbeddingLength] = [3584, 1024]
	FFNUpWeight             *tensor.Tensor // [FeedForwardLength, EmbeddingLength] = [3584, 1024]
	FFNDownWeight           *tensor.Tensor // [EmbeddingLength, FeedForwardLength] = [1024, 3584]
}

// DecoderWeights holds all global and layer parameters for the hybrid decoder.
type DecoderWeights struct {
	TokenEmbed       *tensor.Tensor // [VocabSize, EmbeddingLength]
	OutputNorm       *tensor.Tensor // [EmbeddingLength] (FP32)
	OutputWeight     *tensor.Tensor // [VocabSize, EmbeddingLength]
	SSMLayers        map[int]*SSMLayerWeights
	FullAttnLayers   map[int]*FullAttentionLayerWeights
}

// Summary returns a concise description of the decoder architecture.
func (c *DecoderConfig) Summary() string {
	return fmt.Sprintf("Qwen3.5-VL Decoder [blocks=%d (SSM=%d, FullAttn=%d), emb=%d, ffn=%d, fullAttnInterval=%d, heads=%d/%d, vocab=%d]",
		c.BlockCount, c.NumSSMLayers(), c.NumFullAttentionLayers(), c.EmbeddingLength,
		c.FeedForwardLength, c.FullAttentionInterval, c.HeadCount, c.HeadCountKV, c.VocabSize)
}

