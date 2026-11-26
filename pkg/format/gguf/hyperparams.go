package gguf

import (
	"fmt"
)

// Hyperparameters contains parsed architecture configuration for the model.
type Hyperparameters struct {
	// Architecture name (e.g. "qwen35", "clip")
	Architecture string

	// Model metadata
	Name      string
	FileType  uint32
	SizeLabel string

	// Language Model Hyperparameters
	BlockCount            uint32
	ContextLength         uint32
	EmbeddingLength       uint32
	FeedForwardLength     uint32
	HeadCount             uint32
	HeadCountKV           uint32
	KeyLength             uint32
	ValueLength           uint32
	FullAttentionInterval uint32
	LayerNormRMSEpsilon   float32
	RoPEFreqBase          float32
	RoPEDimensionCount    uint32
	RoPEDimensionSections []int32

	// SSM (State Space Model / Linear Attention) parameters
	SSMConvKernel   uint32
	SSMStateSize    uint32
	SSMGroupCount   uint32
	SSMTimeStepRank uint32
	SSMInnerSize    uint32

	// Vision Tower / Multimodal Projector (mmproj) parameters
	HasVisionEncoder       bool
	VisionImageSize        uint32
	VisionPatchSize        uint32
	VisionEmbeddingLength  uint32
	VisionFeedForwardLength uint32
	VisionBlockCount       uint32
	VisionHeadCount        uint32
	VisionProjectionDim    uint32
	VisionSpatialMergeSize uint32
	VisionLayerNormEpsilon float32
	VisionImageMean        []float32
	VisionImageStd         []float32
	ProjectorType          string
	UseGELU                bool
	IsDeepstackLayers      []int32
}

// ExtractHyperparameters extracts and standardizes hyperparameters from GGUF metadata.
func ExtractHyperparameters(meta Metadata) (*Hyperparameters, error) {
	hp := &Hyperparameters{}

	// General architecture
	arch, _ := meta.String("general.architecture")
	hp.Architecture = arch
	hp.Name, _ = meta.String("general.name")
	hp.FileType, _ = meta.Uint32("general.file_type")
	hp.SizeLabel, _ = meta.String("general.size_label")

	// Determine prefix: usually arch + "." (e.g. "qwen35." or "qwen2.")
	prefix := ""
	if arch != "" {
		prefix = arch + "."
	}

	getU32 := func(field string) uint32 {
		if prefix != "" {
			if v, ok := meta.Uint32(prefix + field); ok {
				return v
			}
		}
		v, _ := meta.Uint32(field)
		return v
	}

	getF32 := func(field string) float32 {
		if prefix != "" {
			if v, ok := meta.Float32(prefix + field); ok {
				return v
			}
		}
		v, _ := meta.Float32(field)
		return v
	}

	hp.BlockCount = getU32("block_count")
	hp.ContextLength = getU32("context_length")
	hp.EmbeddingLength = getU32("embedding_length")
	hp.FeedForwardLength = getU32("feed_forward_length")
	hp.HeadCount = getU32("attention.head_count")
	hp.HeadCountKV = getU32("attention.head_count_kv")
	if hp.HeadCountKV == 0 {
		hp.HeadCountKV = hp.HeadCount // fallback: standard MHA if not GQA
	}
	hp.KeyLength = getU32("attention.key_length")
	hp.ValueLength = getU32("attention.value_length")
	hp.FullAttentionInterval = getU32("full_attention_interval")
	hp.LayerNormRMSEpsilon = getF32("attention.layer_norm_rms_epsilon")
	hp.RoPEFreqBase = getF32("rope.freq_base")
	hp.RoPEDimensionCount = getU32("rope.dimension_count")

	// RoPE dimension sections
	if sections, ok := meta.Int32Array(prefix + "rope.dimension_sections"); ok {
		hp.RoPEDimensionSections = sections
	}

	// SSM fields
	hp.SSMConvKernel = getU32("ssm.conv_kernel")
	hp.SSMStateSize = getU32("ssm.state_size")
	hp.SSMGroupCount = getU32("ssm.group_count")
	hp.SSMTimeStepRank = getU32("ssm.time_step_rank")
	hp.SSMInnerSize = getU32("ssm.inner_size")

	// Vision encoder fields (CLIP / mmproj)
	hp.HasVisionEncoder, _ = meta.Bool("clip.has_vision_encoder")
	hp.VisionImageSize, _ = meta.Uint32("clip.vision.image_size")
	hp.VisionPatchSize, _ = meta.Uint32("clip.vision.patch_size")
	hp.VisionEmbeddingLength, _ = meta.Uint32("clip.vision.embedding_length")
	hp.VisionFeedForwardLength, _ = meta.Uint32("clip.vision.feed_forward_length")
	hp.VisionBlockCount, _ = meta.Uint32("clip.vision.block_count")
	hp.VisionHeadCount, _ = meta.Uint32("clip.vision.attention.head_count")
	hp.VisionProjectionDim, _ = meta.Uint32("clip.vision.projection_dim")
	hp.VisionSpatialMergeSize, _ = meta.Uint32("clip.vision.spatial_merge_size")
	hp.VisionLayerNormEpsilon, _ = meta.Float32("clip.vision.attention.layer_norm_epsilon")
	hp.VisionImageMean, _ = meta.Float32Array("clip.vision.image_mean")
	hp.VisionImageStd, _ = meta.Float32Array("clip.vision.image_std")
	hp.ProjectorType, _ = meta.String("clip.projector_type")
	hp.UseGELU, _ = meta.Bool("clip.use_gelu")
	hp.IsDeepstackLayers, _ = meta.Int32Array("clip.vision.is_deepstack_layers")

	return hp, nil
}

// Summary returns a concise human-readable summary of the model hyperparameters.
func (hp *Hyperparameters) Summary() string {
	if hp.HasVisionEncoder || hp.ProjectorType != "" {
		return fmt.Sprintf("Vision Projector [arch=%s, imgSize=%d, patchSize=%d, emb=%d, heads=%d, blocks=%d, projDim=%d]",
			hp.Architecture, hp.VisionImageSize, hp.VisionPatchSize, hp.VisionEmbeddingLength,
			hp.VisionHeadCount, hp.VisionBlockCount, hp.VisionProjectionDim)
	}
	return fmt.Sprintf("Language Model [arch=%s, blocks=%d, ctx=%d, emb=%d, heads=%d/%d, ffn=%d, fullAttnInterval=%d]",
		hp.Architecture, hp.BlockCount, hp.ContextLength, hp.EmbeddingLength,
		hp.HeadCount, hp.HeadCountKV, hp.FeedForwardLength, hp.FullAttentionInterval)
}

