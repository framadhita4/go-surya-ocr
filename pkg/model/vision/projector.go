package vision

import (
	"github.com/framadhita/go-surya-ocr/pkg/engine/compute"
	"errors"
	"fmt"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

// ProjectorScratch holds preallocated buffers for multimodal projection and spatial merging.
type ProjectorScratch struct {
	PostNormBuf *tensor.Tensor // [TotalPatches, EmbeddingLength]
	MergedBuf   *tensor.Tensor // [TotalVisualTokens, MergedDim]
	MM0Buf      *tensor.Tensor // [TotalVisualTokens, MergedDim]
}

// NewProjectorScratch creates a new preallocated scratch space for multimodal projection.
func NewProjectorScratch(cfg VisionConfig) (*ProjectorScratch, error) {
	n := cfg.TotalPatches()
	emb := cfg.EmbeddingLength
	mTokens := cfg.TotalVisualTokens()
	mDim := cfg.MergedDimension()

	postNormBuf, err := tensor.NewAllocatedTensor([]int{n, emb}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	mergedBuf, err := tensor.NewAllocatedTensor([]int{mTokens, mDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	mm0Buf, err := tensor.NewAllocatedTensor([]int{mTokens, mDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}

	return &ProjectorScratch{
		PostNormBuf: postNormBuf,
		MergedBuf:   mergedBuf,
		MM0Buf:      mm0Buf,
	}, nil
}

// SpatialMerge performs 2D spatial patch merging on token representations:
// Groups a (SpatialMergeSize x SpatialMergeSize) patch neighborhood into a single token
// by concatenating their feature vectors.
// For 768x768 image with patch 16 and merge 2:
// Input: [2304, 768] (48x48 patches)
// Output: [576, 3072] (24x24 merged tokens, each 4*768 = 3072 features).
func SpatialMerge(x *tensor.Tensor, cfg VisionConfig, out *tensor.Tensor) error {
	if x == nil || out == nil {
		return errors.New("vision: nil tensor passed to SpatialMerge")
	}

	gridSize := cfg.NumPatchesPerSide()          // e.g. 48
	mergedGridSize := cfg.NumMergedPatchesPerSide() // e.g. 24
	emb := cfg.EmbeddingLength                   // e.g. 768
	mergedDim := cfg.MergedDimension()           // e.g. 3072

	expectedIn := gridSize * gridSize * emb
	expectedOut := mergedGridSize * mergedGridSize * mergedDim

	if x.NumElements() != expectedIn {
		return fmt.Errorf("%w: input elements %d != expected %d", tensor.ErrDimensionMismatch, x.NumElements(), expectedIn)
	}
	if out.NumElements() != expectedOut {
		return fmt.Errorf("%w: out elements %d != expected %d", tensor.ErrDimensionMismatch, out.NumElements(), expectedOut)
	}

	xData, err := x.Float32Data()
	if err != nil {
		return err
	}
	outData, err := out.Float32Data()
	if err != nil {
		return err
	}

	// Since input tokens are sliced and processed in (macro_r, macro_c, sub_r, sub_c) order,
	// the sub-patches belonging to each merged token are already contiguous in memory.
	copy(outData, xData)
	return nil
}

// ForwardProjector executes the multimodal projection pipeline:
// 1. Post-LayerNorm: x_norm = LayerNorm(x)
// 2. Spatial Merge: merged = SpatialMerge(x_norm) [576, 3072]
// 3. Projector layer 0: mm0 = Linear(merged) [576, 3072]
// 4. Activation: GELU(mm0)
// 5. Projector layer 2: out = Linear(mm0) [576, 1024]
func ForwardProjector(x *tensor.Tensor, cfg VisionConfig, w *ProjectorWeights, scratch *ProjectorScratch, out *tensor.Tensor) error {
	if x == nil || w == nil || scratch == nil || out == nil {
		return errors.New("vision: nil argument passed to ForwardProjector")
	}

	// 1. Post LayerNorm
	if err := compute.LayerNorm(x, w.PostLNWeight, w.PostLNBias, cfg.LayerNormRMSEpsilon, scratch.PostNormBuf); err != nil {
		return fmt.Errorf("projector post_ln failed: %w", err)
	}

	// 2. Spatial patch merging
	if err := SpatialMerge(scratch.PostNormBuf, cfg, scratch.MergedBuf); err != nil {
		return fmt.Errorf("projector spatial merge failed: %w", err)
	}

	// 3. First linear projection mm.0: [576, 3072] -> [576, 3072]
	if err := compute.Linear(scratch.MergedBuf, w.MM0Weight, w.MM0Bias, scratch.MM0Buf); err != nil {
		return fmt.Errorf("projector mm.0 linear failed: %w", err)
	}

	// 4. GELU Activation
	if cfg.UseGELU {
		if err := compute.GELUInPlace(scratch.MM0Buf); err != nil {
			return fmt.Errorf("projector gelu failed: %w", err)
		}
	}

	// 5. Second linear projection mm.2: [576, 3072] -> [576, 1024]
	if err := compute.Linear(scratch.MM0Buf, w.MM2Weight, w.MM2Bias, out); err != nil {
		return fmt.Errorf("projector mm.2 linear failed: %w", err)
	}

	return nil
}

