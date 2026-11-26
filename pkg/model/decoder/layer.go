package decoder

import (
	"github.com/framadhita/go-surya-ocr/pkg/engine/compute"
	"errors"
	"fmt"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

// ForwardLayer executes a single hybrid transformer block for a single token:
// Routes to either GatedDeltaNet (SSM) or Full Attention based on layerIdx,
// followed by SwiGLU FFN and residual connections.
func ForwardLayer(
	x *tensor.Tensor,
	layerIdx int,
	weights *DecoderWeights,
	state *DecoderState,
	cfg *DecoderConfig,
	gridPos [3]int,
) error {
	if x == nil || weights == nil || state == nil || cfg == nil {
		return errors.New("decoder: nil argument passed to ForwardLayer")
	}

	embDim := cfg.EmbeddingLength
	ffnDim := cfg.FeedForwardLength

	scratch := state.Scratch
	var attnOut, normX, ffnOut *tensor.Tensor

	if scratch != nil && scratch.AttnOut != nil {
		attnOut = scratch.AttnOut
		normX = scratch.NormX
		ffnOut = scratch.FFNOut
	} else {
		var err error
		attnOut, err = tensor.NewAllocatedTensor([]int{embDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		normX, err = tensor.NewAllocatedTensor([]int{embDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		ffnOut, err = tensor.NewAllocatedTensor([]int{embDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
	}

	var postNormWeight *tensor.Tensor
	var ffnGate, ffnUp, ffnDown *tensor.Tensor

	if cfg.IsFullAttentionLayer(layerIdx) {
		w, ok := weights.FullAttnLayers[layerIdx]
		if !ok || w == nil {
			return fmt.Errorf("decoder: missing weights for full attention layer %d", layerIdx)
		}
		kvLayerIdx := cfg.FullAttentionLayerIndex(layerIdx)

		if err := StepFullAttention(x, w, state.CurrentPos, gridPos, state.KVCache, kvLayerIdx, cfg, attnOut, scratch); err != nil {
			return fmt.Errorf("full attention layer %d failed: %w", layerIdx, err)
		}

		postNormWeight = w.PostAttentionNormWeight
		ffnGate = w.FFNGateWeight
		ffnUp = w.FFNUpWeight
		ffnDown = w.FFNDownWeight
	} else {
		w, ok := weights.SSMLayers[layerIdx]
		if !ok || w == nil {
			return fmt.Errorf("decoder: missing weights for SSM layer %d", layerIdx)
		}
		ssmState, ok := state.SSMStates[layerIdx]
		if !ok || ssmState == nil {
			return fmt.Errorf("decoder: missing state for SSM layer %d", layerIdx)
		}

		if err := StepGatedDeltaNet(x, w, ssmState, cfg, attnOut, scratch); err != nil {
			return fmt.Errorf("ssm layer %d failed: %w", layerIdx, err)
		}

		postNormWeight = w.PostAttentionNormWeight
		ffnGate = w.FFNGateWeight
		ffnUp = w.FFNUpWeight
		ffnDown = w.FFNDownWeight
	}

	// 1. First residual connection: x = x + attnOut
	xData, _ := x.Float32Data()
	attnData, _ := attnOut.Float32Data()
	for i := range xData {
		xData[i] += attnData[i]
	}

	// 2. Post-attention RMSNorm
	if err := compute.RMSNorm(x, postNormWeight, cfg.RMSEpsilon, normX); err != nil {
		return fmt.Errorf("post attention norm layer %d failed: %w", layerIdx, err)
	}

	// 3. SwiGLU Feed-Forward Network
	if err := StepSwiGLU(normX, ffnGate, ffnUp, ffnDown, ffnDim, ffnOut, scratch); err != nil {
		return fmt.Errorf("ffn layer %d failed: %w", layerIdx, err)
	}

	// 4. Second residual connection: x = x + ffnOut
	ffnData, _ := ffnOut.Float32Data()
	for i := range xData {
		xData[i] += ffnData[i]
	}

	return nil
}

// ForwardBatchedLayer executes a single hybrid transformer block for a batch of N tokens:
// Routes to either GatedDeltaNet (SSM) or Full Attention based on layerIdx,
// followed by residual connection, post-attention RMSNorm, batched SwiGLU FFN, and residual connection.
func ForwardBatchedLayer(
	x *tensor.Tensor,
	layerIdx int,
	weights *DecoderWeights,
	state *DecoderState,
	cfg *DecoderConfig,
	startPos int,
	gridPositions [][3]int,
	batchedScratch *DecoderBatchedScratch,
) error {
	if x == nil || weights == nil || state == nil || cfg == nil {
		return errors.New("decoder: nil argument passed to ForwardBatchedLayer")
	}

	n := x.Shape[0]
	embDim := cfg.EmbeddingLength
	ffnDim := cfg.FeedForwardLength

	var attnOut, normX, ffnOut *tensor.Tensor
	var ffnGateBuf, ffnUpBuf *tensor.Tensor

	if batchedScratch != nil && batchedScratch.MaxTokens >= n {
		attnOut = batchedScratch.AttnOut
		normX = batchedScratch.XNorm2
		ffnOut = batchedScratch.FFNOut
		ffnGateBuf = batchedScratch.FFNGate
		ffnUpBuf = batchedScratch.FFNUp
	} else {
		var err error
		attnOut, err = tensor.NewAllocatedTensor([]int{n, embDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		normX, err = tensor.NewAllocatedTensor([]int{n, embDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
		ffnOut, err = tensor.NewAllocatedTensor([]int{n, embDim}, tensor.DTypeFP32)
		if err != nil {
			return err
		}
	}

	var postNormWeight *tensor.Tensor
	var ffnGate, ffnUp, ffnDown *tensor.Tensor

	if cfg.IsFullAttentionLayer(layerIdx) {
		w, ok := weights.FullAttnLayers[layerIdx]
		if !ok || w == nil {
			return fmt.Errorf("decoder: missing weights for full attention layer %d", layerIdx)
		}
		kvLayerIdx := cfg.FullAttentionLayerIndex(layerIdx)

		if err := ForwardBatchedAttention(x, w, startPos, gridPositions, state.KVCache, kvLayerIdx, cfg, attnOut, batchedScratch); err != nil {
			return fmt.Errorf("batched full attention layer %d failed: %w", layerIdx, err)
		}

		postNormWeight = w.PostAttentionNormWeight
		ffnGate = w.FFNGateWeight
		ffnUp = w.FFNUpWeight
		ffnDown = w.FFNDownWeight
	} else {
		w, ok := weights.SSMLayers[layerIdx]
		if !ok || w == nil {
			return fmt.Errorf("decoder: missing weights for SSM layer %d", layerIdx)
		}
		ssmState, ok := state.SSMStates[layerIdx]
		if !ok || ssmState == nil {
			return fmt.Errorf("decoder: missing state for SSM layer %d", layerIdx)
		}

		if err := ForwardBatchedDeltaNet(x, w, ssmState, cfg, attnOut, batchedScratch); err != nil {
			return fmt.Errorf("batched ssm layer %d failed: %w", layerIdx, err)
		}

		postNormWeight = w.PostAttentionNormWeight
		ffnGate = w.FFNGateWeight
		ffnUp = w.FFNUpWeight
		ffnDown = w.FFNDownWeight
	}

	// 1. First residual connection: x = x + attnOut
	xData, _ := x.Float32Data()
	attnData, _ := attnOut.Float32Data()
	for i := range xData {
		xData[i] += attnData[i]
	}

	// 2. Post-attention RMSNorm on all N tokens
	if err := compute.RMSNorm(x, postNormWeight, cfg.RMSEpsilon, normX); err != nil {
		return fmt.Errorf("batched post attention norm layer %d failed: %w", layerIdx, err)
	}

	// 3. Batched SwiGLU Feed-Forward Network
	if err := ForwardBatchedSwiGLU(normX, ffnGate, ffnUp, ffnDown, ffnDim, ffnOut, ffnGateBuf, ffnUpBuf); err != nil {
		return fmt.Errorf("batched ffn layer %d failed: %w", layerIdx, err)
	}

	// 4. Second residual connection: x = x + ffnOut
	ffnData, _ := ffnOut.Float32Data()
	for i := range xData {
		xData[i] += ffnData[i]
	}

	return nil
}

