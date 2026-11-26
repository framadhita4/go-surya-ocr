package decoder

import (
	"errors"
	"fmt"
	"math"

	"github.com/framadhita/go-surya-ocr/pkg/engine/compute"
	"github.com/framadhita/go-surya-ocr/pkg/engine/quant"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
	"github.com/framadhita/go-surya-ocr/pkg/format/gguf"
)

var ErrTokenOutOfRange = errors.New("decoder: token ID out of range")

// LayerHookFn is an optional callback invoked during decoder forward passes for debugging.
// tokenPos: sequence position of the token
// layerIdx: 0..23 (or -1 for global stages)
// stage: "input", "layer_out", "output_norm", "logits"
// t: tensor at that stage
type LayerHookFn func(tokenPos int, layerIdx int, stage string, t *tensor.Tensor)

// Qwen35Decoder is the complete hybrid linear-attention / full-attention language model engine.
type Qwen35Decoder struct {
	Config  DecoderConfig
	Weights DecoderWeights
	State   *DecoderState

	LayerHook LayerHookFn

	tokenEmbdFloats []float32
	isEmbdFP32      bool
}

// LoadDecoder parses and loads the language model weights from a GGUF file.
func LoadDecoder(gf *gguf.File) (*Qwen35Decoder, error) {
	if gf == nil {
		return nil, errors.New("decoder: nil GGUF file passed to LoadDecoder")
	}

	hp, err := gf.Hyperparameters()
	if err != nil {
		return nil, fmt.Errorf("decoder: failed to extract hyperparameters: %w", err)
	}

	cfg := ConfigFromHyperparameters(hp)
	weights := DecoderWeights{
		SSMLayers:      make(map[int]*SSMLayerWeights),
		FullAttnLayers: make(map[int]*FullAttentionLayerWeights),
	}

	// 1. Global Tensors
	tokenEmbd, err := gf.Tensor("token_embd.weight")
	if err != nil {
		return nil, fmt.Errorf("decoder: missing token_embd.weight: %w", err)
	}
	weights.TokenEmbed = tokenEmbd

	outputNorm, err := gf.Tensor("output_norm.weight")
	if err != nil {
		return nil, fmt.Errorf("decoder: missing output_norm.weight: %w", err)
	}
	weights.OutputNorm = outputNorm

	outputW, err := gf.Tensor("output.weight")
	if err != nil {
		// Output weight might be tied to token_embd
		weights.OutputWeight = tokenEmbd
	} else {
		weights.OutputWeight = outputW
	}

	// 2. Load all 24 blocks
	for i := 0; i < cfg.BlockCount; i++ {
		prefix := fmt.Sprintf("blk.%d.", i)

		attnNorm, err := gf.Tensor(prefix + "attn_norm.weight")
		if err != nil {
			return nil, fmt.Errorf("decoder: missing %sattn_norm.weight: %w", prefix, err)
		}
		postNorm, err := gf.Tensor(prefix + "post_attention_norm.weight")
		if err != nil {
			return nil, fmt.Errorf("decoder: missing %spost_attention_norm.weight: %w", prefix, err)
		}

		ffnGate, err := gf.Tensor(prefix + "ffn_gate.weight")
		if err != nil {
			return nil, fmt.Errorf("decoder: missing %sffn_gate.weight: %w", prefix, err)
		}
		ffnUp, err := gf.Tensor(prefix + "ffn_up.weight")
		if err != nil {
			return nil, fmt.Errorf("decoder: missing %sffn_up.weight: %w", prefix, err)
		}
		ffnDown, err := gf.Tensor(prefix + "ffn_down.weight")
		if err != nil {
			return nil, fmt.Errorf("decoder: missing %sffn_down.weight: %w", prefix, err)
		}

		if cfg.IsFullAttentionLayer(i) {
			attnQ, err := gf.Tensor(prefix + "attn_q.weight")
			if err != nil {
				return nil, fmt.Errorf("decoder: missing %sattn_q.weight: %w", prefix, err)
			}
			attnK, err := gf.Tensor(prefix + "attn_k.weight")
			if err != nil {
				return nil, fmt.Errorf("decoder: missing %sattn_k.weight: %w", prefix, err)
			}
			attnV, err := gf.Tensor(prefix + "attn_v.weight")
			if err != nil {
				return nil, fmt.Errorf("decoder: missing %sattn_v.weight: %w", prefix, err)
			}
			attnQNorm, err := gf.Tensor(prefix + "attn_q_norm.weight")
			if err != nil {
				return nil, fmt.Errorf("decoder: missing %sattn_q_norm.weight: %w", prefix, err)
			}
			attnKNorm, err := gf.Tensor(prefix + "attn_k_norm.weight")
			if err != nil {
				return nil, fmt.Errorf("decoder: missing %sattn_k_norm.weight: %w", prefix, err)
			}
			attnOut, err := gf.Tensor(prefix + "attn_output.weight")
			if err != nil {
				return nil, fmt.Errorf("decoder: missing %sattn_output.weight: %w", prefix, err)
			}

			weights.FullAttnLayers[i] = &FullAttentionLayerWeights{
				AttnNormWeight:          attnNorm,
				AttnQWeight:             attnQ,
				AttnKWeight:             attnK,
				AttnVWeight:             attnV,
				AttnQNormWeight:         attnQNorm,
				AttnKNormWeight:         attnKNorm,
				AttnOutputWeight:        attnOut,
				PostAttentionNormWeight: postNorm,
				FFNGateWeight:           ffnGate,
				FFNUpWeight:             ffnUp,
				FFNDownWeight:           ffnDown,
			}
		} else {
			attnQKV, err := gf.Tensor(prefix + "attn_qkv.weight")
			if err != nil {
				return nil, fmt.Errorf("decoder: missing %sattn_qkv.weight: %w", prefix, err)
			}
			attnGate, err := gf.Tensor(prefix + "attn_gate.weight")
			if err != nil {
				return nil, fmt.Errorf("decoder: missing %sattn_gate.weight: %w", prefix, err)
			}
			conv1D, err := gf.Tensor(prefix + "ssm_conv1d.weight")
			if err != nil {
				return nil, fmt.Errorf("decoder: missing %sssm_conv1d.weight: %w", prefix, err)
			}
			ssmALog, err := gf.Tensor(prefix + "ssm_a")
			if err != nil {
				return nil, fmt.Errorf("decoder: missing %sssm_a: %w", prefix, err)
			}
			ssmAlpha, err := gf.Tensor(prefix + "ssm_alpha.weight")
			if err != nil {
				return nil, fmt.Errorf("decoder: missing %sssm_alpha.weight: %w", prefix, err)
			}
			ssmBeta, err := gf.Tensor(prefix + "ssm_beta.weight")
			if err != nil {
				return nil, fmt.Errorf("decoder: missing %sssm_beta.weight: %w", prefix, err)
			}
			ssmDTBias, err := gf.Tensor(prefix + "ssm_dt.bias")
			if err != nil {
				return nil, fmt.Errorf("decoder: missing %sssm_dt.bias: %w", prefix, err)
			}
			ssmNorm, err := gf.Tensor(prefix + "ssm_norm.weight")
			if err != nil {
				return nil, fmt.Errorf("decoder: missing %sssm_norm.weight: %w", prefix, err)
			}
			ssmOut, err := gf.Tensor(prefix + "ssm_out.weight")
			if err != nil {
				return nil, fmt.Errorf("decoder: missing %sssm_out.weight: %w", prefix, err)
			}

			weights.SSMLayers[i] = &SSMLayerWeights{
				AttnNormWeight:          attnNorm,
				AttnQKVWeight:           attnQKV,
				AttnGateWeight:          attnGate,
				SSMConv1DWeight:         conv1D,
				SSMALog:                 ssmALog,
				SSMAlphaWeight:          ssmAlpha,
				SSMBetaWeight:           ssmBeta,
				SSMDTBias:               ssmDTBias,
				SSMNormWeight:           ssmNorm,
				SSMOutWeight:            ssmOut,
				PostAttentionNormWeight: postNorm,
				FFNGateWeight:           ffnGate,
				FFNUpWeight:             ffnUp,
				FFNDownWeight:           ffnDown,
			}
		}
	}

	state, err := NewDecoderState(&cfg, 4096)
	if err != nil {
		return nil, err
	}

	dec := &Qwen35Decoder{
		Config:  cfg,
		Weights: weights,
		State:   state,
	}

	if tokenEmbd.DType == tensor.DTypeFP32 {
		dec.tokenEmbdFloats, _ = tokenEmbd.Float32Data()
		dec.isEmbdFP32 = true
	}

	return dec, nil
}

// TokenEmbedding retrieves the embedding vector [1024] for a token ID.
func (d *Qwen35Decoder) TokenEmbedding(tokenID int, dst []float32) error {
	embDim := d.Config.EmbeddingLength
	if tokenID < 0 || tokenID >= d.Config.VocabSize {
		return fmt.Errorf("%w: %d (vocab=%d)", ErrTokenOutOfRange, tokenID, d.Config.VocabSize)
	}

	if d.isEmbdFP32 {
		src := d.tokenEmbdFloats[tokenID*embDim : (tokenID+1)*embDim]
		copy(dst, src)
		return nil
	}

	if d.Weights.TokenEmbed.DType == tensor.DTypeFP16 {
		rowOffset := tokenID * embDim * 2
		rowBytes := d.Weights.TokenEmbed.Data[rowOffset : rowOffset+embDim*2]
		return tensor.DequantizeFP16(rowBytes, dst)
	}

	if d.Weights.TokenEmbed.DType == tensor.DTypeQ4_0 {
		blocksPerRow := embDim / 32
		rowBytes := blocksPerRow * 18
		rowOffset := tokenID * rowBytes
		rowBytesSlice := d.Weights.TokenEmbed.Data[rowOffset : rowOffset+rowBytes]
		return quant.DequantizeQ4_0(rowBytesSlice, dst)
	}

	return fmt.Errorf("decoder: unsupported embedding dtype %s", d.Weights.TokenEmbed.DType)
}

// ForwardToken executes a single token through all layers and outputs unnormalized logits over vocabulary.
func (d *Qwen35Decoder) ForwardToken(emb []float32, pos int, gridPos [3]int) ([]float32, error) {
	return d.ForwardTokenWithLogits(emb, pos, gridPos, true)
}

// ForwardTokenWithLogits executes a single token through all layers, optionally computing logits over the vocabulary.
func (d *Qwen35Decoder) ForwardTokenWithLogits(emb []float32, pos int, gridPos [3]int, computeLogits bool) ([]float32, error) {
	embDim := d.Config.EmbeddingLength
	vocabSize := d.Config.VocabSize

	var xTensor, outNorm, logitsTensor *tensor.Tensor
	scratch := d.State.Scratch

	if scratch != nil && scratch.XTensor != nil {
		xTensor = scratch.XTensor
		outNorm = scratch.OutNorm
		logitsTensor = scratch.Logits
	} else {
		var err error
		xTensor, err = tensor.NewAllocatedTensor([]int{embDim}, tensor.DTypeFP32)
		if err != nil {
			return nil, err
		}
		outNorm, err = tensor.NewAllocatedTensor([]int{embDim}, tensor.DTypeFP32)
		if err != nil {
			return nil, err
		}
		logitsTensor, err = tensor.NewAllocatedTensor([]int{vocabSize}, tensor.DTypeFP32)
		if err != nil {
			return nil, err
		}
	}

	xData, _ := xTensor.Float32Data()
	copy(xData, emb)

	d.State.CurrentPos = pos

	if d.LayerHook != nil {
		d.LayerHook(pos, -1, "input", xTensor)
	}

	// Forward through all 24 blocks
	for l := 0; l < d.Config.BlockCount; l++ {
		if err := ForwardLayer(xTensor, l, &d.Weights, d.State, &d.Config, gridPos); err != nil {
			return nil, fmt.Errorf("forward layer %d failed: %w", l, err)
		}
		if d.LayerHook != nil {
			d.LayerHook(pos, l, "layer_out", xTensor)
		}
	}

	// Advance KV cache by 1 token
	if d.State.KVCache != nil {
		if err := d.State.KVCache.Advance(1); err != nil {
			return nil, fmt.Errorf("kv cache advance failed: %w", err)
		}
	}

	if !computeLogits {
		return nil, nil
	}

	// Output RMSNorm
	if err := compute.RMSNorm(xTensor, d.Weights.OutputNorm, d.Config.RMSEpsilon, outNorm); err != nil {
		return nil, fmt.Errorf("output norm failed: %w", err)
	}
	if d.LayerHook != nil {
		d.LayerHook(pos, -1, "output_norm", outNorm)
	}

	// LM Head projection to logits [65425]
	if err := compute.MatMulVec(d.Weights.OutputWeight, outNorm, logitsTensor); err != nil {
		return nil, fmt.Errorf("lm head projection failed: %w", err)
	}
	if d.LayerHook != nil {
		d.LayerHook(pos, -1, "logits", logitsTensor)
	}

	logits, _ := logitsTensor.Float32Data()
	return logits, nil
}

// PrefillProgressFn is called periodically during prefill with current progress.
type PrefillProgressFn func(current, total int)

// Prefill processes prompt tokens (text and continuous visual embeddings) in one pass,
// updating all recurrent states and KV cache, and returning logits for the first decode step.
func (d *Qwen35Decoder) Prefill(promptTokenIDs []int, visualTokens *tensor.Tensor, imagePadID int) ([]float32, error) {
	return d.PrefillWithProgress(promptTokenIDs, visualTokens, imagePadID, nil)
}

// PrefillWithProgress processes prompt tokens while reporting progress via onProgress callback.
// Uses high-performance layer-by-layer batched GEMM execution to load model weights once from RAM,
// achieving up to 50x speedup over sequential single-token evaluation.
func (d *Qwen35Decoder) PrefillWithProgress(promptTokenIDs []int, visualTokens *tensor.Tensor, imagePadID int, onProgress PrefillProgressFn) ([]float32, error) {
	d.State.Reset()

	embDim := d.Config.EmbeddingLength
	vocabSize := d.Config.VocabSize

	var visData []float32
	var numVisTokens int
	if visualTokens != nil {
		var err error
		visData, err = visualTokens.Float32Data()
		if err != nil {
			return nil, err
		}
		numVisTokens = visualTokens.Shape[0]
	}

	// Calculate total prefill token count
	totalTokens := 0
	for _, tokID := range promptTokenIDs {
		if tokID == imagePadID && visualTokens != nil {
			totalTokens += numVisTokens
		} else {
			totalTokens++
		}
	}

	if totalTokens == 0 {
		return nil, errors.New("decoder: no tokens to prefill")
	}

	// 1. Gather all token embeddings and M-RoPE grid positions into a batch
	xTensor, err := tensor.NewAllocatedTensor([]int{totalTokens, embDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	xData, _ := xTensor.Float32Data()
	gridPositions := make([][3]int, totalTokens)

	seqPos := 0
	ropePos := 0

	for _, tokID := range promptTokenIDs {
		if tokID == imagePadID && visualTokens != nil {
			gridSize := int(math.Round(math.Sqrt(float64(numVisTokens))))
			if gridSize <= 0 {
				gridSize = 24
			}
			imgStartRope := ropePos
			for vt := 0; vt < numVisTokens; vt++ {
				copy(xData[seqPos*embDim:(seqPos+1)*embDim], visData[vt*embDim:(vt+1)*embDim])
				r := vt / gridSize
				c := vt % gridSize
				gridPositions[seqPos] = [3]int{imgStartRope, imgStartRope + r, imgStartRope + c}
				seqPos++
			}
			ropePos = imgStartRope + gridSize
		} else {
			if err := d.TokenEmbedding(tokID, xData[seqPos*embDim:(seqPos+1)*embDim]); err != nil {
				return nil, fmt.Errorf("token %d embedding failed: %w", tokID, err)
			}
			gridPositions[seqPos] = [3]int{ropePos, ropePos, ropePos}
			seqPos++
			ropePos++
		}
	}
	d.State.CurrentRoPEPos = ropePos

	lastRowTensor, _ := tensor.NewTensor([]int{embDim}, tensor.DTypeFP32, xTensor.Data[(totalTokens-1)*embDim*4:totalTokens*embDim*4])
	if d.LayerHook != nil {
		d.LayerHook(totalTokens-1, -1, "input", lastRowTensor)
	}

	// 2. Allocate prefill scratch buffers once for all layers
	batchedScratch, err := NewDecoderBatchedScratch(&d.Config, totalTokens)
	if err != nil {
		return nil, fmt.Errorf("failed to allocate batched scratch: %w", err)
	}

	// 3. Forward through all 24 layers (outer loop over layers = weights loaded ONCE)
	for l := 0; l < d.Config.BlockCount; l++ {
		if err := ForwardBatchedLayer(xTensor, l, &d.Weights, d.State, &d.Config, 0, gridPositions, batchedScratch); err != nil {
			return nil, fmt.Errorf("batched layer %d failed: %w", l, err)
		}
		if d.LayerHook != nil {
			d.LayerHook(totalTokens-1, l, "layer_out", lastRowTensor)
		}
		if onProgress != nil {
			onProgress((l+1)*totalTokens/d.Config.BlockCount, totalTokens)
		}
	}

	// 4. Advance KV cache by totalTokens
	if d.State.KVCache != nil {
		if err := d.State.KVCache.Advance(totalTokens); err != nil {
			return nil, fmt.Errorf("kv cache advance failed: %w", err)
		}
	}
	d.State.CurrentPos = totalTokens - 1

	// 5. Final Output RMSNorm and LM Head projection on the last token
	outNorm, err := tensor.NewAllocatedTensor([]int{embDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	logitsTensor, err := tensor.NewAllocatedTensor([]int{vocabSize}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}

	if err := compute.RMSNorm(lastRowTensor, d.Weights.OutputNorm, d.Config.RMSEpsilon, outNorm); err != nil {
		return nil, fmt.Errorf("output norm failed: %w", err)
	}
	if d.LayerHook != nil {
		d.LayerHook(totalTokens-1, -1, "output_norm", outNorm)
	}

	if err := compute.MatMulVec(d.Weights.OutputWeight, outNorm, logitsTensor); err != nil {
		return nil, fmt.Errorf("lm head projection failed: %w", err)
	}
	if d.LayerHook != nil {
		d.LayerHook(totalTokens-1, -1, "logits", logitsTensor)
	}

	logits, _ := logitsTensor.Float32Data()
	lastLogits := make([]float32, len(logits))
	copy(lastLogits, logits)
	return lastLogits, nil
}

// ArgMax returns the token index with maximum logit value (Greedy sampling).
func ArgMax(logits []float32) int {
	bestIdx := 0
	maxVal := float32(-math.MaxFloat32)
	for i, v := range logits {
		if v > maxVal {
			maxVal = v
			bestIdx = i
		}
	}
	return bestIdx
}

// DecodeOptions configures autoregressive generation behavior.
type DecodeOptions struct {
	MaxTokens         int
	StopTokenIDs      []int
	RepetitionPenalty float32 // Values > 1.0 penalize repeated tokens. <= 1.0 disables. Default: 1.15
	OnToken           func(tokenID int) bool
}

// ApplyRepetitionPenalty modifies logits in-place to penalize previously seen tokens.
// If logit > 0 { logit /= penalty } else { logit *= penalty }.
func ApplyRepetitionPenalty(logits []float32, seenTokens []int, penalty float32) {
	if penalty <= 1.0 || len(seenTokens) == 0 {
		return
	}
	seen := make(map[int]struct{}, len(seenTokens))
	for _, tok := range seenTokens {
		if _, exists := seen[tok]; !exists {
			seen[tok] = struct{}{}
			if tok >= 0 && tok < len(logits) {
				if logits[tok] > 0 {
					logits[tok] /= penalty
				} else {
					logits[tok] *= penalty
				}
			}
		}
	}
}

// DecodeWithOptions executes autoregressive token generation with customizable options.
func (d *Qwen35Decoder) DecodeWithOptions(lastLogits []float32, opts DecodeOptions) ([]int, error) {
	maxTokens := opts.MaxTokens
	if maxTokens <= 0 {
		maxTokens = 512
	}
	penalty := opts.RepetitionPenalty

	stopMap := make(map[int]bool, len(opts.StopTokenIDs))
	for _, id := range opts.StopTokenIDs {
		stopMap[id] = true
	}

	var generatedTokens []int
	currentLogits := lastLogits
	embDim := d.Config.EmbeddingLength
	var tokenVec []float32
	if d.State.Scratch != nil && len(d.State.Scratch.TokenVector) == embDim {
		tokenVec = d.State.Scratch.TokenVector
	} else {
		tokenVec = make([]float32, embDim)
	}

	for step := 0; step < maxTokens; step++ {
		if penalty > 1.0 && len(generatedTokens) > 0 {
			ApplyRepetitionPenalty(currentLogits, generatedTokens, penalty)
		}
		nextTok := ArgMax(currentLogits)
		if stopMap[nextTok] {
			break
		}
		generatedTokens = append(generatedTokens, nextTok)

		if opts.OnToken != nil {
			if !opts.OnToken(nextTok) {
				break
			}
		}

		if err := d.TokenEmbedding(nextTok, tokenVec); err != nil {
			return generatedTokens, err
		}

		seqPos := d.State.CurrentPos + 1
		ropePos := d.State.CurrentRoPEPos
		gridPos := [3]int{ropePos, ropePos, ropePos}

		logits, err := d.ForwardToken(tokenVec, seqPos, gridPos)
		if err != nil {
			return generatedTokens, fmt.Errorf("decode step %d failed: %w", step, err)
		}
		d.State.CurrentRoPEPos++
		currentLogits = logits
	}

	return generatedTokens, nil
}

// DecodeStream executes greedy autoregressive token generation starting from lastLogits.
// If onToken is provided, it is invoked for each generated token ID. If it returns false, generation stops early.
func (d *Qwen35Decoder) DecodeStream(lastLogits []float32, maxTokens int, stopTokenIDs []int, onToken func(tokenID int) bool) ([]int, error) {
	return d.DecodeWithOptions(lastLogits, DecodeOptions{
		MaxTokens:         maxTokens,
		StopTokenIDs:      stopTokenIDs,
		RepetitionPenalty: 1.0,
		OnToken:           onToken,
	})
}

// Decode executes greedy autoregressive token generation starting from lastLogits.
func (d *Qwen35Decoder) Decode(lastLogits []float32, maxTokens int, stopTokenIDs []int) ([]int, error) {
	return d.DecodeWithOptions(lastLogits, DecodeOptions{
		MaxTokens:         maxTokens,
		StopTokenIDs:      stopTokenIDs,
		RepetitionPenalty: 1.0,
	})
}
