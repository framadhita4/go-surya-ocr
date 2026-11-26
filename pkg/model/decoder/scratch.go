package decoder

import (
	"fmt"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

// DecoderScratch holds pre-allocated reusable scratch tensors for the decoder,
// eliminating all heap allocations in the forward pass hot loop.
type DecoderScratch struct {
	// Block/Layer level
	AttnOut *tensor.Tensor // [EmbeddingLength]
	NormX   *tensor.Tensor // [EmbeddingLength]
	FFNOut  *tensor.Tensor // [EmbeddingLength]

	// SSM (Gated DeltaNet)
	SSMXNorm *tensor.Tensor // [EmbeddingLength]
	SSMQKV   *tensor.Tensor // [3 * SSMInnerSize] = [6144]
	SSMZ     *tensor.Tensor // [SSMInnerSize] = [2048]
	SSMA     *tensor.Tensor // [SSMGroupCount] = [16]
	SSMB     *tensor.Tensor // [SSMGroupCount] = [16]
	SSMY     *tensor.Tensor // [SSMInnerSize] = [2048]
	YConcat  []float32      // [SSMInnerSize] = [2048]
	QKVConv  []float32      // [3 * SSMInnerSize] = [6144]
	YHead    []float32      // [SSMStateSize] = [128]

	// Full Attention
	AttnXNorm *tensor.Tensor // [EmbeddingLength]
	AttnQGate *tensor.Tensor // [2 * QDim] = [4096]
	AttnK     *tensor.Tensor // [KVDim] = [512]
	AttnV     *tensor.Tensor // [KVDim] = [512]
	AttnQ     *tensor.Tensor // [NumHeads, HeadDim] = [8, 256]
	AttnOutT  *tensor.Tensor // [QDim] = [2048]
	GateData  []float32      // [QDim] = [2048]
	OConcat   []float32      // [QDim] = [2048]
	Scores    []float32      // [MaxSeqLen]

	// SwiGLU FFN
	FFNGate *tensor.Tensor // [FeedForwardLength] = [3584]
	FFNUp   *tensor.Tensor // [FeedForwardLength] = [3584]

	// Global Forward & Prefill
	XTensor     *tensor.Tensor // [EmbeddingLength]
	OutNorm     *tensor.Tensor // [EmbeddingLength]
	Logits      *tensor.Tensor // [VocabSize]
	TokenVector []float32      // [EmbeddingLength]
}

// NewDecoderScratch allocates all intermediate working tensors and slices once.
func NewDecoderScratch(cfg *DecoderConfig, maxSeqLen int) (*DecoderScratch, error) {
	if cfg == nil {
		return nil, fmt.Errorf("decoder: nil config for NewDecoderScratch")
	}
	if maxSeqLen <= 0 {
		maxSeqLen = 4096
	}

	embDim := cfg.EmbeddingLength
	innerDim := cfg.SSMInnerSize
	convDim := 3 * innerDim
	ssmHeads := cfg.SSMGroupCount
	numHeads := cfg.HeadCount
	numHeadsKV := cfg.HeadCountKV
	headDim := cfg.HeadDim
	qDim := numHeads * headDim
	kvDim := numHeadsKV * headDim
	qGateDim := 2 * qDim
	ffnDim := cfg.FeedForwardLength
	vocabSize := cfg.VocabSize

	// Layer level
	attnOut, err := tensor.NewAllocatedTensor([]int{embDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	normX, err := tensor.NewAllocatedTensor([]int{embDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	ffnOut, err := tensor.NewAllocatedTensor([]int{embDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}

	// SSM
	ssmXNorm, err := tensor.NewAllocatedTensor([]int{embDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	ssmQKV, err := tensor.NewAllocatedTensor([]int{convDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	ssmZ, err := tensor.NewAllocatedTensor([]int{innerDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	ssmA, err := tensor.NewAllocatedTensor([]int{ssmHeads}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	ssmB, err := tensor.NewAllocatedTensor([]int{ssmHeads}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	ssmY, err := tensor.NewAllocatedTensor([]int{innerDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}

	// Full Attention
	attnXNorm, err := tensor.NewAllocatedTensor([]int{embDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	attnQGate, err := tensor.NewAllocatedTensor([]int{qGateDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	attnK, err := tensor.NewAllocatedTensor([]int{kvDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	attnV, err := tensor.NewAllocatedTensor([]int{kvDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	attnQ, err := tensor.NewAllocatedTensor([]int{numHeads, headDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	attnOutT, err := tensor.NewAllocatedTensor([]int{qDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}

	// SwiGLU FFN
	ffnGate, err := tensor.NewAllocatedTensor([]int{ffnDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	ffnUp, err := tensor.NewAllocatedTensor([]int{ffnDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}

	// Global Forward
	xTensor, err := tensor.NewAllocatedTensor([]int{embDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	outNorm, err := tensor.NewAllocatedTensor([]int{embDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	logits, err := tensor.NewAllocatedTensor([]int{vocabSize}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}

	return &DecoderScratch{
		AttnOut:     attnOut,
		NormX:       normX,
		FFNOut:      ffnOut,
		SSMXNorm:    ssmXNorm,
		SSMQKV:      ssmQKV,
		SSMZ:        ssmZ,
		SSMA:        ssmA,
		SSMB:        ssmB,
		SSMY:        ssmY,
		YConcat:     make([]float32, innerDim),
		QKVConv:     make([]float32, convDim),
		YHead:       make([]float32, cfg.SSMStateSize),
		AttnXNorm:   attnXNorm,
		AttnQGate:   attnQGate,
		AttnK:       attnK,
		AttnV:       attnV,
		AttnQ:       attnQ,
		AttnOutT:    attnOutT,
		GateData:    make([]float32, qDim),
		OConcat:     make([]float32, qDim),
		Scores:      make([]float32, maxSeqLen),
		FFNGate:     ffnGate,
		FFNUp:       ffnUp,
		XTensor:     xTensor,
		OutNorm:     outNorm,
		Logits:      logits,
		TokenVector: make([]float32, embDim),
	}, nil
}

// DecoderBatchedScratch holds pre-allocated 2D buffers for multi-token batched prefill,
// eliminating all heap allocations across layers during prefill.
type DecoderBatchedScratch struct {
	MaxTokens int
	XNorm     *tensor.Tensor // [N, EmbeddingLength]
	XNorm2    *tensor.Tensor // [N, EmbeddingLength]
	AttnOut   *tensor.Tensor // [N, EmbeddingLength]
	FFNOut    *tensor.Tensor // [N, EmbeddingLength]

	// SSM (Gated DeltaNet)
	SSMQKV     *tensor.Tensor // [N, 3 * SSMInnerSize] = [N, 6144]
	SSMZ       *tensor.Tensor // [N, SSMInnerSize] = [N, 2048]
	SSMA       *tensor.Tensor // [N, SSMGroupCount] = [N, 16]
	SSMB       *tensor.Tensor // [N, SSMGroupCount] = [N, 16]
	SSMY       *tensor.Tensor // [N, SSMInnerSize] = [N, 2048]
	QKVConvAll []float32      // [N * 3 * SSMInnerSize] = [N * 6144]

	// Full Attention
	AttnQGate   *tensor.Tensor // [N, 2 * QDim] = [N, 4096]
	AttnK       *tensor.Tensor // [N, KVDim] = [N, 512]
	AttnV       *tensor.Tensor // [N, KVDim] = [N, 512]
	AttnO       *tensor.Tensor // [N, QDim] = [N, 2048]
	AttnQAll    []float32      // [N * QDim] = [N * 2048]
	AttnGateAll []float32      // [N * QDim] = [N * 2048]

	// SwiGLU FFN
	FFNGate *tensor.Tensor // [N, FeedForwardLength] = [N, 3584]
	FFNUp   *tensor.Tensor // [N, FeedForwardLength] = [N, 3584]
}

// NewDecoderBatchedScratch allocates reusable 2D buffers for N tokens.
func NewDecoderBatchedScratch(cfg *DecoderConfig, nTokens int) (*DecoderBatchedScratch, error) {
	if cfg == nil {
		return nil, fmt.Errorf("decoder: nil config for NewDecoderBatchedScratch")
	}
	if nTokens <= 0 {
		return nil, fmt.Errorf("decoder: nTokens must be positive, got %d", nTokens)
	}

	embDim := cfg.EmbeddingLength
	innerDim := cfg.SSMInnerSize
	convDim := 3 * innerDim
	ssmHeads := cfg.SSMGroupCount
	numHeads := cfg.HeadCount
	numHeadsKV := cfg.HeadCountKV
	headDim := cfg.HeadDim
	qDim := numHeads * headDim
	kvDim := numHeadsKV * headDim
	qGateDim := 2 * qDim
	ffnDim := cfg.FeedForwardLength

	xNorm, err := tensor.NewAllocatedTensor([]int{nTokens, embDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	xNorm2, err := tensor.NewAllocatedTensor([]int{nTokens, embDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	attnOut, err := tensor.NewAllocatedTensor([]int{nTokens, embDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	ffnOut, err := tensor.NewAllocatedTensor([]int{nTokens, embDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}

	ssmQKV, err := tensor.NewAllocatedTensor([]int{nTokens, convDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	ssmZ, err := tensor.NewAllocatedTensor([]int{nTokens, innerDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	ssmA, err := tensor.NewAllocatedTensor([]int{nTokens, ssmHeads}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	ssmB, err := tensor.NewAllocatedTensor([]int{nTokens, ssmHeads}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	ssmY, err := tensor.NewAllocatedTensor([]int{nTokens, innerDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}

	attnQGate, err := tensor.NewAllocatedTensor([]int{nTokens, qGateDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	attnK, err := tensor.NewAllocatedTensor([]int{nTokens, kvDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	attnV, err := tensor.NewAllocatedTensor([]int{nTokens, kvDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	attnO, err := tensor.NewAllocatedTensor([]int{nTokens, qDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}

	ffnGate, err := tensor.NewAllocatedTensor([]int{nTokens, ffnDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	ffnUp, err := tensor.NewAllocatedTensor([]int{nTokens, ffnDim}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}

	return &DecoderBatchedScratch{
		MaxTokens:   nTokens,
		XNorm:       xNorm,
		XNorm2:      xNorm2,
		AttnOut:     attnOut,
		FFNOut:      ffnOut,
		SSMQKV:      ssmQKV,
		SSMZ:        ssmZ,
		SSMA:        ssmA,
		SSMB:        ssmB,
		SSMY:        ssmY,
		QKVConvAll:  make([]float32, nTokens*convDim),
		AttnQGate:   attnQGate,
		AttnK:       attnK,
		AttnV:       attnV,
		AttnO:       attnO,
		AttnQAll:    make([]float32, nTokens*qDim),
		AttnGateAll: make([]float32, nTokens*qDim),
		FFNGate:     ffnGate,
		FFNUp:       ffnUp,
	}, nil
}
