package decoder

import (
	"github.com/framadhita/go-surya-ocr/pkg/engine/memory"
	"errors"
	"fmt"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

// SSMState maintains the recurrent memory and causal conv history for a single Gated DeltaNet layer.
type SSMState struct {
	ConvDim   int       // e.g. 6144
	KernelDim int       // e.g. 4 (history size = KernelDim - 1 = 3)
	ConvBuf   []float32 // [(KernelDim - 1) * ConvDim]
	NumHeads  int       // e.g. 16
	StateSize int       // e.g. 128
	State     []float32 // [NumHeads * StateSize * StateSize] = [16 * 128 * 128]
}

// NewSSMState allocates a zeroed recurrent state for a Gated DeltaNet layer.
func NewSSMState(cfg *DecoderConfig) *SSMState {
	convDim := 3 * cfg.SSMInnerSize // 6144
	kernelHist := cfg.SSMConvKernel - 1
	if kernelHist <= 0 {
		kernelHist = 3
	}

	totalStateElems := cfg.SSMGroupCount * cfg.SSMStateSize * cfg.SSMStateSize
	return &SSMState{
		ConvDim:   convDim,
		KernelDim: cfg.SSMConvKernel,
		ConvBuf:   make([]float32, kernelHist*convDim),
		NumHeads:  cfg.SSMGroupCount,
		StateSize: cfg.SSMStateSize,
		State:     make([]float32, totalStateElems),
	}
}

// Reset clears the SSM layer's history and recurrent memory to zero.
func (s *SSMState) Reset() {
	clear(s.ConvBuf)
	clear(s.State)
}

// Clone creates an independent deep copy of the SSM layer's recurrent state.
func (s *SSMState) Clone() *SSMState {
	c := &SSMState{
		ConvDim:   s.ConvDim,
		KernelDim: s.KernelDim,
		ConvBuf:   make([]float32, len(s.ConvBuf)),
		NumHeads:  s.NumHeads,
		StateSize: s.StateSize,
		State:     make([]float32, len(s.State)),
	}
	copy(c.ConvBuf, s.ConvBuf)
	copy(c.State, s.State)
	return c
}

// StateSnapshot captures the decoder's recurrent states, KV cache position, and RoPE counter.
type StateSnapshot struct {
	SSMStates      map[int]*SSMState
	CurrentPos     int
	CurrentRoPEPos int
	KVSeqLen       int
}

// Save captures the current state for subsequent restoration during search/backtracking.
func (ds *DecoderState) Save() StateSnapshot {
	ssmCopy := make(map[int]*SSMState, len(ds.SSMStates))
	for k, v := range ds.SSMStates {
		ssmCopy[k] = v.Clone()
	}
	kvLen := 0
	if ds.KVCache != nil {
		kvLen = ds.KVCache.SeqLen()
	}
	return StateSnapshot{
		SSMStates:      ssmCopy,
		CurrentPos:     ds.CurrentPos,
		CurrentRoPEPos: ds.CurrentRoPEPos,
		KVSeqLen:       kvLen,
	}
}

// Restore reverts all recurrent states, KV cache length, and position counters back to a saved snapshot.
func (ds *DecoderState) Restore(snap StateSnapshot) {
	for k, v := range snap.SSMStates {
		copy(ds.SSMStates[k].ConvBuf, v.ConvBuf)
		copy(ds.SSMStates[k].State, v.State)
	}
	ds.CurrentPos = snap.CurrentPos
	ds.CurrentRoPEPos = snap.CurrentRoPEPos
	if ds.KVCache != nil {
		diff := ds.KVCache.SeqLen() - snap.KVSeqLen
		if diff > 0 {
			ds.KVCache.Rewind(diff)
		}
	}
}

// DecoderState holds all recurrent states and KV caches across all layers during inference.
type DecoderState struct {
	SSMStates      map[int]*SSMState // Recurrent state per SSM layer index
	KVCache        *memory.KVCache   // Pre-allocated KV Cache for full attention layers
	CurrentPos     int               // Current sequence position (index in KV cache history)
	CurrentRoPEPos int               // Current 1D position for M-RoPE
	Scratch        *DecoderScratch   // Pre-allocated zero-allocation scratchpad for forward passes
}

// NewDecoderState initializes all recurrent states and KV caches for a given decoder configuration.
func NewDecoderState(cfg *DecoderConfig, maxSeqLen int) (*DecoderState, error) {
	if cfg == nil {
		return nil, errors.New("decoder: nil config passed to NewDecoderState")
	}
	if maxSeqLen <= 0 {
		maxSeqLen = 4096
	}

	numFullAttn := cfg.NumFullAttentionLayers()
	kvCfg := memory.KVCacheConfig{
		NumLayers:  numFullAttn,
		MaxSeqLen:  maxSeqLen,
		NumKVHeads: cfg.HeadCountKV,
		HeadDim:    cfg.HeadDim,
		DType:      tensor.DTypeFP32,
	}

	kvCache, err := memory.NewKVCache(kvCfg)
	if err != nil {
		return nil, fmt.Errorf("decoder: failed to initialize KV cache: %w", err)
	}

	ssmStates := make(map[int]*SSMState, cfg.NumSSMLayers())
	for i := 0; i < cfg.BlockCount; i++ {
		if !cfg.IsFullAttentionLayer(i) {
			ssmStates[i] = NewSSMState(cfg)
		}
	}

	scratch, err := NewDecoderScratch(cfg, maxSeqLen)
	if err != nil {
		return nil, fmt.Errorf("decoder: failed to initialize scratchpad: %w", err)
	}

	return &DecoderState{
		SSMStates:  ssmStates,
		KVCache:    kvCache,
		CurrentPos: 0,
		Scratch:    scratch,
	}, nil
}

// Reset clears all recurrent states, resets the KV cache, and rewinds position to zero.
func (ds *DecoderState) Reset() {
	for _, s := range ds.SSMStates {
		s.Reset()
	}
	if ds.KVCache != nil {
		ds.KVCache.Reset()
	}
	ds.CurrentPos = 0
	ds.CurrentRoPEPos = 0
}

// Close releases resources held by the decoder state (e.g. off-heap KV cache).
func (ds *DecoderState) Close() error {
	if ds.KVCache != nil {
		return ds.KVCache.Close()
	}
	return nil
}

