package memory

import (
	"errors"
	"fmt"
	"sync"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

var (
	ErrKVCacheFull     = errors.New("kvcache: maximum sequence length exceeded")
	ErrKVCacheEmpty    = errors.New("kvcache: cache contains no tokens")
	ErrInvalidLayer    = errors.New("kvcache: layer index out of bounds")
	ErrInvalidTokenIdx = errors.New("kvcache: token index out of bounds")
	ErrInvalidKVConfig = errors.New("kvcache: invalid configuration parameters")
	ErrKVCacheClosed   = errors.New("kvcache: cache is closed")
)

// KVCacheConfig defines hyper-parameters for pre-allocating attention history storage.
type KVCacheConfig struct {
	NumLayers  int
	MaxSeqLen  int
	NumKVHeads int
	HeadDim    int
	DType      tensor.DType
}

// Validate checks the consistency of configuration parameters.
func (cfg KVCacheConfig) Validate() error {
	if cfg.NumLayers <= 0 {
		return fmt.Errorf("%w: NumLayers must be positive, got %d", ErrInvalidKVConfig, cfg.NumLayers)
	}
	if cfg.MaxSeqLen <= 0 {
		return fmt.Errorf("%w: MaxSeqLen must be positive, got %d", ErrInvalidKVConfig, cfg.MaxSeqLen)
	}
	if cfg.NumKVHeads <= 0 {
		return fmt.Errorf("%w: NumKVHeads must be positive, got %d", ErrInvalidKVConfig, cfg.NumKVHeads)
	}
	if cfg.HeadDim <= 0 {
		return fmt.Errorf("%w: HeadDim must be positive, got %d", ErrInvalidKVConfig, cfg.HeadDim)
	}
	return nil
}

// KVCache provides pre-allocated, off-heap Key-Value cache storage for attention layers.
// By holding pre-allocated 4D tensors outside the Go GC, it enables continuous autoregressive
// decoding with zero heap allocations during the inference loop.
type KVCache struct {
	mu              sync.RWMutex
	cfg             KVCacheConfig
	arena           *Arena
	ownedArena      bool
	keys4D          *tensor.Tensor
	vals4D          *tensor.Tensor
	layerKeys       []*tensor.Tensor // [NumLayers] views with shape [MaxSeqLen, NumKVHeads, HeadDim]
	layerVals       []*tensor.Tensor // [NumLayers] views with shape [MaxSeqLen, NumKVHeads, HeadDim]
	seqLen          int
	tokenByteStride int
	closed          bool
}

// NewKVCache allocates an off-heap KV cache with pre-allocated 4D storage for all attention layers.
func NewKVCache(cfg KVCacheConfig) (*KVCache, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}

	elemsPerToken := cfg.NumKVHeads * cfg.HeadDim
	tokenByteStride, err := cfg.DType.ByteSizeForElements(elemsPerToken)
	if err != nil {
		return nil, fmt.Errorf("kvcache: failed to calculate token byte size: %w", err)
	}

	totalTokens := cfg.NumLayers * cfg.MaxSeqLen
	totalBytesPerTensor := totalTokens * tokenByteStride
	// Total memory needed: 2 * (NumLayers * MaxSeqLen * NumKVHeads * HeadDim * elemBytes) + alignment
	totalMemoryNeeded := totalBytesPerTensor*2 + Alignment*4

	arena, err := NewArena(totalMemoryNeeded)
	if err != nil {
		return nil, fmt.Errorf("kvcache: failed to allocate off-heap memory: %w", err)
	}

	cache, err := NewKVCacheWithArena(arena, cfg)
	if err != nil {
		_ = arena.Close()
		return nil, err
	}
	cache.ownedArena = true
	return cache, nil
}

// NewKVCacheWithArena builds a KV cache from an externally managed Arena.
func NewKVCacheWithArena(arena *Arena, cfg KVCacheConfig) (*KVCache, error) {
	if arena == nil {
		return nil, errors.New("kvcache: arena cannot be nil")
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}

	elemsPerToken := cfg.NumKVHeads * cfg.HeadDim
	tokenByteStride, err := cfg.DType.ByteSizeForElements(elemsPerToken)
	if err != nil {
		return nil, err
	}

	// 4D tensor shape: [NumLayers, MaxSeqLen, NumKVHeads, HeadDim]
	shape4D := []int{cfg.NumLayers, cfg.MaxSeqLen, cfg.NumKVHeads, cfg.HeadDim}
	keys4D, err := arena.AllocTensor(shape4D, cfg.DType)
	if err != nil {
		return nil, fmt.Errorf("kvcache: failed to allocate keys 4D tensor: %w", err)
	}

	vals4D, err := arena.AllocTensor(shape4D, cfg.DType)
	if err != nil {
		return nil, fmt.Errorf("kvcache: failed to allocate values 4D tensor: %w", err)
	}

	// Create 3D layer views [MaxSeqLen, NumKVHeads, HeadDim]
	layerShape := []int{cfg.MaxSeqLen, cfg.NumKVHeads, cfg.HeadDim}
	layerBytes := cfg.MaxSeqLen * tokenByteStride

	layerKeys := make([]*tensor.Tensor, cfg.NumLayers)
	layerVals := make([]*tensor.Tensor, cfg.NumLayers)

	for l := 0; l < cfg.NumLayers; l++ {
		startByte := l * layerBytes
		endByte := startByte + layerBytes

		kLayer, err := tensor.NewTensor(layerShape, cfg.DType, keys4D.Data[startByte:endByte])
		if err != nil {
			return nil, err
		}
		vLayer, err := tensor.NewTensor(layerShape, cfg.DType, vals4D.Data[startByte:endByte])
		if err != nil {
			return nil, err
		}

		layerKeys[l] = kLayer
		layerVals[l] = vLayer
	}

	return &KVCache{
		cfg:             cfg,
		arena:           arena,
		ownedArena:      false,
		keys4D:          keys4D,
		vals4D:          vals4D,
		layerKeys:       layerKeys,
		layerVals:       layerVals,
		seqLen:          0,
		tokenByteStride: tokenByteStride,
		closed:          false,
	}, nil
}

// Config returns a copy of the cache configuration.
func (c *KVCache) Config() KVCacheConfig {
	return c.cfg
}

// SeqLen returns the number of tokens currently cached.
func (c *KVCache) SeqLen() int {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.seqLen
}

// MaxSeqLen returns the maximum supported context length.
func (c *KVCache) MaxSeqLen() int {
	return c.cfg.MaxSeqLen
}

// AllKeys returns the full pre-allocated 4D tensor of keys [NumLayers, MaxSeqLen, NumKVHeads, HeadDim].
func (c *KVCache) AllKeys() *tensor.Tensor {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.keys4D
}

// AllValues returns the full pre-allocated 4D tensor of values [NumLayers, MaxSeqLen, NumKVHeads, HeadDim].
func (c *KVCache) AllValues() *tensor.Tensor {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.vals4D
}

// Append writes new Key and Value representations into the pre-allocated cache for a specific layer.
// The input tensors k and v can either be:
// - 2D: [NumKVHeads, HeadDim] for a single token decode step, or
// - 3D: [NumTokens, NumKVHeads, HeadDim] for multi-token prompt prefill.
func (c *KVCache) Append(layer int, k, v *tensor.Tensor) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.closed {
		return ErrKVCacheClosed
	}
	if layer < 0 || layer >= c.cfg.NumLayers {
		return fmt.Errorf("%w: layer %d, num layers %d", ErrInvalidLayer, layer, c.cfg.NumLayers)
	}
	if k == nil || v == nil {
		return errors.New("kvcache: k and v tensors cannot be nil")
	}
	if k.DType != c.cfg.DType || v.DType != c.cfg.DType {
		return fmt.Errorf("kvcache: dtype mismatch (expected %s, got k:%s, v:%s)",
			c.cfg.DType, k.DType, v.DType)
	}

	numTokens, err := c.parseTokenCount(k.Shape)
	if err != nil {
		return fmt.Errorf("kvcache: key tensor shape invalid: %w", err)
	}
	vTokens, err := c.parseTokenCount(v.Shape)
	if err != nil {
		return fmt.Errorf("kvcache: val tensor shape invalid: %w", err)
	}
	if numTokens != vTokens {
		return fmt.Errorf("kvcache: token count mismatch between k (%d) and v (%d)", numTokens, vTokens)
	}

	if c.seqLen+numTokens > c.cfg.MaxSeqLen {
		return fmt.Errorf("%w: adding %d tokens at seq_len %d exceeds max %d",
			ErrKVCacheFull, numTokens, c.seqLen, c.cfg.MaxSeqLen)
	}

	byteOffset := c.seqLen * c.tokenByteStride
	copyBytes := numTokens * c.tokenByteStride

	layerK := c.layerKeys[layer].Data
	layerV := c.layerVals[layer].Data

	copy(layerK[byteOffset:byteOffset+copyBytes], k.Data[:copyBytes])
	copy(layerV[byteOffset:byteOffset+copyBytes], v.Data[:copyBytes])

	return nil
}

// Advance increments the sequence position by numTokens after appending to all layers.
func (c *KVCache) Advance(numTokens int) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.closed {
		return ErrKVCacheClosed
	}
	if numTokens <= 0 {
		return errors.New("kvcache: numTokens must be positive")
	}
	if c.seqLen+numTokens > c.cfg.MaxSeqLen {
		return fmt.Errorf("%w: advancing %d from seq_len %d exceeds max %d",
			ErrKVCacheFull, numTokens, c.seqLen, c.cfg.MaxSeqLen)
	}

	c.seqLen += numTokens
	return nil
}

// Rewind decrements the sequence position by numTokens.
func (c *KVCache) Rewind(numTokens int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.seqLen -= numTokens
	if c.seqLen < 0 {
		c.seqLen = 0
	}
}

// Keys returns a 3D slice view [seqLen, NumKVHeads, HeadDim] of all cached keys for a layer.
// Slicing is zero-copy and references the pre-allocated cache memory.
func (c *KVCache) Keys(layer int) (*tensor.Tensor, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	if c.closed {
		return nil, ErrKVCacheClosed
	}
	if layer < 0 || layer >= c.cfg.NumLayers {
		return nil, fmt.Errorf("%w: layer %d", ErrInvalidLayer, layer)
	}
	if c.seqLen == 0 {
		return nil, ErrKVCacheEmpty
	}

	return c.layerKeys[layer].Slice(0, c.seqLen)
}

// LayerKeysFloats returns the underlying flat float32 slice for all cached keys in a layer.
func (c *KVCache) LayerKeysFloats(layer int) ([]float32, error) {
	if c.closed {
		return nil, ErrKVCacheClosed
	}
	if layer < 0 || layer >= c.cfg.NumLayers {
		return nil, fmt.Errorf("%w: layer %d", ErrInvalidLayer, layer)
	}
	return c.layerKeys[layer].Float32Data()
}

// LayerValsFloats returns the underlying flat float32 slice for all cached values in a layer.
func (c *KVCache) LayerValsFloats(layer int) ([]float32, error) {
	if c.closed {
		return nil, ErrKVCacheClosed
	}
	if layer < 0 || layer >= c.cfg.NumLayers {
		return nil, fmt.Errorf("%w: layer %d", ErrInvalidLayer, layer)
	}
	return c.layerVals[layer].Float32Data()
}

// Values returns a 3D slice view [seqLen, NumKVHeads, HeadDim] of all cached values for a layer.
// Slicing is zero-copy and references the pre-allocated cache memory.
func (c *KVCache) Values(layer int) (*tensor.Tensor, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	if c.closed {
		return nil, ErrKVCacheClosed
	}
	if layer < 0 || layer >= c.cfg.NumLayers {
		return nil, fmt.Errorf("%w: layer %d", ErrInvalidLayer, layer)
	}
	if c.seqLen == 0 {
		return nil, ErrKVCacheEmpty
	}

	return c.layerVals[layer].Slice(0, c.seqLen)
}

// KeyAt returns a 2D view [NumKVHeads, HeadDim] for a specific token index in a layer.
func (c *KVCache) KeyAt(layer, tokenIdx int) (*tensor.Tensor, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	if c.closed {
		return nil, ErrKVCacheClosed
	}
	if layer < 0 || layer >= c.cfg.NumLayers {
		return nil, fmt.Errorf("%w: layer %d", ErrInvalidLayer, layer)
	}
	if tokenIdx < 0 || tokenIdx >= c.seqLen {
		return nil, fmt.Errorf("%w: index %d out of bounds [0, %d)", ErrInvalidTokenIdx, tokenIdx, c.seqLen)
	}

	start := tokenIdx * c.tokenByteStride
	end := start + c.tokenByteStride
	return tensor.NewTensor([]int{c.cfg.NumKVHeads, c.cfg.HeadDim}, c.cfg.DType, c.layerKeys[layer].Data[start:end])
}

// ValueAt returns a 2D view [NumKVHeads, HeadDim] for a specific token index in a layer.
func (c *KVCache) ValueAt(layer, tokenIdx int) (*tensor.Tensor, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	if c.closed {
		return nil, ErrKVCacheClosed
	}
	if layer < 0 || layer >= c.cfg.NumLayers {
		return nil, fmt.Errorf("%w: layer %d", ErrInvalidLayer, layer)
	}
	if tokenIdx < 0 || tokenIdx >= c.seqLen {
		return nil, fmt.Errorf("%w: index %d out of bounds [0, %d)", ErrInvalidTokenIdx, tokenIdx, c.seqLen)
	}

	start := tokenIdx * c.tokenByteStride
	end := start + c.tokenByteStride
	return tensor.NewTensor([]int{c.cfg.NumKVHeads, c.cfg.HeadDim}, c.cfg.DType, c.layerVals[layer].Data[start:end])
}

// Reset resets the cached token count back to 0 without reallocating memory.
// Ready for next document inference with 0 GC overhead.
func (c *KVCache) Reset() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.seqLen = 0
}

// Clear zeroes out all cached Key and Value memory and resets sequence length.
func (c *KVCache) Clear() {
	c.mu.Lock()
	defer c.mu.Unlock()
	clear(c.keys4D.Data)
	clear(c.vals4D.Data)
	c.seqLen = 0
}

// Close releases the underlying memory arena if owned by this cache.
func (c *KVCache) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.closed {
		return nil
	}
	c.closed = true

	if c.ownedArena && c.arena != nil {
		return c.arena.Close()
	}
	return nil
}

func (c *KVCache) parseTokenCount(shape []int) (int, error) {
	if len(shape) == 2 {
		// [NumKVHeads, HeadDim]
		if shape[0] != c.cfg.NumKVHeads || shape[1] != c.cfg.HeadDim {
			return 0, fmt.Errorf("expected shape [%d, %d], got %v", c.cfg.NumKVHeads, c.cfg.HeadDim, shape)
		}
		return 1, nil
	}
	if len(shape) == 3 {
		// [NumTokens, NumKVHeads, HeadDim]
		if shape[1] != c.cfg.NumKVHeads || shape[2] != c.cfg.HeadDim {
			return 0, fmt.Errorf("expected shape [tokens, %d, %d], got %v", c.cfg.NumKVHeads, c.cfg.HeadDim, shape)
		}
		return shape[0], nil
	}
	return 0, fmt.Errorf("expected rank 2 or 3, got rank %d shape %v", len(shape), shape)
}
