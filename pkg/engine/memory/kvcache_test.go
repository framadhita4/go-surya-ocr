package memory

import (
	"sync"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

func TestKVCacheConfigValidation(t *testing.T) {
	// Invalid NumLayers
	_, err := NewKVCache(KVCacheConfig{NumLayers: 0, MaxSeqLen: 128, NumKVHeads: 4, HeadDim: 64, DType: tensor.DTypeFP32})
	if err == nil {
		t.Errorf("expected error for NumLayers = 0")
	}

	// Invalid MaxSeqLen
	_, err = NewKVCache(KVCacheConfig{NumLayers: 4, MaxSeqLen: 0, NumKVHeads: 4, HeadDim: 64, DType: tensor.DTypeFP32})
	if err == nil {
		t.Errorf("expected error for MaxSeqLen = 0")
	}

	// Invalid NumKVHeads
	_, err = NewKVCache(KVCacheConfig{NumLayers: 4, MaxSeqLen: 128, NumKVHeads: 0, HeadDim: 64, DType: tensor.DTypeFP32})
	if err == nil {
		t.Errorf("expected error for NumKVHeads = 0")
	}

	// Invalid HeadDim
	_, err = NewKVCache(KVCacheConfig{NumLayers: 4, MaxSeqLen: 128, NumKVHeads: 4, HeadDim: 0, DType: tensor.DTypeFP32})
	if err == nil {
		t.Errorf("expected error for HeadDim = 0")
	}
}

func TestKVCacheBasicOperations(t *testing.T) {
	cfg := KVCacheConfig{
		NumLayers:  4,
		MaxSeqLen:  16,
		NumKVHeads: 2,
		HeadDim:    8,
		DType:      tensor.DTypeFP32,
	}

	cache, err := NewKVCache(cfg)
	if err != nil {
		t.Fatalf("failed to create kvcache: %v", err)
	}
	defer cache.Close()

	if cache.SeqLen() != 0 {
		t.Errorf("expected seqLen 0, got %d", cache.SeqLen())
	}
	if cache.MaxSeqLen() != 16 {
		t.Errorf("expected maxSeqLen 16, got %d", cache.MaxSeqLen())
	}

	// Check 4D tensor shapes
	allK := cache.AllKeys()
	if allK.Rank() != 4 || allK.Shape[0] != 4 || allK.Shape[1] != 16 || allK.Shape[2] != 2 || allK.Shape[3] != 8 {
		t.Errorf("unexpected allKeys shape: %v", allK.Shape)
	}

	// Empty cache should return ErrKVCacheEmpty
	if _, err := cache.Keys(0); err != ErrKVCacheEmpty {
		t.Errorf("expected ErrKVCacheEmpty, got %v", err)
	}

	// Create single token key/value tensors (decode step)
	kToken, _ := tensor.NewAllocatedTensor([]int{2, 8}, tensor.DTypeFP32)
	vToken, _ := tensor.NewAllocatedTensor([]int{2, 8}, tensor.DTypeFP32)
	_ = kToken.SetFloat32At(1.23, 0, 0)
	_ = vToken.SetFloat32At(4.56, 1, 7)

	// Append token to all 4 layers
	for l := 0; l < cfg.NumLayers; l++ {
		if err := cache.Append(l, kToken, vToken); err != nil {
			t.Fatalf("layer %d append failed: %v", l, err)
		}
	}
	if err := cache.Advance(1); err != nil {
		t.Fatalf("advance failed: %v", err)
	}

	if cache.SeqLen() != 1 {
		t.Errorf("expected seqLen 1, got %d", cache.SeqLen())
	}

	// Check Keys and Values views for layer 0
	keys0, err := cache.Keys(0)
	if err != nil {
		t.Fatalf("Keys(0) failed: %v", err)
	}
	if keys0.Rank() != 3 || keys0.Shape[0] != 1 || keys0.Shape[1] != 2 || keys0.Shape[2] != 8 {
		t.Errorf("unexpected keys0 shape: %v", keys0.Shape)
	}
	val, err := keys0.Float32At(0, 0, 0)
	if err != nil || val != 1.23 {
		t.Errorf("expected 1.23, got %f (err: %v)", val, err)
	}

	vals0, err := cache.Values(0)
	if err != nil {
		t.Fatalf("Values(0) failed: %v", err)
	}
	vVal, err := vals0.Float32At(0, 1, 7)
	if err != nil || vVal != 4.56 {
		t.Errorf("expected 4.56, got %f (err: %v)", vVal, err)
	}

	// Check KeyAt and ValueAt
	kAt, err := cache.KeyAt(0, 0)
	if err != nil {
		t.Fatalf("KeyAt failed: %v", err)
	}
	if kAt.Rank() != 2 || kAt.Shape[0] != 2 || kAt.Shape[1] != 8 {
		t.Errorf("unexpected KeyAt shape: %v", kAt.Shape)
	}
	valAt, _ := kAt.Float32At(0, 0)
	if valAt != 1.23 {
		t.Errorf("expected 1.23 from KeyAt, got %f", valAt)
	}
}

func TestKVCachePrefillMultiToken(t *testing.T) {
	cfg := KVCacheConfig{
		NumLayers:  2,
		MaxSeqLen:  32,
		NumKVHeads: 4,
		HeadDim:    16,
		DType:      tensor.DTypeFP32,
	}

	cache, err := NewKVCache(cfg)
	if err != nil {
		t.Fatalf("failed to create kvcache: %v", err)
	}
	defer cache.Close()

	// Prefill batch of 8 tokens
	prefillTokens := 8
	kBatch, _ := tensor.NewAllocatedTensor([]int{prefillTokens, 4, 16}, tensor.DTypeFP32)
	vBatch, _ := tensor.NewAllocatedTensor([]int{prefillTokens, 4, 16}, tensor.DTypeFP32)

	_ = kBatch.SetFloat32At(77.7, 5, 2, 3)

	for l := 0; l < cfg.NumLayers; l++ {
		if err := cache.Append(l, kBatch, vBatch); err != nil {
			t.Fatalf("prefill append layer %d failed: %v", l, err)
		}
	}
	if err := cache.Advance(prefillTokens); err != nil {
		t.Fatalf("advance failed: %v", err)
	}

	if cache.SeqLen() != prefillTokens {
		t.Errorf("expected seqLen %d, got %d", prefillTokens, cache.SeqLen())
	}

	keysLayer1, err := cache.Keys(1)
	if err != nil {
		t.Fatalf("Keys failed: %v", err)
	}
	if keysLayer1.Shape[0] != prefillTokens {
		t.Errorf("expected %d tokens in slice, got %d", prefillTokens, keysLayer1.Shape[0])
	}
	val, _ := keysLayer1.Float32At(5, 2, 3)
	if val != 77.7 {
		t.Errorf("expected 77.7, got %f", val)
	}
}

func TestKVCacheCapacityExceeded(t *testing.T) {
	cfg := KVCacheConfig{
		NumLayers:  1,
		MaxSeqLen:  4,
		NumKVHeads: 2,
		HeadDim:    4,
		DType:      tensor.DTypeFP32,
	}

	cache, err := NewKVCache(cfg)
	if err != nil {
		t.Fatalf("failed to create kvcache: %v", err)
	}
	defer cache.Close()

	k, _ := tensor.NewAllocatedTensor([]int{2, 4}, tensor.DTypeFP32)
	v, _ := tensor.NewAllocatedTensor([]int{2, 4}, tensor.DTypeFP32)

	// Append 4 tokens
	for i := 0; i < 4; i++ {
		_ = cache.Append(0, k, v)
		_ = cache.Advance(1)
	}

	// 5th token should exceed capacity
	err = cache.Append(0, k, v)
	if err == nil {
		t.Errorf("expected ErrKVCacheFull, got nil")
	}

	// Reset and append again
	cache.Reset()
	if cache.SeqLen() != 0 {
		t.Errorf("expected seqLen 0 after reset")
	}
	if err := cache.Append(0, k, v); err != nil {
		t.Errorf("expected append to succeed after reset, got: %v", err)
	}
}

func TestKVCacheClear(t *testing.T) {
	cfg := KVCacheConfig{
		NumLayers:  1,
		MaxSeqLen:  4,
		NumKVHeads: 1,
		HeadDim:    2,
		DType:      tensor.DTypeFP32,
	}

	cache, err := NewKVCache(cfg)
	if err != nil {
		t.Fatalf("failed to create kvcache: %v", err)
	}
	defer cache.Close()

	k, _ := tensor.NewAllocatedTensor([]int{1, 2}, tensor.DTypeFP32)
	v, _ := tensor.NewAllocatedTensor([]int{1, 2}, tensor.DTypeFP32)
	_ = k.SetFloat32At(123.456, 0, 0)
	_ = cache.Append(0, k, v)
	_ = cache.Advance(1)

	cache.Clear()
	if cache.SeqLen() != 0 {
		t.Errorf("expected seqLen 0 after clear")
	}
	for _, b := range cache.AllKeys().Data {
		if b != 0 {
			t.Errorf("expected zeroes after clear")
			break
		}
	}
}

func TestKVCacheConcurrency(t *testing.T) {
	cfg := KVCacheConfig{
		NumLayers:  4,
		MaxSeqLen:  64,
		NumKVHeads: 2,
		HeadDim:    8,
		DType:      tensor.DTypeFP32,
	}

	cache, err := NewKVCache(cfg)
	if err != nil {
		t.Fatalf("failed to create kvcache: %v", err)
	}
	defer cache.Close()

	// Fill initial tokens
	k, _ := tensor.NewAllocatedTensor([]int{2, 8}, tensor.DTypeFP32)
	v, _ := tensor.NewAllocatedTensor([]int{2, 8}, tensor.DTypeFP32)
	for l := 0; l < cfg.NumLayers; l++ {
		_ = cache.Append(l, k, v)
	}
	_ = cache.Advance(1)

	var wg sync.WaitGroup
	// Concurrent readers
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(layer int) {
			defer wg.Done()
			for r := 0; r < 20; r++ {
				_, _ = cache.Keys(layer % cfg.NumLayers)
				_, _ = cache.Values(layer % cfg.NumLayers)
				_ = cache.SeqLen()
			}
		}(i)
	}
	wg.Wait()
}

func BenchmarkKVCacheAppendAndSlice(b *testing.B) {
	cfg := KVCacheConfig{
		NumLayers:  24,
		MaxSeqLen:  2048,
		NumKVHeads: 4,
		HeadDim:    64,
		DType:      tensor.DTypeFP16,
	}

	cache, err := NewKVCache(cfg)
	if err != nil {
		b.Fatalf("failed to create kvcache: %v", err)
	}
	defer cache.Close()

	kToken, _ := tensor.NewAllocatedTensor([]int{4, 64}, tensor.DTypeFP16)
	vToken, _ := tensor.NewAllocatedTensor([]int{4, 64}, tensor.DTypeFP16)

	b.ReportAllocs()
	b.ResetTimer()

	for i := 0; i < b.N; i++ {
		if cache.SeqLen() >= cfg.MaxSeqLen {
			cache.Reset()
		}
		for l := 0; l < cfg.NumLayers; l++ {
			_ = cache.Append(l, kToken, vToken)
		}
		_ = cache.Advance(1)
		for l := 0; l < cfg.NumLayers; l++ {
			_, _ = cache.Keys(l)
		}
	}
}

