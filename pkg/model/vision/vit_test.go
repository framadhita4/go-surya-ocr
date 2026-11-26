package vision_test

import (
	"math"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/engine/compute"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
	"github.com/framadhita/go-surya-ocr/pkg/model/vision"
)

func TestSpatialMerge(t *testing.T) {
	// 4x4 patches, each patch dim = 2.
	// Total patches = 16.
	// Merge size = 2 -> merged grid 2x2 = 4 tokens.
	// Merged dim = 2*2 * 2 = 8.
	cfg := vision.VisionConfig{
		ImageSize:        4,
		PatchSize:        1,
		EmbeddingLength:  2,
		SpatialMergeSize: 2,
	}

	x, _ := tensor.NewAllocatedTensor([]int{16, 2}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{4, 8}, tensor.DTypeFP32)

	xData, _ := x.Float32Data()
	// Fill each patch with its coordinate in macro-block order (as produced by SlicePatches):
	p := 0
	for mr := 0; mr < 2; mr++ {
		for mc := 0; mc < 2; mc++ {
			for sr := 0; sr < 2; sr++ {
				for sc := 0; sc < 2; sc++ {
					r := mr*2 + sr
					c := mc*2 + sc
					xData[p*2] = float32(r)
					xData[p*2+1] = float32(c)
					p++
				}
			}
		}
	}

	if err := vision.SpatialMerge(x, cfg, out); err != nil {
		t.Fatalf("SpatialMerge failed: %v", err)
	}

	outData, _ := out.Float32Data()
	// Merged block (0, 0) contains:
	// (0, 0): [0, 0]
	// (0, 1): [0, 1]
	// (1, 0): [1, 0]
	// (1, 1): [1, 1]
	// So outData[0:8] should be [0, 0, 0, 1, 1, 0, 1, 1]
	expected0 := []float32{0, 0, 0, 1, 1, 0, 1, 1}
	for i := 0; i < 8; i++ {
		if outData[i] != expected0[i] {
			t.Errorf("merged[0][%d] = %f, expected %f", i, outData[i], expected0[i])
		}
	}

	// Merged block (1, 1) contains (r in [2, 3], c in [2, 3]):
	// (2, 2): [2, 2]
	// (2, 3): [2, 3]
	// (3, 2): [3, 2]
	// (3, 3): [3, 3]
	expected3 := []float32{2, 2, 2, 3, 3, 2, 3, 3}
	offset3 := 3 * 8
	for i := 0; i < 8; i++ {
		if outData[offset3+i] != expected3[i] {
			t.Errorf("merged[3][%d] = %f, expected %f", i, outData[offset3+i], expected3[i])
		}
	}
}

func TestForwardViTBlock_Synthetic(t *testing.T) {
	// 4 tokens, emb = 4, 2 heads, headDim = 2, ffn = 8
	cfg := vision.VisionConfig{
		ImageSize:           4,
		PatchSize:           2,
		EmbeddingLength:     4,
		FeedForwardLength:   8,
		BlockCount:          1,
		HeadCount:           2,
		ProjectionDim:       4,
		SpatialMergeSize:    2,
		LayerNormRMSEpsilon: 1e-6,
		UseGELU:             true,
	}

	scratch, err := vision.NewViTScratch(cfg)
	if err != nil {
		t.Fatalf("NewViTScratch failed: %v", err)
	}

	// Create block weights
	ln1W, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)
	ln1B, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)
	ln2W, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)
	ln2B, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)

	// Fill scale=1 for norms
	for i := 0; i < 4; i++ {
		ln1W.Data[i*4] = 0x80 // ~1.0 in float32
		ln2W.Data[i*4] = 0x80
	}
	f1, _ := ln1W.Float32Data()
	f2, _ := ln2W.Float32Data()
	for i := 0; i < 4; i++ {
		f1[i] = 1.0
		f2[i] = 1.0
	}

	qkvW, _ := tensor.NewAllocatedTensor([]int{12, 4}, tensor.DTypeFP32)
	qkvB, _ := tensor.NewAllocatedTensor([]int{12}, tensor.DTypeFP32)
	attnOutW, _ := tensor.NewAllocatedTensor([]int{4, 4}, tensor.DTypeFP32)
	attnOutB, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)

	ffnUpW, _ := tensor.NewAllocatedTensor([]int{8, 4}, tensor.DTypeFP32)
	ffnUpB, _ := tensor.NewAllocatedTensor([]int{8}, tensor.DTypeFP32)
	ffnDownW, _ := tensor.NewAllocatedTensor([]int{4, 8}, tensor.DTypeFP32)
	ffnDownB, _ := tensor.NewAllocatedTensor([]int{4}, tensor.DTypeFP32)

	// Identity-like connections
	qkvData, _ := qkvW.Float32Data()
	for i := 0; i < 4; i++ {
		qkvData[i*4+i] = 1.0     // Q
		qkvData[(4+i)*4+i] = 1.0 // K
		qkvData[(8+i)*4+i] = 1.0 // V
	}

	attnOutData, _ := attnOutW.Float32Data()
	for i := 0; i < 4; i++ {
		attnOutData[i*4+i] = 1.0
	}

	ffnUpData, _ := ffnUpW.Float32Data()
	for i := 0; i < 4; i++ {
		ffnUpData[i*4+i] = 1.0
	}

	ffnDownData, _ := ffnDownW.Float32Data()
	for i := 0; i < 4; i++ {
		ffnDownData[i*8+i] = 1.0
	}

	w := &vision.ViTBlockWeights{
		LN1Weight:     ln1W,
		LN1Bias:       ln1B,
		AttnQKVWeight: qkvW,
		AttnQKVBias:   qkvB,
		AttnOutWeight: attnOutW,
		AttnOutBias:   attnOutB,
		LN2Weight:     ln2W,
		LN2Bias:       ln2B,
		FFNUpWeight:   ffnUpW,
		FFNUpBias:     ffnUpB,
		FFNDownWeight: ffnDownW,
		FFNDownBias:   ffnDownB,
	}

	x, _ := tensor.NewAllocatedTensor([]int{4, 4}, tensor.DTypeFP32)
	xData, _ := x.Float32Data()
	for i := range xData {
		xData[i] = 0.5
	}

	if err := vision.ForwardViTBlock(x, cfg, w, scratch); err != nil {
		t.Fatalf("ForwardViTBlock failed: %v", err)
	}

	for i, val := range xData {
		if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
			t.Fatalf("xData[%d] is NaN or Inf", i)
		}
	}
}

func BenchmarkForwardViTBlock_Real(b *testing.B) {
	cfg := vision.DefaultVisionConfig()
	scratch, err := vision.NewViTScratch(cfg)
	if err != nil {
		b.Fatal(err)
	}

	emb := cfg.EmbeddingLength
	ffn := cfg.FeedForwardLength

	ln1W, _ := tensor.NewAllocatedTensor([]int{emb}, tensor.DTypeFP32)
	ln1B, _ := tensor.NewAllocatedTensor([]int{emb}, tensor.DTypeFP32)
	ln2W, _ := tensor.NewAllocatedTensor([]int{emb}, tensor.DTypeFP32)
	ln2B, _ := tensor.NewAllocatedTensor([]int{emb}, tensor.DTypeFP32)

	qkvW, _ := tensor.NewAllocatedTensor([]int{3 * emb, emb}, tensor.DTypeFP32)
	qkvB, _ := tensor.NewAllocatedTensor([]int{3 * emb}, tensor.DTypeFP32)

	attnOutW, _ := tensor.NewAllocatedTensor([]int{emb, emb}, tensor.DTypeFP32)
	attnOutB, _ := tensor.NewAllocatedTensor([]int{emb}, tensor.DTypeFP32)

	ffnUpW, _ := tensor.NewAllocatedTensor([]int{ffn, emb}, tensor.DTypeFP32)
	ffnUpB, _ := tensor.NewAllocatedTensor([]int{ffn}, tensor.DTypeFP32)

	ffnDownW, _ := tensor.NewAllocatedTensor([]int{emb, ffn}, tensor.DTypeFP32)
	ffnDownB, _ := tensor.NewAllocatedTensor([]int{emb}, tensor.DTypeFP32)

	w := &vision.ViTBlockWeights{
		LN1Weight:     ln1W,
		LN1Bias:       ln1B,
		AttnQKVWeight: qkvW,
		AttnQKVBias:   qkvB,
		AttnOutWeight: attnOutW,
		AttnOutBias:   attnOutB,
		LN2Weight:     ln2W,
		LN2Bias:       ln2B,
		FFNUpWeight:   ffnUpW,
		FFNUpBias:     ffnUpB,
		FFNDownWeight: ffnDownW,
		FFNDownBias:   ffnDownB,
	}

	x, _ := tensor.NewAllocatedTensor([]int{cfg.TotalPatches(), emb}, tensor.DTypeFP32)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := vision.ForwardViTBlock(x, cfg, w, scratch); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkForwardViTBlock_StepByStep(b *testing.B) {
	cfg := vision.DefaultVisionConfig()
	scratch, err := vision.NewViTScratch(cfg)
	if err != nil {
		b.Fatal(err)
	}
	emb := cfg.EmbeddingLength
	headDim := emb / cfg.HeadCount

	b.Run("RoPE_2D", func(b *testing.B) {
		qData, _ := scratch.QBuf.Float32Data()
		kData, _ := scratch.KBuf.Float32Data()
		n := cfg.TotalPatches()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			for t := 0; t < n; t++ {
				pCos := scratch.CosTable[t*headDim : (t+1)*headDim]
				pSin := scratch.SinTable[t*headDim : (t+1)*headDim]
				for h := 0; h < cfg.HeadCount; h++ {
					hOffset := t*emb + h*headDim
					qVec := qData[hOffset : hOffset+headDim]
					kVec := kData[hOffset : hOffset+headDim]
					halfDim := headDim / 2
					for j := 0; j < halfDim; j++ {
						c := pCos[j]
						s := pSin[j]
						q0 := qVec[j]
						q1 := qVec[halfDim+j]
						qVec[j] = q0*c - q1*s
						qVec[halfDim+j] = q1*c + q0*s
						k0 := kVec[j]
						k1 := kVec[halfDim+j]
						kVec[j] = k0*c - k1*s
						kVec[halfDim+j] = k1*c + k0*s
					}
				}
			}
		}
	})

	b.Run("Attention", func(b *testing.B) {
		attnCfg := compute.AttentionConfig{
			NumHeads:   cfg.HeadCount,
			NumHeadsKV: cfg.HeadCount,
			HeadDim:    headDim,
			IsCausal:   false,
		}
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if err := compute.ScaledDotProductAttention(scratch.QBuf, scratch.KBuf, scratch.VBuf, attnCfg, scratch.AttnOutBuf); err != nil {
				b.Fatal(err)
			}
		}
	})
}



