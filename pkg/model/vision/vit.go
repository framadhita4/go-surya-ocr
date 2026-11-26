package vision

import (
	"errors"
	"fmt"
	"math"

	"github.com/framadhita/go-surya-ocr/pkg/engine/compute"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

// ViTScratch contains preallocated workspace buffers for zero-allocation ViT forward passes.
type ViTScratch struct {
	NormBuf     *tensor.Tensor // [N, EmbeddingLength]
	QKVBuf      *tensor.Tensor // [N, 3 * EmbeddingLength]
	QBuf        *tensor.Tensor // [N, EmbeddingLength]
	KBuf        *tensor.Tensor // [N, EmbeddingLength]
	VBuf        *tensor.Tensor // [N, EmbeddingLength]
	AttnOutBuf  *tensor.Tensor // [N, EmbeddingLength]
	AttnProjBuf *tensor.Tensor // [N, EmbeddingLength]
	FFNUpBuf    *tensor.Tensor // [N, FeedForwardLength]
	FFNDownBuf  *tensor.Tensor // [N, EmbeddingLength]

	CosTable []float32 // [N * HeadDim] 2D Axial RoPE cosine table
	SinTable []float32 // [N * HeadDim] 2D Axial RoPE sine table
}

// NewViTScratch creates a new preallocated scratch space for a given VisionConfig.
func NewViTScratch(cfg VisionConfig) (*ViTScratch, error) {
	n := cfg.TotalPatches()
	emb := cfg.EmbeddingLength
	ffn := cfg.FeedForwardLength
	headDim := emb / cfg.HeadCount

	normBuf, err := tensor.NewAllocatedTensor([]int{n, emb}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	qkvBuf, err := tensor.NewAllocatedTensor([]int{n, 3 * emb}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	attnOutBuf, err := tensor.NewAllocatedTensor([]int{n, emb}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	attnProjBuf, err := tensor.NewAllocatedTensor([]int{n, emb}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	ffnUpBuf, err := tensor.NewAllocatedTensor([]int{n, ffn}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	ffnDownBuf, err := tensor.NewAllocatedTensor([]int{n, emb}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}

	// Create contiguous views/slices for Q, K, V
	qBuf, err := tensor.NewAllocatedTensor([]int{n, emb}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	kBuf, err := tensor.NewAllocatedTensor([]int{n, emb}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}
	vBuf, err := tensor.NewAllocatedTensor([]int{n, emb}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}

	// Precompute 2D Axial RoPE tables for vision attention
	cosTable := make([]float32, n*headDim)
	sinTable := make([]float32, n*headDim)

	spatialDim := headDim / 2
	halfSpatial := spatialDim / 2

	base := float64(cfg.VisionRoPEBase)
	if base <= 0 {
		base = 10000.0
	}

	invFreq := make([]float64, halfSpatial)
	for i := 0; i < halfSpatial; i++ {
		invFreq[i] = 1.0 / math.Pow(base, float64(2*i)/float64(spatialDim))
	}

	gridW := cfg.NumPatchesPerSide()
	mergeSize := cfg.SpatialMergeSize
	if mergeSize <= 0 {
		mergeSize = 1
	}
	numMacroX := gridW / mergeSize

	for p := 0; p < n; p++ {
		var y, x float64
		if mergeSize > 1 {
			macroIdx := p / (mergeSize * mergeSize)
			subIdx := p % (mergeSize * mergeSize)

			macroR := macroIdx / numMacroX
			macroC := macroIdx % numMacroX

			subR := subIdx / mergeSize
			subC := subIdx % mergeSize

			y = float64(macroR*mergeSize + subR)
			x = float64(macroC*mergeSize + subC)
		} else {
			y = float64(p / gridW)
			x = float64(p % gridW)
		}

		offset := p * headDim
		for i := 0; i < halfSpatial; i++ {
			c_y := float32(math.Cos(y * invFreq[i]))
			s_y := float32(math.Sin(y * invFreq[i]))
			c_x := float32(math.Cos(x * invFreq[i]))
			s_x := float32(math.Sin(x * invFreq[i]))

			cosTable[offset+i] = c_y
			cosTable[offset+spatialDim+i] = c_y
			sinTable[offset+i] = s_y
			sinTable[offset+spatialDim+i] = s_y

			cosTable[offset+halfSpatial+i] = c_x
			cosTable[offset+spatialDim+halfSpatial+i] = c_x
			sinTable[offset+halfSpatial+i] = s_x
			sinTable[offset+spatialDim+halfSpatial+i] = s_x
		}
	}

	return &ViTScratch{
		NormBuf:     normBuf,
		QKVBuf:      qkvBuf,
		QBuf:        qBuf,
		KBuf:        kBuf,
		VBuf:        vBuf,
		AttnOutBuf:  attnOutBuf,
		AttnProjBuf: attnProjBuf,
		FFNUpBuf:    ffnUpBuf,
		FFNDownBuf:  ffnDownBuf,
		CosTable:    cosTable,
		SinTable:    sinTable,
	}, nil
}

// ForwardViTBlock executes one Vision Transformer block:
// 1. x_norm1 = LayerNorm(x)
// 2. QKV = Linear(x_norm1)
// 3. attn = ScaledDotProductAttention(Q, K, V)
// 4. x = x + Linear(attn)
// 5. x_norm2 = LayerNorm(x)
// 6. ffn = Linear(GELU(Linear(x_norm2)))
// 7. x = x + ffn
func ForwardViTBlock(x *tensor.Tensor, cfg VisionConfig, w *ViTBlockWeights, scratch *ViTScratch) error {
	if x == nil || w == nil || scratch == nil {
		return errors.New("vision: nil argument passed to ForwardViTBlock")
	}

	n := cfg.TotalPatches()
	emb := cfg.EmbeddingLength
	headDim := emb / cfg.HeadCount

	// 1. First Layer Normalization (LN1)
	if err := compute.LayerNorm(x, w.LN1Weight, w.LN1Bias, cfg.LayerNormRMSEpsilon, scratch.NormBuf); err != nil {
		return fmt.Errorf("vit block ln1 failed: %w", err)
	}

	// 2. Linear projection for Q, K, V: [N, EmbeddingLength] -> [N, 3 * EmbeddingLength]
	if err := compute.Linear(scratch.NormBuf, w.AttnQKVWeight, w.AttnQKVBias, scratch.QKVBuf); err != nil {
		return fmt.Errorf("vit block qkv projection failed: %w", err)
	}

	// Unpack Q, K, V
	qkvData, err := scratch.QKVBuf.Float32Data()
	if err != nil {
		return err
	}
	qData, _ := scratch.QBuf.Float32Data()
	kData, _ := scratch.KBuf.Float32Data()
	vData, _ := scratch.VBuf.Float32Data()

	for t := 0; t < n; t++ {
		rowOffset := t * (3 * emb)
		tOffset := t * emb

		copy(qData[tOffset:tOffset+emb], qkvData[rowOffset:rowOffset+emb])
		copy(kData[tOffset:tOffset+emb], qkvData[rowOffset+emb:rowOffset+2*emb])
		copy(vData[tOffset:tOffset+emb], qkvData[rowOffset+2*emb:rowOffset+3*emb])
	}

	// Apply 2D Axial RoPE to Q and K
	if len(scratch.CosTable) >= n*headDim && len(scratch.SinTable) >= n*headDim {
		for t := 0; t < n; t++ {
			pCos := scratch.CosTable[t*headDim : (t+1)*headDim]
			pSin := scratch.SinTable[t*headDim : (t+1)*headDim]

			for h := 0; h < cfg.HeadCount; h++ {
				hOffset := t*emb + h*headDim
				qVec := qData[hOffset : hOffset+headDim]
				kVec := kData[hOffset : hOffset+headDim]

				halfDim := headDim / 2
				for i := 0; i < halfDim; i++ {
					c := pCos[i]
					s := pSin[i]

					q0 := qVec[i]
					q1 := qVec[halfDim+i]
					qVec[i] = q0*c - q1*s
					qVec[halfDim+i] = q1*c + q0*s

					k0 := kVec[i]
					k1 := kVec[halfDim+i]
					kVec[i] = k0*c - k1*s
					kVec[halfDim+i] = k1*c + k0*s
				}
			}
		}
	}

	// 3. Multi-head self-attention (bidirectional, non-causal)
	attnCfg := compute.AttentionConfig{
		NumHeads:   cfg.HeadCount,
		NumHeadsKV: cfg.HeadCount,
		HeadDim:    headDim,
		IsCausal:   false,
	}

	if err := compute.ScaledDotProductAttention(scratch.QBuf, scratch.KBuf, scratch.VBuf, attnCfg, scratch.AttnOutBuf); err != nil {
		return fmt.Errorf("vit block attention failed: %w", err)
	}

	// 4. Attention output projection: [N, EmbeddingLength] -> [N, EmbeddingLength]
	if err := compute.Linear(scratch.AttnOutBuf, w.AttnOutWeight, w.AttnOutBias, scratch.AttnProjBuf); err != nil {
		return fmt.Errorf("vit block attn output linear failed: %w", err)
	}

	// Residual connection: x = x + attn_proj
	xData, err := x.Float32Data()
	if err != nil {
		return err
	}
	attnProjData, _ := scratch.AttnProjBuf.Float32Data()
	for i := range xData {
		xData[i] += attnProjData[i]
	}

	// 5. Second Layer Normalization (LN2)
	if err := compute.LayerNorm(x, w.LN2Weight, w.LN2Bias, cfg.LayerNormRMSEpsilon, scratch.NormBuf); err != nil {
		return fmt.Errorf("vit block ln2 failed: %w", err)
	}

	// 6. MLP Up-projection: [N, EmbeddingLength] -> [N, FeedForwardLength]
	if err := compute.Linear(scratch.NormBuf, w.FFNUpWeight, w.FFNUpBias, scratch.FFNUpBuf); err != nil {
		return fmt.Errorf("vit block ffn up projection failed: %w", err)
	}

	// GELU Activation
	if err := compute.GELUInPlace(scratch.FFNUpBuf); err != nil {
		return fmt.Errorf("vit block gelu failed: %w", err)
	}

	// 7. MLP Down-projection: [N, FeedForwardLength] -> [N, EmbeddingLength]
	if err := compute.Linear(scratch.FFNUpBuf, w.FFNDownWeight, w.FFNDownBias, scratch.FFNDownBuf); err != nil {
		return fmt.Errorf("vit block ffn down projection failed: %w", err)
	}

	// Residual connection: x = x + ffn_down
	ffnDownData, _ := scratch.FFNDownBuf.Float32Data()
	for i := range xData {
		xData[i] += ffnDownData[i]
	}

	return nil
}

