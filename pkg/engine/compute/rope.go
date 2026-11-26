package compute

import (
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
	"errors"
	"fmt"
	"math"
)

// RoPEMode defines the pair rotation convention.
type RoPEMode int

const (
	// RoPEModeSplitHalf rotates pairs (x[i], x[i + P]) as used in Qwen, GPT-NeoX, and Hugging Face.
	RoPEModeSplitHalf RoPEMode = 0

	// RoPEModeAdjacent rotates pairs (x[2*i], x[2*i + 1]) as used in LLaMA GGML.
	RoPEModeAdjacent RoPEMode = 1
)

// RoPEConfig defines hyperparameters for Rotary Position Embeddings.
type RoPEConfig struct {
	DimensionCount    int      // Total rotary dimensions (e.g. 64)
	FreqBase          float32  // Base frequency (e.g. 10,000,000 in Surya 2)
	DimensionSections []int32  // MROPE sections [T, H, W, extra], e.g. [11, 11, 10, 0]
	Mode              RoPEMode // RoPEModeSplitHalf or RoPEModeAdjacent
}

// DefaultRoPEConfig returns the standard RoPE configuration for Surya 2 (Qwen3.5-VL architecture).
func DefaultRoPEConfig() RoPEConfig {
	return RoPEConfig{
		DimensionCount:    64,
		FreqBase:          10000000.0,
		DimensionSections: []int32{11, 11, 10, 0},
		Mode:              RoPEModeSplitHalf,
	}
}

// ComputeRoPEThetas precomputes the inverse frequency bases: theta_i = freq_base^(-2i / dim).
func ComputeRoPEThetas(dim int, freqBase float32) []float32 {
	numPairs := dim / 2
	thetas := make([]float32, numPairs)
	ComputeRoPEThetasSlice(dim, freqBase, thetas)
	return thetas
}

// ComputeRoPEThetasSlice fills dst with theta_i = freq_base^(-2i / dim) without allocating.
func ComputeRoPEThetasSlice(dim int, freqBase float32, dst []float32) {
	numPairs := dim / 2
	for i := 0; i < numPairs && i < len(dst); i++ {
		dst[i] = float32(1.0 / math.Pow(float64(freqBase), float64(2*i)/float64(dim)))
	}
}

// RoPETable precomputes and caches rotary frequencies for zero-allocation RoPE/MROPE applications.
type RoPETable struct {
	cfg    RoPEConfig
	thetas []float32
}

// NewRoPETable creates a precomputed RoPE table with pre-calculated inverse frequencies.
func NewRoPETable(cfg RoPEConfig) (*RoPETable, error) {
	if cfg.DimensionCount <= 0 || cfg.DimensionCount%2 != 0 {
		return nil, errors.New("tensor: DimensionCount must be positive and even")
	}
	thetas := ComputeRoPEThetas(cfg.DimensionCount, cfg.FreqBase)
	return &RoPETable{
		cfg:    cfg,
		thetas: thetas,
	}, nil
}

// Config returns the RoPE configuration.
func (t *RoPETable) Config() RoPEConfig {
	return t.cfg
}

// Thetas returns the precalculated theta slice.
func (t *RoPETable) Thetas() []float32 {
	return t.thetas
}

// Apply applies 1D RoPE in-place to tensor x at position pos with 0 heap allocations.
func (t *RoPETable) Apply(x *tensor.Tensor, pos int) error {
	return applyRoPEWithThetas(x, pos, t.thetas, t.cfg)
}

// ApplyMROPE applies 3D MROPE in-place to tensor x for coordinates [t, h, w] with 0 heap allocations.
func (t *RoPETable) ApplyMROPE(x *tensor.Tensor, gridPos [3]int) error {
	return applyMROPEWithThetas(x, gridPos, t.thetas, t.cfg)
}

// RoPE applies standard 1D Rotary Position Embedding in-place to tensor x at a single position pos.
// x can have shape [..., head_dim] where head_dim >= cfg.DimensionCount.
func RoPE(x *tensor.Tensor, pos int, cfg RoPEConfig) error {
	dim := cfg.DimensionCount
	if dim <= 0 || dim%2 != 0 {
		return errors.New("tensor: RoPE DimensionCount must be positive and even")
	}

	numPairs := dim / 2
	if numPairs <= 128 {
		var stackThetas [128]float32
		ComputeRoPEThetasSlice(dim, cfg.FreqBase, stackThetas[:numPairs])
		return applyRoPEWithThetas(x, pos, stackThetas[:numPairs], cfg)
	}

	thetas := ComputeRoPEThetas(dim, cfg.FreqBase)
	return applyRoPEWithThetas(x, pos, thetas, cfg)
}

func applyRoPEWithThetas(x *tensor.Tensor, pos int, thetas []float32, cfg RoPEConfig) error {
	if x == nil {
		return errors.New("tensor: nil tensor passed to RoPE")
	}
	if x.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: RoPE requires FP32", tensor.ErrTypeMismatch)
	}

	dim := cfg.DimensionCount
	numPairs := dim / 2

	xData, err := x.Float32Data()
	if err != nil {
		return err
	}

	headDim := x.Shape[len(x.Shape)-1]
	if headDim < dim {
		return fmt.Errorf("%w: head_dim (%d) must be >= DimensionCount (%d)", tensor.ErrDimensionMismatch, headDim, dim)
	}

	var stackCos [128]float32
	var stackSin [128]float32
	var cosVals, sinVals []float32

	if numPairs <= 128 {
		cosVals = stackCos[:numPairs]
		sinVals = stackSin[:numPairs]
	} else {
		cosVals = make([]float32, numPairs)
		sinVals = make([]float32, numPairs)
	}

	posF := float32(pos)
	for i := 0; i < numPairs; i++ {
		angle := float64(posF * thetas[i])
		cosVals[i] = float32(math.Cos(angle))
		sinVals[i] = float32(math.Sin(angle))
	}

	numHeads := len(xData) / headDim
	for h := 0; h < numHeads; h++ {
		head := xData[h*headDim : h*headDim+dim]

		if cfg.Mode == RoPEModeSplitHalf {
			// Pairs: (head[i], head[i + numPairs])
			for i := 0; i < numPairs; i++ {
				x0 := head[i]
				x1 := head[i+numPairs]
				c := cosVals[i]
				s := sinVals[i]
				head[i] = x0*c - x1*s
				head[i+numPairs] = x0*s + x1*c
			}
		} else {
			// Pairs: (head[2*i], head[2*i + 1])
			for i := 0; i < numPairs; i++ {
				x0 := head[2*i]
				x1 := head[2*i+1]
				c := cosVals[i]
				s := sinVals[i]
				head[2*i] = x0*c - x1*s
				head[2*i+1] = x0*s + x1*c
			}
		}
	}

	return nil
}

// MROPE applies 3D Multimodal Rotary Position Embedding in-place to tensor x for coordinates [t, h, w].
// Used in Qwen2-VL and Qwen3.5-VL to interleave 1D temporal and 2D spatial image positions.
func MROPE(x *tensor.Tensor, gridPos [3]int, cfg RoPEConfig) error {
	dim := cfg.DimensionCount
	if dim <= 0 || dim%2 != 0 {
		return errors.New("tensor: MROPE DimensionCount must be positive and even")
	}

	numPairs := dim / 2
	if numPairs <= 128 {
		var stackThetas [128]float32
		ComputeRoPEThetasSlice(dim, cfg.FreqBase, stackThetas[:numPairs])
		return applyMROPEWithThetas(x, gridPos, stackThetas[:numPairs], cfg)
	}

	thetas := ComputeRoPEThetas(dim, cfg.FreqBase)
	return applyMROPEWithThetas(x, gridPos, thetas, cfg)
}

func applyMROPEWithThetas(x *tensor.Tensor, gridPos [3]int, thetas []float32, cfg RoPEConfig) error {
	if x == nil {
		return errors.New("tensor: nil tensor passed to MROPE")
	}
	if x.DType != tensor.DTypeFP32 {
		return fmt.Errorf("%w: MROPE requires FP32", tensor.ErrTypeMismatch)
	}

	dim := cfg.DimensionCount
	halfDim := dim / 2

	xData, err := x.Float32Data()
	if err != nil {
		return err
	}

	headDim := x.Shape[len(x.Shape)-1]
	if headDim < dim {
		return fmt.Errorf("%w: head_dim (%d) must be >= DimensionCount (%d)", tensor.ErrDimensionMismatch, headDim, dim)
	}

	// Dimension sections: [T, H, W, extra]
	// In Qwen2-VL, Qwen2.5-VL, and Surya 2 (Qwen3.5), sections specify pair counts.
	// In the standard interleaved M-RoPE specification (matching Hugging Face transformers):
	// Slices across the feature dimension are cut at:
	//   cut0 = 2 * secT
	//   cut1 = cut0 + 2 * secH
	//   cut2 = cut1 + 2 * secW
	// Dims in [0, cut0) use T coordinate, with frequency index k % halfDim
	// Dims in [cut0, cut1) use H coordinate, with frequency index k % halfDim
	// Dims in [cut1, cut2) use W coordinate, with frequency index k % halfDim
	secT := halfDim
	secH := 0
	secW := 0
	if len(cfg.DimensionSections) >= 3 {
		secT = int(cfg.DimensionSections[0])
		secH = int(cfg.DimensionSections[1])
		secW = int(cfg.DimensionSections[2])
	}

	if secT+secH+secW > halfDim {
		return fmt.Errorf("tensor: MROPE dimension sections sum (%d) exceeds halfDim (%d)",
			secT+secH+secW, halfDim)
	}

	var stackCos [128]float32
	var stackSin [128]float32
	var cosVals, sinVals []float32

	if dim <= 128 {
		cosVals = stackCos[:dim]
		sinVals = stackSin[:dim]
	} else {
		cosVals = make([]float32, dim)
		sinVals = make([]float32, dim)
	}

	tPos := float32(gridPos[0])
	hPos := float32(gridPos[1])
	wPos := float32(gridPos[2])

	cut0 := 2 * secT
	cut1 := cut0 + 2 * secH
	cut2 := cut1 + 2 * secW

	for k := 0; k < dim; k++ {
		var pos float32
		if k < cut0 {
			pos = tPos
		} else if k < cut1 {
			pos = hPos
		} else if k < cut2 {
			pos = wPos
		} else {
			pos = tPos
		}

		freqIdx := k % halfDim
		angle := float64(pos * thetas[freqIdx])
		cosVals[k] = float32(math.Cos(angle))
		sinVals[k] = float32(math.Sin(angle))
	}

	numHeads := len(xData) / headDim
	for h := 0; h < numHeads; h++ {
		head := xData[h*headDim : h*headDim+dim]

		if cfg.Mode == RoPEModeSplitHalf {
			for j := 0; j < halfDim; j++ {
				x0 := head[j]
				x1 := head[j+halfDim]

				c0 := cosVals[j]
				s0 := sinVals[j]
				c1 := cosVals[j+halfDim]
				s1 := sinVals[j+halfDim]

				head[j] = x0*c0 - x1*s0
				head[j+halfDim] = x1*c1 + x0*s1
			}
		} else {
			for j := 0; j < halfDim; j++ {
				x0 := head[2*j]
				x1 := head[2*j+1]

				c0 := cosVals[2*j]
				s0 := sinVals[2*j]
				c1 := cosVals[2*j+1]
				s1 := sinVals[2*j+1]

				head[2*j] = x0*c0 - x1*s0
				head[2*j+1] = x1*c1 + x0*s1
			}
		}
	}

	return nil
}
