package compute

import (
	"math"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

func TestScaledDotProductAttention_BasicMHA(t *testing.T) {
	// 2 tokens, 2 heads, headDim = 2 -> total Dim = 4
	seqLen := 2
	numHeads := 2
	headDim := 2
	totalDim := numHeads * headDim

	q, _ := tensor.NewAllocatedTensor([]int{seqLen, totalDim}, tensor.DTypeFP32)
	k, _ := tensor.NewAllocatedTensor([]int{seqLen, totalDim}, tensor.DTypeFP32)
	v, _ := tensor.NewAllocatedTensor([]int{seqLen, totalDim}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{seqLen, totalDim}, tensor.DTypeFP32)

	qFloats, _ := q.Float32Data()
	kFloats, _ := k.Float32Data()
	vFloats, _ := v.Float32Data()

	// Fill with simple values:
	// Q = [[1, 0,  0, 1],
	//      [0, 1,  1, 0]]
	qFloats[0] = 1
	qFloats[1] = 0
	qFloats[2] = 0
	qFloats[3] = 1
	qFloats[4] = 0
	qFloats[5] = 1
	qFloats[6] = 1
	qFloats[7] = 0

	// K = Q
	copy(kFloats, qFloats)

	// V = [[10, 20,  30, 40],
	//      [50, 60,  70, 80]]
	vFloats[0] = 10
	vFloats[1] = 20
	vFloats[2] = 30
	vFloats[3] = 40
	vFloats[4] = 50
	vFloats[5] = 60
	vFloats[6] = 70
	vFloats[7] = 80

	cfg := AttentionConfig{
		NumHeads:   numHeads,
		NumHeadsKV: numHeads,
		HeadDim:    headDim,
		Scale:      1.0, // unit scale for easy checking
		IsCausal:   false,
	}

	err := ScaledDotProductAttention(q, k, v, cfg, out)
	if err != nil {
		t.Fatalf("ScaledDotProductAttention failed: %v", err)
	}

	outFloats, _ := out.Float32Data()
	// Check sanity: output values should be weighted averages of V values
	for i, val := range outFloats {
		if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
			t.Fatalf("out[%d] is NaN or Inf", i)
		}
		if val < 5.0 || val > 85.0 {
			t.Errorf("out[%d] = %f out of expected range [10, 80]", i, val)
		}
	}

	// Verify head 0 token 0:
	// Q[0, h0] = [1, 0]
	// K[0, h0] = [1, 0] -> dot = 1
	// K[1, h0] = [0, 1] -> dot = 0
	// Softmax([1, 0]) -> e^1 / (e^1 + 1) = 0.7310586, e^0 / (e^1 + 1) = 0.2689414
	// V[0, h0] = [10, 20], V[1, h0] = [50, 60]
	// Expected out[0] = 0.7310586 * 10 + 0.2689414 * 50 = 7.310586 + 13.44707 = 20.757656
	// Expected out[1] = 0.7310586 * 20 + 0.2689414 * 60 = 14.621172 + 16.136484 = 30.757656
	exp0 := float32(20.757656)
	exp1 := float32(30.757656)
	if math.Abs(float64(outFloats[0]-exp0)) > 1e-3 {
		t.Errorf("out[0] = %f, expected %f", outFloats[0], exp0)
	}
	if math.Abs(float64(outFloats[1]-exp1)) > 1e-3 {
		t.Errorf("out[1] = %f, expected %f", outFloats[1], exp1)
	}
}

func TestScaledDotProductAttention_CausalMask(t *testing.T) {
	// 3 tokens, 1 head, headDim = 2
	seqLen := 3
	numHeads := 1
	headDim := 2
	totalDim := numHeads * headDim

	q, _ := tensor.NewAllocatedTensor([]int{seqLen, totalDim}, tensor.DTypeFP32)
	k, _ := tensor.NewAllocatedTensor([]int{seqLen, totalDim}, tensor.DTypeFP32)
	v, _ := tensor.NewAllocatedTensor([]int{seqLen, totalDim}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{seqLen, totalDim}, tensor.DTypeFP32)

	qFloats, _ := q.Float32Data()
	kFloats, _ := k.Float32Data()
	vFloats, _ := v.Float32Data()

	for i := range qFloats {
		qFloats[i] = 1.0
		kFloats[i] = 1.0
	}
	vFloats[0] = 10
	vFloats[1] = 10
	vFloats[2] = 20
	vFloats[3] = 20
	vFloats[4] = 30
	vFloats[5] = 30

	cfg := AttentionConfig{
		NumHeads:   numHeads,
		NumHeadsKV: numHeads,
		HeadDim:    headDim,
		IsCausal:   true,
	}

	err := ScaledDotProductAttention(q, k, v, cfg, out)
	if err != nil {
		t.Fatalf("ScaledDotProductAttention failed: %v", err)
	}

	outFloats, _ := out.Float32Data()
	// Token 0 can only attend to token 0 -> out = V[0] = [10, 10]
	if math.Abs(float64(outFloats[0]-10.0)) > 1e-4 || math.Abs(float64(outFloats[1]-10.0)) > 1e-4 {
		t.Errorf("token 0 output expected [10, 10], got [%f, %f]", outFloats[0], outFloats[1])
	}
	// Token 1 attends equally to token 0 and 1 (dots are equal) -> out = (V[0]+V[1])/2 = [15, 15]
	if math.Abs(float64(outFloats[2]-15.0)) > 1e-4 || math.Abs(float64(outFloats[3]-15.0)) > 1e-4 {
		t.Errorf("token 1 output expected [15, 15], got [%f, %f]", outFloats[2], outFloats[3])
	}
	// Token 2 attends equally to token 0, 1, 2 -> out = (V[0]+V[1]+V[2])/3 = [20, 20]
	if math.Abs(float64(outFloats[4]-20.0)) > 1e-4 || math.Abs(float64(outFloats[5]-20.0)) > 1e-4 {
		t.Errorf("token 2 output expected [20, 20], got [%f, %f]", outFloats[4], outFloats[5])
	}
}

func TestScaledDotProductAttention_GQA(t *testing.T) {
	// 2 tokens, 4 query heads, 2 KV heads (2 query heads share 1 KV head)
	seqLen := 2
	numHeads := 4
	numHeadsKV := 2
	headDim := 2

	q, _ := tensor.NewAllocatedTensor([]int{seqLen, numHeads * headDim}, tensor.DTypeFP32)
	k, _ := tensor.NewAllocatedTensor([]int{seqLen, numHeadsKV * headDim}, tensor.DTypeFP32)
	v, _ := tensor.NewAllocatedTensor([]int{seqLen, numHeadsKV * headDim}, tensor.DTypeFP32)
	out, _ := tensor.NewAllocatedTensor([]int{seqLen, numHeads * headDim}, tensor.DTypeFP32)

	cfg := AttentionConfig{
		NumHeads:   numHeads,
		NumHeadsKV: numHeadsKV,
		HeadDim:    headDim,
		IsCausal:   false,
	}

	err := ScaledDotProductAttention(q, k, v, cfg, out)
	if err != nil {
		t.Fatalf("GQA ScaledDotProductAttention failed: %v", err)
	}
}
