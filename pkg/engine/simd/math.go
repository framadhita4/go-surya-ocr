package simd

import (
	"math"

	"github.com/framadhita/go-surya-ocr/pkg/engine/pool"
)

const (
	log2e   = 1.4426950408889634    // 1 / ln(2)
	ln2Hi   = 0.69314718056         // High part of ln(2)
	ln2Lo   = 1.4286068203094172e-6 // Low part of ln(2)

	// Degree-6 Taylor polynomial coefficients for exp(z) on [-ln(2)/2, ln(2)/2]
	expC1 = 1.0
	expC2 = 0.5
	expC3 = 0.16666666666666666   // 1/6
	expC4 = 0.041666666666666664  // 1/24
	expC5 = 0.008333333333333333  // 1/120
	expC6 = 0.001388888888888889  // 1/720
)

// FastExp computes single-precision e^x with maximum relative error < 1e-6.
// Uses argument reduction x = k*ln(2) + r and a degree-6 Horner polynomial.
func FastExp(x float32) float32 {
	if x <= -87.33 {
		return 0.0
	}
	if x >= 88.72 {
		return float32(math.Inf(1))
	}

	y := x * log2e
	var k int32
	if y >= 0 {
		k = int32(y + 0.5)
	} else {
		k = int32(y - 0.5)
	}

	const ln2 = 0.693147180559945309417232121458176568
	r := float32(float64(x) - float64(k)*ln2)

	p := expC6*r + expC5
	p = p*r + expC4
	p = p*r + expC3
	p = p*r + expC2
	p = p*r + expC1
	p = p*r + 1.0

	scale := math.Float32frombits(uint32(k+127) << 23)
	return p * scale
}

// FastSigmoid computes the sigmoid activation: 1 / (1 + e^-x).
func FastSigmoid(x float32) float32 {
	if x >= 16.0 {
		return 1.0
	}
	if x <= -16.0 {
		return 0.0
	}
	return 1.0 / (1.0 + FastExp(-x))
}

// FastSiLU computes the SiLU (Swish) activation: x * sigmoid(x).
func FastSiLU(x float32) float32 {
	if x >= 16.0 {
		return x
	}
	if x <= -16.0 {
		return 0.0
	}
	return x / (1.0 + FastExp(-x))
}

const (
	geluAlpha = float32(1.5957691216057308) // 2 * sqrt(2/pi)
	geluBeta  = float32(0.071354854583152)  // 2 * sqrt(2/pi) * 0.044715
)

// FastGELU computes the Gaussian Error Linear Unit activation using the tanh approximation:
//
//	GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) = x * sigmoid(2 * sqrt(2/pi) * (x + 0.044715 * x^3))
func FastGELU(x float32) float32 {
	if x >= 10.0 {
		return x
	}
	if x <= -10.0 {
		return 0.0
	}
	// 2y = geluAlpha * x + geluBeta * x^3
	x2 := x * x
	arg := x * (geluAlpha + geluBeta*x2)
	return x * FastSigmoid(arg)
}

// FastSoftplus computes ln(1 + e^x).
func FastSoftplus(x float32) float32 {
	if x > 20.0 {
		return x
	}
	if x < -20.0 {
		return FastExp(x)
	}
	return float32(math.Log(float64(1.0 + FastExp(x))))
}

// SwiGLUInPlace computes gate = silu(gate) * up in-place on the gate slice.
// Multi-threaded across CPU cores via persistent worker pool when n >= 8192.
func SwiGLUInPlace(gate, up []float32) {
	n := len(gate)
	if len(up) < n {
		n = len(up)
	}
	if n == 0 {
		return
	}

	if n >= 8192 {
		pool.ParallelFor(n, 2048, func(start, end int) {
			swiGLUChunk(gate[start:end], up[start:end])
		})
		return
	}
	swiGLUChunk(gate[:n], up[:n])
}

func swiGLUChunk(gate, up []float32) {
	n := len(gate)
	i := 0
	for ; i <= n-4; i += 4 {
		g0, u0 := gate[i+0], up[i+0]
		g1, u1 := gate[i+1], up[i+1]
		g2, u2 := gate[i+2], up[i+2]
		g3, u3 := gate[i+3], up[i+3]

		gate[i+0] = FastSiLU(g0) * u0
		gate[i+1] = FastSiLU(g1) * u1
		gate[i+2] = FastSiLU(g2) * u2
		gate[i+3] = FastSiLU(g3) * u3
	}
	for ; i < n; i++ {
		gate[i] = FastSiLU(gate[i]) * up[i]
	}
}

// SiLUMultiplyInPlace computes dst[i] *= silu(gate[i]) in-place.
func SiLUMultiplyInPlace(dst, gate []float32) {
	n := len(dst)
	if len(gate) < n {
		n = len(gate)
	}
	if n == 0 {
		return
	}

	if n >= 8192 {
		pool.ParallelFor(n, 2048, func(start, end int) {
			siLUMultiplyChunk(dst[start:end], gate[start:end])
		})
		return
	}
	siLUMultiplyChunk(dst[:n], gate[:n])
}

func siLUMultiplyChunk(dst, gate []float32) {
	n := len(dst)
	i := 0
	for ; i <= n-4; i += 4 {
		dst[i+0] *= FastSiLU(gate[i+0])
		dst[i+1] *= FastSiLU(gate[i+1])
		dst[i+2] *= FastSiLU(gate[i+2])
		dst[i+3] *= FastSiLU(gate[i+3])
	}
	for ; i < n; i++ {
		dst[i] *= FastSiLU(gate[i])
	}
}

// SigmoidMultiplyInPlace computes dst[i] *= sigmoid(gate[i]) in-place.
func SigmoidMultiplyInPlace(dst, gate []float32) {
	n := len(dst)
	if len(gate) < n {
		n = len(gate)
	}
	if n == 0 {
		return
	}

	if n >= 8192 {
		pool.ParallelFor(n, 2048, func(start, end int) {
			sigmoidMultiplyChunk(dst[start:end], gate[start:end])
		})
		return
	}
	sigmoidMultiplyChunk(dst[:n], gate[:n])
}

func sigmoidMultiplyChunk(dst, gate []float32) {
	n := len(dst)
	i := 0
	for ; i <= n-4; i += 4 {
		dst[i+0] *= FastSigmoid(gate[i+0])
		dst[i+1] *= FastSigmoid(gate[i+1])
		dst[i+2] *= FastSigmoid(gate[i+2])
		dst[i+3] *= FastSigmoid(gate[i+3])
	}
	for ; i < n; i++ {
		dst[i] *= FastSigmoid(gate[i])
	}
}
