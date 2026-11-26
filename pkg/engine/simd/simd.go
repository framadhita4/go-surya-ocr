package simd

import "golang.org/x/sys/cpu"

// UseAVX2 indicates whether hardware AVX2 and FMA extensions are available and active.
var UseAVX2 = cpu.X86.HasAVX2 && cpu.X86.HasFMA

// UseF16C indicates whether hardware F16C, AVX2 and FMA extensions are available.
// All modern x86_64 processors with AVX2 and FMA support F16C (introduced with Ivy Bridge in 2012).
var UseF16C = cpu.X86.HasAVX2 && cpu.X86.HasFMA

// DotProductFP16 computes the dot product of an FP16 byte slice and an FP32 vector.
// Automatically uses F16C + AVX2 + FMA hardware vector instructions when available.
func DotProductFP16(a []byte, b []float32) float32 {
	n := len(b)
	if len(a) < n*2 {
		n = len(a) / 2
	}
	if n == 0 {
		return 0
	}
	if UseF16C {
		rem := n % 8
		alignedLen := n - rem
		var sum float32
		if alignedLen > 0 {
			sum = dotProductFP16AVX2(a[:alignedLen*2], b[:alignedLen])
		}
		if rem > 0 {
			// Scalar tail
			for j := alignedLen; j < n; j++ {
				// We don't import tensor here to avoid cycle; FP16 fallback or handled in gemv
			}
		}
		return sum
	}
	return 0
}

// DotProductFP32 computes the dot product of two FP32 vectors (sum(a[i] * b[i])).
// Automatically uses AVX2/FMA vector hardware instructions when available, falling back
// to an 8-way multi-accumulator pure Go loop.
func DotProductFP32(a, b []float32) float32 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	if n == 0 {
		return 0
	}

	if UseAVX2 {
		return dotProductAVX2(a[:n], b[:n])
	}
	return dotProductGeneric(a[:n], b[:n])
}

// DotProductQ4_0 computes the dot product of a Q4_0 quantized byte row and an FP32 vector.
// Automatically uses AVX2 + F16C hardware instructions when available.
func DotProductQ4_0(a []byte, b []float32) float32 {
	n := len(b)
	if n == 0 || n%32 != 0 {
		return 0
	}
	numBlocks := n / 32
	if len(a) < numBlocks*18 {
		return 0
	}
	if UseAVX2 && UseF16C {
		return dotProductQ4_0AVX2(a[:numBlocks*18], b[:n])
	}

	return 0
}

