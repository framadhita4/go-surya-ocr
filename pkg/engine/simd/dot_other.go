//go:build !amd64

package simd

func dotProductAVX2(a, b []float32) float32 {
	return dotProductGeneric(a, b)
}

func dotProductFP16AVX2(a []byte, b []float32) float32 {
	return 0
}

func dotProductQ4_0AVX2(a []byte, b []float32) float32 {
	return 0
}

