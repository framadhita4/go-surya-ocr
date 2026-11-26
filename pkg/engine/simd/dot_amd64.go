//go:build amd64

package simd

// dotProductAVX2 is implemented in dot_amd64.s using AVX2 and FMA instructions.
func dotProductAVX2(a, b []float32) float32

// dotProductFP16AVX2 computes dot product of FP16 raw bytes and FP32 slice using F16C + AVX2 + FMA.
func dotProductFP16AVX2(a []byte, b []float32) float32

// dotProductQ4_0AVX2 computes dot product of Q4_0 raw bytes and FP32 slice using AVX2 + F16C + FMA.
func dotProductQ4_0AVX2(a []byte, b []float32) float32

