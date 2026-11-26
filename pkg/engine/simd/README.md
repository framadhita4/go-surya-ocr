# SIMD Package (`pkg/engine/simd`)

The `simd` package provides hardware-accelerated vector arithmetic routines, optimizing performance-critical inner loops such as dot products for matrix-vector multiplication (`GEMV`).

---

## Hardware Acceleration & Fallback Strategy

* **AVX2 & FMA (x86_64 / AMD64):**
  * Handcrafted Go assembly ([`dot_amd64.s`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/simd/dot_amd64.s)) utilizing fused multiply-accumulate instructions (`VFMADD231PS`).
  * Employs dual 256-bit accumulator registers (`Y0`, `Y1`) with 16-element loop unrolling to maximize pipeline throughput and eliminate CPU dependency stalls.
* **Pure Go Generic Fallback:**
  * Active on non-x86 architectures (e.g. ARM64, RISC-V) or x86 CPUs without AVX2/FMA.
  * Implements an 8-way multi-accumulator loop unrolling pattern (`s0` through `s7`) allowing the Go compiler to schedule parallel superscalar instructions.

---

## File Breakdown

| File | Purpose | Key Symbols / APIs |
| :--- | :--- | :--- |
| [`simd.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/simd/simd.go) | Hardware capability detection and top-level dot product dispatcher. | [`DotProductFP32`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/simd/simd.go#L11), [`UseAVX2`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/simd/simd.go#L6) |
| [`dot_amd64.s`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/simd/dot_amd64.s) | Plan 9 / Go AMD64 assembly implementing AVX2 + FMA vectorized dot product. | `·dotProductAVX2(SB)` |
| [`dot_amd64.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/simd/dot_amd64.go) | Forward declaration for the assembly symbol under the `amd64` build tag. | `dotProductAVX2` |
| [`dot_generic.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/simd/dot_generic.go) | Pure Go 8-way unrolled scalar dot product implementation. | `dotProductGeneric` |
| [`dot_other.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/simd/dot_other.go) | Stub routing `dotProductAVX2` to `dotProductGeneric` on non-amd64 architectures (`!amd64`). | `dotProductAVX2` |
| [`simd_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/simd/simd_test.go) | Numerical parity tests comparing AVX2 against Generic across varied vector lengths and benchmarks. | `TestDotProductSIMD_ParityWithGeneric`, `BenchmarkDotProductFP32_AVX2` |

