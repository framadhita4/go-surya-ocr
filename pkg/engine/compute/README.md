# Compute Package (`pkg/engine/compute`)

The `compute` package implements all tensor math kernels, linear algebra operators, neural network layers, and transformer attention routines required for Qwen3.5-VL and Surya 2 OCR model execution.

---

## Core Operator Categories

1. **Matrix Multiplication (GEMV & GEMM):**
   * **Matrix-Vector (`GEMV`):** Hot path for autoregressive token decoding ($y = Wx$). Features fused on-the-fly dequantization for `FP16`, `BF16`, `Q8_0`, and `Q4_K` weights, eliminating temporary allocations.
   * **Matrix-Matrix (`GEMM`):** Blocked 64x64 cache-tiled loop scheduling (`MatMul`) and batch matrix multiplications (`BatchMatMul`) for prompt prefill.
2. **Positional Embeddings (RoPE & MROPE):**
   * 1D standard RoPE and 3D Multimodal RoPE (`MROPE`) decomposing time/sequence, height, and width coordinates.
   * Pre-calculated frequency tables ([`RoPETable`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/rope.go#L55)) allowing zero-allocation in-place rotation.
3. **Normalization & Activations:**
   * Root Mean Square Normalization (`RMSNorm`) and Layer Normalization (`LayerNorm`).
   * Numerically stable `Softmax`, `SiLU` (Swish), and `GELU` (tanh approximation and exact).
4. **Attention:**
   * Scaled Dot-Product Attention supporting Multi-Head Attention (MHA) and Grouped-Query Attention (GQA) with optional causal masking.

---

## File Breakdown

| File | Purpose | Key Symbols / APIs |
| :--- | :--- | :--- |
| [`gemv.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/gemv.go) | Matrix-vector dot products with fused weight dequantization and SIMD integration. | [`MatMulVec`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/gemv.go#L332), [`MatMulVecFP32`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/gemv.go#L12), [`MatMulVecFP16`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/gemv.go#L58), [`MatMulVecBF16`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/gemv.go#L119), [`MatMulVecQ8_0`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/gemv.go#L167), [`MatMulVecQ4_K`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/gemv.go#L251) |
| [`gemm.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/gemm.go) | Cache-tiled matrix multiplication, transposed projections, and batched GEMM. | [`MatMul`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/gemm.go#L13), [`MatMulTransposeB`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/gemm.go#L94), [`BatchMatMul`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/gemm.go#L180) |
| [`linear.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/linear.go) | Affine linear projection operator ($y = xW^T + b$). | [`Linear`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/linear.go#L15) |
| [`rope.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/rope.go) | Standard 1D RoPE, 3D MROPE (time, height, width), and precomputed tables. | [`RoPE`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/rope.go#L104), [`MROPE`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/rope.go#L145), [`RoPEConfig`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/rope.go#L21), [`RoPETable`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/rope.go#L55) |
| [`attention.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/attention.go) | Scaled Dot-Product Attention with GQA support and causal mask logic. | [`ScaledDotProductAttention`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/attention.go#L25), [`AttentionConfig`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/attention.go#L16) |
| [`norm.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/norm.go) | Root Mean Square Normalization and Layer Normalization. | [`RMSNorm`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/norm.go#L15), [`RMSNormInPlace`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/norm.go#L69), [`LayerNorm`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/norm.go#L121) |
| [`activations.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/activations.go) | Non-linear activations: SiLU (Swish), GELU, and Softmax. | [`SiLU`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/activations.go#L19), [`GELU`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/activations.go#L64), [`Softmax`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/activations.go#L136) |
| [`math.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/math.go) | Elementwise arithmetic with broadcasting support. | [`Add`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/math.go#L18), [`Mul`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/math.go#L95), [`Scale`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/math.go#L129) |
| [`parity_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/parity_test.go) | Numerical parity tests checking kernel outputs against known PyTorch values. | `TestNumericalParity_RMSNorm`, `TestNumericalParity_RoPE`, `TestNumericalParity_MatMul` |
| [`zero_alloc_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/zero_alloc_test.go) | Memory assertion suite verifying strictly **0 GC allocations** in hot loops. | `TestZeroAllocInferenceLoop`, `BenchmarkZeroAllocInferenceLoop` |
| [`real_model_kernels_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/real_model_kernels_test.go) | Verification of kernels running against real weights extracted from `surya-2.gguf`. | `TestRealModelComputeKernels` |
| [`kernels_bench_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/kernels_bench_test.go) | Throughput benchmarks for RMSNorm, RoPE, and GEMV. | `BenchmarkRMSNorm`, `BenchmarkRoPE`, `BenchmarkRoPETable` |
| Test Suites | Comprehensive unit test coverage for each operator. | `math_test.go`, `activations_test.go`, `norm_test.go`, `rope_test.go`, `attention_test.go`, `gemv_test.go`, `gemm_test.go`, `linear_test.go` |

