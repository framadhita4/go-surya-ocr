# Engine Layer (`pkg/engine`)

The `engine` layer is the high-performance computational backbone of `go-surya-ocr`. Engineered for low-latency, zero-copy, and pure Go (`CGO_ENABLED=0`) execution, it provides off-heap memory management, tensor abstractions, quantization dequantizers, AVX2 SIMD acceleration, and optimized compute kernels.

---

## Engine Subpackages Overview

```
pkg/engine/
├── tensor/   - Core Tensor struct, row-major strides, DTypes, and FP16/BF16 conversions
├── memory/   - Off-heap Arena bump allocator, Mmap zero-copy file loader, Workspace, and KVCache
├── quant/    - GGML block dequantizers (Q4_K, Q6_K, Q8_0)
├── simd/     - AVX2/FMA AMD64 assembly and pure Go multi-accumulator dot products
└── compute/  - Math kernels, GEMM, GEMV, Linear, RMSNorm, RoPE, MROPE, Attention, and Activations
```

### Module Responsibilities

1. **[`tensor`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/tensor/README.md):** Defines multi-dimensional arrays, data types, and byte-level views without heap pinning.
2. **[`memory`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/memory/README.md):** Manages all dynamic and persistent allocations outside the Go runtime garbage collector to prevent GC pauses during inference.
3. **[`quant`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/quant/README.md):** Unpacks 4-bit, 6-bit, and 8-bit quantized weight blocks into 32-bit floats.
4. **[`simd`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/simd/README.md):** Executes hardware-vectorized dot products using AVX2 and FMA assembly instructions on x86_64, falling back to 8-way unrolled Go on other architectures.
5. **[`compute`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/compute/README.md):** Executes linear algebra, transformer positional embeddings, normalization, and attention routines with strictly 0 GC allocations in inner loops.
