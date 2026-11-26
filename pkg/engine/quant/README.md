# Quant Package (`pkg/engine/quant`)

The `quant` package provides specialized block dequantization routines for compressed GGUF model weights, enabling low-memory inference without sacrificing numerical fidelity.

---

## Supported Quantization Schemes

1. **`Q8_0` (8-bit Quantization):**
   * Block size: 32 elements in 34 bytes (2 bytes `FP16` scale factor $d$ + 32 bytes signed `int8` quants $q_i$).
   * Mathematical formula: $x_i = d \cdot q_i$.
2. **`Q4_K` (4-bit k-quants):**
   * Block size: 256 elements in 144 bytes (`FP16` super-scale $d$, `FP16` minimum $d_{min}$, packed 6-bit scales/mins, and 4-bit quants).
   * Mathematical formula: $x_i = d \cdot s_j \cdot q_i - d_{min} \cdot m_j$.
3. **`Q6_K` (6-bit k-quants):**
   * Block size: 256 elements in 210 bytes (low 4 bits, high 2 bits, 8-bit scales, and `FP16` super-scale).
   * Mathematical formula: $x_i = d \cdot s_j \cdot (q_i - 32)$.

---

## File Breakdown

| File | Purpose | Key Symbols / APIs |
| :--- | :--- | :--- |
| [`quant.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/quant/quant.go) | Block dequantization kernels and generic tensor dequantizer. | [`DequantizeQ4_0`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/quant/quant.go), [`DequantizeQ8_0`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/quant/quant.go), [`DequantizeQ4_K`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/quant/quant.go), [`DequantizeQ6_K`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/quant/quant.go), [`DequantizeTensor`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/quant/quant.go) |
| [`quant_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/quant/quant_test.go) | Unit tests verifying block unpacking accuracy against known reference values. | `TestDequantizeQ4_0`, `TestDequantizeQ8_0`, `TestDequantizeQ4_K`, `TestDequantizeQ6_K`, `TestDequantizeTensor` |

