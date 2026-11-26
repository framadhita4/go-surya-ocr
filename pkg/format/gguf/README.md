# GGUF Format Package (`pkg/format/gguf`)

The `gguf` package implements a binary parser for the GGUF (GGML Universal File) model weight format. It loads model metadata, hyperparameters, and tensor descriptors, and provides zero-copy tensor extraction backed by memory-mapped files.

---

## Architectural Highlights

* **Streaming Header & Metadata Parser:** Decodes the GGUF header (`GGUF` magic byte sequence `0x46554747`), file version, tensor count, and metadata key-value pairs (including string arrays, booleans, and floating-point parameters).
* **Hyperparameter Extraction:** Automatically detects model dimensions such as `block_count`, `embedding_length`, `head_count`, `head_count_kv`, and RoPE settings.
* **Zero-Copy Tensor Slicing:** Rather than reading weight data into heap slices, [`Tensor`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/format/gguf/parser.go#L99) creates [`Tensor`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/engine/tensor/tensor.go#L20) views pointing directly to the mapped page cache.

---

## File Breakdown

| File | Purpose | Key Symbols / APIs |
| :--- | :--- | :--- |
| [`parser.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/format/gguf/parser.go) | Main GGUF file reader, binary parsing loop, and zero-copy tensor accessor. | [`File`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/format/gguf/parser.go#L27), [`OpenFile`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/format/gguf/parser.go#L40), [`Tensor`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/format/gguf/parser.go#L99), [`Close`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/format/gguf/parser.go#L81) |
| [`types.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/format/gguf/types.go) | GGUF binary format specifications, metadata value types, and tensor metadata descriptors. | [`Header`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/format/gguf/types.go#L21), [`TensorInfo`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/format/gguf/types.go#L81), [`MetadataValueType`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/format/gguf/types.go#L37), `Magic` |
| [`hyperparams.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/format/gguf/hyperparams.go) | Structured extraction of model hyperparameters (dimensions, layer counts, RoPE settings). | [`Hyperparameters`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/format/gguf/hyperparams.go#L11), [`Hyperparameters()`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/format/gguf/hyperparams.go#L33) |
| [`gguf_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/format/gguf/gguf_test.go) | Unit tests with synthetic GGUF binary files testing all value types and error bounds. | `TestGGUFSynthetic`, `TestGGUFInvalidHeader` |
| [`real_weights_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/format/gguf/real_weights_test.go) | Test suite running verification against real model files (`surya-2.gguf`, `surya-2-mmproj.gguf`). | `TestRealSurya2Weights_DecoderGGUF`, `TestRealSurya2Weights_VisionGGUF` |

