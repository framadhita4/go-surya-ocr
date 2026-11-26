# go-surya-ocr

Pure Go inference engine from scratch for the **Surya 2 OCR model** (~650M Qwen3.5-VL multimodal architecture).

Designed for low latency, zero-copy memory management, and pure Go compatibility (`CGO_ENABLED=0`).

---

## Key Highlights

- **Pure Go (`CGO_ENABLED=0`):** Zero C/C++ or Python dependencies at runtime. Compiles into a single standalone binary or reusable Go library.
- **Zero-Copy Memory Mapping:** GGUF model weights are mapped directly from the filesystem into virtual memory using read-only POSIX `mmap`, avoiding multi-gigabyte heap allocations.
- **Off-Heap Arena Subsystem:** Uses anonymous virtual memory pages (`unix.Mmap(MAP_ANON)`) with strict 64-byte alignment and instant bump recycling, achieving **strictly 0 GC allocations** during inference loops.
- **Hardware SIMD Acceleration:** AVX2 and FMA hand-tuned AMD64 assembly routines (`dot_amd64.s`) for dot products with automatic pure Go fallback for non-x86 architectures.
- **Quantization Support:** Native execution and on-the-fly fused dequantization for `FP32`, `FP16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, and `Q6_K` GGUF weights.
- **End-to-End Multimodal Pipeline:**
  - **Vision Tower:** SigLIP Vision Transformer (ViT) with patch embedding and bicubic image resampling.
  - **Multimodal Projector (`mmproj`):** 2x2 spatial patch token reduction and 2-layer MLP projection.
  - **Hybrid Decoder:** Qwen3.5-VL architecture combining Gated DeltaNet linear state-space recurrence with full attention and 3D Multimodal RoPE (`MROPE`).
  - **Structured HTML Parser:** Streaming tokenization recovering document hierarchies, pixel bounding boxes, LaTeX mathematical formulas, and tables.

---

## Architecture Diagram

```mermaid
flowchart TD
    subgraph Input ["Input Processing"]
        IMG["Input Document Image"] --> PRE["Image Preprocessor<br/>(Bicubic Resize & Patches)"]
        PROMPT["Prompt Contract<br/>(Full-Page / Block / Table)"] --> TOK["BPE Tokenizer<br/>(Qwen Vocab)"]
    end

    subgraph Vision ["Vision Tower (mmproj)"]
        PRE --> VIT["SigLIP ViT Blocks<br/>(LayerNorm + Self-Attention + MLP)"]
        VIT --> MERGE["Spatial Merge (2x2)"]
        MERGE --> PROJ["Multimodal Projector MLP"]
    end

    subgraph Decoder ["Qwen3.5-VL Hybrid Decoder"]
        TOK --> EMB["Token Embedding Table"]
        PROJ --> COMBINE["Visual Tokens & Prompt Prefill"]
        EMB --> COMBINE
        COMBINE --> HYBRID["24x Hybrid Decoder Layers"]
        HYBRID --> SSM["Linear Layers (Gated DeltaNet)"]
        HYBRID --> ATTN["Full Attention (MROPE + KVCache)"]
        SSM --> FFN["SwiGLU FFN"]
        ATTN --> FFN
        FFN --> NORM["Output RMSNorm"]
        NORM --> LMHEAD["LM Head Logits (Argmax / Greedy)"]
    end

    subgraph Engine ["Low-Level Engine Subsystem"]
        MMAP["Mmap File Loader<br/>(Zero-Copy GGUF)"] -.-> VIT & HYBRID & LMHEAD
        ARENA["Off-Heap Arena Allocator<br/>(unix.Mmap MAP_ANON)"] -.-> HYBRID
        SIMD["SIMD Dot Products<br/>(AVX2 / FMA Assembly)"] -.-> HYBRID
    end

    subgraph Output ["Output Intelligence"]
        LMHEAD --> STREAM["Streaming Token Output"]
        STREAM --> HTML["HTML & Coordinate Parser"]
        HTML --> DOC["Structured Document<br/>(BBoxes, LaTeX Math, Tables)"]
    end
```

---

## Codebase Organization & Module Guide

```
go-surya-ocr/
├── cmd/
│   └── surya-ocr/               # Standalone CLI binary for document OCR
├── pkg/
│   ├── engine/                  # [Engine Layer] Compute, memory, quantization & SIMD
│   │   ├── tensor/              # Multi-dimensional array struct, strides, DTypes, FP16/BF16
│   │   ├── memory/              # Off-heap Arena, MmapFile, Workspace, and KVCache
│   │   ├── quant/               # GGML block dequantizers (Q4_0, Q4_K, Q6_K, Q8_0)
│   │   ├── simd/                # AVX2/FMA AMD64 assembly and vectorized dot products
│   │   └── compute/             # GEMM, GEMV, Linear, RMSNorm, RoPE, MROPE, Attention
│   ├── format/                  # [Format Layer] Model weight format parsers
│   │   └── gguf/                # GGUF binary format loader, metadata & tensor index
│   ├── model/                   # [Model Layer] Neural network architectures
│   │   ├── vision/              # SigLIP Vision Transformer & Multimodal Projector
│   │   ├── decoder/             # Qwen3.5-VL hybrid SSM/Full Attention autoregressive decoder
│   │   └── tokenizer/           # Qwen BPE tokenizer, vocab & merge rules
│   └── ocr/                     # [OCR Layer] Document understanding & output parsing
│       ├── document/            # Core domain types (Document, Page, Block, Table, BBox)
│       ├── prompt/              # Surya 2 prompt templates & task contract builder
│       └── htmlparser/          # Streaming HTML tokenizer, bbox scaler, LaTeX & table parser
├── scripts/                     # Helper utilities (e.g. quantization)
├── Makefile                     # Build and test orchestration
└── TODO.md                      # Engineering roadmap and checklist
```

---

## Go Library Usage (Webapps, Services & Controllers)

`go-surya-ocr` is designed as a reusable, thread-safe Go library. You can load model weights once at application startup (via zero-copy `mmap`) and reuse the engine across multiple HTTP controllers, worker services, or background queues.

### 1. Installation

```bash
go get github.com/framadhita/go-surya-ocr
```

### 2. Explicit Model Path Requirement

> [!IMPORTANT]
> Model weights are **not bundled** and **no hardcoded paths are assumed**. You must explicitly download the model files and provide their exact paths when initializing the engine or executing the CLI.

You need two GGUF model files:
1. **Decoder Model (`ModelPath`)**: The language decoder GGUF (e.g. `surya-2-q4_0.gguf` or `surya-2.gguf`).
2. **Vision Projector (`MMProjPath`)**: The multimodal projector GGUF (e.g. `surya-2-mmproj.gguf`).

Models can be obtained from Hugging Face (e.g., using `huggingface-cli` or direct download):

```bash
# Example: downloading Surya 2 GGUF weights into your project directory
mkdir -p /path/to/models
huggingface-cli download vikp/surya-2-gguf surya-2-q4_0.gguf --local-dir /path/to/models
huggingface-cli download vikp/surya-2-gguf surya-2-mmproj.gguf --local-dir /path/to/models
```

### 3. Integration Example (Web Application / REST Controller)

```go
package main

import (
	"encoding/json"
	"log"
	"net/http"

	surya "github.com/framadhita/go-surya-ocr"
)

type OCRController struct {
	engine *surya.Engine
}

func (c *OCRController) HandleUpload(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	// 1. Receive uploaded multipart image
	file, _, err := r.FormFile("document")
	if err != nil {
		http.Error(w, "Missing 'document' form file", http.StatusBadRequest)
		return
	}
	defer file.Close()

	// 2. Perform OCR directly from io.Reader with context timeout/cancellation
	result, err := c.engine.RecognizeReaderContext(
		r.Context(),
		file,
		surya.WithTask(surya.TaskFullPage), // Task: TaskFullPage, TaskBlock, TaskLayout, TaskTable
		surya.WithMaxTokens(512),
		surya.WithRepeatPenalty(1.15),
	)
	if err != nil {
		http.Error(w, "OCR inference failed: "+err.Error(), http.StatusInternalServerError)
		return
	}

	// 3. Return structured document response (text + bounding boxes)
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{
		"text":         result.Text,
		"raw_html":     result.RawHTML,
		"blocks":       result.Blocks,
		"image_width":  result.ImageWidth,
		"image_height": result.ImageHeight,
		"tokens_count": result.TokenCount,
		"duration_ms":  result.Duration.Milliseconds(),
	})
}

func main() {
	// Must explicitly specify the path to both model files:
	engine, err := surya.Load(surya.Config{
		ModelPath:  "/path/to/models/surya-2-q4_0.gguf",
		MMProjPath: "/path/to/models/surya-2-mmproj.gguf",
	})
	if err != nil {
		log.Fatalf("Failed to initialize Surya OCR: %v", err)
	}
	defer engine.Close()

	controller := &OCRController{engine: engine}
	http.HandleFunc("/api/v1/ocr", controller.HandleUpload)

	log.Println("Server running on :8080...")
	log.Fatal(http.ListenAndServe(":8080", nil))
}
```

### 4. Supported Input Sources

The `*surya.Engine` provides flexible recognition methods supporting all common Go input patterns:

| Method | Input Source | Typical Use Case |
| :--- | :--- | :--- |
| `Recognize(img, opts...)` | `image.Image` | Standard Go decoded in-memory image |
| `RecognizeFile(path, opts...)` | `string` (path) | Files stored on disk |
| `RecognizeReader(r, opts...)` | `io.Reader` | HTTP multipart file uploads, S3 streams |
| `RecognizeBytes(data, opts...)` | `[]byte` | Raw byte buffers, database BLOBs |

*All methods provide `*Context` counterparts (`RecognizeContext`, `RecognizeReaderContext`, etc.) which automatically abort decoding if a client disconnects or an HTTP timeout triggers.*

### 5. Tasks & Options

- `surya.WithTask(surya.Task)`: Select prompt contract:
  - `surya.TaskFullPage` (default): Full-page OCR with normalized coordinates ($0-1000$).
  - `surya.TaskBlock`: Block-level text recognition.
  - `surya.TaskLayout`: Layout segmentation and region types.
  - `surya.TaskTable`: Table structure and cell detection.
- `surya.WithMaxTokens(int)`: Maximum generated tokens (default: 512).
- `surya.WithRepeatPenalty(float32)`: Repetition penalty (default: 1.15).
- `surya.WithStream(func(token string) bool)`: Real-time token streaming callback.
- `surya.WithProgress(func(current, total int))`: Token prefill progress callback.

---

## Standalone CLI Usage

### 1. Build the Binary

```bash
make build
# Binary is generated at bin/surya-ocr
```

### 2. Run OCR via CLI

Specify both `-model` and `-mmproj` flags explicitly along with `-image`:

```bash
./bin/surya-ocr \
  -model /path/to/models/surya-2-q4_0.gguf \
  -mmproj /path/to/models/surya-2-mmproj.gguf \
  -image /path/to/document.png \
  -task full_page \
  -format json
```

CLI options:
- `-model <path>`: **(Required)** Path to decoder GGUF model file.
- `-mmproj <path>`: **(Required)** Path to vision projector GGUF model file.
- `-image <path>`: **(Required)** Path to input document image (PNG/JPEG).
- `-task <name>`: Task type: `full_page` (default), `block`, `layout`, `table`.
- `-format <type>`: Output format: `text` (default), `json`, `html`.
- `-max-tokens <int>`: Maximum tokens to generate (default: 512).
- `-repeat-penalty <float>`: Repetition penalty (default: 1.15).
- `-stream`: Stream generated tokens to stderr in real-time (default: true).
- `-o <path>`: Write output to file instead of stdout.

---

## Run Tests & Benchmarks

```bash
# Run unit tests across all packages
make test

# Run allocation and throughput benchmarks
go test -bench=. ./pkg/engine/compute ./pkg/engine/memory ./pkg/engine/simd
```

---

## License

This project is licensed under the Apache 2.0 License.
Model weights are subject to the original Surya 2 / Qwen model license terms.
