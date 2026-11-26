# Tokenizer Package (`pkg/model/tokenizer`)

The `tokenizer` package provides a pure Go Byte-Pair Encoding (BPE) tokenizer compliant with Qwen and GPT-2 tokenization standards, extracting vocabulary, merge rules, and chat templates directly from GGUF metadata.

---

## Capabilities

* **Byte-to-Unicode Mapping:** Reversible byte-level encoding mapping all 256 individual bytes to printable unicode characters without losing raw byte data.
* **GGUF Vocabulary Recovery:** Inverts llama.cpp GPT-2 byte encoding to restore exact HuggingFace vocabulary fidelity (65,425 tokens) for Surya OCR 2 / Qwen3.5-VL.
* **Special & Added Tokens:** Proper encoding and decoding of special tokens (`<|im_start|>`, `<|im_end|>`, `<|vision_start|>`, `<|vision_end|>`, `<|image_pad|>`, `<|endoftext|>`) and user-defined document structure tokens (`block`, `1000`, LaTeX, HTML tags).
* **Multimodal Pad Expansion:** `ExpandImagePad` helper to expand `<|image_pad|>` placeholders to match visual token grids (e.g. 576 tokens).
* **Chat Template Support:** Renders Jinja-compatible chat structures into formatted instruction strings.

---

## File Breakdown

| File | Purpose | Key Symbols / APIs |
| :--- | :--- | :--- |
| [`tokenizer.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/tokenizer/tokenizer.go) | High-level tokenizer interface, vocabulary loader from GGUF metadata, and text encode/decode APIs. | [`Tokenizer`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/tokenizer/tokenizer.go#L30), [`NewFromGGUF`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/tokenizer/tokenizer.go#L44), [`Encode`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/tokenizer/tokenizer.go#L112), [`Decode`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/tokenizer/tokenizer.go#L154), [`SpecialToken`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/tokenizer/tokenizer.go#L173) |
| [`bpe.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/tokenizer/bpe.go) | Low-level BPE merge logic, word segmentation, and reversible byte-to-unicode tables. | [`BPE`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/tokenizer/bpe.go#L10), [`NewBPE`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/tokenizer/bpe.go#L17), [`EncodeWord`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/tokenizer/bpe.go#L29) |
| [`tokenizer_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/tokenizer/tokenizer_test.go) | Tests validating 256-byte reversibility, synthetic vocabularies, and real model tokenization. | `TestByteToUnicodeReversible`, `TestTokenizerSynthetic`, `TestTokenizerRealModel` |

