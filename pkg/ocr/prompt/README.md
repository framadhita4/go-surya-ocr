# Prompt Package (`pkg/ocr/prompt`)

The `prompt` package implements Surya 2 prompt templates, system instructions, and task contract builders that format instructions according to Surya 2 / Qwen3.5-VL training contracts.

---

## Supported Surya 2 Task Prompts

1. **High Accuracy Bounding Box OCR (`HighAccuracyBBoxPrompt`):**
   * Full-page OCR extracting text with block classifications (`data-label`) and normalized bounding boxes (`data-bbox="x0 y0 x1 y1"`).
2. **Block-Level OCR (`BlockPrompt`):**
   * Focuses on extracting text and structure within an individual cropped region or bounding box hint.
3. **Table & Structure Recognition (`TablePrompt`, `TableStructurePrompt`):**
   * Prompts the model to render tabular structures into clean HTML `<table>` trees with preserved headers and spans.
4. **Layout Analysis (`LayoutPrompt`):**
   * Detects document layout blocks (headings, figures, captions, paragraphs) without emitting full body text.

---

## File Breakdown

| File | Purpose | Key Symbols / APIs |
| :--- | :--- | :--- |
| [`prompts.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/prompt/prompts.go) | Standard prompt templates and label registry for Surya 2 layout block types. | `HighAccuracyBBoxPrompt`, `BlockPrompt`, `TablePrompt`, `TableStructurePrompt`, `LayoutPrompt`, `AllLabels`, [`IsValidLabel`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/prompt/prompts.go#L69) |
| [`contract.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/prompt/contract.go) | Fluent builder pattern for configuring OCR requests, bounding box hints, language settings, and generating token sequences. | [`Contract`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/prompt/contract.go#L16), [`NewHighAccuracyBBoxContract`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/prompt/contract.go#L37), [`WithBBoxHint`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/prompt/contract.go#L76), [`FormatPrompt`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/prompt/contract.go#L96), [`TokenIDs`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/prompt/contract.go#L145) |
| [`contract_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/prompt/contract_test.go) | Tests verifying contract prompt formatting, label registries, and tokenizer token IDs. | `TestContractFormatting`, `TestLabels`, `TestContractTokenIDs_Mock`, `TestContractTokenIDs_RealModel` |

