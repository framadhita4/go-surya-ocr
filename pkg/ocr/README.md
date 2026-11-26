# OCR & Document Intelligence Layer (`pkg/ocr`)

The `ocr` layer contains the domain entities, prompt contracts, and structured HTML parsers that translate raw multimodal language model outputs into clean, structured document representations.

---

## Subpackages Overview

```
pkg/ocr/
├── document/    - Core domain types (Document, Page, Block, Table, BBox) and coordinate math
├── prompt/      - Surya 2 task prompt templates (Full-page, Block, Table, Layout) and contract builders
└── htmlparser/  - Streaming HTML tokenizer, bounding box scaler, LaTeX math, and table extractor
```

### Module Responsibilities

1. **[`document`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/document/README.md):** Defines standard document representations, pages, bounding box normalization, and spatial containment/IoU helpers.
2. **[`prompt`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/prompt/README.md):** Formats inference instructions according to Surya 2 contracts for full-page OCR, block recognition, table extraction, and layout analysis.
3. **[`htmlparser`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/README.md):** Reconstructs hierarchical document blocks, denormalizes bounding boxes to image pixel space, extracts LaTeX math equations, and parses HTML table grids.

