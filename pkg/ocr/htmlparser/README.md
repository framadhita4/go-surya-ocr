# HTML Parser Package (`pkg/ocr/htmlparser`)

The `htmlparser` package parses the structured HTML emitted by Surya 2 during inference, reconstructing hierarchical documents, scaled pixel bounding boxes, table structures, and extracted LaTeX mathematical equations.

---

## Output Parsing Pipeline

```
Raw Model Output Stream:
<div data-label="Title" data-bbox="50 100 450 150">Document Title</div>
<div data-label="Formula" data-bbox="50 180 300 230"><math>E = mc^2</math></div>
<table>...</table>
       │
       ▼
[StreamingParser] ──► Tokenizes HTML tags, attributes, and text nodes on-the-fly
       │
       ├─► [ParseBBox]        ──► Parses "50 100 450 150" into normalized 0-1000 BBox
       ├─► [ScaleBBox]        ──► Denormalizes BBox into pixel coordinates [x0, y0, x1, y1]
       ├─► [ParseBlockLabel]  ──► Normalizes label names (Title, Section-Header, Formula, Table)
       ├─► [ExtractLaTeXMath] ──► Decodes XML entities and extracts LaTeX equation strings
       └─► [ParseHTMLTable]   ──► Reconstructs 2D table grid, colspans, rowspans, and cell bboxes
       │
       ▼
Structured Document & Page Objects (`pkg/ocr/document`)
```

---

## File Breakdown

| File | Purpose | Key Symbols / APIs |
| :--- | :--- | :--- |
| [`parser.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/parser.go) | Streaming HTML tokenizer and document builder recovering structured pages from text chunks. | [`ParseDocument`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/parser.go#L18), [`ParsePage`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/parser.go#L29), [`StreamingParser`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/parser.go#L62), [`Feed`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/parser.go#L84), [`Flush`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/parser.go#L173) |
| [`bbox.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/bbox.go) | Parser for `data-bbox` attribute strings and coordinate scaling to image pixel space. | [`ParseBBox`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/bbox.go#L15), [`ScaleBBox`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/bbox.go#L62) |
| [`label.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/label.go) | Canonicalization and mapping of `data-label` attribute values to document block categories. | [`ParseBlockLabel`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/label.go#L12) |
| [`math.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/math.go) | LaTeX mathematical formula extraction and XML/HTML entity unescaping. | [`ExtractLaTeXMath`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/math.go#L17), [`UnescapeLaTeX`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/math.go#L44) |
| [`table.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/table.go) | Table structure parser extracting rows, columns, headers, multi-cell spans (`colspan`, `rowspan`), and cell coordinates. | [`ParseHTMLTable`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/table.go#L14) |
| [`parser_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/parser_test.go) | Tests for streaming token-by-token HTML parsing, full-page reconstruction, and truncated recovery. | `TestParsePage_Surya2FullPage`, `TestStreamingParser_TokenByToken`, `TestStreamingParser_TruncatedOutputRecovery` |
| [`bbox_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/bbox_test.go) | Tests validating coordinate parsing (space/comma/bracket separated) and scaling. | `TestParseBBox`, `TestScaleBBox` |
| [`label_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/label_test.go) | Tests validating layout classification label mapping. | `TestParseBlockLabel` |
| [`math_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/math_test.go) | Tests verifying LaTeX formula extraction and HTML entity translation. | `TestExtractLaTeXMath`, `TestUnescapeLaTeX` |
| [`table_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/htmlparser/table_test.go) | Tests for HTML table parsing with colspan, rowspan, and cell bounding box attributes. | `TestParseHTMLTable_Simple`, `TestParseHTMLTable_ColSpanAndRowSpan`, `TestParseHTMLTable_WithBBoxes` |

