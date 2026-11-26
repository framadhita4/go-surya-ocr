# Document Domain Package (`pkg/ocr/document`)

The `document` package defines the core domain model representing structured documents, pages, semantic content blocks, bounding boxes, and tables produced by the OCR engine.

---

## Domain Entity Model

```
Document
 └── Page (Width, Height, PageNumber)
      ├── Block (BBox, Label, Text, Order)
      │    └── Table (Rows, Columns, Cells)
      └── Polygon / Point (Polygonal region coordinates)
```

---

## File Breakdown

| File | Purpose | Key Symbols / APIs |
| :--- | :--- | :--- |
| [`types.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/document/types.go) | Data structures for `Document`, `Page`, `Block`, `Table`, `TableCell`, and `Point`. | [`Document`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/document/types.go#L6), [`Page`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/document/types.go#L16), [`Block`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/document/types.go#L30), [`Table`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/document/types.go#L44), [`TableCell`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/document/types.go#L53) |
| [`bbox.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/document/bbox.go) | 2D axis-aligned bounding box math: coordinate normalization ($0-1000 \leftrightarrow \text{pixels}$), intersection, IoU, and containment. | [`BBox`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/document/bbox.go#L11), [`NewBBox`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/document/bbox.go#L19), [`Normalize`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/document/bbox.go#L46), [`Denormalize`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/document/bbox.go#L57), [`IntersectionOverUnion`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/document/bbox.go#L86), [`Contains`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/document/bbox.go#L97) |
| [`types_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/document/types_test.go) | Unit tests verifying JSON serialization and deserialization of documents and blocks. | `TestDocumentJSONSerialization` |
| [`bbox_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/ocr/document/bbox_test.go) | Unit tests verifying bounding box normalization, IoU calculations, and geometric containment. | `TestCoordinateNormalization`, `TestIntersectionAndIoU`, `TestContainment` |

