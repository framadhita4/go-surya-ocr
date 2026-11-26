# Vision Model Package (`pkg/model/vision`)

The `vision` package implements the multimodal vision pipeline of Surya 2: image preprocessing, the SigLIP Vision Transformer (ViT) tower, and the multimodal projector (`mmproj`).

---

## Vision Architecture Pipeline

```
Raw Image (PNG/JPEG)
       │
       ▼
[PreprocessImage] ──► Aspect-ratio resizing, RGB normalization, patch extraction
       │
       ▼
 [VisionTower]   ──► Patch Linear Projection + Position Embeddings
       │              24x ViT Blocks (LayerNorm + Multi-Head Self-Attention + MLP)
       ▼
 [SpatialMerge]  ──► 2x2 spatial patch token reduction
       │
       ▼
 [Projector]     ──► 2-layer MLP projection into language model embedding dimension
       │
       ▼
Visual Tokens: [TotalVisualTokens, LLMEmbeddingDim] ──► Wrapped into <|vision_start|>...<|vision_end|>
```

---

## File Breakdown

| File                                                                                                                         | Purpose                                                                                              | Key Symbols / APIs                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| :--------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`model.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/model.go)                     | Complete `VisionTower` lifecycle, image encoding, visual token generation, and weight loading.       | [`VisionTower`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/model.go#L22), [`NewVisionTower`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/model.go#L182), [`EncodeImage`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/model.go#L334), [`ConstructPromptVisualTokens`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/model.go#L350) |
| [`preprocess.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/preprocess.go)           | Bilinear/Bicubic image resizing, RGB mean/std normalization, and patch grid slicing.                 | [`PreprocessImage`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/preprocess.go#L297), [`SlicePatches`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/preprocess.go#L382), [`ResizeImageBicubic`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/preprocess.go#L81)                                                                                                           |
| [`vit.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/vit.go)                         | Single ViT block execution (LayerNorm, Multi-Head Self-Attention, GELU Feed-Forward Network).        | [`ForwardViTBlock`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/vit.go#L89), [`ViTScratch`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/vit.go#L11), [`NewViTScratch`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/vit.go#L23)                                                                                                                                         |
| [`projector.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/projector.go)             | 2x2 spatial patch merger (`SpatialMerge`) and 2-layer MLP multimodal projector (`ForwardProjector`). | [`SpatialMerge`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/projector.go#L50), [`ForwardProjector`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/projector.go#L113), [`ProjectorScratch`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/projector.go#L11)                                                                                                                |
| [`types.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/types.go)                     | Hyperparameters (`VisionConfig`), weights tables, and scratch buffer definitions.                    | [`VisionConfig`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/types.go#L10), [`DefaultVisionConfig`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/types.go#L32), [`VisionTowerWeights`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/types.go#L104), [`ViTBlockWeights`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/types.go#L84)  |
| [`preprocess_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/preprocess_test.go) | Tests for bilinear and bicubic image resampling and patch tensor generation.                         | `TestResizeBilinearAndBicubic`, `TestPreprocessImageAndSlicePatches`                                                                                                                                                                                                                                                                                                                                                                                                                     |
| [`vit_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/vit_test.go)               | Tests for spatial merging and single ViT transformer block forward pass.                             | `TestSpatialMerge`, `TestForwardViTBlock_Synthetic`                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| [`model_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/model_test.go)           | Integration test verifying Vision Tower weight loading and execution from `surya-2-mmproj.gguf`.     | `TestRealModelVisionTower`                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
