# Model Layer (`pkg/model`)

The `model` layer encapsulates all neural network architectures and tokenization logic for Surya 2 OCR.

---

## Architecture Overview

```
pkg/model/
├── vision/     - SigLIP Vision Transformer (ViT) & Multimodal Projector (mmproj)
├── decoder/    - Qwen3.5-VL hybrid SSM/Full Attention autoregressive decoder
└── tokenizer/  - Byte-Pair Encoding (BPE) tokenizer and prompt text encoder
```

### Module Responsibilities

1. **[`vision`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/vision/README.md):** Encodes input document images into high-dimensional visual patch tokens using a SigLIP Vision Transformer and 2-layer MLP projector.
2. **[`decoder`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/README.md):** Processes visual and prompt tokens to generate structured OCR text autoregressively using a hybrid architecture of Gated DeltaNet linear state-space layers and full attention layers.
3. **[`tokenizer`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/tokenizer/README.md):** Converts prompt text into token IDs and decodes generated output token IDs back into readable strings.

