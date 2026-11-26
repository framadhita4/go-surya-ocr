# Decoder Model Package (`pkg/model/decoder`)

The `decoder` package implements the Qwen3.5-VL hybrid language model decoder (~650M parameters) powering Surya 2 OCR.

---

## Hybrid Architecture

Qwen3.5-VL uses a **hybrid architecture** combining linear recurrence layers with full attention layers to achieve both linear context scaling and high retrieval capacity:

1. **Linear Attention (Gated DeltaNet / SSM):**
   * Evaluated on layers where `layer_idx % 4 != 3`.
   * Implements a state recurrence update: maintains an inner state matrix without expanding quadratic memory.
2. **Full Multi-Head Attention:**
   * Evaluated periodically on layers where `(layer_idx + 1) % full_attention_interval == 0` (every 4th layer).
   * Incorporates 3D Multimodal RoPE (`MROPE`) and reuses pre-allocated Key-Value cache entries.
3. **Feed-Forward Networks (SwiGLU):**
   * Standard SwiGLU projection: $y = W_{down}(\text{SiLU}(W_{gate}x) \cdot W_{up}x)$.

---

## File Breakdown

| File | Purpose | Key Symbols / APIs |
| :--- | :--- | :--- |
| [`model.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/model.go) | Main `Qwen35Decoder` inference engine, prompt prefill, token-by-token generation loop, and weights loader. | [`Qwen35Decoder`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/model.go#L16), [`NewQwen35Decoder`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/model.go#L37), [`Prefill`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/model.go#L276), [`DecodeToken`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/model.go#L341) |
| [`layer.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/layer.go) | Routing dispatcher selecting between Gated DeltaNet and Full Attention layers based on layer index. | [`ForwardDecoderLayer`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/layer.go#L12) |
| [`deltanet.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/deltanet.go) | Gated DeltaNet linear state-space attention step execution and recurrent state update. | [`StepGatedDeltaNet`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/deltanet.go#L41) |
| [`attention.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/attention.go) | Full multi-head attention step execution with MROPE rotation and KV-cache persistence. | [`StepFullAttention`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/attention.go#L18) |
| [`ffn.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/ffn.go) | SwiGLU feed-forward network evaluation with in-place activation buffers. | [`StepSwiGLU`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/ffn.go#L16) |
| [`state.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/state.go) | Recurrent inference state holding 1D/2D convolution states, SSM states, and the attention KV-cache. | [`DecoderState`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/state.go#L44), [`NewDecoderState`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/state.go#L53), [`SSMState`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/state.go#L10) |
| [`types.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/types.go) | Decoder configuration options, layer weights models, and tensor definitions. | [`DecoderConfig`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/types.go#L11), [`DefaultDecoderConfig`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/types.go#L37), [`DecoderWeights`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/types.go#L164), [`SSMLayerWeights`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/types.go#L132) |
| [`model_test.go`](file:///home/framadhita/Documents/Projects/personal/go-surya-ocr/pkg/model/decoder/model_test.go) | Unit tests verifying SwiGLU, DeltaNet, Full Attention, layer routing, and real weights forward pass. | `TestSwiGLU_Synthetic`, `TestGatedDeltaNet_Synthetic`, `TestFullAttention_Synthetic`, `TestRealModelDecoder` |

