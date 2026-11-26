package prompt_test

import (
	"image"
	"image/color"
	"os"
	"strings"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/format/gguf"
	"github.com/framadhita/go-surya-ocr/pkg/model/decoder"
	"github.com/framadhita/go-surya-ocr/pkg/model/tokenizer"
	"github.com/framadhita/go-surya-ocr/pkg/model/vision"
	"github.com/framadhita/go-surya-ocr/pkg/ocr/document"
	"github.com/framadhita/go-surya-ocr/pkg/ocr/prompt"
)

func TestContractFormatting(t *testing.T) {
	tests := []struct {
		name     string
		contract *prompt.Contract
		contains []string
	}{
		{
			name:     "HighAccuracyBBox",
			contract: prompt.NewHighAccuracyBBoxContract(),
			contains: []string{
				"<|im_start|>user\n",
				"<|vision_start|><|image_pad|><|vision_end|>",
				"OCR this image to HTML. Each block is a div with data-label and data-bbox (x0 y0 x1 y1, normalized 0-1000).",
				"<|im_end|>\n",
				"<|im_start|>assistant\n",
			},
		},
		{
			name:     "BlockOCR",
			contract: prompt.NewBlockOCRContract(),
			contains: []string{
				"<|im_start|>user\n",
				"<|vision_start|><|image_pad|><|vision_end|>",
				"OCR this block image to HTML.",
				"<|im_end|>\n<|im_start|>assistant\n",
			},
		},
		{
			name:     "Layout",
			contract: prompt.NewLayoutContract(),
			contains: []string{
				"<|im_start|>user\n",
				"<|vision_start|><|image_pad|><|vision_end|>",
				"OCR this image to HTML, arranged as layout blocks.",
				"<|im_end|>\n<|im_start|>assistant\n",
			},
		},
		{
			name:     "Table",
			contract: prompt.NewTableContract(),
			contains: []string{
				"<|im_start|>user\n",
				"<|vision_start|><|image_pad|><|vision_end|>",
				"OCR this table image to HTML.",
				"<|im_end|>\n<|im_start|>assistant\n",
			},
		},
		{
			name:     "TableStructure",
			contract: prompt.NewTableStructureContract(),
			contains: []string{
				"<|im_start|>user\n",
				"<|vision_start|><|image_pad|><|vision_end|>",
				"Extract the table in this image to HTML format with rows and columns.",
				"<|im_end|>\n<|im_start|>assistant\n",
			},
		},
		{
			name:     "RawOCR",
			contract: prompt.NewRawOCRContract(),
			contains: []string{
				"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n",
			},
		},
		{
			name:     "CustomInstruction",
			contract: prompt.NewCustomContract("Extract only header items."),
			contains: []string{
				"<|im_start|>user\n",
				"<|vision_start|><|image_pad|><|vision_end|>",
				"Extract only header items.",
				"<|im_end|>\n<|im_start|>assistant\n",
			},
		},
		{
			name: "WithOptions",
			contract: prompt.NewBlockOCRContract(
				prompt.WithSystemPrompt("You are a specialized OCR engine."),
				prompt.WithLanguage("fr"),
				prompt.WithBBoxHint(document.NewBBox(100, 200, 300, 400)),
				prompt.WithImageCount(2),
			),
			contains: []string{
				"<|im_start|>system\nYou are a specialized OCR engine.<|im_end|>\n",
				"<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|image_pad|><|vision_end|>",
				"OCR this block image to HTML.",
				"Target bbox: [x0=100, y0=200, x1=300, y1=400].",
				"Language: fr.",
				"<|im_end|>\n<|im_start|>assistant\n",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			formatted := tc.contract.FormatPrompt()
			for _, exp := range tc.contains {
				if !strings.Contains(formatted, exp) {
					t.Errorf("contract %s missing expected substring:\nExpected: %q\nGot:\n%s",
						tc.name, exp, formatted)
				}
			}
		})
	}
}

func TestLabels(t *testing.T) {
	if len(prompt.AllLabels) != 19 {
		t.Errorf("expected 19 labels, got %d", len(prompt.AllLabels))
	}

	for _, label := range prompt.AllLabels {
		if !prompt.IsValidLabel(label) {
			t.Errorf("expected label %q to be valid", label)
		}
	}

	invalidLabels := []string{"", "Unknown", "invalid", "paragraph", "HEADING"}
	for _, l := range invalidLabels {
		if prompt.IsValidLabel(l) {
			t.Errorf("expected label %q to be invalid", l)
		}
	}
}

type mockTokenizer struct {
	lastText string
}

func (m *mockTokenizer) Encode(text string) ([]int, error) {
	m.lastText = text
	return []int{1, 9, 11, 10, 2}, nil
}

func TestContractTokenIDs_Mock(t *testing.T) {
	c := prompt.NewHighAccuracyBBoxContract()
	mock := &mockTokenizer{}

	tokens, err := c.TokenIDs(mock)
	if err != nil {
		t.Fatalf("TokenIDs failed: %v", err)
	}

	if len(tokens) != 5 {
		t.Errorf("expected 5 tokens, got %d", len(tokens))
	}

	if !strings.Contains(mock.lastText, prompt.HighAccuracyBBoxPrompt) {
		t.Errorf("tokenizer did not receive expected prompt text")
	}

	// Test nil tokenizer error
	if _, err := c.TokenIDs(nil); err == nil {
		t.Errorf("expected error when nil tokenizer passed")
	}
}

func findPromptModel(name string) string {
	candidates := []string{
		"../../../models/" + name,
		"../../models/" + name,
		"models/" + name,
	}
	for _, c := range candidates {
		if _, err := os.Stat(c); err == nil {
			return c
		}
	}
	return ""
}

func TestContractTokenIDs_RealModel(t *testing.T) {
	modelPath := findPromptModel("surya-2.gguf")
	if modelPath == "" {
		t.Skip("skipping real model test: surya-2.gguf not found")
	}

	gf, err := gguf.OpenFile(modelPath)
	if err != nil {
		t.Fatalf("failed to open GGUF: %v", err)
	}
	defer gf.Close()

	tok, err := tokenizer.NewFromGGUF(gf)
	if err != nil {
		t.Fatalf("failed to load tokenizer: %v", err)
	}

	contracts := []*prompt.Contract{
		prompt.NewHighAccuracyBBoxContract(),
		prompt.NewBlockOCRContract(),
		prompt.NewLayoutContract(),
		prompt.NewTableContract(),
		prompt.NewTableStructureContract(),
		prompt.NewRawOCRContract(),
	}

	for _, c := range contracts {
		t.Run(string(c.Task), func(t *testing.T) {
			ids, err := c.TokenIDs(tok)
			if err != nil {
				t.Fatalf("TokenIDs failed: %v", err)
			}
			if len(ids) == 0 {
				t.Fatalf("empty token IDs generated")
			}

			// First token must be <|im_start|> (ID 1)
			if ids[0] != 1 {
				t.Errorf("expected first token to be 1 (<|im_start|>), got %d", ids[0])
			}

			// Verify image pad token is present (ID 11)
			foundImagePad := false
			for _, id := range ids {
				if id == 11 {
					foundImagePad = true
					break
				}
			}
			if !foundImagePad {
				t.Errorf("expected prompt to contain image pad token ID 11")
			}

			// Roundtrip decode to verify structure
			decoded, err := tok.Decode(ids)
			if err != nil {
				t.Fatalf("Decode failed: %v", err)
			}
			if !strings.Contains(decoded, "<|vision_start|><|image_pad|><|vision_end|>") {
				t.Errorf("decoded prompt missing vision tokens: %s", decoded)
			}
		})
	}
}

func TestIntegration_PromptContractWithDecoder(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping integration test in short mode")
	}

	decoderPath := findPromptModel("surya-2.gguf")
	mmprojPath := findPromptModel("surya-2-mmproj.gguf")

	if decoderPath == "" {
		t.Skip("decoder model not found: surya-2.gguf")
	}
	if mmprojPath == "" {
		t.Skip("vision model not found: surya-2-mmproj.gguf")
	}

	// 1. Encode a synthetic image with Vision Tower
	mmGf, err := gguf.OpenFile(mmprojPath)
	if err != nil {
		t.Fatalf("failed to open vision GGUF: %v", err)
	}
	defer mmGf.Close()

	visModel, err := vision.LoadVisionModel(mmGf)
	if err != nil {
		t.Fatalf("failed to load vision model: %v", err)
	}

	img := image.NewRGBA(image.Rect(0, 0, 336, 336))
	for y := 0; y < 336; y++ {
		for x := 0; x < 336; x++ {
			img.Set(x, y, color.RGBA{R: 255, G: 255, B: 255, A: 255})
		}
	}

	visTokens, err := visModel.EncodeImage(img)
	if err != nil {
		t.Fatalf("EncodeImage failed: %v", err)
	}

	// Slice to 4 tokens for fast CPU execution
	smallVisTokens, err := visTokens.Slice(0, 4)
	if err != nil {
		t.Fatalf("slice failed: %v", err)
	}

	// 2. Load Decoder & Tokenizer
	gf, err := gguf.OpenFile(decoderPath)
	if err != nil {
		t.Fatalf("failed to open decoder GGUF: %v", err)
	}
	defer gf.Close()

	tok, err := tokenizer.NewFromGGUF(gf)
	if err != nil {
		t.Fatalf("failed to load tokenizer: %v", err)
	}

	dec, err := decoder.LoadDecoder(gf)
	if err != nil {
		t.Fatalf("failed to load decoder: %v", err)
	}

	// 3. Build HighAccuracyBBox prompt contract
	c := prompt.NewHighAccuracyBBoxContract()
	promptTokenIDs, err := c.TokenIDs(tok)
	if err != nil {
		t.Fatalf("TokenIDs failed: %v", err)
	}

	t.Logf("HighAccuracyBBox prompt encoded into %d tokens", len(promptTokenIDs))

	// 4. Run Prefill
	imagePadID := tok.SpecialTokens().ImagePad
	lastLogits, err := dec.Prefill(promptTokenIDs, smallVisTokens, imagePadID)
	if err != nil {
		t.Fatalf("Prefill failed: %v", err)
	}

	// 5. Decode 2 tokens
	genTokens, err := dec.Decode(lastLogits, 2, []int{0, 2})
	if err != nil {
		t.Fatalf("Decode failed: %v", err)
	}

	decodedText, err := tok.Decode(genTokens)
	if err != nil {
		t.Fatalf("failed to decode generated tokens: %v", err)
	}

	t.Logf("Generated tokens: %v, text: %q", genTokens, decodedText)
	if len(genTokens) != 2 {
		t.Errorf("expected 2 generated tokens, got %d", len(genTokens))
	}
}
