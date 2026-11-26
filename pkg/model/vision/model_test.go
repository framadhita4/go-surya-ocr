package vision_test

import (
	"image"
	"image/color"
	"math"
	"os"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/format/gguf"
	"github.com/framadhita/go-surya-ocr/pkg/model/vision"
)

func TestRealModelVisionTower(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping real model test in short mode")
	}

	modelPath := "../../../models/surya-2-mmproj.gguf"
	if _, err := os.Stat(modelPath); err != nil {
		t.Skip("skipping real model test: surya-2-mmproj.gguf not found")
	}

	gf, err := gguf.OpenFile(modelPath)
	if err != nil {
		t.Fatalf("failed to open %s: %v", modelPath, err)
	}
	defer gf.Close()

	vt, err := vision.LoadVisionModel(gf)
	if err != nil {
		t.Fatalf("LoadVisionModel failed: %v", err)
	}

	// Verify configuration
	if vt.Config.ImageSize != 768 {
		t.Errorf("expected ImageSize 768, got %d", vt.Config.ImageSize)
	}
	if vt.Config.PatchSize != 16 {
		t.Errorf("expected PatchSize 16, got %d", vt.Config.PatchSize)
	}
	if vt.Config.EmbeddingLength != 768 {
		t.Errorf("expected EmbeddingLength 768, got %d", vt.Config.EmbeddingLength)
	}
	if vt.Config.BlockCount != 12 {
		t.Errorf("expected BlockCount 12, got %d", vt.Config.BlockCount)
	}
	if vt.Config.TotalVisualTokens() != 576 {
		t.Errorf("expected 576 visual tokens, got %d", vt.Config.TotalVisualTokens())
	}
	if vt.Config.ProjectionDim != 1024 {
		t.Errorf("expected ProjectionDim 1024, got %d", vt.Config.ProjectionDim)
	}

	// Create a test synthetic document image: 768x768 white background with some black lines
	img := image.NewRGBA(image.Rect(0, 0, 768, 768))
	for y := 0; y < 768; y++ {
		for x := 0; x < 768; x++ {
			if y > 100 && y < 120 && x > 50 && x < 700 {
				img.SetRGBA(x, y, color.RGBA{R: 0, G: 0, B: 0, A: 255})
			} else {
				img.SetRGBA(x, y, color.RGBA{R: 255, G: 255, B: 255, A: 255})
			}
		}
	}

	// Execute end-to-end vision tower forward pass: Image -> [576, 1024]
	visualTokens, err := vt.EncodeImage(img)
	if err != nil {
		t.Fatalf("EncodeImage failed: %v", err)
	}

	// Validate shape
	if len(visualTokens.Shape) != 2 || visualTokens.Shape[0] != 576 || visualTokens.Shape[1] != 1024 {
		t.Fatalf("expected visual tokens shape [576, 1024], got %v", visualTokens.Shape)
	}

	// Validate numerical integrity
	tokData, err := visualTokens.Float32Data()
	if err != nil {
		t.Fatalf("failed to read visual tokens: %v", err)
	}

	hasNonZero := false
	for i, val := range tokData {
		if math.IsNaN(float64(val)) {
			t.Fatalf("NaN encountered in visual token at element %d", i)
		}
		if math.IsInf(float64(val), 0) {
			t.Fatalf("Inf encountered in visual token at element %d", i)
		}
		if val != 0 {
			hasNonZero = true
		}
	}

	if !hasNonZero {
		t.Errorf("all visual tokens were suspiciously zero")
	}

	// Test ConstructPromptVisualTokens
	prompt, err := vt.ConstructPromptVisualTokens(visualTokens)
	if err != nil {
		t.Fatalf("ConstructPromptVisualTokens failed: %v", err)
	}
	if prompt.TokenCount != 576 {
		t.Errorf("expected 576 tokens, got %d", prompt.TokenCount)
	}
	if prompt.StartToken != "<|vision_start|>" || prompt.EndToken != "<|vision_end|>" {
		t.Errorf("unexpected special tokens: %s, %s", prompt.StartToken, prompt.EndToken)
	}
}
