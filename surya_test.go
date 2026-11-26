package surya

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"image"
	"image/color"
	"image/png"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/framadhita/go-surya-ocr/pkg/ocr/document"
)

func createTestImage(w, h int) image.Image {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.Set(x, y, color.RGBA{R: uint8(x % 256), G: uint8(y % 256), B: 128, A: 255})
		}
	}
	return img
}

func TestLoad_MissingPaths(t *testing.T) {
	_, err := Load(Config{
		ModelPath:  "",
		MMProjPath: "models/surya-2-mmproj.gguf",
	})
	if !errors.Is(err, ErrMissingModelPath) {
		t.Errorf("expected ErrMissingModelPath, got %v", err)
	}

	_, err = Load(Config{
		ModelPath:  "models/surya-2.gguf",
		MMProjPath: "",
	})
	if !errors.Is(err, ErrMissingMMProjPath) {
		t.Errorf("expected ErrMissingMMProjPath, got %v", err)
	}
}

func TestOptions(t *testing.T) {
	opts := defaultOptions()
	if opts.Task != TaskFullPage {
		t.Errorf("expected default TaskFullPage, got %s", opts.Task)
	}
	if opts.MaxTokens != 512 {
		t.Errorf("expected default MaxTokens=512, got %d", opts.MaxTokens)
	}
	if opts.RepetitionPenalty != 1.15 {
		t.Errorf("expected default RepetitionPenalty=1.15, got %f", opts.RepetitionPenalty)
	}

	streamCalled := false
	progressCalled := false

	modOpts := defaultOptions()
	WithTask(TaskTable)(&modOpts)
	WithMaxTokens(128)(&modOpts)
	WithRepetitionPenalty(1.2)(&modOpts)
	WithStream(func(token string) bool {
		streamCalled = true
		return true
	})(&modOpts)
	WithProgress(func(current, total int) {
		progressCalled = true
	})(&modOpts)

	if modOpts.Task != TaskTable {
		t.Errorf("expected TaskTable, got %s", modOpts.Task)
	}
	if modOpts.MaxTokens != 128 {
		t.Errorf("expected MaxTokens=128, got %d", modOpts.MaxTokens)
	}
	if modOpts.RepetitionPenalty != 1.2 {
		t.Errorf("expected RepetitionPenalty=1.2, got %f", modOpts.RepetitionPenalty)
	}
	if modOpts.Stream != nil {
		modOpts.Stream("test")
		if !streamCalled {
			t.Errorf("expected stream callback to be called")
		}
	}
	if modOpts.Progress != nil {
		modOpts.Progress(1, 10)
		if !progressCalled {
			t.Errorf("expected progress callback to be called")
		}
	}
}

func TestResult_JSON(t *testing.T) {
	res := &Result{
		Text:    "Hello World",
		RawHTML: "<p>Hello World</p>",
		Blocks: []document.Block{
			{
				Label: "text",
				Text:  "Hello World",
				BBox:  document.BBox{XMin: 10, YMin: 20, XMax: 100, YMax: 50},
			},
		},
		ImageWidth:  800,
		ImageHeight: 600,
		TokenCount:  5,
		Duration:    100 * time.Millisecond,
	}

	if res.String() != "Hello World" {
		t.Errorf("unexpected String() result: %s", res.String())
	}
	if res.HTML() != "<p>Hello World</p>" {
		t.Errorf("unexpected HTML() result: %s", res.HTML())
	}

	data, err := res.JSON()
	if err != nil {
		t.Fatalf("JSON() failed: %v", err)
	}

	var parsed map[string]interface{}
	if err := json.Unmarshal(data, &parsed); err != nil {
		t.Fatalf("json.Unmarshal failed: %v", err)
	}
	if parsed["text"] != "Hello World" {
		t.Errorf("expected parsed text 'Hello World', got %v", parsed["text"])
	}
	if parsed["image_width"] != float64(800) {
		t.Errorf("expected image_width 800, got %v", parsed["image_width"])
	}

	pretty, err := res.JSONIndent()
	if err != nil {
		t.Fatalf("JSONIndent() failed: %v", err)
	}
	if len(pretty) <= len(data) {
		t.Errorf("expected pretty JSON to have indentations/newlines")
	}
}

func TestLoad_MissingModel(t *testing.T) {
	_, err := Load(Config{
		ModelPath:  "nonexistent/decoder.gguf",
		MMProjPath: "nonexistent/mmproj.gguf",
	})
	if err == nil {
		t.Fatalf("expected error for nonexistent model files, got nil")
	}
	if !errors.Is(err, ErrModelNotFound) {
		t.Errorf("expected ErrModelNotFound, got %v", err)
	}
}

func TestRecognize_NilImage(t *testing.T) {
	eng := &Engine{}
	_, err := eng.Recognize(nil)
	if !errors.Is(err, ErrInvalidImage) {
		t.Errorf("expected ErrInvalidImage, got %v", err)
	}
}

func TestRecognize_ClosedEngine(t *testing.T) {
	eng := &Engine{isClosed: true}
	img := createTestImage(100, 100)
	_, err := eng.Recognize(img)
	if !errors.Is(err, ErrEngineClosed) {
		t.Errorf("expected ErrEngineClosed, got %v", err)
	}
}

func TestRecognizeReader_InvalidImage(t *testing.T) {
	eng := &Engine{}
	_, err := eng.RecognizeReader(nil)
	if !errors.Is(err, ErrInvalidImage) {
		t.Errorf("expected ErrInvalidImage for nil reader, got %v", err)
	}

	invalidBuf := bytes.NewReader([]byte("not an image"))
	_, err = eng.RecognizeReader(invalidBuf)
	if !errors.Is(err, ErrInvalidImage) {
		t.Errorf("expected ErrInvalidImage for corrupt reader, got %v", err)
	}
}

func TestRecognizeBytes_InvalidData(t *testing.T) {
	eng := &Engine{}
	_, err := eng.RecognizeBytes([]byte("corrupted data"))
	if !errors.Is(err, ErrInvalidImage) {
		t.Errorf("expected ErrInvalidImage for corrupt bytes, got %v", err)
	}
}

func TestRecognizeContext_Cancelled(t *testing.T) {
	eng := &Engine{}
	img := createTestImage(100, 100)

	ctx, cancel := context.WithCancel(context.Background())
	cancel() // cancel immediately

	_, err := eng.RecognizeContext(ctx, img)
	if !errors.Is(err, context.Canceled) {
		t.Errorf("expected context.Canceled, got %v", err)
	}
}

func TestEngineClose_Idempotent(t *testing.T) {
	eng := &Engine{}
	if err := eng.Close(); err != nil {
		t.Errorf("Close failed: %v", err)
	}
	if err := eng.Close(); err != nil {
		t.Errorf("second Close failed: %v", err)
	}
	if !eng.isClosed {
		t.Errorf("expected isClosed=true")
	}
}

func TestEngine_ConcurrencyLocking(t *testing.T) {
	eng := &Engine{}
	var wg sync.WaitGroup
	ctx, cancel := context.WithCancel(context.Background())
	cancel() // instantly canceled to test concurrency without real weights

	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			img := createTestImage(10, 10)
			_, _ = eng.RecognizeContext(ctx, img)
		}()
	}
	wg.Wait()
}

func TestLiveModel_IfAvailable(t *testing.T) {
	modelPath := "models/surya-2-q4_0.gguf"
	if _, err := os.Stat(modelPath); os.IsNotExist(err) {
		modelPath = "models/surya-2.gguf"
	}
	mmprojPath := "models/surya-2-mmproj.gguf"

	if _, err := os.Stat(modelPath); os.IsNotExist(err) {
		t.Skipf("skipping live test: %s not found", modelPath)
	}
	if _, err := os.Stat(mmprojPath); os.IsNotExist(err) {
		t.Skipf("skipping live test: %s not found", mmprojPath)
	}

	t.Logf("Loading live model: %s, %s", modelPath, mmprojPath)
	eng, err := Load(Config{
		ModelPath:  modelPath,
		MMProjPath: mmprojPath,
	})
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	defer eng.Close()

	// Create a synthetic test image with text-like pattern
	img := createTestImage(128, 128)
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("png encode failed: %v", err)
	}

	// Test RecognizeBytes with small max tokens for quick smoke verification
	res, err := eng.RecognizeBytes(buf.Bytes(), WithMaxTokens(8))
	if err != nil {
		t.Fatalf("RecognizeBytes failed: %v", err)
	}

	if res == nil {
		t.Fatalf("expected non-nil result")
	}
	t.Logf("Live OCR result generated %d tokens in %v", res.TokenCount, res.Duration)
}
