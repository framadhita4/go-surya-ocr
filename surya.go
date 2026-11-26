package surya

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/framadhita/go-surya-ocr/pkg/format/gguf"
	"github.com/framadhita/go-surya-ocr/pkg/model/decoder"
	"github.com/framadhita/go-surya-ocr/pkg/model/tokenizer"
	"github.com/framadhita/go-surya-ocr/pkg/model/vision"
	"github.com/framadhita/go-surya-ocr/pkg/ocr/document"
	"github.com/framadhita/go-surya-ocr/pkg/ocr/htmlparser"
	"github.com/framadhita/go-surya-ocr/pkg/ocr/prompt"
)

// Engine is the thread-safe, reusable Surya OCR inference engine.
// It loads model weights, tokenizer, vision tower, and decoder once, and can be
// safely shared across multiple concurrent HTTP handlers, controllers, or services.
type Engine struct {
	mu       sync.Mutex
	decGf    *gguf.File
	mmGf     *gguf.File
	tok      *tokenizer.Tokenizer
	dec      *decoder.Qwen35Decoder
	vis      *vision.VisionTower
	isClosed bool
}

// Load loads and initializes the Surya OCR engine using the provided configuration.
// Both ModelPath and MMProjPath must be specified explicitly in Config.
func Load(cfg Config) (*Engine, error) {
	if cfg.ModelPath == "" {
		return nil, ErrMissingModelPath
	}
	if cfg.MMProjPath == "" {
		return nil, ErrMissingMMProjPath
	}
	if cfg.MaxSeqLen <= 0 {
		cfg.MaxSeqLen = 4096
	}

	if _, err := os.Stat(cfg.ModelPath); os.IsNotExist(err) {
		return nil, fmt.Errorf("%w: decoder model at %q", ErrModelNotFound, cfg.ModelPath)
	}
	if _, err := os.Stat(cfg.MMProjPath); os.IsNotExist(err) {
		return nil, fmt.Errorf("%w: vision model at %q", ErrModelNotFound, cfg.MMProjPath)
	}

	decGf, err := gguf.OpenFile(cfg.ModelPath)
	if err != nil {
		return nil, fmt.Errorf("surya: failed to open decoder GGUF: %w", err)
	}

	mmGf, err := gguf.OpenFile(cfg.MMProjPath)
	if err != nil {
		decGf.Close()
		return nil, fmt.Errorf("surya: failed to open mmproj GGUF: %w", err)
	}

	tok, err := tokenizer.NewFromGGUF(decGf)
	if err != nil {
		decGf.Close()
		mmGf.Close()
		return nil, fmt.Errorf("surya: failed to initialize tokenizer: %w", err)
	}

	dec, err := decoder.LoadDecoder(decGf)
	if err != nil {
		decGf.Close()
		mmGf.Close()
		return nil, fmt.Errorf("surya: failed to initialize decoder: %w", err)
	}

	vis, err := vision.LoadVisionModel(mmGf)
	if err != nil {
		dec.State.Close()
		decGf.Close()
		mmGf.Close()
		return nil, fmt.Errorf("surya: failed to initialize vision tower: %w", err)
	}

	return &Engine{
		decGf: decGf,
		mmGf:  mmGf,
		tok:   tok,
		dec:   dec,
		vis:   vis,
	}, nil
}

// LoadModel is a convenience function that loads the engine from explicit file paths.
func LoadModel(modelPath, mmprojPath string) (*Engine, error) {
	return Load(Config{
		ModelPath:  modelPath,
		MMProjPath: mmprojPath,
	})
}

// Close gracefully releases off-heap buffers and closes memory-mapped GGUF files.
func (e *Engine) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()

	if e.isClosed {
		return nil
	}
	e.isClosed = true

	var errs []error
	if e.dec != nil && e.dec.State != nil {
		if err := e.dec.State.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if e.decGf != nil {
		if err := e.decGf.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if e.mmGf != nil {
		if err := e.mmGf.Close(); err != nil {
			errs = append(errs, err)
		}
	}

	if len(errs) > 0 {
		return errors.Join(errs...)
	}
	return nil
}

// Recognize performs OCR on a Go image.Image.
func (e *Engine) Recognize(img image.Image, opts ...Option) (*Result, error) {
	return e.RecognizeContext(context.Background(), img, opts...)
}

// RecognizeContext performs OCR on a Go image.Image with context cancellation support.
func (e *Engine) RecognizeContext(ctx context.Context, img image.Image, opts ...Option) (*Result, error) {
	if img == nil {
		return nil, ErrInvalidImage
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	if e.isClosed {
		return nil, ErrEngineClosed
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	opt := defaultOptions()
	for _, fn := range opts {
		if fn != nil {
			fn(&opt)
		}
	}

	t0 := time.Now()
	bounds := img.Bounds()
	imgWidth, imgHeight := bounds.Dx(), bounds.Dy()

	// 1. Reset decoder recurrent state and KV cache
	e.dec.State.Reset()

	// 2. Encode image through Vision Tower
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	visTokens, err := e.vis.EncodeImage(img)
	if err != nil {
		return nil, fmt.Errorf("surya: vision encoding failed: %w", err)
	}

	// 3. Format Prompt Contract according to task
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var contract *prompt.Contract
	switch opt.Task {
	case TaskBlock:
		contract = prompt.NewBlockOCRContract()
	case TaskLayout:
		contract = prompt.NewLayoutContract()
	case TaskTable:
		contract = prompt.NewTableContract()
	case TaskFullPage:
		fallthrough
	default:
		contract = prompt.NewHighAccuracyBBoxContract()
	}

	promptStr := contract.FormatPrompt()
	promptIDs, err := e.tok.Encode(promptStr)
	if err != nil {
		return nil, fmt.Errorf("surya: tokenizing prompt failed: %w", err)
	}

	// 4. Prefill prompt & visual tokens into hybrid decoder
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	imagePadID := e.tok.SpecialTokens().ImagePad
	lastLogits, err := e.dec.PrefillWithProgress(promptIDs, visTokens, imagePadID, opt.Progress)
	if err != nil {
		return nil, fmt.Errorf("surya: prefill failed: %w", err)
	}

	// 5. Autoregressive greedy decoding
	stopTokens := []int{
		e.tok.SpecialTokens().ImEnd,
		e.tok.SpecialTokens().EndOfText,
	}

	decodeOpts := decoder.DecodeOptions{
		MaxTokens:         opt.MaxTokens,
		StopTokenIDs:      stopTokens,
		RepetitionPenalty: opt.RepetitionPenalty,
	}

	if opt.Stream != nil {
		decodeOpts.OnToken = func(tokenID int) bool {
			if err := ctx.Err(); err != nil {
				return false
			}
			piece, decErr := e.tok.Decode([]int{tokenID})
			if decErr == nil {
				return opt.Stream(piece)
			}
			return true
		}
	} else {
		decodeOpts.OnToken = func(tokenID int) bool {
			return ctx.Err() == nil
		}
	}

	rawTokenIDs, err := e.dec.DecodeWithOptions(lastLogits, decodeOpts)
	if err != nil {
		return nil, fmt.Errorf("surya: decoding failed: %w", err)
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	// 6. Convert generated tokens to HTML string
	rawHTML, err := e.tok.DecodeSkipSpecial(rawTokenIDs)
	if err != nil {
		return nil, fmt.Errorf("surya: decoding tokens to text failed: %w", err)
	}

	// 7. Parse HTML into structured document representation
	parsedPage, _ := htmlparser.ParsePage(rawHTML, htmlparser.WithImageDimensions(imgWidth, imgHeight))

	// 8. Format readable text
	var plainText string
	if parsedPage != nil && len(parsedPage.Blocks) > 0 {
		var sb strings.Builder
		for i, b := range parsedPage.Blocks {
			sb.WriteString(fmt.Sprintf("[%s] bbox=(%.0f, %.0f, %.0f, %.0f):\n",
				b.Label, b.BBox.XMin, b.BBox.YMin, b.BBox.XMax, b.BBox.YMax))
			sb.WriteString(b.Text)
			sb.WriteString("\n\n")
			if i < len(parsedPage.Blocks)-1 {
				sb.WriteString("---\n")
			}
		}
		plainText = sb.String()
	} else {
		plainText = rawHTML
	}

	var blocks []document.Block
	if parsedPage != nil {
		blocks = parsedPage.Blocks
	}

	return &Result{
		Text:        plainText,
		RawHTML:     rawHTML,
		Blocks:      blocks,
		ImageWidth:  imgWidth,
		ImageHeight: imgHeight,
		TokenCount:  len(rawTokenIDs),
		Duration:    time.Since(t0),
	}, nil
}

// RecognizeFile loads an image file from disk and performs OCR.
func (e *Engine) RecognizeFile(path string, opts ...Option) (*Result, error) {
	return e.RecognizeFileContext(context.Background(), path, opts...)
}

// RecognizeFileContext loads an image file from disk and performs OCR with context cancellation.
func (e *Engine) RecognizeFileContext(ctx context.Context, path string, opts ...Option) (*Result, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("surya: cannot open image file: %w", err)
	}
	defer f.Close()

	img, _, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("%w: failed to decode %q: %v", ErrInvalidImage, path, err)
	}

	return e.RecognizeContext(ctx, img, opts...)
}

// RecognizeReader decodes an image from an io.Reader and performs OCR.
func (e *Engine) RecognizeReader(r io.Reader, opts ...Option) (*Result, error) {
	return e.RecognizeReaderContext(context.Background(), r, opts...)
}

// RecognizeReaderContext decodes an image from an io.Reader and performs OCR with context cancellation.
func (e *Engine) RecognizeReaderContext(ctx context.Context, r io.Reader, opts ...Option) (*Result, error) {
	if r == nil {
		return nil, ErrInvalidImage
	}
	img, _, err := image.Decode(r)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInvalidImage, err)
	}
	return e.RecognizeContext(ctx, img, opts...)
}

// RecognizeBytes decodes an image from a byte slice and performs OCR.
func (e *Engine) RecognizeBytes(data []byte, opts ...Option) (*Result, error) {
	return e.RecognizeBytesContext(context.Background(), data, opts...)
}

// RecognizeBytesContext decodes an image from a byte slice and performs OCR with context cancellation.
func (e *Engine) RecognizeBytesContext(ctx context.Context, data []byte, opts ...Option) (*Result, error) {
	return e.RecognizeReaderContext(ctx, bytes.NewReader(data), opts...)
}
