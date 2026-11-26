package vision_test

import (
	"image"
	"image/color"
	"math"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/model/vision"
)

func TestResizeBilinearAndBicubic(t *testing.T) {
	// Create a simple 4x4 test image
	src := image.NewRGBA(image.Rect(0, 0, 4, 4))
	for y := 0; y < 4; y++ {
		for x := 0; x < 4; x++ {
			src.SetRGBA(x, y, color.RGBA{R: uint8(x * 60), G: uint8(y * 60), B: 100, A: 255})
		}
	}

	// Resize bilinear to 8x8
	dstBilinear := vision.ResizeBilinear(src, 8, 8)
	if dstBilinear.Bounds().Dx() != 8 || dstBilinear.Bounds().Dy() != 8 {
		t.Fatalf("unexpected bilinear size: %v", dstBilinear.Bounds())
	}

	// Resize bicubic to 8x8
	dstBicubic := vision.ResizeBicubic(src, 8, 8)
	if dstBicubic.Bounds().Dx() != 8 || dstBicubic.Bounds().Dy() != 8 {
		t.Fatalf("unexpected bicubic size: %v", dstBicubic.Bounds())
	}

	// Aspect ratio preservation resize to 16x16 canvas
	resCanvas := vision.ResizePreserveAspectRatio(src, 16, vision.InterpolationBilinear)
	if resCanvas.Image.Bounds().Dx() != 16 || resCanvas.Image.Bounds().Dy() != 16 {
		t.Fatalf("unexpected canvas size: %v", resCanvas.Image.Bounds())
	}
	if resCanvas.ScaledW != 16 || resCanvas.ScaledH != 16 {
		t.Fatalf("square image should scale to 16x16, got %dx%d", resCanvas.ScaledW, resCanvas.ScaledH)
	}
}

func TestPreprocessImageAndSlicePatches(t *testing.T) {
	// Create a 32x32 image with patch size 16 -> exactly 2x2 = 4 patches
	img := image.NewRGBA(image.Rect(0, 0, 32, 32))
	for y := 0; y < 32; y++ {
		for x := 0; x < 32; x++ {
			img.SetRGBA(x, y, color.RGBA{R: 128, G: 128, B: 128, A: 255})
		}
	}

	cfg := vision.PreprocessConfig{
		ImageSize:           32,
		PatchSize:           16,
		Mean:                [3]float32{0.5, 0.5, 0.5},
		Std:                 [3]float32{0.5, 0.5, 0.5},
		Interpolation:       vision.InterpolationBilinear,
		PreserveAspectRatio: false,
	}

	tensorImg, canvas, err := vision.PreprocessImage(img, cfg)
	if err != nil {
		t.Fatalf("PreprocessImage failed: %v", err)
	}
	if tensorImg.Shape[0] != 3 || tensorImg.Shape[1] != 32 || tensorImg.Shape[2] != 32 {
		t.Fatalf("expected shape [3, 32, 32], got %v", tensorImg.Shape)
	}
	if canvas == nil {
		t.Fatalf("expected canvas metadata, got nil")
	}

	// (128 / 255 - 0.5) / 0.5 = (0.50196 - 0.5) / 0.5 ~ 0.00392
	data, _ := tensorImg.Float32Data()
	if math.Abs(float64(data[0])) > 0.05 {
		t.Errorf("expected normalized value close to 0.0, got %f", data[0])
	}

	// Slice into patches of size 16
	patches, err := vision.SlicePatches(tensorImg, 16)
	if err != nil {
		t.Fatalf("SlicePatches failed: %v", err)
	}

	// 2x2 = 4 patches, each patch has 3 * 16 * 16 = 768 elements
	expectedShape := []int{4, 768}
	if len(patches.Shape) != 2 || patches.Shape[0] != expectedShape[0] || patches.Shape[1] != expectedShape[1] {
		t.Fatalf("expected patches shape %v, got %v", expectedShape, patches.Shape)
	}
}

