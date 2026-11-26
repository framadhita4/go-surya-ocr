package vision

import (
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"math"
	"os"

	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

var (
	ErrInvalidImageShape = errors.New("vision: invalid image tensor shape")
)

// InterpolationMethod selects the image resizing interpolation kernel.
type InterpolationMethod int

const (
	InterpolationBilinear InterpolationMethod = iota
	InterpolationBicubic
)

// PreprocessConfig holds configuration parameters for image preprocessing.
type PreprocessConfig struct {
	ImageSize           int                 // Target image size (e.g. 768)
	PatchSize           int                 // Vision transformer patch size (e.g. 16)
	SpatialMergeSize    int                 // Spatial merge block size (e.g. 2 for 2x2 grouping)
	Mean                [3]float32          // Per-channel RGB mean (e.g. [0.5, 0.5, 0.5])
	Std                 [3]float32          // Per-channel RGB std (e.g. [0.5, 0.5, 0.5])
	Interpolation       InterpolationMethod // Bilinear or Bicubic
	PreserveAspectRatio bool                // Whether to pad or stretch
}

// DefaultPreprocessConfig returns standard settings for Surya 2 OCR vision tower.
func DefaultPreprocessConfig() PreprocessConfig {
	return PreprocessConfig{
		ImageSize:           768,
		PatchSize:           16,
		SpatialMergeSize:    2,
		Mean:                [3]float32{0.5, 0.5, 0.5},
		Std:                 [3]float32{0.5, 0.5, 0.5},
		Interpolation:       InterpolationBilinear,
		PreserveAspectRatio: true,
	}
}

// LoadImage loads and decodes an image from a file path (supports PNG, JPEG).
func LoadImage(path string) (image.Image, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("vision: failed to open image %s: %w", path, err)
	}
	defer file.Close()
	return DecodeImage(file)
}

// DecodeImage decodes an image from any io.Reader.
func DecodeImage(r io.Reader) (image.Image, error) {
	img, _, err := image.Decode(r)
	if err != nil {
		return nil, fmt.Errorf("vision: failed to decode image: %w", err)
	}
	return img, nil
}

// ResizeBilinear resizes src to targetWidth x targetHeight using bilinear interpolation.
func ResizeBilinear(src image.Image, targetWidth, targetHeight int) *image.RGBA {
	bounds := src.Bounds()
	srcW := bounds.Dx()
	srcH := bounds.Dy()
	dst := image.NewRGBA(image.Rect(0, 0, targetWidth, targetHeight))

	if targetWidth <= 0 || targetHeight <= 0 || srcW <= 0 || srcH <= 0 {
		return dst
	}

	scaleX := float64(srcW) / float64(targetWidth)
	scaleY := float64(srcH) / float64(targetHeight)

	for y := 0; y < targetHeight; y++ {
		srcY := (float64(y)+0.5)*scaleY - 0.5
		if srcY < 0 {
			srcY = 0
		}
		if srcY > float64(srcH-1) {
			srcY = float64(srcH - 1)
		}
		y0 := int(math.Floor(srcY))
		y1 := y0 + 1
		if y1 >= srcH {
			y1 = srcH - 1
		}
		fy := srcY - float64(y0)

		for x := 0; x < targetWidth; x++ {
			srcX := (float64(x)+0.5)*scaleX - 0.5
			if srcX < 0 {
				srcX = 0
			}
			if srcX > float64(srcW-1) {
				srcX = float64(srcW - 1)
			}
			x0 := int(math.Floor(srcX))
			x1 := x0 + 1
			if x1 >= srcW {
				x1 = srcW - 1
			}
			fx := srcX - float64(x0)

			c00 := src.At(bounds.Min.X+x0, bounds.Min.Y+y0)
			c10 := src.At(bounds.Min.X+x1, bounds.Min.Y+y0)
			c01 := src.At(bounds.Min.X+x0, bounds.Min.Y+y1)
			c11 := src.At(bounds.Min.X+x1, bounds.Min.Y+y1)

			r00, g00, b00, a00 := c00.RGBA()
			r10, g10, b10, a10 := c10.RGBA()
			r01, g01, b01, a01 := c01.RGBA()
			r11, g11, b11, a11 := c11.RGBA()

			w00 := (1.0 - fx) * (1.0 - fy)
			w10 := fx * (1.0 - fy)
			w01 := (1.0 - fx) * fy
			w11 := fx * fy

			r := uint8(math.Round((w00*float64(r00) + w10*float64(r10) + w01*float64(r01) + w11*float64(r11)) / 257.0))
			g := uint8(math.Round((w00*float64(g00) + w10*float64(g10) + w01*float64(g01) + w11*float64(g11)) / 257.0))
			b := uint8(math.Round((w00*float64(b00) + w10*float64(b10) + w01*float64(b01) + w11*float64(b11)) / 257.0))
			a := uint8(math.Round((w00*float64(a00) + w10*float64(a10) + w01*float64(a01) + w11*float64(a11)) / 257.0))

			dst.SetRGBA(x, y, color.RGBA{R: r, G: g, B: b, A: a})
		}
	}
	return dst
}

// cubicWeight computes the standard Catmull-Rom cubic spline coefficient.
func cubicWeight(t float64) float64 {
	const a = -0.5
	t = math.Abs(t)
	if t <= 1.0 {
		return (a+2.0)*t*t*t - (a+3.0)*t*t + 1.0
	} else if t < 2.0 {
		return a*t*t*t - 5.0*a*t*t + 8.0*a*t - 4.0*a
	}
	return 0.0
}

// ResizeBicubic resizes src to targetWidth x targetHeight using bicubic interpolation.
func ResizeBicubic(src image.Image, targetWidth, targetHeight int) *image.RGBA {
	bounds := src.Bounds()
	srcW := bounds.Dx()
	srcH := bounds.Dy()
	dst := image.NewRGBA(image.Rect(0, 0, targetWidth, targetHeight))

	if targetWidth <= 0 || targetHeight <= 0 || srcW <= 0 || srcH <= 0 {
		return dst
	}

	scaleX := float64(srcW) / float64(targetWidth)
	scaleY := float64(srcH) / float64(targetHeight)

	clampCoord := func(v, maxVal int) int {
		if v < 0 {
			return 0
		}
		if v >= maxVal {
			return maxVal - 1
		}
		return v
	}

	for y := 0; y < targetHeight; y++ {
		srcY := (float64(y)+0.5)*scaleY - 0.5
		yInt := int(math.Floor(srcY))
		fy := srcY - float64(yInt)

		var yWeights [4]float64
		for m := -1; m <= 2; m++ {
			yWeights[m+1] = cubicWeight(float64(m) - fy)
		}

		for x := 0; x < targetWidth; x++ {
			srcX := (float64(x)+0.5)*scaleX - 0.5
			xInt := int(math.Floor(srcX))
			fx := srcX - float64(xInt)

			var rSum, gSum, bSum, aSum, wTotal float64

			for m := -1; m <= 2; m++ {
				curY := clampCoord(yInt+m, srcH)
				wy := yWeights[m+1]

				for n := -1; n <= 2; n++ {
					curX := clampCoord(xInt+n, srcW)
					wx := cubicWeight(float64(n) - fx)
					w := wx * wy

					c := src.At(bounds.Min.X+curX, bounds.Min.Y+curY)
					r, g, b, a := c.RGBA()

					rSum += float64(r) / 257.0 * w
					gSum += float64(g) / 257.0 * w
					bSum += float64(b) / 257.0 * w
					aSum += float64(a) / 257.0 * w
					wTotal += w
				}
			}

			clampByte := func(val float64) uint8 {
				if val < 0 {
					return 0
				}
				if val > 255 {
					return 255
				}
				return uint8(math.Round(val))
			}

			if wTotal != 0 {
				rSum /= wTotal
				gSum /= wTotal
				bSum /= wTotal
				aSum /= wTotal
			}

			dst.SetRGBA(x, y, color.RGBA{
				R: clampByte(rSum),
				G: clampByte(gSum),
				B: clampByte(bSum),
				A: clampByte(aSum),
			})
		}
	}
	return dst
}

// ResizedCanvas contains the resized image fitted into a fixed canvas with layout metadata.
type ResizedCanvas struct {
	Image   *image.RGBA // Target canvas (e.g. 768x768)
	OffsetX int         // Horizontal padding offset
	OffsetY int         // Vertical padding offset
	ScaledW int         // Scaled width of original image
	ScaledH int         // Scaled height of original image
	Scale   float64     // Scale factor applied to original image
}

// ResizePreserveAspectRatio resizes an image maintaining its aspect ratio to fit inside targetSize x targetSize canvas.
func ResizePreserveAspectRatio(src image.Image, targetSize int, method InterpolationMethod) ResizedCanvas {
	bounds := src.Bounds()
	srcW := bounds.Dx()
	srcH := bounds.Dy()

	scale := math.Min(float64(targetSize)/float64(srcW), float64(targetSize)/float64(srcH))
	scaledW := int(math.Round(float64(srcW) * scale))
	scaledH := int(math.Round(float64(srcH) * scale))

	if scaledW <= 0 {
		scaledW = 1
	}
	if scaledH <= 0 {
		scaledH = 1
	}

	var resized *image.RGBA
	if method == InterpolationBicubic {
		resized = ResizeBicubic(src, scaledW, scaledH)
	} else {
		resized = ResizeBilinear(src, scaledW, scaledH)
	}

	// Create canvas filled with neutral background (white 255 for documents, or 128)
	canvas := image.NewRGBA(image.Rect(0, 0, targetSize, targetSize))
	draw.Draw(canvas, canvas.Bounds(), &image.Uniform{C: color.RGBA{255, 255, 255, 255}}, image.Point{}, draw.Src)

	offsetX := (targetSize - scaledW) / 2
	offsetY := (targetSize - scaledH) / 2

	dstRect := image.Rect(offsetX, offsetY, offsetX+scaledW, offsetY+scaledH)
	draw.Draw(canvas, dstRect, resized, image.Point{}, draw.Over)

	return ResizedCanvas{
		Image:   canvas,
		OffsetX: offsetX,
		OffsetY: offsetY,
		ScaledW: scaledW,
		ScaledH: scaledH,
		Scale:   scale,
	}
}

// PreprocessImage prepares an image into a normalized 3D tensor [3, ImageSize, ImageSize].
func PreprocessImage(img image.Image, cfg PreprocessConfig) (*tensor.Tensor, *ResizedCanvas, error) {
	if img == nil {
		return nil, nil, errors.New("vision: nil image passed to PreprocessImage")
	}
	if cfg.ImageSize <= 0 {
		cfg.ImageSize = 768
	}

	var canvas *image.RGBA
	var resCanvas *ResizedCanvas

	if cfg.PreserveAspectRatio {
		rc := ResizePreserveAspectRatio(img, cfg.ImageSize, cfg.Interpolation)
		canvas = rc.Image
		resCanvas = &rc
	} else {
		if cfg.Interpolation == InterpolationBicubic {
			canvas = ResizeBicubic(img, cfg.ImageSize, cfg.ImageSize)
		} else {
			canvas = ResizeBilinear(img, cfg.ImageSize, cfg.ImageSize)
		}
		bounds := img.Bounds()
		resCanvas = &ResizedCanvas{
			Image:   canvas,
			OffsetX: 0,
			OffsetY: 0,
			ScaledW: cfg.ImageSize,
			ScaledH: cfg.ImageSize,
			Scale:   float64(cfg.ImageSize) / math.Max(float64(bounds.Dx()), float64(bounds.Dy())),
		}
	}

	// Normalization constants
	mean := cfg.Mean
	std := cfg.Std
	if std[0] == 0 {
		std[0] = 1.0
	}
	if std[1] == 0 {
		std[1] = 1.0
	}
	if std[2] == 0 {
		std[2] = 1.0
	}

	// Create output tensor with shape [3, ImageSize, ImageSize]
	outTensor, err := tensor.NewAllocatedTensor([]int{3, cfg.ImageSize, cfg.ImageSize}, tensor.DTypeFP32)
	if err != nil {
		return nil, nil, err
	}
	data, err := outTensor.Float32Data()
	if err != nil {
		return nil, nil, err
	}

	planeSize := cfg.ImageSize * cfg.ImageSize
	rPlane := data[0*planeSize : 1*planeSize]
	gPlane := data[1*planeSize : 2*planeSize]
	bPlane := data[2*planeSize : 3*planeSize]

	invStd0 := 1.0 / std[0]
	invStd1 := 1.0 / std[1]
	invStd2 := 1.0 / std[2]

	for y := 0; y < cfg.ImageSize; y++ {
		rowOffset := y * cfg.ImageSize
		for x := 0; x < cfg.ImageSize; x++ {
			c := canvas.RGBAAt(x, y)
			idx := rowOffset + x

			rNorm := (float32(c.R)/255.0 - mean[0]) * invStd0
			gNorm := (float32(c.G)/255.0 - mean[1]) * invStd1
			bNorm := (float32(c.B)/255.0 - mean[2]) * invStd2

			rPlane[idx] = rNorm
			gPlane[idx] = gNorm
			bPlane[idx] = bNorm
		}
	}

	return outTensor, resCanvas, nil
}

// SlicePatches slices a normalized [3, H, W] image tensor into non-overlapping [NumPatches, 3 * P * P] patches.
// When spatialMergeSize > 1 is specified, patches are extracted in 2D macro-block grouping order
// (macro_row, macro_col, sub_row, sub_col) matching Qwen2VL/Qwen3VL processor expectations.
// Each patch is structured in row-major order: [C, P, P] (C=3, P=patchSize).
func SlicePatches(imgTensor *tensor.Tensor, patchSize int, spatialMergeSize ...int) (*tensor.Tensor, error) {
	if imgTensor == nil {
		return nil, errors.New("vision: nil tensor passed to SlicePatches")
	}
	if imgTensor.DType != tensor.DTypeFP32 {
		return nil, fmt.Errorf("%w: SlicePatches requires FP32", tensor.ErrTypeMismatch)
	}

	shape := imgTensor.Shape
	if len(shape) != 3 || shape[0] != 3 {
		return nil, fmt.Errorf("%w: expected [3, H, W], got %v", ErrInvalidImageShape, shape)
	}
	h, w := shape[1], shape[2]

	if h%patchSize != 0 || w%patchSize != 0 {
		return nil, fmt.Errorf("%w: dimensions [%d, %d] must be divisible by patchSize %d", ErrInvalidImageShape, h, w, patchSize)
	}

	numPatchesY := h / patchSize
	numPatchesX := w / patchSize
	numPatches := numPatchesY * numPatchesX
	patchElems := 3 * patchSize * patchSize

	patchesTensor, err := tensor.NewAllocatedTensor([]int{numPatches, patchElems}, tensor.DTypeFP32)
	if err != nil {
		return nil, err
	}

	srcData, err := imgTensor.Float32Data()
	if err != nil {
		return nil, err
	}
	dstData, err := patchesTensor.Float32Data()
	if err != nil {
		return nil, err
	}

	planeSize := h * w
	patchArea := patchSize * patchSize

	mergeSize := 1
	if len(spatialMergeSize) > 0 && spatialMergeSize[0] > 1 {
		mergeSize = spatialMergeSize[0]
	}

	if mergeSize > 1 && numPatchesY%mergeSize == 0 && numPatchesX%mergeSize == 0 {
		numMacroY := numPatchesY / mergeSize
		numMacroX := numPatchesX / mergeSize

		patchIdx := 0
		for my := 0; my < numMacroY; my++ {
			for mx := 0; mx < numMacroX; mx++ {
				for dy := 0; dy < mergeSize; dy++ {
					py := my*mergeSize + dy
					startY := py * patchSize
					for dx := 0; dx < mergeSize; dx++ {
						px := mx*mergeSize + dx
						startX := px * patchSize
						dstOffset := patchIdx * patchElems

						// Slicing patch in [C, P, P] order
						for c := 0; c < 3; c++ {
							srcPlane := srcData[c*planeSize : (c+1)*planeSize]
							cDstOffset := dstOffset + c*patchArea

							for ky := 0; ky < patchSize; ky++ {
								y := startY + ky
								srcRow := srcPlane[y*w : (y+1)*w]
								dstRow := dstData[cDstOffset+ky*patchSize : cDstOffset+(ky+1)*patchSize]

								copy(dstRow, srcRow[startX:startX+patchSize])
							}
						}

						patchIdx++
					}
				}
			}
		}
	} else {
		patchIdx := 0
		for py := 0; py < numPatchesY; py++ {
			startY := py * patchSize
			for px := 0; px < numPatchesX; px++ {
				startX := px * patchSize
				dstOffset := patchIdx * patchElems

				// Slicing patch in [C, P, P] order
				for c := 0; c < 3; c++ {
					srcPlane := srcData[c*planeSize : (c+1)*planeSize]
					cDstOffset := dstOffset + c*patchArea

					for ky := 0; ky < patchSize; ky++ {
						y := startY + ky
						srcRow := srcPlane[y*w : (y+1)*w]
						dstRow := dstData[cDstOffset+ky*patchSize : cDstOffset+(ky+1)*patchSize]

						copy(dstRow, srcRow[startX:startX+patchSize])
					}
				}

				patchIdx++
			}
		}
	}

	return patchesTensor, nil
}

