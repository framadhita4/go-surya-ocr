package htmlparser

import (
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/framadhita/go-surya-ocr/pkg/ocr/document"
)

var (
	ErrInvalidBBoxFormat = errors.New("htmlparser: invalid bbox coordinate format")
	ErrEmptyBBoxString   = errors.New("htmlparser: empty bbox string")
)

// ParseBBox parses a bounding box string from Surya 2 HTML attributes.
// Surya 2 outputs normalized coordinates (0-1000) in various formats:
//   - Space-separated: "120 340 560 780"
//   - Comma-separated: "120, 340, 560, 780"
//   - Bracketed: "[120, 340, 560, 780]" or "[120 340 560 780]"
//   - Floating point strings: "120.5 340.2 560.8 780.1"
func ParseBBox(attr string) (document.BBox, error) {
	trimmed := strings.TrimSpace(attr)
	if trimmed == "" {
		return document.BBox{}, ErrEmptyBBoxString
	}

	// Remove surrounding quotes, brackets, parentheses if present
	trimmed = strings.Trim(trimmed, "\"'[](){}")

	// Replace commas, semicolons with space
	replacer := strings.NewReplacer(",", " ", ";", " ", "\t", " ", "\n", " ")
	cleaned := replacer.Replace(trimmed)

	fields := strings.Fields(cleaned)
	if len(fields) != 4 {
		return document.BBox{}, fmt.Errorf("%w: expected 4 coordinates, got %d in %q", ErrInvalidBBoxFormat, len(fields), attr)
	}

	coords := make([]float64, 4)
	for i, f := range fields {
		val, err := strconv.ParseFloat(f, 64)
		if err != nil {
			return document.BBox{}, fmt.Errorf("%w: failed to parse coordinate %q: %v", ErrInvalidBBoxFormat, f, err)
		}
		if math.IsNaN(val) || math.IsInf(val, 0) {
			return document.BBox{}, fmt.Errorf("%w: non-finite coordinate value %q", ErrInvalidBBoxFormat, f)
		}
		coords[i] = val
	}

	// Surya 2 format is (x0, y0, x1, y1)
	x0, y0, x1, y1 := coords[0], coords[1], coords[2], coords[3]

	// Order coordinates so min <= max
	if x0 > x1 {
		x0, x1 = x1, x0
	}
	if y0 > y1 {
		y0, y1 = y1, y0
	}

	// Clamp to non-negative bounds
	if x0 < 0 {
		x0 = 0
	}
	if y0 < 0 {
		y0 = 0
	}

	bbox := document.NewBBox(x0, y0, x1, y1)
	return bbox, nil
}

// ScaleBBox scales a bounding box from normalized space (0-1000) to pixel dimensions.
// If imgWidth <= 0 or imgHeight <= 0, the original bounding box is returned unchanged.
func ScaleBBox(bbox document.BBox, imgWidth, imgHeight int) document.BBox {
	if imgWidth <= 0 || imgHeight <= 0 {
		return bbox
	}
	return bbox.NormToPixel(imgWidth, imgHeight)
}

