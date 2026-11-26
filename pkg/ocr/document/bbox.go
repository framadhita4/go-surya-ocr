package document

import "math"

// NormalizationBase is the coordinate scale used by Surya 2 (0 - 1000).
const NormalizationBase = 1000.0

// BBox represents a 2D axis-aligned bounding box.
// Coordinates can be normalized (typically 0-1000 for Surya OCR) or in absolute pixel space.
type BBox struct {
	XMin float64 `json:"x_min"`
	YMin float64 `json:"y_min"`
	XMax float64 `json:"x_max"`
	YMax float64 `json:"y_max"`
}

// NewBBox constructs a bounding box, ensuring coordinates are ordered (min <= max).
func NewBBox(xMin, yMin, xMax, yMax float64) BBox {
	if xMin > xMax {
		xMin, xMax = xMax, xMin
	}
	if yMin > yMax {
		yMin, yMax = yMax, yMin
	}
	return BBox{
		XMin: xMin,
		YMin: yMin,
		XMax: xMax,
		YMax: yMax,
	}
}

// Width returns the width of the bounding box.
func (b BBox) Width() float64 {
	w := b.XMax - b.XMin
	if w < 0 {
		return 0
	}
	return w
}

// Height returns the height of the bounding box.
func (b BBox) Height() float64 {
	h := b.YMax - b.YMin
	if h < 0 {
		return 0
	}
	return h
}

// Area calculates the area enclosed by the bounding box.
func (b BBox) Area() float64 {
	return b.Width() * b.Height()
}

// Center calculates the center point of the bounding box.
func (b BBox) Center() Point {
	return Point{
		X: b.XMin + b.Width()/2.0,
		Y: b.YMin + b.Height()/2.0,
	}
}

// IsValid checks whether the bounding box has non-negative dimensions and finite values.
func (b BBox) IsValid() bool {
	if math.IsNaN(b.XMin) || math.IsNaN(b.YMin) || math.IsNaN(b.XMax) || math.IsNaN(b.YMax) {
		return false
	}
	if math.IsInf(b.XMin, 0) || math.IsInf(b.YMin, 0) || math.IsInf(b.XMax, 0) || math.IsInf(b.YMax, 0) {
		return false
	}
	return b.XMax >= b.XMin && b.YMax >= b.YMin
}

// NormToPixel scales normalized coordinates (0-1000) to absolute image pixel space.
func (b BBox) NormToPixel(imgWidth, imgHeight int) BBox {
	if imgWidth <= 0 || imgHeight <= 0 {
		return b
	}
	scaleX := float64(imgWidth) / NormalizationBase
	scaleY := float64(imgHeight) / NormalizationBase
	return BBox{
		XMin: b.XMin * scaleX,
		YMin: b.YMin * scaleY,
		XMax: b.XMax * scaleX,
		YMax: b.YMax * scaleY,
	}
}

// PixelToNorm scales absolute pixel coordinates to normalized space (0-1000).
func (b BBox) PixelToNorm(imgWidth, imgHeight int) BBox {
	if imgWidth <= 0 || imgHeight <= 0 {
		return b
	}
	scaleX := NormalizationBase / float64(imgWidth)
	scaleY := NormalizationBase / float64(imgHeight)
	return BBox{
		XMin: b.XMin * scaleX,
		YMin: b.YMin * scaleY,
		XMax: b.XMax * scaleX,
		YMax: b.YMax * scaleY,
	}
}

// Clamp constrains coordinates to the given range [minVal, maxVal].
func (b BBox) Clamp(minVal, maxVal float64) BBox {
	clamp := func(v float64) float64 {
		if v < minVal {
			return minVal
		}
		if v > maxVal {
			return maxVal
		}
		return v
	}
	return NewBBox(clamp(b.XMin), clamp(b.YMin), clamp(b.XMax), clamp(b.YMax))
}

// Intersection calculates the overlapping region between two bounding boxes.
// Returns the intersection box and a boolean indicating whether an overlap exists.
func (b BBox) Intersection(other BBox) (BBox, bool) {
	xMin := math.Max(b.XMin, other.XMin)
	yMin := math.Max(b.YMin, other.YMin)
	xMax := math.Min(b.XMax, other.XMax)
	yMax := math.Min(b.YMax, other.YMax)

	if xMin < xMax && yMin < yMax {
		return BBox{XMin: xMin, YMin: yMin, XMax: xMax, YMax: yMax}, true
	}
	return BBox{}, false
}

// Intersects returns true if this bounding box overlaps with another bounding box.
func (b BBox) Intersects(other BBox) bool {
	_, ok := b.Intersection(other)
	return ok
}

// Union calculates the smallest bounding box containing both boxes.
func (b BBox) Union(other BBox) BBox {
	return BBox{
		XMin: math.Min(b.XMin, other.XMin),
		YMin: math.Min(b.YMin, other.YMin),
		XMax: math.Max(b.XMax, other.XMax),
		YMax: math.Max(b.YMax, other.YMax),
	}
}

// IoU (Intersection over Union) calculates the overlap ratio between two bounding boxes.
// Returns a value between 0.0 (no overlap) and 1.0 (identical boxes).
func (b BBox) IoU(other BBox) float64 {
	intersection, ok := b.Intersection(other)
	if !ok {
		return 0.0
	}
	interArea := intersection.Area()
	unionArea := b.Area() + other.Area() - interArea
	if unionArea <= 0 {
		return 0.0
	}
	return interArea / unionArea
}

// Contains checks whether this bounding box completely encloses the other bounding box.
func (b BBox) Contains(other BBox) bool {
	return b.XMin <= other.XMin &&
		b.YMin <= other.YMin &&
		b.XMax >= other.XMax &&
		b.YMax >= other.YMax
}

// ContainsPoint checks whether a 2D point lies within or on the boundary of this bounding box.
func (b BBox) ContainsPoint(p Point) bool {
	return p.X >= b.XMin && p.X <= b.XMax && p.Y >= b.YMin && p.Y <= b.YMax
}
