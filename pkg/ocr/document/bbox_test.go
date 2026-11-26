package document

import (
	"math"
	"testing"
)

func TestNewBBoxOrdering(t *testing.T) {
	// Reversed coords should be swapped
	box := NewBBox(100, 200, 50, 100)
	if box.XMin != 50 || box.XMax != 100 {
		t.Errorf("expected XMin=50, XMax=100, got XMin=%f, XMax=%f", box.XMin, box.XMax)
	}
	if box.YMin != 100 || box.YMax != 200 {
		t.Errorf("expected YMin=100, YMax=200, got YMin=%f, YMax=%f", box.YMin, box.YMax)
	}
}

func TestBBoxDimensionsAndArea(t *testing.T) {
	box := NewBBox(10, 20, 60, 120)
	if box.Width() != 50 {
		t.Errorf("expected width=50, got %f", box.Width())
	}
	if box.Height() != 100 {
		t.Errorf("expected height=100, got %f", box.Height())
	}
	if box.Area() != 5000 {
		t.Errorf("expected area=5000, got %f", box.Area())
	}
	center := box.Center()
	if center.X != 35 || center.Y != 70 {
		t.Errorf("expected center=(35, 70), got (%f, %f)", center.X, center.Y)
	}
}

func TestCoordinateNormalization(t *testing.T) {
	// Normalized box: 0-1000
	normBox := NewBBox(100, 200, 500, 600)
	imgW, imgH := 1920, 1080

	pixelBox := normBox.NormToPixel(imgW, imgH)
	expectedXMin := 100.0 * 1.92
	expectedYMin := 200.0 * 1.08
	expectedXMax := 500.0 * 1.92
	expectedYMax := 600.0 * 1.08

	if math.Abs(pixelBox.XMin-expectedXMin) > 1e-6 || math.Abs(pixelBox.YMin-expectedYMin) > 1e-6 {
		t.Errorf("unexpected pixel min coords: got (%f, %f)", pixelBox.XMin, pixelBox.YMin)
	}
	if math.Abs(pixelBox.XMax-expectedXMax) > 1e-6 || math.Abs(pixelBox.YMax-expectedYMax) > 1e-6 {
		t.Errorf("unexpected pixel max coords: got (%f, %f)", pixelBox.XMax, pixelBox.YMax)
	}

	// Invert back to norm
	backToNorm := pixelBox.PixelToNorm(imgW, imgH)
	if math.Abs(backToNorm.XMin-normBox.XMin) > 1e-6 || math.Abs(backToNorm.YMax-normBox.YMax) > 1e-6 {
		t.Errorf("roundtrip conversion failed: got %+v, expected %+v", backToNorm, normBox)
	}
}

func TestIntersectionAndIoU(t *testing.T) {
	b1 := NewBBox(0, 0, 10, 10) // Area 100
	b2 := NewBBox(5, 0, 15, 10) // Area 100

	inter, ok := b1.Intersection(b2)
	if !ok {
		t.Fatalf("expected intersection, got none")
	}
	if inter.XMin != 5 || inter.XMax != 10 || inter.YMin != 0 || inter.YMax != 10 {
		t.Errorf("unexpected intersection box: %+v", inter)
	}
	if inter.Area() != 50 {
		t.Errorf("expected intersection area=50, got %f", inter.Area())
	}

	// Union area = 100 + 100 - 50 = 150
	// IoU = 50 / 150 = 1/3
	iou := b1.IoU(b2)
	if math.Abs(iou-(1.0/3.0)) > 1e-6 {
		t.Errorf("expected IoU=0.333333, got %f", iou)
	}

	// Identical boxes
	if math.Abs(b1.IoU(b1)-1.0) > 1e-6 {
		t.Errorf("expected self-IoU=1.0, got %f", b1.IoU(b1))
	}

	// Disjoint boxes
	b3 := NewBBox(20, 20, 30, 30)
	if _, ok := b1.Intersection(b3); ok {
		t.Errorf("expected no intersection with disjoint box")
	}
	if b1.IoU(b3) != 0.0 {
		t.Errorf("expected IoU=0 with disjoint box, got %f", b1.IoU(b3))
	}
}

func TestContainment(t *testing.T) {
	parent := NewBBox(0, 0, 100, 100)
	child := NewBBox(10, 10, 50, 50)
	outside := NewBBox(50, 50, 150, 150)

	if !parent.Contains(child) {
		t.Errorf("expected parent to contain child")
	}
	if parent.Contains(outside) {
		t.Errorf("expected parent NOT to contain outside box")
	}

	pInside := Point{X: 25, Y: 25}
	pOutside := Point{X: 105, Y: 50}

	if !parent.ContainsPoint(pInside) {
		t.Errorf("expected parent to contain point (25, 25)")
	}
	if parent.ContainsPoint(pOutside) {
		t.Errorf("expected parent NOT to contain point (105, 50)")
	}
}

func TestClampAndValidity(t *testing.T) {
	box := NewBBox(-10, -5, 1050, 1100)
	clamped := box.Clamp(0, 1000)

	if clamped.XMin != 0 || clamped.YMin != 0 || clamped.XMax != 1000 || clamped.YMax != 1000 {
		t.Errorf("unexpected clamped box: %+v", clamped)
	}
	if !clamped.IsValid() {
		t.Errorf("clamped box should be valid")
	}

	invalid := BBox{XMin: math.NaN(), YMin: 0, XMax: 10, YMax: 10}
	if invalid.IsValid() {
		t.Errorf("box with NaN should be invalid")
	}
}
