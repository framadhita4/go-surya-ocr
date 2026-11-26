package htmlparser_test

import (
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/ocr/document"
	"github.com/framadhita/go-surya-ocr/pkg/ocr/htmlparser"
)

func TestParseBBox(t *testing.T) {
	tests := []struct {
		name      string
		input     string
		wantBBox  document.BBox
		expectErr bool
	}{
		{
			name:     "standard space-separated",
			input:    "120 340 560 780",
			wantBBox: document.NewBBox(120, 340, 560, 780),
		},
		{
			name:     "comma-separated",
			input:    "120, 340, 560, 780",
			wantBBox: document.NewBBox(120, 340, 560, 780),
		},
		{
			name:     "bracketed comma-separated",
			input:    "[120, 340, 560, 780]",
			wantBBox: document.NewBBox(120, 340, 560, 780),
		},
		{
			name:     "bracketed space-separated",
			input:    "[120 340 560 780]",
			wantBBox: document.NewBBox(120, 340, 560, 780),
		},
		{
			name:     "floats with spaces and tabs",
			input:    "120.5 \t 340.25   560.75  780.0",
			wantBBox: document.NewBBox(120.5, 340.25, 560.75, 780.0),
		},
		{
			name:     "reversed coordinates ordered automatically",
			input:    "560 780 120 340",
			wantBBox: document.NewBBox(120, 340, 560, 780),
		},
		{
			name:      "empty string error",
			input:     "",
			expectErr: true,
		},
		{
			name:      "too few coordinates",
			input:     "100 200 300",
			expectErr: true,
		},
		{
			name:      "too many coordinates",
			input:     "100 200 300 400 500",
			expectErr: true,
		},
		{
			name:      "non-numeric",
			input:     "abc def ghi jkl",
			expectErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			b, err := htmlparser.ParseBBox(tc.input)
			if tc.expectErr {
				if err == nil {
					t.Fatalf("expected error, got nil")
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if b.XMin != tc.wantBBox.XMin || b.YMin != tc.wantBBox.YMin ||
				b.XMax != tc.wantBBox.XMax || b.YMax != tc.wantBBox.YMax {
				t.Errorf("expected %+v, got %+v", tc.wantBBox, b)
			}
		})
	}
}

func TestScaleBBox(t *testing.T) {
	norm := document.NewBBox(100, 200, 500, 600) // 10%, 20%, 50%, 60%
	scaled := htmlparser.ScaleBBox(norm, 1920, 1080)

	// Expected: x0 = 192, y0 = 216, x1 = 960, y1 = 648
	if scaled.XMin != 192.0 || scaled.YMin != 216.0 {
		t.Errorf("unexpected top-left: (%f, %f)", scaled.XMin, scaled.YMin)
	}
	if scaled.XMax != 960.0 || scaled.YMax != 648.0 {
		t.Errorf("unexpected bottom-right: (%f, %f)", scaled.XMax, scaled.YMax)
	}

	// Zero/negative dimensions return original
	unscaled := htmlparser.ScaleBBox(norm, 0, 0)
	if unscaled != norm {
		t.Errorf("expected unscaled bbox with 0 dims")
	}
}

