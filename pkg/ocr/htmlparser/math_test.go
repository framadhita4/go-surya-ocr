package htmlparser_test

import (
	"strings"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/ocr/htmlparser"
)

func TestUnescapeLaTeX(t *testing.T) {
	cases := []struct {
		name     string
		input    string
		contains string
	}{
		{
			name:     "xml entities",
			input:    "x &lt; y &amp; y &gt; z",
			contains: "x < y & y > z",
		},
		{
			name:     "math comparison and signs",
			input:    "a &le; b &ge; c &pm; 5",
			contains: `a \le b \ge c \pm 5`,
		},
		{
			name:     "greek symbols",
			input:    "&alpha; + &beta; = &gamma;",
			contains: `\alpha + \beta = \gamma`,
		},
		{
			name:     "calculus and operators",
			input:    "&int; f(x) dx = &sum; x_i",
			contains: `\int f(x) dx = \sum x_i`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := htmlparser.UnescapeLaTeX(tc.input)
			if !strings.Contains(got, tc.contains) {
				t.Errorf("expected %q to contain %q", got, tc.contains)
			}
		})
	}
}

func TestExtractLaTeXMath(t *testing.T) {
	input := `
<div>Some preceding text</div>
<math>E = mc^2</math>
<p>In addition, we have $$f(x) = \int_0^1 x dx$$ as a known result.</p>
<div>And inline \(a^2 + b^2 = c^2\) expression.</div>
<formula>y = mx + b</formula>
`
	formulas := htmlparser.ExtractLaTeXMath(input)
	if len(formulas) != 4 {
		t.Fatalf("expected 4 formulas, got %d: %v", len(formulas), formulas)
	}

	expected := []string{
		"E = mc^2",
		`f(x) = \int_0^1 x dx`,
		"a^2 + b^2 = c^2",
		"y = mx + b",
	}

	for i, exp := range expected {
		if formulas[i] != exp {
			t.Errorf("formula %d: expected %q, got %q", i, exp, formulas[i])
		}
	}
}

