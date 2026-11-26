package htmlparser_test

import (
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/ocr/document"
	"github.com/framadhita/go-surya-ocr/pkg/ocr/htmlparser"
)

func TestParseBlockLabel(t *testing.T) {
	cases := []struct {
		input    string
		expected document.BlockLabel
	}{
		{"Title", document.LabelTitle},
		{"title", document.LabelTitle},
		{"Section-Header", document.LabelSectionHeader},
		{"section_header", document.LabelSectionHeader},
		{"Text", document.LabelText},
		{"text", document.LabelText},
		{"Table", document.LabelTable},
		{"Equation-Block", document.LabelFormula},
		{"Formula", document.LabelFormula},
		{"math", document.LabelFormula},
		{"Picture", document.LabelPicture},
		{"Image", document.LabelPicture},
		{"Figure", document.LabelPicture},
		{"Caption", document.LabelCaption},
		{"List-Group", document.LabelList},
		{"List", document.LabelList},
		{"Footnote", document.LabelFootnote},
		{"Page-Header", document.LabelHeader},
		{"Page-Footer", document.LabelFooter},
		{"Code-Block", document.LabelCodeBlock},
		{"Form", document.LabelForm},
		{"Table-Of-Contents", document.LabelTableOfContents},
		{"Complex-Block", document.LabelComplexBlock},
		{"Chemical-Block", document.LabelChemicalBlock},
		{"Bibliography", document.LabelBibliography},
		{"Blank-Page", document.LabelBlankPage},
		{"", document.LabelText},
	}

	for _, c := range cases {
		t.Run(c.input, func(t *testing.T) {
			got := htmlparser.ParseBlockLabel(c.input)
			if got != c.expected {
				t.Errorf("input %q: expected %q, got %q", c.input, c.expected, got)
			}
		})
	}
}

