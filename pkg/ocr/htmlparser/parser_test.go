package htmlparser_test

import (
	"strings"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/ocr/document"
	"github.com/framadhita/go-surya-ocr/pkg/ocr/htmlparser"
)

func TestParsePage_Surya2FullPage(t *testing.T) {
	htmlSample := `
<div data-bbox="100 50 900 120" data-label="Title">
  <h1>Annual Engineering Report 2026</h1>
</div>
<div data-bbox="100 150 900 220" data-label="Section-Header">
  <h2>1. Overview & Performance</h2>
</div>
<div data-bbox="100 240 900 380" data-label="Text">
  <p>Our pure Go OCR engine achieved sub-50ms latency per page.</p>
  <p>Memory allocations in the inference loop remain at zero GC allocs.</p>
</div>
<div data-bbox="100 400 900 650" data-label="Table">
  <table>
    <tr><th>Component</th><th>Pure Go Time</th><th>Allocations</th></tr>
    <tr><td>Vision Tower</td><td>18ms</td><td>0 allocs</td></tr>
    <tr><td>Decoder Loop</td><td>24ms</td><td>0 allocs</td></tr>
  </table>
</div>
<div data-bbox="100 700 900 780" data-label="Equation-Block">
  <math>\mathcal{L}_{total} = \alpha \mathcal{L}_{rec} + \beta \mathcal{L}_{bbox}</math>
</div>
`

	// Test with coordinate scaling: image size 1920x1080
	page, err := htmlparser.ParsePage(htmlSample,
		htmlparser.WithImageDimensions(1920, 1080),
		htmlparser.WithPageNumber(1),
	)
	if err != nil {
		t.Fatalf("ParsePage failed: %v", err)
	}

	if len(page.Blocks) != 5 {
		t.Fatalf("expected 5 blocks, got %d", len(page.Blocks))
	}

	// 1. Title Block
	b0 := page.Blocks[0]
	if b0.Label != document.LabelTitle {
		t.Errorf("block 0: expected LabelTitle, got %s", b0.Label)
	}
	if !strings.Contains(b0.Text, "Annual Engineering Report 2026") {
		t.Errorf("block 0 text mismatch: %q", b0.Text)
	}
	// BBox scaled from 100 50 900 120:
	// X: 100 * 1.92 = 192, Y: 50 * 1.08 = 54
	// XMax: 900 * 1.92 = 1728, YMax: 120 * 1.08 = 129.6
	if b0.BBox.XMin != 192.0 || b0.BBox.YMin != 54.0 {
		t.Errorf("block 0 BBox top-left unexpected: %+v", b0.BBox)
	}

	// 2. Section Header Block
	b1 := page.Blocks[1]
	if b1.Label != document.LabelSectionHeader {
		t.Errorf("block 1: expected LabelSectionHeader, got %s", b1.Label)
	}

	// 3. Text Block
	b2 := page.Blocks[2]
	if b2.Label != document.LabelText {
		t.Errorf("block 2: expected LabelText, got %s", b2.Label)
	}
	if len(b2.Lines) < 2 {
		t.Errorf("expected at least 2 lines in block 2, got %d", len(b2.Lines))
	}

	// 4. Table Block
	b3 := page.Blocks[3]
	if b3.Label != document.LabelTable {
		t.Errorf("block 3: expected LabelTable, got %s", b3.Label)
	}
	if b3.Table == nil {
		t.Fatalf("block 3: expected non-nil Table")
	}
	if b3.Table.Rows != 3 || b3.Table.Cols != 3 {
		t.Errorf("block 3 table dims: expected 3x3, got %dx%d", b3.Table.Rows, b3.Table.Cols)
	}

	// 5. Equation Block
	b4 := page.Blocks[4]
	if b4.Label != document.LabelFormula {
		t.Errorf("block 4: expected LabelFormula, got %s", b4.Label)
	}
	latex, ok := b4.Metadata["latex"].(string)
	if !ok || !strings.Contains(latex, `\mathcal{L}_{total}`) {
		t.Errorf("block 4 missing expected LaTeX formula in metadata: %v", b4.Metadata)
	}
}

func TestStreamingParser_TokenByToken(t *testing.T) {
	fullHTML := `<div data-bbox="50 100 950 200" data-label="Section-Header">Streaming Header</div><div data-bbox="50 250 950 400" data-label="Text">Streaming content paragraph.</div>`

	var blocksReceived []document.Block
	parser := htmlparser.NewStreamingParser(
		htmlparser.WithOnBlock(func(b *document.Block) {
			blocksReceived = append(blocksReceived, *b)
		}),
	)

	// Feed 3 bytes at a time simulating granular token streaming from LLM
	chunkSize := 3
	for i := 0; i < len(fullHTML); i += chunkSize {
		end := i + chunkSize
		if end > len(fullHTML) {
			end = len(fullHTML)
		}
		if err := parser.Feed(fullHTML[i:end]); err != nil {
			t.Fatalf("feed error: %v", err)
		}
	}

	page, err := parser.Finish()
	if err != nil {
		t.Fatalf("finish error: %v", err)
	}

	if len(page.Blocks) != 2 {
		t.Fatalf("expected 2 page blocks, got %d", len(page.Blocks))
	}
	if len(blocksReceived) != 2 {
		t.Fatalf("expected 2 blocks via onBlock callback, got %d", len(blocksReceived))
	}

	if blocksReceived[0].Text != "Streaming Header" {
		t.Errorf("block 0 text: %q", blocksReceived[0].Text)
	}
	if blocksReceived[1].Text != "Streaming content paragraph." {
		t.Errorf("block 1 text: %q", blocksReceived[1].Text)
	}
}

func TestStreamingParser_TruncatedOutputRecovery(t *testing.T) {
	// Truncated HTML: model stops generating abruptly without closing </div>
	truncatedHTML := `<div data-bbox="100 200 800 500" data-label="Text">Paragraph text before generation was stopped`

	page, err := htmlparser.ParsePage(truncatedHTML)
	if err != nil {
		t.Fatalf("ParsePage failed on truncated HTML: %v", err)
	}

	if len(page.Blocks) != 1 {
		t.Fatalf("expected 1 recovered block, got %d", len(page.Blocks))
	}
	if page.Blocks[0].Text != "Paragraph text before generation was stopped" {
		t.Errorf("unexpected recovered text: %q", page.Blocks[0].Text)
	}
}

func TestParseDocument(t *testing.T) {
	content := `<div data-bbox="100 200 300 400" data-label="Title">Document Title</div>`
	doc, err := htmlparser.ParseDocument(content)
	if err != nil {
		t.Fatalf("ParseDocument failed: %v", err)
	}
	if len(doc.Pages) != 1 {
		t.Fatalf("expected 1 page, got %d", len(doc.Pages))
	}
	if doc.TotalBlocks() != 1 {
		t.Fatalf("expected 1 total block, got %d", doc.TotalBlocks())
	}
}

