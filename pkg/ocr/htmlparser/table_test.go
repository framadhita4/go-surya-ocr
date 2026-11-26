package htmlparser_test

import (
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/ocr/htmlparser"
)

func TestParseHTMLTable_Simple(t *testing.T) {
	tableHTML := `
<table>
  <tr><th>Header 1</th><th>Header 2</th></tr>
  <tr><td>Value A</td><td>Value B</td></tr>
  <tr><td>Value C</td><td>Value D</td></tr>
</table>
`
	tbl, err := htmlparser.ParseHTMLTable(tableHTML, 1000, 1000)
	if err != nil {
		t.Fatalf("ParseHTMLTable failed: %v", err)
	}

	if tbl.Rows != 3 {
		t.Errorf("expected 3 rows, got %d", tbl.Rows)
	}
	if tbl.Cols != 2 {
		t.Errorf("expected 2 cols, got %d", tbl.Cols)
	}
	if len(tbl.Cells) != 6 {
		t.Errorf("expected 6 cells, got %d", len(tbl.Cells))
	}

	// Verify cell positions
	firstCell := tbl.Cells[0]
	if firstCell.Row != 0 || firstCell.Col != 0 || firstCell.Text != "Header 1" {
		t.Errorf("unexpected cell 0: %+v", firstCell)
	}

	lastCell := tbl.Cells[5]
	if lastCell.Row != 2 || lastCell.Col != 1 || lastCell.Text != "Value D" {
		t.Errorf("unexpected cell 5: %+v", lastCell)
	}
}

func TestParseHTMLTable_ColSpanAndRowSpan(t *testing.T) {
	// Table layout:
	// Row 0: [Merged H1 (colspan 2)] [H2]
	// Row 1: [Merged R1 (rowspan 2)] [Cell 1,1] [Cell 1,2]
	// Row 2:                         [Cell 2,1] [Cell 2,2]
	tableHTML := `
<table>
  <tr>
    <th colspan="2">Merged Header</th>
    <th>Single Header</th>
  </tr>
  <tr>
    <td rowspan="2">Spanning Row Cell</td>
    <td>Row 1 Col 1</td>
    <td>Row 1 Col 2</td>
  </tr>
  <tr>
    <td>Row 2 Col 1</td>
    <td>Row 2 Col 2</td>
  </tr>
</table>
`
	tbl, err := htmlparser.ParseHTMLTable(tableHTML, 1000, 1000)
	if err != nil {
		t.Fatalf("ParseHTMLTable failed: %v", err)
	}

	if tbl.Rows != 3 {
		t.Errorf("expected 3 rows, got %d", tbl.Rows)
	}
	if tbl.Cols != 3 {
		t.Errorf("expected 3 cols, got %d", tbl.Cols)
	}

	// Find the cell at Row 2, Col 1
	var cell21 *struct{ text string }
	for _, c := range tbl.Cells {
		if c.Row == 2 && c.Col == 1 {
			cell21 = &struct{ text string }{text: c.Text}
			break
		}
	}

	if cell21 == nil {
		t.Fatalf("cell at row 2, col 1 not found (grid layout error with rowspan)")
	}
	if cell21.text != "Row 2 Col 1" {
		t.Errorf("expected 'Row 2 Col 1', got %q", cell21.text)
	}
}

func TestParseHTMLTable_WithBBoxes(t *testing.T) {
	tableHTML := `
<table>
  <tr>
    <td data-bbox="100 200 300 400">Cell A</td>
    <td data-bbox="300 200 500 400">Cell B</td>
  </tr>
</table>
`
	tbl, err := htmlparser.ParseHTMLTable(tableHTML, 2000, 1000)
	if err != nil {
		t.Fatalf("ParseHTMLTable failed: %v", err)
	}

	if len(tbl.Cells) != 2 {
		t.Fatalf("expected 2 cells, got %d", len(tbl.Cells))
	}

	// Cell A normalized 100, 200, 300, 400 -> scaled to (200, 200, 600, 400)
	cellA := tbl.Cells[0]
	if cellA.BBox.XMin != 200 || cellA.BBox.YMin != 200 || cellA.BBox.XMax != 600 || cellA.BBox.YMax != 400 {
		t.Errorf("unexpected scaled bbox for Cell A: %+v", cellA.BBox)
	}
}

