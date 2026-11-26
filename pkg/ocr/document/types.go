package document

// BlockLabel represents the classification label of a document block.
type BlockLabel string

const (
	LabelText          BlockLabel = "text"
	LabelTitle         BlockLabel = "title"
	LabelSectionHeader BlockLabel = "section_header"
	LabelTable         BlockLabel = "table"
	LabelFormula       BlockLabel = "formula"
	LabelPicture       BlockLabel = "picture"
	LabelCaption       BlockLabel = "caption"
	LabelList          BlockLabel = "list"
	LabelFootnote      BlockLabel = "footnote"
	LabelHeader        BlockLabel = "header"
	LabelFooter        BlockLabel = "footer"
	LabelCodeBlock     BlockLabel = "code_block"
	LabelForm          BlockLabel = "form"
	LabelTableOfContents BlockLabel = "table_of_contents"
	LabelComplexBlock  BlockLabel = "complex_block"
	LabelChemicalBlock BlockLabel = "chemical_block"
	LabelBibliography  BlockLabel = "bibliography"
	LabelBlankPage     BlockLabel = "blank_page"
)

// Point represents a 2D coordinate in document or image space.
type Point struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
}

// TableCell represents a single cell within a structured table.
type TableCell struct {
	Row     int    `json:"row"`
	Col     int    `json:"col"`
	RowSpan int    `json:"row_span,omitempty"`
	ColSpan int    `json:"col_span,omitempty"`
	Text    string `json:"text"`
	BBox    BBox   `json:"bbox"`
}

// Table represents a detected structured table.
type Table struct {
	Rows  int         `json:"rows"`
	Cols  int         `json:"cols"`
	Cells []TableCell `json:"cells"`
	HTML  string      `json:"html,omitempty"`
}

// Block represents a recognized document block (paragraph, heading, table, etc.).
type Block struct {
	ID         string         `json:"id,omitempty"`
	BBox       BBox           `json:"bbox"`
	Label      BlockLabel     `json:"label"`
	Text       string         `json:"text"`
	Lines      []string       `json:"lines,omitempty"`
	Confidence float64        `json:"confidence,omitempty"`
	Table      *Table         `json:"table,omitempty"`
	Metadata   map[string]any `json:"metadata,omitempty"`
}

// Page represents a single page in a document with its recognized elements.
type Page struct {
	PageNumber int     `json:"page_number"`
	Width      int     `json:"width"`
	Height     int     `json:"height"`
	Blocks     []Block `json:"blocks"`
	RawHTML    string  `json:"raw_html,omitempty"`
}

// Document represents a complete document with one or more pages.
type Document struct {
	Title    string            `json:"title,omitempty"`
	Metadata map[string]string `json:"metadata,omitempty"`
	Pages    []Page            `json:"pages"`
}

// TotalBlocks returns the aggregate block count across all pages.
func (d *Document) TotalBlocks() int {
	total := 0
	for _, page := range d.Pages {
		total += len(page.Blocks)
	}
	return total
}
