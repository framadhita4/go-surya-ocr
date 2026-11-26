package prompt

// Exact Surya 2 training prompt contracts.
// In Surya 2, a unified 650M Vision-Language Model handles multiple document understanding
// tasks (full-page OCR, block recognition, layout analysis, table extraction) by strictly
// adhering to these prompt strings established during model training.
const (
	// HighAccuracyBBoxPrompt is the exact training contract used by Surya 2 for full-page OCR.
	// Instructs the model to output structured HTML where every detected block is a <div>
	// with data-label and data-bbox (x0 y0 x1 y1, normalized to 0-1000).
	HighAccuracyBBoxPrompt = "OCR this image to HTML. Each block is a div with data-label and data-bbox (x0 y0 x1 y1, normalized 0-1000)."

	// BlockPrompt is the exact contract used for cropped or isolated single-block OCR.
	BlockPrompt = "OCR this block image to HTML."

	// LayoutPrompt instructs the model to arrange the document into layout blocks with normalized bboxes and semantic labels.
	LayoutPrompt = "OCR this image to HTML, arranged as layout blocks. Each layout block should be a div with the data-bbox attribute representing the bounding box of the block in x0 y0 x1 y1 format. Bboxes are normalized 0-1000. The data-label attribute is the label for the block."

	// TablePrompt is the contract for extracting an isolated table into structured HTML format.
	TablePrompt = "OCR this table image to HTML."

	// TableStructurePrompt instructs the model to extract complex table rows and columns.
	TableStructurePrompt = "Extract the table in this image to HTML format with rows and columns."

	// RawOCRPrompt is an empty instruction used in minimal single-image direct transcription mode.
	RawOCRPrompt = ""
)

// Supported Surya 2 document layout block labels.
const (
	LabelCaption         = "Caption"
	LabelFootnote        = "Footnote"
	LabelEquationBlock   = "Equation-Block"
	LabelListGroup       = "List-Group"
	LabelPageHeader      = "Page-Header"
	LabelPageFooter      = "Page-Footer"
	LabelImage           = "Image"
	LabelSectionHeader   = "Section-Header"
	LabelTable           = "Table"
	LabelText            = "Text"
	LabelComplexBlock    = "Complex-Block"
	LabelCodeBlock       = "Code-Block"
	LabelForm            = "Form"
	LabelTableOfContents = "Table-Of-Contents"
	LabelFigure          = "Figure"
	LabelChemicalBlock   = "Chemical-Block"
	LabelDiagram         = "Diagram"
	LabelBibliography    = "Bibliography"
	LabelBlankPage       = "Blank-Page"
)

// AllLabels returns the list of all standard Surya 2 layout block labels.
var AllLabels = []string{
	LabelCaption,
	LabelFootnote,
	LabelEquationBlock,
	LabelListGroup,
	LabelPageHeader,
	LabelPageFooter,
	LabelImage,
	LabelSectionHeader,
	LabelTable,
	LabelText,
	LabelComplexBlock,
	LabelCodeBlock,
	LabelForm,
	LabelTableOfContents,
	LabelFigure,
	LabelChemicalBlock,
	LabelDiagram,
	LabelBibliography,
	LabelBlankPage,
}

// IsValidLabel checks if a given string corresponds to a valid Surya 2 layout label.
func IsValidLabel(label string) bool {
	switch label {
	case LabelCaption, LabelFootnote, LabelEquationBlock, LabelListGroup,
		LabelPageHeader, LabelPageFooter, LabelImage, LabelSectionHeader,
		LabelTable, LabelText, LabelComplexBlock, LabelCodeBlock,
		LabelForm, LabelTableOfContents, LabelFigure, LabelChemicalBlock,
		LabelDiagram, LabelBibliography, LabelBlankPage:
		return true
	default:
		return false
	}
}

