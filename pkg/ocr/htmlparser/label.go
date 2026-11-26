package htmlparser

import (
	"strings"

	"github.com/framadhita/go-surya-ocr/pkg/ocr/document"
	"github.com/framadhita/go-surya-ocr/pkg/ocr/prompt"
)

// ParseBlockLabel normalizes Surya 2 and standard document layout block labels
// into strongly-typed document.BlockLabel constants.
// Tolerates varying casing (e.g., "Section-Header", "section_header", "SECTION_HEADER")
// and maps synonyms appropriately.
func ParseBlockLabel(raw string) document.BlockLabel {
	cleaned := strings.TrimSpace(raw)
	if cleaned == "" {
		return document.LabelText
	}

	// Canonical lowercase comparison
	lower := strings.ToLower(cleaned)
	lower = strings.ReplaceAll(lower, "-", "_")
	lower = strings.ReplaceAll(lower, " ", "_")

	switch lower {
	case "title", "heading", "h1", "h2", "h3":
		return document.LabelTitle
	case "section_header", "section_title", "header_section", "subheader":
		return document.LabelSectionHeader
	case "text", "paragraph", "p", "body", "content":
		return document.LabelText
	case "table", "tabular":
		return document.LabelTable
	case "formula", "equation", "equation_block", "math", "latex":
		return document.LabelFormula
	case "picture", "image", "figure", "diagram", "photo", "graphic":
		return document.LabelPicture
	case "caption", "figure_caption", "table_caption":
		return document.LabelCaption
	case "list", "list_group", "list_item", "item", "ul", "ol":
		return document.LabelList
	case "footnote", "footer_note":
		return document.LabelFootnote
	case "header", "page_header", "running_head":
		return document.LabelHeader
	case "footer", "page_footer", "running_foot":
		return document.LabelFooter
	case "code_block", "code", "source_code":
		return document.LabelCodeBlock
	case "form", "form_field", "input":
		return document.LabelForm
	case "table_of_contents", "toc":
		return document.LabelTableOfContents
	case "complex_block":
		return document.LabelComplexBlock
	case "chemical_block", "chemical":
		return document.LabelChemicalBlock
	case "bibliography", "references":
		return document.LabelBibliography
	case "blank_page", "blank":
		return document.LabelBlankPage
	default:
		// Check exact match in prompt.AllLabels
		for _, std := range prompt.AllLabels {
			if strings.EqualFold(std, cleaned) {
				return document.BlockLabel(lower)
			}
		}
		return document.BlockLabel(lower)
	}
}

