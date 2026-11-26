package htmlparser

import (
	"fmt"
	"html"
	"io"
	"strconv"
	"strings"

	"github.com/framadhita/go-surya-ocr/pkg/ocr/document"
)

// Option defines a functional configuration option for the parser.
type Option func(*StreamingParser)

// WithImageDimensions configures the image width and height for coordinate scaling.
// When set to positive values, bounding boxes are converted from Surya's normalized
// 0-1000 coordinate space to pixel coordinates.
func WithImageDimensions(width, height int) Option {
	return func(p *StreamingParser) {
		p.imgWidth = width
		p.imgHeight = height
	}
}

// WithPageNumber sets the page number of the resulting document.Page (defaults to 1).
func WithPageNumber(pageNumber int) Option {
	return func(p *StreamingParser) {
		p.pageNumber = pageNumber
	}
}

// WithOnBlock sets a streaming callback that fires whenever a block is completely parsed.
func WithOnBlock(fn func(*document.Block)) Option {
	return func(p *StreamingParser) {
		p.onBlock = fn
	}
}

// WithOnTableCell sets a streaming callback that fires for each parsed table cell.
func WithOnTableCell(fn func(*document.TableCell)) Option {
	return func(p *StreamingParser) {
		p.onTableCell = fn
	}
}

var _ io.Writer = (*StreamingParser)(nil)

// activeBlockState holds the in-progress block during streaming parsing.
type activeBlockState struct {
	id          string
	label       document.BlockLabel
	rawLabel    string
	normBBox    document.BBox
	hasBBox     bool
	confidence  float64
	attrs       map[string]string
	textBuf     strings.Builder
	lineBuf     strings.Builder
	lines       []string
	inTable     bool
	tableBuf    strings.Builder
	inMath      bool
	mathBuf     strings.Builder
	mathFormulas []string
}

// StreamingParser implements an incremental, streaming HTML parser designed
// for on-the-fly parsing of Surya 2 Vision-Language Model generation outputs.
type StreamingParser struct {
	imgWidth    int
	imgHeight   int
	pageNumber  int
	onBlock     func(*document.Block)
	onTableCell func(*document.TableCell)

	page        *document.Page
	rawHTMLBuf  strings.Builder
	activeBlock *activeBlockState

	// Streaming buffer for token reconstruction
	streamBuf   strings.Builder
}

// NewStreamingParser creates a new StreamingParser configured with options.
func NewStreamingParser(opts ...Option) *StreamingParser {
	p := &StreamingParser{
		pageNumber: 1,
		page: &document.Page{
			PageNumber: 1,
			Blocks:     make([]document.Block, 0),
		},
	}
	for _, opt := range opts {
		opt(p)
	}
	p.page.PageNumber = p.pageNumber
	p.page.Width = p.imgWidth
	p.page.Height = p.imgHeight
	return p
}

// Write implements io.Writer, enabling direct piping of model output streams.
func (p *StreamingParser) Write(b []byte) (int, error) {
	err := p.Feed(string(b))
	if err != nil {
		return 0, err
	}
	return len(b), nil
}

// Feed receives an incremental text chunk (one or more tokens) from the model.
func (p *StreamingParser) Feed(chunk string) error {
	p.rawHTMLBuf.WriteString(chunk)
	p.streamBuf.WriteString(chunk)
	p.processStream()
	return nil
}

// processStream consumes complete HTML tags and text segments from streamBuf.
func (p *StreamingParser) processStream() {
	for {
		buf := p.streamBuf.String()
		ltIdx := strings.IndexByte(buf, '<')
		if ltIdx < 0 {
			// No '<' in buffer, characters are text
			if len(buf) > 0 {
				p.handleText(buf)
				p.streamBuf.Reset()
			}
			return
		}

		// If there is text before the '<', process it
		if ltIdx > 0 {
			p.handleText(buf[:ltIdx])
			p.streamBuf.Reset()
			p.streamBuf.WriteString(buf[ltIdx:])
			buf = p.streamBuf.String()
		}

		// Look for closing '>' of tag
		gtIdx := strings.IndexByte(buf, '>')
		if gtIdx < 0 {
			// Incomplete tag split across stream chunks, await next Feed
			return
		}

		tagContent := buf[1:gtIdx]
		p.streamBuf.Reset()
		p.streamBuf.WriteString(buf[gtIdx+1:])

		p.handleTag(tagContent)
	}
}

// handleTag parses and executes actions for an HTML tag.
func (p *StreamingParser) handleTag(rawTag string) {
	trimmed := strings.TrimSpace(rawTag)
	if trimmed == "" {
		return
	}

	// Handle comments: <!-- ... -->
	if strings.HasPrefix(trimmed, "!--") {
		return
	}

	isClosing := strings.HasPrefix(trimmed, "/")
	if isClosing {
		tagName := strings.ToLower(strings.TrimSpace(trimmed[1:]))
		p.handleClosingTag(tagName)
		return
	}

	// Self-closing check
	isSelfClosing := strings.HasSuffix(trimmed, "/")
	content := trimmed
	if isSelfClosing {
		content = strings.TrimSpace(strings.TrimSuffix(content, "/"))
	}

	// Extract tag name and attributes
	parts := strings.SplitN(content, " ", 2)
	tagName := strings.ToLower(parts[0])
	var attrStr string
	if len(parts) > 1 {
		attrStr = parts[1]
	}

	p.handleOpeningTag(tagName, attrStr, isSelfClosing)
}

// handleOpeningTag handles start tags like <div ...>, <table>, <math>, <p>, <br>.
func (p *StreamingParser) handleOpeningTag(tagName, attrStr string, isSelfClosing bool) {
	attrs := parseAttributes(attrStr)

	// Check if this tag defines a Surya block container (usually <div data-bbox="..." data-label="...">)
	_, hasBBox := attrs["data-bbox"]
	if !hasBBox {
		_, hasBBox = attrs["bbox"]
	}
	_, hasLabel := attrs["data-label"]

	isSuryaBlock := tagName == "div" && (hasBBox || hasLabel)

	if isSuryaBlock {
		// If there is an existing active block, finalize it first
		if p.activeBlock != nil {
			p.finalizeActiveBlock()
		}

		// Initialize new block
		state := &activeBlockState{
			attrs: attrs,
		}

		if bboxVal, ok := attrs["data-bbox"]; ok {
			if b, err := ParseBBox(bboxVal); err == nil {
				state.normBBox = b
				state.hasBBox = true
			}
		} else if bboxVal, ok := attrs["bbox"]; ok {
			if b, err := ParseBBox(bboxVal); err == nil {
				state.normBBox = b
				state.hasBBox = true
			}
		}

		rawLbl := ""
		if lblVal, ok := attrs["data-label"]; ok {
			rawLbl = lblVal
			state.label = ParseBlockLabel(lblVal)
		} else {
			state.label = document.LabelText
		}
		state.rawLabel = rawLbl

		if idVal, ok := attrs["id"]; ok {
			state.id = idVal
		} else if idVal, ok := attrs["data-id"]; ok {
			state.id = idVal
		}

		if confVal, ok := attrs["data-confidence"]; ok {
			if c, err := strconv.ParseFloat(confVal, 64); err == nil {
				state.confidence = c
			}
		}

		p.activeBlock = state
		if isSelfClosing {
			p.finalizeActiveBlock()
		}
		return
	}

	// If inside a block, handle nested elements
	if p.activeBlock != nil {
		if p.activeBlock.inTable {
			p.activeBlock.tableBuf.WriteString("<" + tagName)
			if attrStr != "" {
				p.activeBlock.tableBuf.WriteString(" " + attrStr)
			}
			if isSelfClosing {
				p.activeBlock.tableBuf.WriteString("/>")
			} else {
				p.activeBlock.tableBuf.WriteString(">")
			}
			return
		}

		if p.activeBlock.inMath {
			p.activeBlock.mathBuf.WriteString("<" + tagName)
			if attrStr != "" {
				p.activeBlock.mathBuf.WriteString(" " + attrStr)
			}
			p.activeBlock.mathBuf.WriteString(">")
			return
		}

		switch tagName {
		case "table":
			p.activeBlock.inTable = true
			p.activeBlock.tableBuf.Reset()
			p.activeBlock.tableBuf.WriteString("<table")
			if attrStr != "" {
				p.activeBlock.tableBuf.WriteString(" " + attrStr)
			}
			p.activeBlock.tableBuf.WriteString(">")
			if p.activeBlock.label == document.LabelText {
				p.activeBlock.label = document.LabelTable
			}
		case "math", "formula":
			p.activeBlock.inMath = true
			p.activeBlock.mathBuf.Reset()
			if p.activeBlock.label == document.LabelText {
				p.activeBlock.label = document.LabelFormula
			}
		case "br":
			p.flushLine()
		case "p", "tr", "li":
			p.flushLine()
		}
	} else if tagName == "table" {
		// Standalone table without wrapping <div>
		state := &activeBlockState{
			label:   document.LabelTable,
			inTable: true,
			attrs:   attrs,
		}
		state.tableBuf.WriteString("<table")
		if attrStr != "" {
			state.tableBuf.WriteString(" " + attrStr)
		}
		state.tableBuf.WriteString(">")
		p.activeBlock = state
	}
}

// handleClosingTag handles end tags like </div>, </table>, </math>, </p>.
func (p *StreamingParser) handleClosingTag(tagName string) {
	if p.activeBlock == nil {
		return
	}

	if p.activeBlock.inTable {
		p.activeBlock.tableBuf.WriteString("</" + tagName + ">")
		if tagName == "table" {
			p.activeBlock.inTable = false
		}
		return
	}

	if p.activeBlock.inMath {
		if tagName == "math" || tagName == "formula" {
			p.activeBlock.inMath = false
			mathContent := CleanFormula(p.activeBlock.mathBuf.String())
			if mathContent != "" {
				p.activeBlock.mathFormulas = append(p.activeBlock.mathFormulas, mathContent)
				if p.activeBlock.textBuf.Len() > 0 {
					p.activeBlock.textBuf.WriteString(" ")
				}
				p.activeBlock.textBuf.WriteString(mathContent)
				p.activeBlock.lineBuf.WriteString(mathContent)
			}
		} else {
			p.activeBlock.mathBuf.WriteString("</" + tagName + ">")
		}
		return
	}

	switch tagName {
	case "div":
		p.finalizeActiveBlock()
	case "p", "tr", "li":
		p.flushLine()
	}
}

// handleText handles character data outside of tag definitions.
func (p *StreamingParser) handleText(text string) {
	if p.activeBlock == nil {
		return
	}

	if p.activeBlock.inTable {
		p.activeBlock.tableBuf.WriteString(text)
		return
	}

	if p.activeBlock.inMath {
		p.activeBlock.mathBuf.WriteString(text)
		return
	}

	decoded := html.UnescapeString(text)
	p.activeBlock.textBuf.WriteString(decoded)
	p.activeBlock.lineBuf.WriteString(decoded)
}

// flushLine commits characters in lineBuf into lines slice.
func (p *StreamingParser) flushLine() {
	if p.activeBlock == nil {
		return
	}
	line := strings.TrimSpace(p.activeBlock.lineBuf.String())
	if line != "" {
		p.activeBlock.lines = append(p.activeBlock.lines, line)
	}
	p.activeBlock.lineBuf.Reset()
}

// finalizeActiveBlock transforms activeBlockState into a document.Block and commits it.
func (p *StreamingParser) finalizeActiveBlock() {
	if p.activeBlock == nil {
		return
	}

	p.flushLine()
	state := p.activeBlock
	p.activeBlock = nil

	// Check math expressions in accumulated text
	fullText := strings.TrimSpace(state.textBuf.String())
	inlineMaths := ExtractLaTeXMath(fullText)
	for _, m := range inlineMaths {
		state.mathFormulas = append(state.mathFormulas, m)
	}

	// Prepare metadata
	metadata := make(map[string]any)
	for k, v := range state.attrs {
		metadata[k] = v
	}
	if state.rawLabel != "" {
		metadata["raw_label"] = state.rawLabel
	}
	if state.hasBBox {
		metadata["normalized_bbox"] = state.normBBox
	}
	if len(state.mathFormulas) > 0 {
		metadata["formulas"] = state.mathFormulas
		metadata["latex"] = state.mathFormulas[0]
		if state.label == document.LabelText {
			state.label = document.LabelFormula
		}
	}

	// Build BBox (scaled to pixel space if dimensions configured)
	var finalBBox document.BBox
	if state.hasBBox {
		finalBBox = ScaleBBox(state.normBBox, p.imgWidth, p.imgHeight)
	}

	// Table parsing if table buffer contains content
	var tableObj *document.Table
	if state.tableBuf.Len() > 0 {
		parsedTable, err := ParseHTMLTable(state.tableBuf.String(), p.imgWidth, p.imgHeight)
		if err == nil {
			tableObj = parsedTable
			state.label = document.LabelTable
			if fullText == "" {
				// Synthesize text from table cells
				var tableWords []string
				for _, c := range parsedTable.Cells {
					if c.Text != "" {
						tableWords = append(tableWords, c.Text)
					}
					if p.onTableCell != nil {
						p.onTableCell(&c)
					}
				}
				fullText = strings.Join(tableWords, " ")
			}
		}
	}

	// Prepare lines
	var finalLines []string
	if len(state.lines) > 0 {
		finalLines = state.lines
	} else if fullText != "" {
		// Split by newline if present
		rawLines := strings.Split(fullText, "\n")
		for _, rl := range rawLines {
			trimmed := strings.TrimSpace(rl)
			if trimmed != "" {
				finalLines = append(finalLines, trimmed)
			}
		}
	}

	block := document.Block{
		ID:         state.id,
		BBox:       finalBBox,
		Label:      state.label,
		Text:       fullText,
		Lines:      finalLines,
		Confidence: state.confidence,
		Table:      tableObj,
		Metadata:   metadata,
	}

	if p.onBlock != nil {
		p.onBlock(&block)
	}

	p.page.Blocks = append(p.page.Blocks, block)
}

// Finish completes stream parsing, flushes any trailing active block or buffer,
// and returns the constructed document.Page.
func (p *StreamingParser) Finish() (*document.Page, error) {
	// Flush any remaining characters in streamBuf
	rem := p.streamBuf.String()
	if len(rem) > 0 {
		p.handleText(rem)
		p.streamBuf.Reset()
	}

	if p.activeBlock != nil {
		p.finalizeActiveBlock()
	}

	p.page.RawHTML = p.rawHTMLBuf.String()
	return p.page, nil
}

// Page returns the current state of the parsed Page.
func (p *StreamingParser) Page() *document.Page {
	return p.page
}

// ParsePage is a convenient top-level function to parse an entire HTML string into a document.Page.
func ParsePage(htmlContent string, opts ...Option) (*document.Page, error) {
	parser := NewStreamingParser(opts...)
	if err := parser.Feed(htmlContent); err != nil {
		return nil, fmt.Errorf("htmlparser: feed failed: %w", err)
	}
	return parser.Finish()
}

// ParseDocument parses HTML content into a document.Document structure.
// Handles single-page and multi-page documents (delimited by page containers).
func ParseDocument(htmlContent string, opts ...Option) (*document.Document, error) {
	page, err := ParsePage(htmlContent, opts...)
	if err != nil {
		return nil, err
	}

	doc := &document.Document{
		Pages: []document.Page{*page},
	}
	return doc, nil
}

// ExtractBlocks is a convenience function that returns parsed blocks from HTML.
func ExtractBlocks(htmlContent string, opts ...Option) ([]document.Block, error) {
	page, err := ParsePage(htmlContent, opts...)
	if err != nil {
		return nil, err
	}
	return page.Blocks, nil
}
