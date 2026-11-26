package htmlparser

import (
	"html"
	"regexp"
	"strconv"
	"strings"

	"github.com/framadhita/go-surya-ocr/pkg/ocr/document"
)

var (
	tagStripRegex = regexp.MustCompile(`<[^>]*>`)
	trTagRegex   = regexp.MustCompile(`(?is)<tr[^>]*>(.*?)</tr>`)
	cellTagRegex = regexp.MustCompile(`(?is)<(td|th)([^>]*)>(.*?)</(?:td|th)>`)
	attrRegex    = regexp.MustCompile(`([a-zA-Z0-9_\-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))`)
)

// RawCell holds intermediate parsed data for a table cell before 2D grid placement.
type RawCell struct {
	IsHeader bool
	RowSpan  int
	ColSpan  int
	BBoxAttr string
	Text     string
	HTML     string
}

// ParseHTMLTable parses an HTML <table> string into a structured document.Table.
// Correctly maps row and column coordinates while accounting for colspan and rowspan attributes.
// If imgWidth and imgHeight are greater than 0, any data-bbox on cells will be scaled to pixel space.
func ParseHTMLTable(tableHTML string, imgWidth, imgHeight int) (*document.Table, error) {
	trimmed := strings.TrimSpace(tableHTML)
	if trimmed == "" {
		return &document.Table{HTML: tableHTML}, nil
	}

	// Extract all <tr> rows
	trMatches := trTagRegex.FindAllStringSubmatch(trimmed, -1)
	if len(trMatches) == 0 {
		// Fallback: table without <tr> tags or single row
		return parseCellsWithoutRows(trimmed, imgWidth, imgHeight)
	}

	var rowCells [][]RawCell
	for _, trMatch := range trMatches {
		rowContent := trMatch[1]
		cellMatches := cellTagRegex.FindAllStringSubmatch(rowContent, -1)
		var cells []RawCell
		for _, cm := range cellMatches {
			tagType := strings.ToLower(cm[1])
			attrsStr := cm[2]
			content := cm[3]

			attrs := parseAttributes(attrsStr)
			rowSpan := 1
			if val, ok := attrs["rowspan"]; ok {
				if rs, err := strconv.Atoi(val); err == nil && rs > 1 {
					rowSpan = rs
				}
			}
			colSpan := 1
			if val, ok := attrs["colspan"]; ok {
				if cs, err := strconv.Atoi(val); err == nil && cs > 1 {
					colSpan = cs
				}
			}

			bboxStr := attrs["data-bbox"]
			if bboxStr == "" {
				bboxStr = attrs["bbox"]
			}

			cleanText := cleanCellText(content)

			cells = append(cells, RawCell{
				IsHeader: tagType == "th",
				RowSpan:  rowSpan,
				ColSpan:  colSpan,
				BBoxAttr: bboxStr,
				Text:     cleanText,
				HTML:     strings.TrimSpace(cm[0]),
			})
		}
		if len(cells) > 0 {
			rowCells = append(rowCells, cells)
		}
	}

	return layoutGrid(rowCells, trimmed, imgWidth, imgHeight), nil
}

// layoutGrid positions raw cells into a 2D grid resolving colspans and rowspans.
func layoutGrid(rowCells [][]RawCell, rawHTML string, imgWidth, imgHeight int) *document.Table {
	occupied := make(map[[2]int]bool)
	var finalCells []document.TableCell
	maxRow := 0
	maxCol := 0

	for r, row := range rowCells {
		c := 0
		for _, rawCell := range row {
			// Find next available column in current row
			for occupied[[2]int{r, c}] {
				c++
			}

			cellRow := r
			cellCol := c

			// Mark grid occupancy for rowspan and colspan
			for dr := 0; dr < rawCell.RowSpan; dr++ {
				for dc := 0; dc < rawCell.ColSpan; dc++ {
					targetR := r + dr
					targetC := c + dc
					occupied[[2]int{targetR, targetC}] = true
					if targetR > maxRow {
						maxRow = targetR
					}
					if targetC > maxCol {
						maxCol = targetC
					}
				}
			}

			var cellBBox document.BBox
			if rawCell.BBoxAttr != "" {
				if parsedBBox, err := ParseBBox(rawCell.BBoxAttr); err == nil {
					cellBBox = ScaleBBox(parsedBBox, imgWidth, imgHeight)
				}
			}

			docCell := document.TableCell{
				Row:     cellRow,
				Col:     cellCol,
				RowSpan: rawCell.RowSpan,
				ColSpan: rawCell.ColSpan,
				Text:    rawCell.Text,
				BBox:    cellBBox,
			}
			finalCells = append(finalCells, docCell)

			c += rawCell.ColSpan
		}
	}

	numRows := 0
	numCols := 0
	if len(finalCells) > 0 {
		numRows = maxRow + 1
		numCols = maxCol + 1
	}

	return &document.Table{
		Rows:  numRows,
		Cols:  numCols,
		Cells: finalCells,
		HTML:  rawHTML,
	}
}

// parseCellsWithoutRows handles malformed tables without <tr> tags.
func parseCellsWithoutRows(tableHTML string, imgWidth, imgHeight int) (*document.Table, error) {
	cellMatches := cellTagRegex.FindAllStringSubmatch(tableHTML, -1)
	var cells []document.TableCell
	for col, cm := range cellMatches {
		attrs := parseAttributes(cm[2])
		var cellBBox document.BBox
		if bStr, ok := attrs["data-bbox"]; ok {
			if pb, err := ParseBBox(bStr); err == nil {
				cellBBox = ScaleBBox(pb, imgWidth, imgHeight)
			}
		}

		cells = append(cells, document.TableCell{
			Row:     0,
			Col:     col,
			RowSpan: 1,
			ColSpan: 1,
			Text:    cleanCellText(cm[3]),
			BBox:    cellBBox,
		})
	}
	return &document.Table{
		Rows:  1,
		Cols:  len(cells),
		Cells: cells,
		HTML:  tableHTML,
	}, nil
}

// cleanCellText strips nested tags, unescapes entities, and collapses spaces.
func cleanCellText(raw string) string {
	noTags := tagStripRegex.ReplaceAllString(raw, " ")
	unescaped := html.UnescapeString(noTags)
	return strings.Join(strings.Fields(unescaped), " ")
}

// parseAttributes extracts a key-value map from HTML tag attribute strings.
func parseAttributes(attrStr string) map[string]string {
	result := make(map[string]string)
	matches := attrRegex.FindAllStringSubmatch(attrStr, -1)
	for _, m := range matches {
		if len(m) < 2 {
			continue
		}
		key := strings.ToLower(m[1])
		val := ""
		if len(m) > 2 && m[2] != "" {
			val = m[2]
		} else if len(m) > 3 && m[3] != "" {
			val = m[3]
		} else if len(m) > 4 && m[4] != "" {
			val = m[4]
		}
		result[key] = val
	}
	return result
}

