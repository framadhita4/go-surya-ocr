package document

import (
	"encoding/json"
	"testing"
)

func TestDocumentJSONSerialization(t *testing.T) {
	doc := Document{
		Title: "Sample Document",
		Metadata: map[string]string{
			"source": "scan_01.png",
		},
		Pages: []Page{
			{
				PageNumber: 1,
				Width:      1000,
				Height:     1500,
				Blocks: []Block{
					{
						ID:    "block-1",
						BBox:  NewBBox(100, 150, 900, 250),
						Label: LabelTitle,
						Text:  "Deep Learning in Pure Go",
					},
					{
						ID:    "block-2",
						BBox:  NewBBox(100, 300, 900, 800),
						Label: LabelText,
						Text:  "This is a demonstration of low-latency OCR inference.",
					},
				},
			},
		},
	}

	if doc.TotalBlocks() != 2 {
		t.Errorf("expected 2 total blocks, got %d", doc.TotalBlocks())
	}

	data, err := json.Marshal(doc)
	if err != nil {
		t.Fatalf("failed to marshal document: %v", err)
	}

	var decoded Document
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("failed to unmarshal document: %v", err)
	}

	if decoded.Title != doc.Title {
		t.Errorf("expected title %q, got %q", doc.Title, decoded.Title)
	}
	if len(decoded.Pages) != 1 || len(decoded.Pages[0].Blocks) != 2 {
		t.Fatalf("unexpected structure after roundtrip: %+v", decoded)
	}
	if decoded.Pages[0].Blocks[0].Label != LabelTitle {
		t.Errorf("expected label %v, got %v", LabelTitle, decoded.Pages[0].Blocks[0].Label)
	}
}
