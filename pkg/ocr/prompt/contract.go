package prompt

import (
	"fmt"
	"strings"

	"github.com/framadhita/go-surya-ocr/pkg/ocr/document"
)

// TaskType identifies the specific document processing contract for Surya 2.
type TaskType string

const (
	// TaskHighAccuracyBBox denotes full-page OCR with normalized coordinates and semantic labels.
	TaskHighAccuracyBBox TaskType = "high_accuracy_bbox"

	// TaskBlockOCR denotes isolated or cropped single-block text recognition.
	TaskBlockOCR TaskType = "block_ocr"

	// TaskLayout denotes document layout segmentation and block detection.
	TaskLayout TaskType = "layout"

	// TaskTable denotes single-table structure recognition.
	TaskTable TaskType = "table"

	// TaskTableStructure denotes fine-grained table row/column extraction.
	TaskTableStructure TaskType = "table_structure"

	// TaskRawOCR denotes raw unconditioned vision transcription.
	TaskRawOCR TaskType = "raw_ocr"

	// TaskCustom denotes user-supplied custom instructions.
	TaskCustom TaskType = "custom"
)

// Tokenizer abstracts the text encoding capability (e.g. *tokenizer.Tokenizer).
type Tokenizer interface {
	Encode(text string) ([]int, error)
}

// Contract encapsulates a structured prompt contract for Surya 2 inference.
type Contract struct {
	Task         TaskType
	SystemPrompt string
	Instruction  string
	ImageCount   int
	BBoxHint     *document.BBox
	Language     string
}

// Option configures contract properties.
type Option func(*Contract)

// WithSystemPrompt sets an optional system instruction.
func WithSystemPrompt(sys string) Option {
	return func(c *Contract) {
		c.SystemPrompt = strings.TrimSpace(sys)
	}
}

// WithInstruction overrides the default task instruction.
func WithInstruction(instr string) Option {
	return func(c *Contract) {
		c.Instruction = strings.TrimSpace(instr)
	}
}

// WithLanguage specifies a target document language hint (e.g. "en", "zh", "de").
func WithLanguage(lang string) Option {
	return func(c *Contract) {
		c.Language = strings.TrimSpace(lang)
	}
}

// WithImageCount specifies how many visual input images are included in this turn.
func WithImageCount(count int) Option {
	return func(c *Contract) {
		if count > 0 {
			c.ImageCount = count
		}
	}
}

// WithBBoxHint provides an optional bounding box context (e.g. for block-level OCR).
func WithBBoxHint(bbox document.BBox) Option {
	return func(c *Contract) {
		c.BBoxHint = &bbox
	}
}

// New creates a contract for a given TaskType with options applied.
func New(task TaskType, opts ...Option) *Contract {
	var defaultInstruction string
	switch task {
	case TaskHighAccuracyBBox:
		defaultInstruction = HighAccuracyBBoxPrompt
	case TaskBlockOCR:
		defaultInstruction = BlockPrompt
	case TaskLayout:
		defaultInstruction = LayoutPrompt
	case TaskTable:
		defaultInstruction = TablePrompt
	case TaskTableStructure:
		defaultInstruction = TableStructurePrompt
	case TaskRawOCR:
		defaultInstruction = RawOCRPrompt
	}

	c := &Contract{
		Task:        task,
		Instruction: defaultInstruction,
		ImageCount:  1,
	}

	for _, opt := range opts {
		opt(c)
	}

	return c
}

// NewHighAccuracyBBoxContract creates a contract for full-page OCR with normalized coordinates.
func NewHighAccuracyBBoxContract(opts ...Option) *Contract {
	return New(TaskHighAccuracyBBox, opts...)
}

// NewBlockOCRContract creates a contract for single-block OCR.
func NewBlockOCRContract(opts ...Option) *Contract {
	return New(TaskBlockOCR, opts...)
}

// NewLayoutContract creates a contract for document layout analysis.
func NewLayoutContract(opts ...Option) *Contract {
	return New(TaskLayout, opts...)
}

// NewTableContract creates a contract for table extraction into HTML.
func NewTableContract(opts ...Option) *Contract {
	return New(TaskTable, opts...)
}

// NewTableStructureContract creates a contract for table row/col extraction.
func NewTableStructureContract(opts ...Option) *Contract {
	return New(TaskTableStructure, opts...)
}

// NewRawOCRContract creates a contract for minimal raw OCR.
func NewRawOCRContract(opts ...Option) *Contract {
	return New(TaskRawOCR, opts...)
}

// NewCustomContract creates a contract with custom user prompt text.
func NewCustomContract(instruction string, opts ...Option) *Contract {
	c := New(TaskCustom, opts...)
	c.Instruction = strings.TrimSpace(instruction)
	return c
}

// UserContent constructs the inner user message content (image placeholders, bbox context, instructions).
func (c *Contract) UserContent() string {
	var sb strings.Builder

	// 1. Visual image placeholders: <|vision_start|><|image_pad|><|vision_end|>
	for i := 0; i < c.ImageCount; i++ {
		sb.WriteString("<|vision_start|><|image_pad|><|vision_end|>")
	}

	var textParts []string

	// 2. Task instruction
	if c.Instruction != "" {
		textParts = append(textParts, c.Instruction)
	}

	// 3. Bounding box conditioning if present
	if c.BBoxHint != nil {
		textParts = append(textParts, fmt.Sprintf("Target bbox: [x0=%d, y0=%d, x1=%d, y1=%d].",
			int(c.BBoxHint.XMin), int(c.BBoxHint.YMin), int(c.BBoxHint.XMax), int(c.BBoxHint.YMax)))
	}

	// 4. Language conditioning if present
	if c.Language != "" {
		textParts = append(textParts, fmt.Sprintf("Language: %s.", c.Language))
	}

	if len(textParts) > 0 {
		sb.WriteString(strings.Join(textParts, " "))
	}

	return sb.String()
}

// FormatPrompt constructs the complete chat-templated prompt matching Qwen3.5-VL and Surya 2 specifications:
//
//	<|im_start|>user
//	<|vision_start|><|image_pad|><|vision_end|>
//	{instruction}<|im_end|>
//	<|im_start|>assistant
func (c *Contract) FormatPrompt() string {
	var sb strings.Builder

	if c.SystemPrompt != "" {
		sb.WriteString("<|im_start|>system\n")
		sb.WriteString(c.SystemPrompt)
		sb.WriteString("<|im_end|>\n")
	}

	sb.WriteString("<|im_start|>user\n")
	sb.WriteString(c.UserContent())
	sb.WriteString("<|im_end|>\n")
	sb.WriteString("<|im_start|>assistant\n")

	return sb.String()
}

// TokenIDs tokenizes the complete prompt contract using the provided Tokenizer.
func (c *Contract) TokenIDs(tok Tokenizer) ([]int, error) {
	if tok == nil {
		return nil, fmt.Errorf("prompt: nil tokenizer provided to TokenIDs")
	}
	return tok.Encode(c.FormatPrompt())
}
