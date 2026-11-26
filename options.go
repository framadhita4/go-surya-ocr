package surya

// Task specifies the OCR task contract.
type Task string

const (
	// TaskFullPage extracts full-page OCR text and bounding boxes (default).
	TaskFullPage Task = "full_page"

	// TaskBlock extracts text by document blocks.
	TaskBlock Task = "block"

	// TaskLayout extracts document layout structure and regions.
	TaskLayout Task = "layout"

	// TaskTable extracts tabular structures and cell coordinates.
	TaskTable Task = "table"
)

// ProcessOptions holds configuration for an OCR recognition run.
type ProcessOptions struct {
	// Task specifies the OCR contract to use (default: TaskFullPage).
	Task Task

	// MaxTokens is the maximum number of tokens to generate (default: 512).
	MaxTokens int

	// RepetitionPenalty penalizes repeated tokens to avoid loops (default: 1.15).
	RepetitionPenalty float32

	// Stream is an optional callback invoked for each generated token piece in real-time.
	// Return false to halt generation early.
	Stream func(token string) bool

	// Progress is an optional callback reporting token prefill progress (current, total).
	Progress func(current, total int)
}

func defaultOptions() ProcessOptions {
	return ProcessOptions{
		Task:              TaskFullPage,
		MaxTokens:         512,
		RepetitionPenalty: 1.15,
	}
}

// Option modifies ProcessOptions.
type Option func(*ProcessOptions)

// WithTask sets the OCR task.
func WithTask(t Task) Option {
	return func(o *ProcessOptions) {
		o.Task = t
	}
}

// WithMaxTokens sets the maximum tokens to generate.
func WithMaxTokens(maxTokens int) Option {
	return func(o *ProcessOptions) {
		if maxTokens > 0 {
			o.MaxTokens = maxTokens
		}
	}
}

// WithRepeatPenalty sets the repetition penalty (1.0 disables).
func WithRepeatPenalty(penalty float32) Option {
	return func(o *ProcessOptions) {
		if penalty >= 1.0 {
			o.RepetitionPenalty = penalty
		}
	}
}

// WithRepetitionPenalty is an alias for WithRepeatPenalty.
func WithRepetitionPenalty(penalty float32) Option {
	return WithRepeatPenalty(penalty)
}

// WithStream sets a streaming callback for real-time token reception.
func WithStream(stream func(token string) bool) Option {
	return func(o *ProcessOptions) {
		o.Stream = stream
	}
}

// WithProgress sets a callback for prefill progress tracking.
func WithProgress(progress func(current, total int)) Option {
	return func(o *ProcessOptions) {
		o.Progress = progress
	}
}
