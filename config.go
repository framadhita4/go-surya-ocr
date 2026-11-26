package surya

// Config specifies settings for loading and initializing the Surya OCR Engine.
// Both ModelPath and MMProjPath must be explicitly defined by the consumer.
type Config struct {
	// ModelPath specifies the exact path to the Surya 2 language/decoder GGUF file
	// (e.g. "/path/to/surya-2-q4_0.gguf" or "models/surya-2.gguf"). Required.
	ModelPath string

	// MMProjPath specifies the exact path to the Surya 2 vision projector GGUF file
	// (e.g. "/path/to/surya-2-mmproj.gguf" or "models/surya-2-mmproj.gguf"). Required.
	MMProjPath string

	// MaxSeqLen is the maximum sequence length for KV caching (default: 4096).
	MaxSeqLen int
}
