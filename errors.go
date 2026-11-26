package surya

import "errors"

var (
	// ErrEngineClosed is returned when an operation is performed on a closed Engine.
	ErrEngineClosed = errors.New("surya: engine is closed")

	// ErrMissingModelPath is returned when ModelPath is empty.
	ErrMissingModelPath = errors.New("surya: ModelPath is required")

	// ErrMissingMMProjPath is returned when MMProjPath is empty.
	ErrMissingMMProjPath = errors.New("surya: MMProjPath is required")

	// ErrModelNotFound is returned when specified model files cannot be found on disk.
	ErrModelNotFound = errors.New("surya: model file not found")

	// ErrInvalidImage is returned when an image is nil or cannot be decoded.
	ErrInvalidImage = errors.New("surya: invalid or undecodable image")
)
