package ocr

import (
	surya "github.com/framadhita/go-surya-ocr"
)

// Re-export core engine types and functions from the root module
// for users importing github.com/framadhita/go-surya-ocr/pkg/ocr.
type (
	Engine         = surya.Engine
	Config         = surya.Config
	Result         = surya.Result
	Task           = surya.Task
	ProcessOptions = surya.ProcessOptions
	Option         = surya.Option
)

const (
	TaskFullPage = surya.TaskFullPage
	TaskBlock    = surya.TaskBlock
	TaskLayout   = surya.TaskLayout
	TaskTable    = surya.TaskTable
)

var (
	Load                  = surya.Load
	LoadModel             = surya.LoadModel
	WithTask              = surya.WithTask
	WithMaxTokens         = surya.WithMaxTokens
	WithRepeatPenalty     = surya.WithRepeatPenalty
	WithRepetitionPenalty = surya.WithRepetitionPenalty
	WithStream            = surya.WithStream
	WithProgress          = surya.WithProgress
	ErrEngineClosed       = surya.ErrEngineClosed
	ErrMissingModelPath   = surya.ErrMissingModelPath
	ErrMissingMMProjPath  = surya.ErrMissingMMProjPath
	ErrModelNotFound      = surya.ErrModelNotFound
	ErrInvalidImage       = surya.ErrInvalidImage
)
