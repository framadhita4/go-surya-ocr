.PHONY: all build test clean ocr help

BIN_DIR := bin
BINARY_OCR := $(BIN_DIR)/surya-ocr

all: test build

build:
	@mkdir -p $(BIN_DIR)
	go build -o $(BINARY_OCR) ./cmd/surya-ocr

test:
	go test -v -race ./...

ocr: build
	@./$(BINARY_OCR) -model $(MODEL) -mmproj $(MMPROJ) -image $(IMAGE)

clean:
	rm -rf $(BIN_DIR)

help:
	@echo "Available make targets:"
	@echo "  make build  - Build surya-ocr binary into ./bin"
	@echo "  make ocr    - Run surya-ocr (e.g. make ocr MODEL=path/to/model.gguf MMPROJ=path/to/mmproj.gguf IMAGE=path/to/doc.png)"
	@echo "  make test   - Run all unit tests with race detection"
	@echo "  make clean  - Clean compiled binaries"
