package gguf

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"

	"github.com/framadhita/go-surya-ocr/pkg/engine/memory"
	"github.com/framadhita/go-surya-ocr/pkg/engine/tensor"
)

var (
	ErrInvalidMagic        = errors.New("gguf: invalid magic header (expected 'GGUF')")
	ErrUnsupportedVersion  = errors.New("gguf: unsupported GGUF version")
	ErrUnexpectedEOF       = errors.New("gguf: unexpected end of file while parsing")
	ErrInvalidString       = errors.New("gguf: invalid string length or data")
	ErrUnknownValueType    = errors.New("gguf: unknown metadata value type")
	ErrTensorNotFound      = errors.New("gguf: tensor not found")
	ErrTensorOutOfBounds   = errors.New("gguf: tensor data exceeds file boundaries")
)

// DefaultAlignment is the default byte alignment for tensor data in GGUF files (32 bytes).
const DefaultAlignment uint32 = 32

// File represents a parsed GGUF model file.
type File struct {
	Header           Header
	Metadata         Metadata
	TensorInfos      []TensorInfo
	TensorIndex      map[string]*TensorInfo
	TensorDataOffset int64
	Alignment        uint32

	mmapFile *memory.MmapFile
	data     []byte
}

// OpenFile opens and parses a GGUF file from the filesystem using zero-copy memory mapping.
func OpenFile(path string) (*File, error) {
	mf, err := memory.OpenMmapFile(path)
	if err != nil {
		return nil, fmt.Errorf("gguf: open file %s: %w", path, err)
	}

	gf, err := parseBytes(mf.Data())
	if err != nil {
		_ = mf.Close()
		return nil, fmt.Errorf("gguf: parse %s: %w", path, err)
	}

	gf.mmapFile = mf
	return gf, nil
}

// ParseBytes parses a GGUF model directly from a byte slice.
func ParseBytes(data []byte) (*File, error) {
	return parseBytes(data)
}

// ParseReader parses a GGUF model from an io.ReaderAt.
func ParseReader(r io.ReaderAt, size int64) (*File, error) {
	if size <= 0 {
		return nil, errors.New("gguf: invalid reader size")
	}

	buf := make([]byte, size)
	if _, err := r.ReadAt(buf, 0); err != nil && err != io.EOF {
		return nil, fmt.Errorf("gguf: read failed: %w", err)
	}

	return parseBytes(buf)
}

// Close closes the underlying mmap mapping if opened via OpenFile.
func (f *File) Close() error {
	if f.mmapFile != nil {
		return f.mmapFile.Close()
	}
	return nil
}

// TensorInfo returns the descriptor for a named tensor if present.
func (f *File) TensorInfo(name string) (*TensorInfo, bool) {
	info, ok := f.TensorIndex[name]
	return info, ok
}

// TensorNames returns an ordered list of all tensor names contained in the file.
func (f *File) TensorNames() []string {
	names := make([]string, len(f.TensorInfos))
	for i, ti := range f.TensorInfos {
		names[i] = ti.Name
	}
	return names
}

// Tensor retrieves a zero-copy Tensor view referencing the weights of the given tensor.
func (f *File) Tensor(name string) (*tensor.Tensor, error) {
	info, ok := f.TensorIndex[name]
	if !ok {
		return nil, fmt.Errorf("%w: %q", ErrTensorNotFound, name)
	}

	absOffset := f.TensorDataOffset + int64(info.Offset)

	if f.mmapFile != nil {
		return f.mmapFile.TensorAt(absOffset, info.Shape, info.DType)
	}

	if f.data != nil {
		end := absOffset + info.ByteSize
		if end > int64(len(f.data)) {
			return nil, fmt.Errorf("%w: tensor %s [offset=%d, size=%d] > buffer size %d",
				ErrTensorOutOfBounds, name, absOffset, info.ByteSize, len(f.data))
		}
		return tensor.NewTensor(info.Shape, info.DType, f.data[absOffset:end])
	}

	return nil, errors.New("gguf: no backing memory available for tensor data")
}

// Hyperparameters extracts and standardizes hyperparameters from this GGUF file.
func (f *File) Hyperparameters() (*Hyperparameters, error) {
	return ExtractHyperparameters(f.Metadata)
}

// parseBytes parses the GGUF data from a contiguous memory buffer.
func parseBytes(data []byte) (*File, error) {
	r := &byteReader{buf: data, pos: 0}

	// 1. Read Magic
	magic, err := r.readUint32()
	if err != nil {
		return nil, err
	}
	if magic != Magic {
		return nil, fmt.Errorf("%w: got 0x%08X", ErrInvalidMagic, magic)
	}

	// 2. Read Version
	version, err := r.readUint32()
	if err != nil {
		return nil, err
	}
	if version != Version2 && version != Version3 {
		return nil, fmt.Errorf("%w: got %d", ErrUnsupportedVersion, version)
	}

	// 3. Read Counts
	tensorCount, err := r.readUint64()
	if err != nil {
		return nil, err
	}
	metadataKVCount, err := r.readUint64()
	if err != nil {
		return nil, err
	}

	header := Header{
		Magic:           magic,
		Version:         version,
		TensorCount:     tensorCount,
		MetadataKVCount: metadataKVCount,
	}

	metadata := make(Metadata, metadataKVCount)

	// 4. Read Metadata KV pairs
	for i := uint64(0); i < metadataKVCount; i++ {
		key, err := r.readString()
		if err != nil {
			return nil, fmt.Errorf("reading metadata key #%d: %w", i, err)
		}

		valType, err := r.readUint32()
		if err != nil {
			return nil, fmt.Errorf("reading metadata value type for %q: %w", key, err)
		}

		val, err := r.readValue(ValueType(valType))
		if err != nil {
			return nil, fmt.Errorf("reading metadata value for %q: %w", key, err)
		}

		metadata[key] = val
	}

	// 5. Determine Alignment
	alignment := DefaultAlignment
	if alignVal, ok := metadata.Uint32("general.alignment"); ok && alignVal > 0 {
		alignment = alignVal
	}

	// 6. Read Tensor Infos
	tensorInfos := make([]TensorInfo, tensorCount)
	tensorIndex := make(map[string]*TensorInfo, tensorCount)

	for i := uint64(0); i < tensorCount; i++ {
		name, err := r.readString()
		if err != nil {
			return nil, fmt.Errorf("reading tensor #%d name: %w", i, err)
		}

		nDims, err := r.readUint32()
		if err != nil {
			return nil, fmt.Errorf("reading tensor #%d dims count: %w", i, err)
		}

		rawDims := make([]int64, nDims)
		numElems := 1
		for d := uint32(0); d < nDims; d++ {
			dim, err := r.readUint64()
			if err != nil {
				return nil, fmt.Errorf("reading tensor #%d dim %d: %w", i, d, err)
			}
			rawDims[d] = int64(dim)
			numElems *= int(dim)
		}

		dtypeVal, err := r.readUint32()
		if err != nil {
			return nil, fmt.Errorf("reading tensor #%d dtype: %w", i, err)
		}
		dtype := tensor.DType(dtypeVal)

		offset, err := r.readUint64()
		if err != nil {
			return nil, fmt.Errorf("reading tensor #%d offset: %w", i, err)
		}

		// Convert GGML column-major dimensions [ne0, ne1, ...] to row-major shape [..., ne1, ne0]
		shape := make([]int, len(rawDims))
		for d := 0; d < len(rawDims); d++ {
			shape[d] = int(rawDims[len(rawDims)-1-d])
		}
		if len(shape) == 0 {
			shape = []int{1}
		}

		byteSize, err := dtype.ByteSizeForElements(numElems)
		if err != nil {
			return nil, fmt.Errorf("computing byte size for tensor %q: %w", name, err)
		}

		ti := TensorInfo{
			Name:       name,
			Dimensions: rawDims,
			Shape:      shape,
			DType:      dtype,
			Offset:     offset,
			ByteSize:   int64(byteSize),
		}

		tensorInfos[i] = ti
		tensorIndex[name] = &tensorInfos[i]
	}

	// 7. Calculate Tensor Data Start Offset
	curPos := int64(r.pos)
	alignMask := int64(alignment) - 1
	dataStart := (curPos + alignMask) &^ alignMask

	return &File{
		Header:           header,
		Metadata:         metadata,
		TensorInfos:      tensorInfos,
		TensorIndex:      tensorIndex,
		TensorDataOffset: dataStart,
		Alignment:        alignment,
		data:             data,
	}, nil
}

// byteReader provides fast, safe sequentially buffered reading across memory buffers.
type byteReader struct {
	buf []byte
	pos int
}

func (r *byteReader) readByte() (byte, error) {
	if r.pos >= len(r.buf) {
		return 0, ErrUnexpectedEOF
	}
	b := r.buf[r.pos]
	r.pos++
	return b, nil
}

func (r *byteReader) readBytes(n int) ([]byte, error) {
	if n < 0 || r.pos+n > len(r.buf) {
		return nil, ErrUnexpectedEOF
	}
	slice := r.buf[r.pos : r.pos+n]
	r.pos += n
	return slice, nil
}

func (r *byteReader) readUint8() (uint8, error) {
	return r.readByte()
}

func (r *byteReader) readInt8() (int8, error) {
	b, err := r.readByte()
	return int8(b), err
}

func (r *byteReader) readUint16() (uint16, error) {
	slice, err := r.readBytes(2)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint16(slice), nil
}

func (r *byteReader) readInt16() (int16, error) {
	u, err := r.readUint16()
	return int16(u), err
}

func (r *byteReader) readUint32() (uint32, error) {
	slice, err := r.readBytes(4)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(slice), nil
}

func (r *byteReader) readInt32() (int32, error) {
	u, err := r.readUint32()
	return int32(u), err
}

func (r *byteReader) readUint64() (uint64, error) {
	slice, err := r.readBytes(8)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(slice), nil
}

func (r *byteReader) readInt64() (int64, error) {
	u, err := r.readUint64()
	return int64(u), err
}

func (r *byteReader) readFloat32() (float32, error) {
	u, err := r.readUint32()
	if err != nil {
		return 0, err
	}
	return math.Float32frombits(u), nil
}

func (r *byteReader) readFloat64() (float64, error) {
	u, err := r.readUint64()
	if err != nil {
		return 0, err
	}
	return math.Float64frombits(u), nil
}

func (r *byteReader) readBool() (bool, error) {
	b, err := r.readByte()
	if err != nil {
		return false, err
	}
	return b != 0, nil
}

func (r *byteReader) readString() (string, error) {
	length, err := r.readUint64()
	if err != nil {
		return "", err
	}
	if length == 0 {
		return "", nil
	}
	if length > uint64(len(r.buf)-r.pos) {
		return "", ErrUnexpectedEOF
	}
	slice, err := r.readBytes(int(length))
	if err != nil {
		return "", err
	}
	return string(slice), nil
}

func (r *byteReader) readValue(vt ValueType) (any, error) {
	switch vt {
	case TypeUint8:
		return r.readUint8()
	case TypeInt8:
		return r.readInt8()
	case TypeUint16:
		return r.readUint16()
	case TypeInt16:
		return r.readInt16()
	case TypeUint32:
		return r.readUint32()
	case TypeInt32:
		return r.readInt32()
	case TypeFloat32:
		return r.readFloat32()
	case TypeBool:
		return r.readBool()
	case TypeString:
		return r.readString()
	case TypeUint64:
		return r.readUint64()
	case TypeInt64:
		return r.readInt64()
	case TypeFloat64:
		return r.readFloat64()
	case TypeArray:
		elemTypeVal, err := r.readUint32()
		if err != nil {
			return nil, err
		}
		count, err := r.readUint64()
		if err != nil {
			return nil, err
		}
		return r.readArray(ValueType(elemTypeVal), count)
	default:
		return nil, fmt.Errorf("%w: %d", ErrUnknownValueType, vt)
	}
}

func (r *byteReader) readArray(elemType ValueType, count uint64) (any, error) {
	switch elemType {
	case TypeString:
		arr := make([]string, count)
		for i := uint64(0); i < count; i++ {
			s, err := r.readString()
			if err != nil {
				return nil, err
			}
			arr[i] = s
		}
		return arr, nil

	case TypeInt32:
		arr := make([]int32, count)
		for i := uint64(0); i < count; i++ {
			v, err := r.readInt32()
			if err != nil {
				return nil, err
			}
			arr[i] = v
		}
		return arr, nil

	case TypeUint32:
		arr := make([]uint32, count)
		for i := uint64(0); i < count; i++ {
			v, err := r.readUint32()
			if err != nil {
				return nil, err
			}
			arr[i] = v
		}
		return arr, nil

	case TypeFloat32:
		arr := make([]float32, count)
		for i := uint64(0); i < count; i++ {
			v, err := r.readFloat32()
			if err != nil {
				return nil, err
			}
			arr[i] = v
		}
		return arr, nil

	case TypeFloat64:
		arr := make([]float64, count)
		for i := uint64(0); i < count; i++ {
			v, err := r.readFloat64()
			if err != nil {
				return nil, err
			}
			arr[i] = v
		}
		return arr, nil

	case TypeInt64:
		arr := make([]int64, count)
		for i := uint64(0); i < count; i++ {
			v, err := r.readInt64()
			if err != nil {
				return nil, err
			}
			arr[i] = v
		}
		return arr, nil

	case TypeUint64:
		arr := make([]uint64, count)
		for i := uint64(0); i < count; i++ {
			v, err := r.readUint64()
			if err != nil {
				return nil, err
			}
			arr[i] = v
		}
		return arr, nil

	case TypeBool:
		arr := make([]bool, count)
		for i := uint64(0); i < count; i++ {
			v, err := r.readBool()
			if err != nil {
				return nil, err
			}
			arr[i] = v
		}
		return arr, nil

	case TypeUint8:
		arr := make([]uint8, count)
		for i := uint64(0); i < count; i++ {
			v, err := r.readUint8()
			if err != nil {
				return nil, err
			}
			arr[i] = v
		}
		return arr, nil

	case TypeInt8:
		arr := make([]int8, count)
		for i := uint64(0); i < count; i++ {
			v, err := r.readInt8()
			if err != nil {
				return nil, err
			}
			arr[i] = v
		}
		return arr, nil

	default:
		// Generic fallback array
		arr := make([]any, count)
		for i := uint64(0); i < count; i++ {
			v, err := r.readValue(elemType)
			if err != nil {
				return nil, err
			}
			arr[i] = v
		}
		return arr, nil
	}
}

