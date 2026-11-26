package tokenizer

import (
	"errors"
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/framadhita/go-surya-ocr/pkg/format/gguf"
)

var (
	ErrVocabEmpty     = errors.New("tokenizer: vocabulary is empty")
	ErrTokenNotFound  = errors.New("tokenizer: token not found in vocabulary")
	ErrInvalidTokenID = errors.New("tokenizer: token ID out of range")
	ErrEncodingFailed = errors.New("tokenizer: encoding failed")
)

// SpecialTokens defines the standard special token IDs for Qwen / Surya models.
type SpecialTokens struct {
	EndOfText   int // <|endoftext|>
	ImStart     int // <|im_start|>
	ImEnd       int // <|im_end|>
	VisionStart int // <|vision_start|>
	VisionEnd   int // <|vision_end|>
	ImagePad    int // <|image_pad|>
	VideoPad    int // <|video_pad|>
	BoxStart    int // <|box_start|>
	BoxEnd      int // <|box_end|>
	QuadStart   int // <|quad_start|>
	QuadEnd     int // <|quad_end|>
	Unknown     int // <unk>
	Padding     int // Padding token ID
	EOS         int // End of sequence stop token ID (typically <|im_end|>)
	BOS         int // Beginning of sequence token ID
}

// IsSpecial returns true if the token ID is any of the known special tokens.
func (st *SpecialTokens) IsSpecial(id int) bool {
	return id == st.EndOfText ||
		id == st.ImStart ||
		id == st.ImEnd ||
		id == st.VisionStart ||
		id == st.VisionEnd ||
		id == st.ImagePad ||
		id == st.VideoPad ||
		id == st.BoxStart ||
		id == st.BoxEnd ||
		id == st.QuadStart ||
		id == st.QuadEnd ||
		id == st.Unknown
}

// IsStop returns true if the token ID is a generation stop token (<|im_end|> or <|endoftext|>).
func (st *SpecialTokens) IsStop(id int) bool {
	return id == st.ImEnd || id == st.EndOfText || id == st.EOS
}

// Tokenizer represents a Qwen BPE tokenizer with Surya-specific multimodal & OCR tokens.
type Tokenizer struct {
	vocab          []string
	tokenToID      map[string]int
	tokenTypes     []int32
	specialTokens  SpecialTokens
	specialIDs     map[int]bool
	specialStrings map[string]int
	merges         []string
	mergeRanks     map[string]int

	byteToUnicode [256]rune
	unicodeToByte map[rune]byte

	specialTrie *trieNode
	addedTrie   *trieNode
	vocabTrie   *trieNode
	bpeTrie     *trieNode

	chatTemplate string
}

// New creates a new Tokenizer from raw vocabulary arrays.
func New(tokens []string, tokenTypes []int32, merges []string, special SpecialTokens) *Tokenizer {
	tokenToID := make(map[string]int, len(tokens))
	for i, t := range tokens {
		tokenToID[t] = i
	}

	mergeRanks := make(map[string]int, len(merges))
	for i, m := range merges {
		mergeRanks[m] = i
	}

	b2u, u2b := buildByteToUnicode()

	specialIDs := make(map[int]bool)
	specialStrings := make(map[string]int)
	specialTrie := newTrie()
	addedTrie := newTrie()
	vocabTrie := newTrie()
	bpeTrie := newTrie()

	registerSpecial := func(s string, id int) {
		if id >= 0 && id < len(tokens) {
			specialIDs[id] = true
			specialStrings[s] = id
			specialTrie.insert(s, id)
		}
	}

	registerSpecial("<|endoftext|>", special.EndOfText)
	registerSpecial("<|im_start|>", special.ImStart)
	registerSpecial("<|im_end|>", special.ImEnd)
	registerSpecial("<|vision_start|>", special.VisionStart)
	registerSpecial("<|vision_end|>", special.VisionEnd)
	registerSpecial("<|image_pad|>", special.ImagePad)
	registerSpecial("<|video_pad|>", special.VideoPad)
	registerSpecial("<|box_start|>", special.BoxStart)
	registerSpecial("<|box_end|>", special.BoxEnd)
	registerSpecial("<|quad_start|>", special.QuadStart)
	registerSpecial("<|quad_end|>", special.QuadEnd)
	registerSpecial("<unk>", special.Unknown)

	for i, t := range tokens {
		var tType int32 = 1
		if i < len(tokenTypes) {
			tType = tokenTypes[i]
		}

		if specialIDs[i] || tType == 3 || (strings.HasPrefix(t, "<|") && strings.HasSuffix(t, "|>")) {
			specialIDs[i] = true
			specialStrings[t] = i
			specialTrie.insert(t, i)
		} else if tType == 4 || len(t) > 1 {
			// Added tokens (user-defined tokens like <div ..., block, 1000)
			addedTrie.insert(t, i)
			vocabTrie.insert(t, i)
			bpeTrie.insert(t, i)
		} else {
			vocabTrie.insert(t, i)
			bpeTrie.insert(t, i)
		}
	}

	return &Tokenizer{
		vocab:          tokens,
		tokenToID:      tokenToID,
		tokenTypes:     tokenTypes,
		specialTokens:  special,
		specialIDs:     specialIDs,
		specialStrings: specialStrings,
		merges:         merges,
		mergeRanks:     mergeRanks,
		byteToUnicode:  b2u,
		unicodeToByte:  u2b,
		specialTrie:    specialTrie,
		addedTrie:      addedTrie,
		vocabTrie:      vocabTrie,
		bpeTrie:        bpeTrie,
	}
}

// NewFromGGUF extracts vocabulary, merge rules, and special tokens from GGUF metadata.
func NewFromGGUF(gf *gguf.File) (*Tokenizer, error) {
	tokens, ok := gf.Metadata.StringArray("tokenizer.ggml.tokens")
	if !ok || len(tokens) == 0 {
		return nil, ErrVocabEmpty
	}

	tokenTypes, _ := gf.Metadata.Int32Array("tokenizer.ggml.token_type")
	merges, _ := gf.Metadata.StringArray("tokenizer.ggml.merges")

	// Recover original tokens if converted with GPT-2 byte encoding by llama.cpp convert_hf_to_gguf
	modelType, _ := gf.Metadata.String("tokenizer.ggml.model")
	_, u2b := buildByteToUnicode()
	if modelType == "gpt2" {
		recovered := make([]string, len(tokens))
		for i, t := range tokens {
			recovered[i] = string(unicodeStringToBytes(t, u2b))
		}
		tokens = recovered
	}

	tokenMap := make(map[string]int, len(tokens))
	for i, t := range tokens {
		tokenMap[t] = i
	}

	findID := func(name string, defaultID int) int {
		if id, found := tokenMap[name]; found {
			return id
		}
		return defaultID
	}

	eosIDVal, hasEOS := gf.Metadata.Uint32("tokenizer.ggml.eos_token_id")
	eosID := int(eosIDVal)
	if !hasEOS {
		eosID = findID("<|im_end|>", 2)
	}

	unkIDVal, hasUnk := gf.Metadata.Uint32("tokenizer.ggml.unknown_token_id")
	unkID := int(unkIDVal)
	if !hasUnk {
		unkID = findID("<unk>", len(tokens)-1)
	}

	padIDVal, hasPad := gf.Metadata.Uint32("tokenizer.ggml.padding_token_id")
	padID := int(padIDVal)
	if !hasPad {
		padID = findID("<|endoftext|>", 0)
	}

	special := SpecialTokens{
		EndOfText:   findID("<|endoftext|>", 0),
		ImStart:     findID("<|im_start|>", 1),
		ImEnd:       findID("<|im_end|>", 2),
		VisionStart: findID("<|vision_start|>", 9),
		VisionEnd:   findID("<|vision_end|>", 10),
		ImagePad:    findID("<|image_pad|>", 11),
		VideoPad:    findID("<|video_pad|>", 12),
		BoxStart:    findID("<|box_start|>", 5),
		BoxEnd:      findID("<|box_end|>", 6),
		QuadStart:   findID("<|quad_start|>", 7),
		QuadEnd:     findID("<|quad_end|>", 8),
		Unknown:     unkID,
		Padding:     padID,
		EOS:         eosID,
		BOS:         findID("<|im_start|>", 1),
	}

	tok := New(tokens, tokenTypes, merges, special)
	if chatTmpl, ok := gf.Metadata.String("tokenizer.chat_template"); ok {
		tok.chatTemplate = chatTmpl
	}

	return tok, nil
}

// VocabSize returns the total number of tokens in the vocabulary.
func (t *Tokenizer) VocabSize() int {
	return len(t.vocab)
}

// ChatTemplate returns the model's raw Jinja chat template if present in GGUF metadata.
func (t *Tokenizer) ChatTemplate() string {
	return t.chatTemplate
}

// SpecialTokens returns the configured special token IDs.
func (t *Tokenizer) SpecialTokens() SpecialTokens {
	return t.specialTokens
}

// TokenToID returns the ID for a given token string.
func (t *Tokenizer) TokenToID(token string) (int, bool) {
	id, ok := t.tokenToID[token]
	return id, ok
}

// IDToToken returns the token string corresponding to the ID.
func (t *Tokenizer) IDToToken(id int) (string, bool) {
	if id < 0 || id >= len(t.vocab) {
		return "", false
	}
	return t.vocab[id], true
}

// IsStopToken returns true if the token is a generation stop token.
func (t *Tokenizer) IsStopToken(id int) bool {
	return t.specialTokens.IsStop(id)
}

// IsSpecialToken returns true if the token is a special control token.
func (t *Tokenizer) IsSpecialToken(id int) bool {
	return t.specialIDs[id]
}

// Encode converts input text into a sequence of token IDs.
// Automatically recognizes special tokens (<|im_start|>, <|vision_start|>, etc.),
// user-defined added tokens (structured HTML tags, math blocks, words),
// and handles BPE subwords and UTF-8 characters without data loss.
func (t *Tokenizer) Encode(text string) ([]int, error) {
	var tokenIDs []int

	rem := text
	for len(rem) > 0 {
		// 1. Check for special tokens first
		if matchLen, specialID, found := t.specialTrie.findLongestMatch(rem); found {
			tokenIDs = append(tokenIDs, specialID)
			rem = rem[matchLen:]
			continue
		}

		// 2. Check for added tokens (structured HTML tags, data-bbox, LaTeX, words)
		if matchLen, addedID, found := t.addedTrie.findLongestMatch(rem); found {
			tokenIDs = append(tokenIDs, addedID)
			rem = rem[matchLen:]
			continue
		}

		// 3. Find slice up to next special token or added token (or end of text)
		nextBoundaryIdx := -1
		for i := 1; i < len(rem); i++ {
			if _, _, found := t.specialTrie.findLongestMatch(rem[i:]); found {
				nextBoundaryIdx = i
				break
			}
			if _, _, found := t.addedTrie.findLongestMatch(rem[i:]); found {
				nextBoundaryIdx = i
				break
			}
		}

		var chunk string
		if nextBoundaryIdx != -1 {
			chunk = rem[:nextBoundaryIdx]
			rem = rem[nextBoundaryIdx:]
		} else {
			chunk = rem
			rem = ""
		}

		// 4. Tokenize chunk using GPT-2 byte encoding and vocab trie
		chunkIDs := t.encodeTextChunk(chunk)
		tokenIDs = append(tokenIDs, chunkIDs...)
	}

	return tokenIDs, nil
}

// ExpandImagePad expands any <|image_pad|> tokens to numVisTokens repetitions,
// matching the multimodal input_ids format of HuggingFace processors.
func (t *Tokenizer) ExpandImagePad(ids []int, numVisTokens int) []int {
	if numVisTokens <= 0 {
		return ids
	}
	var out []int
	padID := t.specialTokens.ImagePad
	for _, id := range ids {
		if id == padID {
			for i := 0; i < numVisTokens; i++ {
				out = append(out, id)
			}
		} else {
			out = append(out, id)
		}
	}
	return out
}

// encodeTextChunk converts a regular text chunk (no special tokens) into token IDs.
func (t *Tokenizer) encodeTextChunk(chunk string) []int {
	var ids []int

	// Map raw UTF-8 bytes to GPT-2 unicode runes
	rawBytes := []byte(chunk)
	encodedStr := bytesToUnicodeString(rawBytes, &t.byteToUnicode)

	// Longest match using BPE Trie directly across the byte-encoded string
	rem := encodedStr
	for len(rem) > 0 {
		if matchLen, id, found := t.bpeTrie.findLongestMatch(rem); found {
			ids = append(ids, id)
			rem = rem[matchLen:]
		} else {
			// Character fallback
			ids = append(ids, t.specialTokens.Unknown)
			_, size := utf8.DecodeRuneInString(rem)
			rem = rem[size:]
		}
	}

	return ids
}

// Decode converts a sequence of token IDs back into the decoded text string.
func (t *Tokenizer) Decode(ids []int) (string, error) {
	return t.decodeInternal(ids, false)
}

// DecodeSkipSpecial converts token IDs to text while omitting any special tokens.
func (t *Tokenizer) DecodeSkipSpecial(ids []int) (string, error) {
	return t.decodeInternal(ids, true)
}

func (t *Tokenizer) decodeInternal(ids []int, skipSpecial bool) (string, error) {
	var rawBytes []byte
	var sb strings.Builder

	flushRawBytes := func() {
		if len(rawBytes) > 0 {
			sb.Write(rawBytes)
			rawBytes = rawBytes[:0]
		}
	}

	for _, id := range ids {
		if id < 0 || id >= len(t.vocab) {
			return "", fmt.Errorf("%w: %d", ErrInvalidTokenID, id)
		}

		// Handle special tokens
		if t.specialIDs[id] {
			flushRawBytes()
			if !skipSpecial {
				sb.WriteString(t.vocab[id])
			}
			continue
		}

		tok := t.vocab[id]

		// Map token runes back to raw bytes using unicodeToByte mapping
		tokBytes := unicodeStringToBytes(tok, t.unicodeToByte)
		rawBytes = append(rawBytes, tokBytes...)
	}

	flushRawBytes()
	return sb.String(), nil
}

// FormatPrompt constructs a chat conversation prompt formatted according to the model's chat template.
func (t *Tokenizer) FormatPrompt(systemPrompt, userPrompt string, imageCount int) string {
	var sb strings.Builder

	if systemPrompt != "" {
		sb.WriteString("<|im_start|>system\n")
		sb.WriteString(strings.TrimSpace(systemPrompt))
		sb.WriteString("<|im_end|>\n")
	}

	sb.WriteString("<|im_start|>user\n")
	for i := 0; i < imageCount; i++ {
		sb.WriteString("<|vision_start|><|image_pad|><|vision_end|>")
	}
	if userPrompt != "" {
		if imageCount > 0 {
			sb.WriteString("\n")
		}
		sb.WriteString(strings.TrimSpace(userPrompt))
	}
	sb.WriteString("<|im_end|>\n")
	sb.WriteString("<|im_start|>assistant\n")

	return sb.String()
}

// FormatSuryaOCR returns the standard Surya 2 OCR prompt for single-image inference.
func (t *Tokenizer) FormatSuryaOCR(imageIdx int) string {
	return "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n"
}
