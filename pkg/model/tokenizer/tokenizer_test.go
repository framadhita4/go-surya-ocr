package tokenizer

import (
	"os"
	"strings"
	"testing"

	"github.com/framadhita/go-surya-ocr/pkg/format/gguf"
)

func TestByteToUnicodeReversible(t *testing.T) {
	b2u, u2b := buildByteToUnicode()

	// Verify all 256 bytes roundtrip cleanly
	for b := 0; b < 256; b++ {
		origByte := byte(b)
		r := b2u[origByte]
		decByte, ok := u2b[r]
		if !ok {
			t.Fatalf("rune %c (U+%04X) not found in u2b map", r, r)
		}
		if decByte != origByte {
			t.Fatalf("byte mismatch: orig=%d, decoded=%d", origByte, decByte)
		}
	}

	// Verify specific well-known GPT-2 characters
	if b2u[' '] != 'Ġ' { // U+0120
		t.Errorf("expected space -> 'Ġ', got '%c'", b2u[' '])
	}
	if b2u['\n'] != 'Ċ' { // U+010A
		t.Errorf("expected newline -> 'Ċ', got '%c'", b2u['\n'])
	}
	if b2u['\t'] != 'ĉ' { // U+0109
		t.Errorf("expected tab -> 'ĉ', got '%c'", b2u['\t'])
	}
	if b2u['A'] != 'A' {
		t.Errorf("expected 'A' -> 'A', got '%c'", b2u['A'])
	}
}

func TestTokenizerSynthetic(t *testing.T) {
	tokens := []string{
		"<|endoftext|>", // 0
		"<|im_start|>",  // 1
		"<|im_end|>",    // 2
		"Ġ",             // 3 (space)
		"Ċ",             // 4 (newline)
		"h",             // 5
		"e",             // 6
		"l",             // 7
		"o",             // 8
		"w",             // 9
		"r",             // 10
		"d",             // 11
		"!",             // 12
		"<unk>",         // 13
	}

	special := SpecialTokens{
		EndOfText: 0,
		ImStart:   1,
		ImEnd:     2,
		Unknown:   13,
		EOS:       2,
		Padding:   0,
	}

	tok := New(tokens, nil, nil, special)

	if tok.VocabSize() != 14 {
		t.Errorf("expected vocab size 14, got %d", tok.VocabSize())
	}

	// Test Special Tokens
	if !tok.IsStopToken(2) {
		t.Errorf("token 2 (<|im_end|>) should be stop token")
	}
	if !tok.IsStopToken(0) {
		t.Errorf("token 0 (<|endoftext|>) should be stop token")
	}
	if tok.IsStopToken(5) {
		t.Errorf("token 5 should not be stop token")
	}

	// Test Encoding with special tokens
	input := "<|im_start|>hello<|im_end|>"
	ids, err := tok.Encode(input)
	if err != nil {
		t.Fatalf("Encode failed: %v", err)
	}

	// Expected: [1, 5, 6, 7, 7, 8, 2]
	expected := []int{1, 5, 6, 7, 7, 8, 2}
	if len(ids) != len(expected) {
		t.Fatalf("expected len %d, got %d: %v", len(expected), len(ids), ids)
	}
	for i, exp := range expected {
		if ids[i] != exp {
			t.Errorf("at index %d: expected %d, got %d", i, exp, ids[i])
		}
	}

	// Test Decoding
	decoded, err := tok.Decode(ids)
	if err != nil {
		t.Fatalf("Decode failed: %v", err)
	}
	if decoded != input {
		t.Errorf("expected %q, got %q", input, decoded)
	}

	// Test DecodeSkipSpecial
	skipDecoded, err := tok.DecodeSkipSpecial(ids)
	if err != nil {
		t.Fatalf("DecodeSkipSpecial failed: %v", err)
	}
	if skipDecoded != "hello" {
		t.Errorf("expected %q, got %q", "hello", skipDecoded)
	}
}

func findTokenizerModel(name string) string {
	candidates := []string{
		"../../../models/" + name,
		"../../models/" + name,
		"models/" + name,
	}
	for _, c := range candidates {
		if _, err := os.Stat(c); err == nil {
			return c
		}
	}
	return ""
}

func TestTokenizerRealModel(t *testing.T) {
	modelPath := findTokenizerModel("surya-2.gguf")
	if modelPath == "" {
		t.Skip("skipping real model test: surya-2.gguf not found")
	}

	gf, err := gguf.OpenFile(modelPath)
	if err != nil {
		t.Fatalf("OpenFile failed: %v", err)
	}
	defer gf.Close()

	tok, err := NewFromGGUF(gf)
	if err != nil {
		t.Fatalf("NewFromGGUF failed: %v", err)
	}
	t.Logf("ChatTemplate: %q", tok.ChatTemplate())

	if tok.VocabSize() != 65425 {
		t.Errorf("expected 65425 tokens, got %d", tok.VocabSize())
	}

	st := tok.SpecialTokens()
	if st.EndOfText != 0 {
		t.Errorf("expected EndOfText=0, got %d", st.EndOfText)
	}
	if st.ImStart != 1 {
		t.Errorf("expected ImStart=1, got %d", st.ImStart)
	}
	if st.ImEnd != 2 {
		t.Errorf("expected ImEnd=2, got %d", st.ImEnd)
	}
	if st.VisionStart != 9 {
		t.Errorf("expected VisionStart=9, got %d", st.VisionStart)
	}
	if st.VisionEnd != 10 {
		t.Errorf("expected VisionEnd=10, got %d", st.VisionEnd)
	}
	if st.ImagePad != 11 {
		t.Errorf("expected ImagePad=11, got %d", st.ImagePad)
	}

	// Verify Stop Tokens
	if !tok.IsStopToken(2) {
		t.Errorf("<|im_end|> should be stop token")
	}
	if !tok.IsStopToken(0) {
		t.Errorf("<|endoftext|> should be stop token")
	}

	// Test Surya OCR Prompt generation and encoding
	prompt := tok.FormatSuryaOCR(0)
	expectedPrompt := "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n"
	if prompt != expectedPrompt {
		t.Errorf("expected prompt %q, got %q", expectedPrompt, prompt)
	}

	promptIDs, err := tok.Encode(prompt)
	if err != nil {
		t.Fatalf("Encode(prompt) failed: %v", err)
	}
	// Decode back
	decPrompt, err := tok.Decode(promptIDs)
	if err != nil {
		t.Fatalf("Decode(promptIDs) failed: %v", err)
	}
	if decPrompt != prompt {
		t.Errorf("prompt roundtrip mismatch:\nexpected: %q\ngot:      %q", prompt, decPrompt)
	}

	// Test FormatPrompt
	chatPrompt := tok.FormatPrompt("You are an OCR engine.", "Extract text.", 1)
	if !strings.Contains(chatPrompt, "<|im_start|>system\nYou are an OCR engine.<|im_end|>\n") {
		t.Errorf("missing system prompt in chatPrompt: %s", chatPrompt)
	}
	if !strings.Contains(chatPrompt, "<|vision_start|><|image_pad|><|vision_end|>\nExtract text.<|im_end|>\n") {
		t.Errorf("missing user prompt with image in chatPrompt: %s", chatPrompt)
	}

	chatIDs, err := tok.Encode(chatPrompt)
	if err != nil {
		t.Fatalf("Encode(chatPrompt) failed: %v", err)
	}
	decChatPrompt, err := tok.Decode(chatIDs)
	if err != nil {
		t.Fatalf("Decode(chatIDs) failed: %v", err)
	}
	if decChatPrompt != chatPrompt {
		t.Errorf("chatPrompt roundtrip mismatch:\nexpected: %q\ngot:      %q", chatPrompt, decChatPrompt)
	}

	// Test OCR output string roundtripping
	ocrTestStrings := []string{
		`<div data-label="Text" data-bbox="100 200 800 400"><p>Hello World!</p></div>`,
		`<table><thead><tr><th>Name</th><th>Score</th></tr></thead><tbody><tr><td>Alice</td><td>95</td></tr></tbody></table>`,
		`<math display="inline">\frac{a}{b} = c</math>`,
		`Sample text with Cyrillic: Привет мир and Chinese: 䚐 and digits 1234567890.`,
	}

	for i, testStr := range ocrTestStrings {
		ids, err := tok.Encode(testStr)
		if err != nil {
			t.Fatalf("test %d: Encode failed: %v", i, err)
		}
		decoded, err := tok.Decode(ids)
		if err != nil {
			t.Fatalf("test %d: Decode failed: %v", i, err)
		}
		if decoded != testStr {
			t.Errorf("test %d roundtrip mismatch:\nexpected: %q\ngot:      %q", i, testStr, decoded)
		}
	}
}

func TestTokenizerEdgeCases(t *testing.T) {
	tokens := []string{"<|endoftext|>", "<|im_start|>", "<|im_end|>", "a", "b", "<unk>"}
	tok := New(tokens, nil, nil, SpecialTokens{
		EndOfText: 0,
		ImStart:   1,
		ImEnd:     2,
		Unknown:   5,
		EOS:       2,
	})

	// Empty string
	ids, err := tok.Encode("")
	if err != nil || len(ids) != 0 {
		t.Fatalf("expected empty ids for empty string, got: %v (err: %v)", ids, err)
	}
	dec, err := tok.Decode([]int{})
	if err != nil || dec != "" {
		t.Fatalf("expected empty string for empty ids, got: %q", dec)
	}

	// Invalid token ID out of range
	if _, err := tok.Decode([]int{999}); err == nil {
		t.Errorf("expected error for invalid token ID")
	}

	// IDToToken out of range
	if _, ok := tok.IDToToken(-1); ok {
		t.Errorf("expected false for ID -1")
	}
	if _, ok := tok.IDToToken(100); ok {
		t.Errorf("expected false for ID 100")
	}
}

func TestStructuredTagTokenization(t *testing.T) {
	if _, err := os.Stat("../../../models/surya-2.gguf"); os.IsNotExist(err) {
		t.Skip("skipping real model test; models/surya-2.gguf not found")
	}

	gf, err := gguf.OpenFile("../../../models/surya-2.gguf")
	if err != nil {
		t.Fatalf("failed to open real model: %v", err)
	}
	defer gf.Close()

	tok, err := NewFromGGUF(gf)
	if err != nil {
		t.Fatalf("failed to load tokenizer: %v", err)
	}

	// Structured tag should tokenize into a single discrete token
	tag := `<div data-label="Text" data-bbox="`
	ids, err := tok.Encode(tag)
	if err != nil {
		t.Fatalf("failed to encode tag: %v", err)
	}
	if len(ids) != 1 || ids[0] != 1222 {
		t.Errorf("expected tag to encode as [1222], got %v", ids)
	}

	// Tag preceded by assistant header
	input := "assistant\n<div data-label=\"Text\" data-bbox=\""
	ids, err = tok.Encode(input)
	if err != nil {
		t.Fatalf("failed to encode input: %v", err)
	}
	if len(ids) == 0 || ids[len(ids)-1] != 1222 {
		t.Errorf("expected last token to be 1222, got %v", ids)
	}
}

func TestOracleInputIDsParity(t *testing.T) {
	modelPath := findTokenizerModel("surya-2.gguf")
	if modelPath == "" {
		t.Skip("skipping test: surya-2.gguf not found")
	}

	oraclePaths := []string{
		"../../../testdata/oracle/checkpoint1_input_ids.bin",
		"../../testdata/oracle/checkpoint1_input_ids.bin",
		"testdata/oracle/checkpoint1_input_ids.bin",
	}
	var binPath string
	for _, p := range oraclePaths {
		if _, err := os.Stat(p); err == nil {
			binPath = p
			break
		}
	}
	if binPath == "" {
		t.Skip("skipping test: checkpoint1_input_ids.bin not found")
	}

	gf, err := gguf.OpenFile(modelPath)
	if err != nil {
		t.Fatalf("OpenFile failed: %v", err)
	}
	defer gf.Close()

	tok, err := NewFromGGUF(gf)
	if err != nil {
		t.Fatalf("NewFromGGUF failed: %v", err)
	}

	prompt := "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>OCR this image to HTML. Each block is a div with data-label and data-bbox (x0 y0 x1 y1, normalized 0-1000).<|im_end|>\n<|im_start|>assistant\n"
	rawIDs, err := tok.Encode(prompt)
	if err != nil {
		t.Fatalf("Encode failed: %v", err)
	}
	if len(rawIDs) != 122 {
		t.Errorf("expected 122 raw prompt IDs, got %d", len(rawIDs))
	}

	expandedIDs := tok.ExpandImagePad(rawIDs, 576)
	if len(expandedIDs) != 697 {
		t.Errorf("expected 697 expanded IDs, got %d", len(expandedIDs))
	}

	b, err := os.ReadFile(binPath)
	if err != nil {
		t.Fatalf("ReadFile failed: %v", err)
	}
	n := len(b) / 4
	oracleIDs := make([]int, n)
	for i := 0; i < n; i++ {
		oracleIDs[i] = int(binaryLittleEndian(b[i*4 : (i+1)*4]))
	}

	if len(oracleIDs) != len(expandedIDs) {
		t.Fatalf("length mismatch: oracle=%d vs go=%d", len(oracleIDs), len(expandedIDs))
	}

	for i := range oracleIDs {
		if oracleIDs[i] != expandedIDs[i] {
			t.Fatalf("mismatch at index %d: oracle=%d vs go=%d", i, oracleIDs[i], expandedIDs[i])
		}
	}
}

func binaryLittleEndian(b []byte) uint32 {
	return uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16 | uint32(b[3])<<24
}
