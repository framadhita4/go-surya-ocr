package tokenizer

import (
	"strings"
	"unicode/utf8"
)

// buildByteToUnicode creates the standard GPT-2 / Qwen byte-to-unicode reversible mapping.
// Maps every byte 0..255 to a distinct Unicode rune, avoiding whitespace and control characters.
func buildByteToUnicode() ([256]rune, map[rune]byte) {
	var b2u [256]rune
	u2b := make(map[rune]byte, 256)

	// Printable ASCII: 33..126 ('!' through '~')
	// Latin-1 Supplement printables: 161..172 ('¡' through '¬') and 174..255 ('®' through 'ÿ')
	isDirect := func(b int) bool {
		return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)
	}

	n := rune(256)
	for b := 0; b < 256; b++ {
		if isDirect(b) {
			r := rune(b)
			b2u[b] = r
			u2b[r] = byte(b)
		} else {
			r := n
			n++
			b2u[b] = r
			u2b[r] = byte(b)
		}
	}

	return b2u, u2b
}

// bytesToUnicodeString maps a raw byte slice into its GPT-2 unicode string representation.
func bytesToUnicodeString(b []byte, b2u *[256]rune) string {
	var sb strings.Builder
	sb.Grow(len(b) * 2)
	for _, byteVal := range b {
		sb.WriteRune(b2u[byteVal])
	}
	return sb.String()
}

// unicodeStringToBytes maps a GPT-2 unicode string back into its original raw bytes.
// If a rune is not in the mapping (e.g. from plain text tokens), it falls back to raw UTF-8 encoding of the rune.
func unicodeStringToBytes(s string, u2b map[rune]byte) []byte {
	var buf []byte
	for _, r := range s {
		if b, ok := u2b[r]; ok {
			buf = append(buf, b)
		} else {
			var utfBuf [4]byte
			n := utf8.EncodeRune(utfBuf[:], r)
			buf = append(buf, utfBuf[:n]...)
		}
	}
	return buf
}

// bpeMerge segments a piece of text into BPE subwords using merge ranks.
func bpeMerge(piece string, mergeRanks map[string]int) []string {
	// Start with individual runes
	runes := []rune(piece)
	if len(runes) <= 1 {
		return []string{piece}
	}

	parts := make([]string, len(runes))
	for i, r := range runes {
		parts[i] = string(r)
	}

	for len(parts) > 1 {
		minRank := -1
		minIdx := -1

		// Find adjacent pair with lowest merge rank (highest priority)
		for i := 0; i < len(parts)-1; i++ {
			pairKey := parts[i] + " " + parts[i+1]
			if rank, ok := mergeRanks[pairKey]; ok {
				if minRank == -1 || rank < minRank {
					minRank = rank
					minIdx = i
				}
			}
		}

		if minIdx == -1 {
			// No more merges possible
			break
		}

		// Merge parts[minIdx] and parts[minIdx+1]
		newParts := make([]string, 0, len(parts)-1)
		newParts = append(newParts, parts[:minIdx]...)
		newParts = append(newParts, parts[minIdx]+parts[minIdx+1])
		newParts = append(newParts, parts[minIdx+2:]...)
		parts = newParts
	}

	return parts
}

// trieNode implements a prefix tree for efficient multi-character token matching.
type trieNode struct {
	children map[rune]*trieNode
	tokenID  int
	isLeaf   bool
}

func newTrie() *trieNode {
	return &trieNode{
		children: make(map[rune]*trieNode),
		tokenID:  -1,
		isLeaf:   false,
	}
}

func (t *trieNode) insert(s string, tokenID int) {
	curr := t
	for _, r := range s {
		next, exists := curr.children[r]
		if !exists {
			next = newTrie()
			curr.children[r] = next
		}
		curr = next
	}
	curr.tokenID = tokenID
	curr.isLeaf = true
}

// findLongestMatch finds the longest matching token from the start of s.
// Returns the length in bytes of the match and the matched tokenID.
func (t *trieNode) findLongestMatch(s string) (matchLen int, tokenID int, found bool) {
	curr := t
	bestLen := 0
	bestID := -1

	bytesConsumed := 0
	for _, r := range s {
		next, exists := curr.children[r]
		if !exists {
			break
		}
		curr = next
		bytesConsumed += utf8.RuneLen(r)
		if curr.isLeaf {
			bestLen = bytesConsumed
			bestID = curr.tokenID
		}
	}

	if bestID != -1 {
		return bestLen, bestID, true
	}
	return 0, -1, false
}

