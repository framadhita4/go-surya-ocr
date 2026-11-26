package htmlparser

import (
	"html"
	"regexp"
	"sort"
	"strings"
)

var (
	mathTagRegex     = regexp.MustCompile(`(?is)<(?:math|formula)[^>]*>(.*?)</(?:math|formula)>`)
	displayMathRegex = regexp.MustCompile(`(?s)\$\$(.*?)\$\$`)
	bracketMathRegex = regexp.MustCompile(`(?s)\\\[(.*?)\\\]`)
	inlineMathRegex  = regexp.MustCompile(`(?s)\\\((.*?)\\\)`)
)

// UnescapeLaTeX unescapes standard HTML/XML entities into their LaTeX equivalents or raw characters.
func UnescapeLaTeX(input string) string {
	if !strings.Contains(input, "&") {
		return input
	}

	// Replace common LaTeX math entities
	latexEntityMap := map[string]string{
		"&le;":     `\le`,
		"&ge;":     `\ge`,
		"&ne;":     `\ne`,
		"&times;":  `\times`,
		"&divide;": `\div`,
		"&pm;":     `\pm`,
		"&plusmn;": `\pm`,
		"&infin;":  `\infty`,
		"&alpha;":  `\alpha`,
		"&beta;":   `\beta`,
		"&gamma;":  `\gamma`,
		"&delta;":  `\delta`,
		"&theta;":  `\theta`,
		"&lambda;": `\lambda`,
		"&mu;":     `\mu`,
		"&pi;":     `\pi`,
		"&sigma;":  `\sigma`,
		"&phi;":    `\phi`,
		"&omega;":  `\omega`,
		"&sum;":    `\sum`,
		"&int;":    `\int`,
		"&prod;":   `\prod`,
		"&radic;":  `\sqrt`,
		"&asymp;":  `\approx`,
		"&equiv;":  `\equiv`,
		"&sub;":    `\subset`,
		"&sup;":    `\supset`,
		"&isin;":   `\in`,
		"&notin;":  `\notin`,
	}

	result := input
	for entity, replacement := range latexEntityMap {
		result = strings.ReplaceAll(result, entity, replacement)
	}

	// Standard HTML unescaping for &lt;, &gt;, &amp;, &quot;, &#39;, &apos;, numeric entities
	result = html.UnescapeString(result)
	return result
}

type mathOccurrence struct {
	pos int
	val string
}

// ExtractLaTeXMath searches an HTML or text string for all embedded LaTeX mathematical formulas
// in the exact order they appear in the source.
func ExtractLaTeXMath(content string) []string {
	var occurrences []mathOccurrence

	collect := func(re *regexp.Regexp) {
		indexes := re.FindAllStringSubmatchIndex(content, -1)
		for _, idx := range indexes {
			if len(idx) >= 4 && idx[2] >= 0 && idx[3] >= 0 {
				raw := content[idx[2]:idx[3]]
				occurrences = append(occurrences, mathOccurrence{
					pos: idx[0],
					val: CleanFormula(raw),
				})
			}
		}
	}

	collect(mathTagRegex)
	collect(displayMathRegex)
	collect(bracketMathRegex)
	collect(inlineMathRegex)

	// Sort occurrences by their position in source text
	sort.Slice(occurrences, func(i, j int) bool {
		return occurrences[i].pos < occurrences[j].pos
	})

	var formulas []string
	seen := make(map[string]bool)
	for _, occ := range occurrences {
		if occ.val != "" && !seen[occ.val] {
			seen[occ.val] = true
			formulas = append(formulas, occ.val)
		}
	}

	return formulas
}

// CleanFormula unescapes HTML entities, strips unwanted outer delimiters, and trims whitespace.
func CleanFormula(raw string) string {
	s := strings.TrimSpace(raw)
	s = strings.TrimPrefix(s, "<math>")
	s = strings.TrimPrefix(s, "<formula>")
	s = strings.TrimSuffix(s, "</math>")
	s = strings.TrimSuffix(s, "</formula>")
	s = strings.TrimPrefix(s, "$$")
	s = strings.TrimSuffix(s, "$$")
	s = strings.TrimPrefix(s, `\[`)
	s = strings.TrimSuffix(s, `\]`)
	s = strings.TrimPrefix(s, `\(`)
	s = strings.TrimSuffix(s, `\)`)
	return strings.TrimSpace(UnescapeLaTeX(s))
}

// IsMathTag returns true if the tag name represents a mathematical formula.
func IsMathTag(name string) bool {
	lower := strings.ToLower(name)
	return lower == "math" || lower == "formula"
}
