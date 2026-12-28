// `Intl.Segmenter` for engines without it (QuickJS): UAX #29 extended
// grapheme clusters, which is what PixiJS's `CanvasTextMetrics` splits text
// into for measuring advance ranges and bitmap fonts. Words and sentences
// are approximated (enough for a `Segmenter` that is asked for them), while
// grapheme clusters cover CRLF, combining marks, variation selectors,
// emoji modifiers, keycaps, emoji tag sequences, regional indicator flags
// and emoji ZWJ sequences.

/** One segment as `Intl.Segmenter` yields: the piece, where it starts in UTF-16 units, and the input. */
export interface SegmentData {
  readonly segment: string
  readonly index: number
  readonly input: string
}

/** The iterable `grammar.segment(text)` answers, with `containing`. */
export interface Segments extends Iterable<SegmentData> {
  containing: (index: number) => SegmentData | undefined
}

/** What `new Intl.Segmenter(locales, options)` takes. */
export interface SegmenterOptions {
  granularity?: 'grapheme' | 'word' | 'sentence'
  localeMatcher?: 'best fit' | 'lookup'
}

/** The resolved options `resolvedOptions()` answers. */
export interface ResolvedSegmenterOptions {
  readonly locale: string
  readonly granularity: 'grapheme' | 'word' | 'sentence'
}

interface CodePoint {
  cp: number
  start: number
  end: number
}

function isControl(cp: number): boolean {
  return cp <= 0x1F
    || (cp >= 0x7F && cp <= 0x9F)
    || cp === 0x2028
    || cp === 0x2029
}

function isExtend(cp: number): boolean {
  return cp === 0x200C
    || (cp >= 0x0300 && cp <= 0x036F)
    || (cp >= 0x0483 && cp <= 0x0489)
    || (cp >= 0x0591 && cp <= 0x05BD)
    || cp === 0x05BF
    || cp === 0x05C1 || cp === 0x05C2
    || cp === 0x05C4 || cp === 0x05C5
    || cp === 0x05C7
    || (cp >= 0x0610 && cp <= 0x061A)
    || (cp >= 0x064B && cp <= 0x065F)
    || cp === 0x0670
    || (cp >= 0x06D6 && cp <= 0x06DC)
    || (cp >= 0x06DF && cp <= 0x06E4)
    || (cp >= 0x06E7 && cp <= 0x06E8)
    || (cp >= 0x06EA && cp <= 0x06ED)
    || cp === 0x0711
    || (cp >= 0x0730 && cp <= 0x074A)
    || (cp >= 0x07A6 && cp <= 0x07B0)
    || (cp >= 0x07EB && cp <= 0x07F3)
    || (cp >= 0x0816 && cp <= 0x0819)
    || (cp >= 0x081B && cp <= 0x0823)
    || (cp >= 0x0825 && cp <= 0x0827)
    || (cp >= 0x0829 && cp <= 0x082D)
    || (cp >= 0x0859 && cp <= 0x085B)
    || (cp >= 0x08D3 && cp <= 0x08E1)
    || (cp >= 0x08E3 && cp <= 0x0902)
    || cp === 0x093A || cp === 0x093C
    || (cp >= 0x0941 && cp <= 0x0948)
    || cp === 0x094D
    || (cp >= 0x0951 && cp <= 0x0957)
    || (cp >= 0x0962 && cp <= 0x0963)
    || cp === 0x0981 || cp === 0x09BC
    || (cp >= 0x09C1 && cp <= 0x09C4)
    || cp === 0x09CD
    || (cp >= 0x09E2 && cp <= 0x09E3)
    || (cp >= 0x1AB0 && cp <= 0x1AFF)
    || (cp >= 0x1DC0 && cp <= 0x1DFF)
    || (cp >= 0x20D0 && cp <= 0x20FF)
    || (cp >= 0xFE00 && cp <= 0xFE0F)
    || (cp >= 0xFE20 && cp <= 0xFE2F)
    || (cp >= 0xE0020 && cp <= 0xE007F)
    || (cp >= 0xE0100 && cp <= 0xE01EF)
    || (cp >= 0x1F3FB && cp <= 0x1F3FF)
}

function isSpacingMark(cp: number): boolean {
  return (cp >= 0x0903 && cp <= 0x0903)
    || cp === 0x093B
    || (cp >= 0x093E && cp <= 0x0940)
    || (cp >= 0x0949 && cp <= 0x094C)
    || cp === 0x094E || cp === 0x094F
    || (cp >= 0x0982 && cp <= 0x0983)
    || cp === 0x09BE || cp === 0x09BF
    || (cp >= 0x09C7 && cp <= 0x09C8)
    || (cp >= 0x09CB && cp <= 0x09CC)
    || (cp >= 0x0E33 && cp <= 0x0E33)
    || (cp >= 0x0EB3 && cp <= 0x0EB3)
}

function isRegionalIndicator(cp: number): boolean {
  return cp >= 0x1F1E6 && cp <= 0x1F1FF
}

function isExtendedPictographic(cp: number): boolean {
  return cp === 0x00A9 || cp === 0x00AE
    || cp === 0x203C || cp === 0x2049
    || cp === 0x2122 || cp === 0x2139
    || (cp >= 0x2194 && cp <= 0x2199)
    || (cp >= 0x21A9 && cp <= 0x21AA)
    || (cp >= 0x231A && cp <= 0x231B)
    || cp === 0x2328 || cp === 0x2388
    || cp === 0x23CF
    || (cp >= 0x23E9 && cp <= 0x23F3)
    || (cp >= 0x23F8 && cp <= 0x23FA)
    || cp === 0x24C2
    || (cp >= 0x25AA && cp <= 0x25AB)
    || cp === 0x25B6 || cp === 0x25C0
    || (cp >= 0x25FB && cp <= 0x25FE)
    || (cp >= 0x2600 && cp <= 0x27BF)
    || (cp >= 0x2934 && cp <= 0x2935)
    || (cp >= 0x2B05 && cp <= 0x2B07)
    || (cp >= 0x2B1B && cp <= 0x2B1C)
    || cp === 0x2B50 || cp === 0x2B55
    || cp === 0x3030 || cp === 0x303D
    || cp === 0x3297 || cp === 0x3299
    || (cp >= 0x1F000 && cp <= 0x1FAFF)
}

function codePoints(text: string): CodePoint[] {
  const points: CodePoint[] = []
  for (let i = 0; i < text.length;) {
    const cp = text.codePointAt(i)!
    const end = i + (cp > 0xFFFF
      ? 2
      : 1)
    points.push({ cp, start: i, end })
    i = end
  }
  return points
}

function graphemeBoundaries(text: string): number[] {
  const points = codePoints(text)
  const boundaries: number[] = [0]
  if (points.length === 0)
    return boundaries
  let riCount = 0
  let pictState = 0

  const updateState = (cp: number, extending: boolean): void => {
    if (isRegionalIndicator(cp)) {
      riCount = extending ? riCount : 1
      if (!extending)
        riCount = 1
      else
        riCount += 1
    }
    else if (!isExtend(cp) && cp !== 0x200D && !isSpacingMark(cp)) {
      riCount = 0
    }
    if (isExtendedPictographic(cp)) {
      pictState = 1
    }
    else if (cp === 0x200D) {
      pictState = pictState === 1
        ? 2
        : 0
    }
    else if (isExtend(cp) || isSpacingMark(cp)) {
      if (pictState === 2)
        pictState = 0
    }
    else {
      pictState = 0
    }
  }

  updateState(points[0].cp, false)
  for (let k = 1; k < points.length; k++) {
    const prev = points[k - 1].cp
    const cur = points[k].cp
    let joined = false
    if (prev === 0x0D && cur === 0x0A) {
      joined = true
    }
    else if (isControl(prev) || isControl(cur)) {
      joined = false
    }
    else if (isExtend(cur) || cur === 0x200D || isSpacingMark(cur)) {
      joined = true
    }
    else if (isExtendedPictographic(cur) && pictState === 2) {
      joined = true
    }
    else if (isRegionalIndicator(prev) && isRegionalIndicator(cur) && riCount % 2 === 1) {
      joined = true
    }
    if (!joined) {
      boundaries.push(points[k].start)
      riCount = 0
      pictState = 0
    }
    updateState(cur, joined)
  }
  boundaries.push(text.length)
  return boundaries
}

function wordBoundaries(text: string): number[] {
  const boundaries: number[] = [0]
  for (let i = 0; i < text.length;) {
    const cp = text.codePointAt(i)!
    const isWord = cp === 0x27 || cp === 0x2019 || (cp >= 0x30 && cp <= 0x39) || (cp >= 0x41 && cp <= 0x5A) || (cp >= 0x61 && cp <= 0x7A) || (cp >= 0xC0 && cp <= 0x2FF)
    const isSpace = cp === 0x20 || cp === 0x09 || cp === 0x0A || cp === 0x0D
    let j = i + (cp > 0xFFFF
      ? 2
      : 1)
    if (isWord) {
      while (j < text.length && isWordLike(text.codePointAt(j)!)) {
        j += text.codePointAt(j)! > 0xFFFF
          ? 2
          : 1
      }
    }
    else if (isSpace) {
      while (j < text.length && isSpaceLike(text.codePointAt(j)!)) {
        j += text.codePointAt(j)! > 0xFFFF
          ? 2
          : 1
      }
    }
    boundaries.push(j)
    i = j
  }
  return boundaries
}

function isWordLike(cp: number): boolean {
  return cp === 0x27 || cp === 0x2019 || (cp >= 0x30 && cp <= 0x39) || (cp >= 0x41 && cp <= 0x5A) || (cp >= 0x61 && cp <= 0x7A) || (cp >= 0xC0 && cp <= 0x2FF)
}

function isSpaceLike(cp: number): boolean {
  return cp === 0x20 || cp === 0x09 || cp === 0x0A || cp === 0x0D
}

function sentenceBoundaries(text: string): number[] {
  const boundaries: number[] = [0]
  const re = /[.!?]+\s+/g
  for (const match of text.matchAll(re))
    boundaries.push((match.index ?? 0) + match[0].length)
  if (text.length > 0 && boundaries[boundaries.length - 1] !== text.length)
    boundaries.push(text.length)
  return boundaries
}

function wrapSegments(input: string, boundaries: number[]): Segments {
  const items: SegmentData[] = []
  for (let i = 0; i + 1 < boundaries.length; i++) {
    const start = boundaries[i]!
    const end = boundaries[i + 1]!
    if (end > start) {
      items.push({
        segment: input.slice(start, end),
        index: start,
        input,
      })
    }
  }
  const containing = (index: number): SegmentData | undefined => {
    for (const item of items) {
      if (index >= item.index && index < item.index + item.segment.length)
        return item
    }
    return undefined
  }
  const iterable: Segments = {
    containing,
    [Symbol.iterator]() {
      let at = 0
      return {
        next(): IteratorResult<SegmentData> {
          if (at < items.length)
            return { value: items[at++]!, done: false }
          return { value: undefined, done: true }
        },
        [Symbol.iterator]() {
          return this
        },
      }
    },
  }
  return iterable
}

/** `Intl.Segmenter` for engines without one: grapheme clusters (default), words or sentences. */
export class Segmenter {
  private readonly granularity: 'grapheme' | 'word' | 'sentence'
  private readonly locale: string

  constructor(locales?: string | string[], options: SegmenterOptions = {}) {
    const granularity = options.granularity ?? 'grapheme'
    if (granularity !== 'grapheme' && granularity !== 'word' && granularity !== 'sentence')
      throw new RangeError(`Segmenter: granularity is 'grapheme', 'word' or 'sentence', not ${JSON.stringify(granularity)}`)
    this.granularity = granularity
    this.locale = Array.isArray(locales)
      ? (locales[0] ?? 'en-US')
      : (locales ?? 'en-US')
  }

  segment(input: string): Segments {
    const text = String(input)
    if (this.granularity === 'word')
      return wrapSegments(text, wordBoundaries(text))
    if (this.granularity === 'sentence')
      return wrapSegments(text, sentenceBoundaries(text))
    return wrapSegments(text, graphemeBoundaries(text))
  }

  resolvedOptions(): ResolvedSegmenterOptions {
    return { locale: this.locale, granularity: this.granularity }
  }
}
