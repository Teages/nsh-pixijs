// Fonts on native: `FontFace` and `FontFaceSet` over the engine's font
// system, where `NativeCanvas2D.registerFont` loads a font from its bytes
// for `font` to name by family. `pixi.js`'s `loadWebFont` (an `Assets.load`
// of a `.ttf`) makes a `FontFace` of the URL and adds it to the set that
// `DOMAdapter.getFontFaceSet()` answers (`adapter.ts` hands out
// `nshFontFaceSet`); `bootstrap.ts` installs the two classes as the globals
// it names them by. `registerFont`, `hasSystemFonts` and
// `getInstalledFontFamilies` are the same for an app to call itself. In a
// browser the document's fonts stand: nothing is installed, and the calls
// answer as browsers' (there is no engine font system to add to).

import { NativeCanvas2D } from 'nsh-pixijs/native'
import { hasBrowserDom } from './env'

/** What a `FontFace` is made from: the font's bytes (a TrueType, OpenType or WOFF file, or a collection) as an `ArrayBuffer` or a view of one, or a URL to load them from: `url("…")` as `pixi.js` writes it, `https://…`, or a `data:` URL. */
export type FontFaceSource = string | ArrayBuffer | ArrayBufferView

/** The descriptors of a `FontFace`, kept as given: the family is what names the font to a canvas; the rest is a browser's business. */
export interface FontFaceDescriptors {
  style?: string
  weight?: string | number
  stretch?: string
  display?: string
  featureSettings?: string
  variationSettings?: string
  unicodeRange?: string
}

/**
 * A font of the engine's font system, as the DOM's `FontFace`: `load()`
 * registers the bytes with the font system (`registerFont`) and the canvas
 * finds the family from then on. A face made of bytes registers them as
 * they are; one made of a URL fetches them (`data:` URLs decode here).
 */
export class FontFace {
  readonly family: string
  readonly descriptors: FontFaceDescriptors
  private readonly source: FontFaceSource
  private statusValue: 'unloaded' | 'loading' | 'loaded' | 'error' = 'unloaded'
  private readonly settled: Promise<FontFace>
  private resolve!: (face: FontFace) => void
  private reject!: (error: unknown) => void

  constructor(family: string, source: FontFaceSource, descriptors: FontFaceDescriptors = {}) {
    if (typeof family !== 'string' || family.trim() === '') {
      throw new TypeError(`FontFace: the family is a non-empty string, not ${JSON.stringify(family)}`)
    }
    if (!(typeof source === 'string' || source instanceof ArrayBuffer || ArrayBuffer.isView(source))) {
      throw new TypeError(`FontFace: the source is the font's bytes (an ArrayBuffer or a view of one) or a URL string, not ${typeof source}`)
    }
    this.family = family
    this.source = source
    this.descriptors = { ...descriptors }
    this.settled = new Promise<FontFace>((resolve, reject) => {
      this.resolve = resolve
      this.reject = reject
    })
    // A face that fails to load rejects this too; a document that never reads it hears nothing of it.
    this.settled.catch(() => {})
  }

  /** `"unloaded"` until `load()`, then `"loading"`, and `"loaded"` or `"error"`. */
  get status(): 'unloaded' | 'loading' | 'loaded' | 'error' {
    return this.statusValue
  }

  /** Resolves to the face once `load()` loaded it; rejects with what it threw. */
  get loaded(): Promise<FontFace> {
    return this.settled
  }

  /** Registers the font: resolves to this face; rejects when the bytes are no font or the URL did not fetch. A loaded face resolves at once. */
  async load(): Promise<FontFace> {
    if (this.statusValue === 'loaded')
      return this
    if (hasBrowserDom()) {
      throw new Error('nsh-pixijs: FontFace of nsh-pixijs loads fonts into the engine\'s font system on native; in a browser the global FontFace is the document\'s own')
    }
    this.statusValue = 'loading'
    try {
      const [weightMin, weightMax] = fontWeightRange(this.descriptors.weight)
      NativeCanvas2D.registerFontFace(unquotedFamily(this.family), await fontBytes(this.source), weightMin, weightMax)
    }
    catch (error) {
      this.statusValue = 'error'
      this.reject(error)
      throw error
    }
    this.statusValue = 'loaded'
    this.resolve(this)
    return this
  }
}

/** A `FontFace` weight descriptor as the CSS weight range it declares: `auto` or omitted (`0, 0`, meaning the font's own weight or variable axis), `normal` (400), `bold` (700), a number, or two numbers. Anything else is `normal`. */
function fontWeightRange(weight: string | number | undefined): [number, number] {
  const clamp = (value: number): number => Math.min(1000, Math.max(1, Math.round(value)))
  if (weight === undefined)
    return [0, 0]
  if (typeof weight === 'number') {
    return Number.isFinite(weight)
      ? [
          clamp(weight),
          clamp(weight),
        ]
      : [400, 400]
  }
  const text = weight.trim().toLowerCase()
  if (text === 'auto')
    return [0, 0]
  if (text === 'normal')
    return [400, 400]
  if (text === 'bold')
    return [700, 700]
  const parts = text.split(/\s+/)
  if (parts.length === 1 && parts[0] !== undefined && /^\d+$/.test(parts[0])) {
    const value = clamp(Number(parts[0]))
    return [value, value]
  }
  if (parts.length === 2 && parts[0] !== undefined && parts[1] !== undefined && /^\d+$/.test(parts[0]) && /^\d+$/.test(parts[1])) {
    const a = clamp(Number(parts[0]))
    const b = clamp(Number(parts[1]))
    return a <= b
      ? [a, b]
      : [b, a]
  }
  return [400, 400]
}

/** A `FontFace`'s family without the CSS quotes a quoted family may carry (`"'Outfit'"`, `'"Outfit"'`), trimmed. */
function unquotedFamily(family: string): string {
  const trimmed = family.trim()
  const quoted = trimmed.length >= 2 && ((trimmed[0] === '"' && trimmed.at(-1) === '"') || (trimmed[0] === '\'' && trimmed.at(-1) === '\''))
  return quoted
    ? trimmed.slice(1, -1).trim()
    : trimmed
}

/** The bytes of `source`: the font's own, or fetched from its URL (`data:` URLs decoded here). */
async function fontBytes(source: FontFaceSource): Promise<Uint8Array> {
  if (source instanceof ArrayBuffer)
    return new Uint8Array(source)
  if (ArrayBuffer.isView(source)) {
    // What crosses to Rust is a view's own bytes.
    const bytes = new Uint8Array(source.buffer, source.byteOffset, source.byteLength)
    return bytes.byteOffset === 0 && bytes.byteLength === source.buffer.byteLength
      ? bytes
      : bytes.slice()
  }
  const url = urlOf(source)
  if (url.startsWith('data:')) {
    const comma = url.indexOf(',')
    if (comma < 0)
      throw new TypeError(`FontFace: a data URL has a comma before its data, not ${JSON.stringify(url)}`)
    const meta = url.slice(5, comma)
    const data = url.slice(comma + 1)
    if (/;base64$/i.test(meta)) {
      const binary = atob(data)
      const bytes = new Uint8Array(binary.length)
      for (let i = 0; i < binary.length; i++)
        bytes[i] = binary.charCodeAt(i)
      return bytes
    }
    const percent = decodeURIComponent(data)
    const bytes = new Uint8Array(percent.length)
    for (let i = 0; i < percent.length; i++)
      bytes[i] = percent.charCodeAt(i)
    return bytes
  }
  const response = await fetch(url)
  if (!response.ok)
    throw new Error(`FontFace: fetching ${JSON.stringify(url)} answered ${response.status} ${response.statusText}`)
  return new Uint8Array(await response.arrayBuffer())
}

/** The URL of a `FontFace` string source: `url("…")` (as `pixi.js` writes it) unwrapped and unquoted, or the string itself. */
function urlOf(source: string): string {
  const css = source.trim()
  const wrapped = /^url\((.*)\)$/i.exec(css)
  if (wrapped === null)
    return css
  const inside = wrapped[1].trim()
  const quoted = inside.length >= 2 && ((inside[0] === '"' && inside.at(-1) === '"') || (inside[0] === '\'' && inside.at(-1) === '\''))
  return (quoted
    ? inside.slice(1, -1)
    : inside).trim()
}

/**
 * The fonts of the document as the DOM's `FontFaceSet` is, `[SetLike]`:
 * `pixi.js` adds the faces it loads here and deletes them on unload.
 * `ready` is resolved and `status` `"loaded"`: a face registers with the
 * font system as it loads, so nothing is ever pending.
 */
export class FontFaceSet extends Set<FontFace> {
  /** `"loaded"`: no face of the set is ever loading from the document's point of view. */
  readonly status = 'loaded' as const
  /** Resolved: nothing is ever loading. */
  readonly ready = Promise.resolve()

  /** Whether a font is available to draw with (`font`, a CSS shorthand, and the `text` it would draw): on native every family is (the canvas falls back by script as browsers do). */
  check(_font: string, _text?: string): boolean {
    return true
  }
}

/** The font set `DOMAdapter.getFontFaceSet()` answers on native. */
export const nshFontFaceSet: FontFaceSet = new FontFaceSet()

/**
 * Registers a font from its bytes (a TrueType, OpenType, WOFF or WOFF2
 * file, or a collection) in the engine's font system, for `font` to name by
 * family: the number of faces loaded; throws when the bytes are no font.
 * `family`, when given, aliases the loaded faces under that name whatever
 * the font calls itself (as a `FontFace`'s `family` does). In a browser
 * there is no engine font system to add to: 0.
 */
export function registerFont(bytes: Uint8Array, family?: string): number {
  if (hasBrowserDom())
    return 0
  if (family !== undefined) {
    const alias = unquotedFamily(family)
    if (alias === '')
      throw new TypeError('registerFont: the family alias is a non-empty string')
    return NativeCanvas2D.registerFontAs(alias, bytes)
  }
  return NativeCanvas2D.registerFont(bytes)
}

/** Whether the machine's fonts were found (one without any needs `registerFont`); in a browser, the document's are there. */
export function hasSystemFonts(): boolean {
  if (hasBrowserDom())
    return true
  return NativeCanvas2D.hasSystemFonts()
}

/** The installed families, sorted, for `font` to name; in a browser, the document does not list them. */
export function getInstalledFontFamilies(): string[] {
  if (hasBrowserDom())
    return []
  return NativeCanvas2D.fontFamilies()
}
