// The Canvas 2D context of a `VirtualCanvas` (`adapter.ts`) on native: the
// Rust canvas `NativeCanvas2D` (`nsh-pixijs/native`), drawn into
// synchronously, behind the properties and methods `pixi.js` v8 sets and
// calls for text (`CanvasTextGenerator`, `CanvasTextMetrics` and
// `DynamicBitmapFont`) and for a canvas texture's upload. In a browser the
// DOM's own context stands; this class is what `DOMAdapter.get()
// .getCanvasRenderingContext2D()` answers (`pixi.js` reads `'letterSpacing'
// in prototype` off it) and the global `CanvasRenderingContext2D`
// (`bootstrap.ts` installs it).
//
// The Rust canvas holds the truth (the font and text settings, the paints,
// the stroke, the shadow, the letter spacing, the transform, and their
// stack): every setter forwards to it. This side keeps what the DOM splits
// differently: the shadow, four properties over one call, sent before the
// next drawing or `save`; a gradient, which `pixi.js` fills with stops
// before assigning and may add stops to after, sent when assigned and again
// before drawing when a stop was added since; and the DOM's own forms (the
// colors and the font as set, `letterSpacing` as a px string).
//
// What the Rust canvas has no call for says so by throwing, never by drawing
// something else.

import type { NativeCanvas2D } from 'nsh-pixijs/native'
import type { VirtualCanvas } from './adapter'
import { NativeCanvasPattern, NativeImageBitmap } from 'nsh-pixijs/native'

// --- Gradients -------------------------------------------------------------------------------------------------

/** A stop of a gradient: where along it (`0..1`) and its CSS color. */
export interface NshCanvasGradientStop {
  offset: number
  color: string
}

/** A `CanvasGradient` as the Rust canvas takes it (`setFillGradient`, `setStrokeGradient`), in user space. */
export type NshCanvasGradientJson
  = | { kind: 'linear', x0: number, y0: number, x1: number, y1: number, stops: NshCanvasGradientStop[] }
    | { kind: 'radial', x0: number, y0: number, r0: number, x1: number, y1: number, r1: number, stops: NshCanvasGradientStop[] }

type NshCanvasGradientGeometry
  = | { kind: 'linear', x0: number, y0: number, x1: number, y1: number }
    | { kind: 'radial', x0: number, y0: number, r0: number, x1: number, y1: number, r1: number }

/**
 * A `CanvasGradient`: its stops as they were added (the canvas sorts them
 * and clamps their offsets), serialized into the canvas each time it is
 * assigned as a paint, and before a drawing when a stop was added since.
 * A gradient with no stop paints nothing, as a canvas's does.
 */
export class NshCanvasGradient {
  private readonly stops: NshCanvasGradientStop[] = []
  /** How many stops were added so far: what a context compares its last sending of the gradient with. */
  private revision = 0

  constructor(private readonly geometry: NshCanvasGradientGeometry) {}

  /** Adds a stop: `offset` is in `0..1` (else it throws, as the DOM's `IndexSizeError`). The color is the canvas's to refuse, when the gradient is assigned. */
  addColorStop(offset: number, color: string): void {
    const value = Number(offset)
    if (!Number.isFinite(value) || value < 0 || value > 1) {
      throw new RangeError(`addColorStop: the offset is a number from 0 to 1, not ${offset}`)
    }
    if (typeof color !== 'string') {
      throw new TypeError(`addColorStop: the color is a CSS color string, not ${typeof color}`)
    }
    this.stops.push({ offset: value, color })
    this.revision++
  }

  /** The stops added so far: a gradient with none paints nothing. */
  get stopCount(): number {
    return this.stops.length
  }

  /** Changes with every stop added: the revision of the gradient's stops. */
  get stopsRevision(): number {
    return this.revision
  }

  /** The gradient as the Rust canvas takes it, with its stops in the order added. */
  toJson(): NshCanvasGradientJson {
    return {
      ...this.geometry,
      stops: this.stops.map(stop => ({ ...stop })),
    }
  }
}

// --- Text metrics ----------------------------------------------------------------------------------------------

/** What `measureText` answers, as the DOM's `TextMetrics`: the advance and the ink and font boxes, in user space (see `NativeCanvas2D.measureText`). */
export interface NshTextMetrics {
  /** The advance, the letter spacing after the last glyph included. */
  width: number
  /** From the `textBaseline` line up to the ink. */
  actualBoundingBoxAscent: number
  /** From the `textBaseline` line down to the ink. */
  actualBoundingBoxDescent: number
  /** From the `textAlign` point left to the ink. */
  actualBoundingBoxLeft: number
  /** From the `textAlign` point right to the ink. */
  actualBoundingBoxRight: number
  /** From the alphabetic baseline up to the font's box. */
  fontBoundingBoxAscent: number
  /** From the alphabetic baseline down to the font's box. */
  fontBoundingBoxDescent: number
}

/** What `getImageData` answers, as the DOM's `ImageData`: straight RGBA, rows from the top. */
export interface NshImageData {
  data: Uint8ClampedArray
  width: number
  height: number
  colorSpace: 'srgb'
}

/** A `CanvasPattern` (`createPattern`): pixels tiled as a fill or stroke, with a transform. */
export class NshCanvasPattern {
  constructor(readonly native: NativeCanvasPattern) {}

  /** `CanvasPattern.setTransform(matrix)`: a `DOMMatrix2DInit` (`a`..`f` or `m11`..) or a PixiJS `Matrix` (`a`..`d`, `tx`, `ty`). */
  setTransform(transform?: ArrayLike<number> | Record<string, number | undefined> | null): void {
    if (transform === null || transform === undefined) {
      this.native.setTransform(1, 0, 0, 1, 0, 0)
      return
    }
    if ('length' in transform) {
      const values = transform as ArrayLike<number>
      this.native.setTransform(values[0] ?? 1, values[1] ?? 0, values[2] ?? 0, values[3] ?? 1, values[4] ?? 0, values[5] ?? 0)
      return
    }
    const m = transform as Record<string, number | undefined>
    this.native.setTransform(
      m.a ?? m.m11 ?? 1,
      m.b ?? m.m12 ?? 0,
      m.c ?? m.m21 ?? 0,
      m.d ?? m.m22 ?? 1,
      m.e ?? m.tx ?? m.m41 ?? 0,
      m.f ?? m.ty ?? m.m42 ?? 0,
    )
  }
}

// --- The state this side keeps ----------------------------------------------------------------------------------

type Paint = string | NshCanvasGradient | NshCanvasPattern

interface State {
  font: string
  textBaseline: string
  textAlign: string
  /** A CSS color as set, a gradient or a pattern. */
  fill: Paint
  stroke: Paint
  /** The stops revision of `fill` and `stroke` last sent to the canvas (when they are gradients). */
  fillSent: number
  strokeSent: number
  lineWidth: number
  lineCap: string
  lineJoin: string
  miterLimit: number
  /** The shadow as set: sent to the canvas together, when `shadowPending`. */
  shadowColor: string
  shadowBlur: number
  shadowOffsetX: number
  shadowOffsetY: number
  shadowPending: boolean
  /** In pixels. */
  letterSpacing: number
  /** `source-over` or `copy`. */
  composite: string
}

/** The Canvas 2D defaults (and what a resize resets to). */
function defaultState(): State {
  return {
    font: '10px sans-serif',
    textBaseline: 'alphabetic',
    textAlign: 'start',
    fill: '#000000',
    stroke: '#000000',
    fillSent: -1,
    strokeSent: -1,
    lineWidth: 1,
    lineCap: 'butt',
    lineJoin: 'miter',
    miterLimit: 10,
    shadowColor: 'rgba(0,0,0,0)',
    shadowBlur: 0,
    shadowOffsetX: 0,
    shadowOffsetY: 0,
    shadowPending: false,
    letterSpacing: 0,
    composite: 'source-over',
  }
}

const TEXT_BASELINES: ReadonlySet<string> = new Set([
  'alphabetic',
  'top',
  'hanging',
  'middle',
  'ideographic',
  'bottom',
])
const TEXT_ALIGNS: ReadonlySet<string> = new Set([
  'start',
  'end',
  'left',
  'right',
  'center',
])
const LINE_CAPS: ReadonlySet<string> = new Set(['butt', 'round', 'square'])
const LINE_JOINS: ReadonlySet<string> = new Set(['miter', 'round', 'bevel'])
const COMPOSITE_OPS: ReadonlySet<string> = new Set(['source-over', 'copy'])

/** The DOM's `long`: a whole number, and 0 for what is not finite. */
function whole(value: number): number {
  const number = Number(value)
  return Number.isFinite(number)
    ? Math.trunc(number)
    : 0
}

/**
 * The `letterSpacing` of a CSS length in px (`"2px"`, `"-1.5px"`, `"0"`),
 * or 0 for `"normal"`; `undefined` for anything else (another unit, a
 * unitless number), which a canvas ignores, keeping the previous one.
 */
function letterSpacingPx(value: unknown): number | undefined {
  if (typeof value !== 'string')
    return undefined
  const css = value.trim()
  if (css === 'normal')
    return 0
  const match = /^([+-]?(?:\d+(?:\.\d*)?|\.\d+))(px)?$/.exec(css)
  if (match === null)
    return undefined
  const px = Number(match[1])
  if (!Number.isFinite(px) || (match[2] === undefined && px !== 0))
    return undefined
  return px
}

/** A `letterSpacing` as the DOM answers it: a px string. */
function letterSpacingCss(px: number): string {
  return `${px}px`
}

// --- The context -----------------------------------------------------------------------------------------------

/**
 * The Canvas 2D context of a `VirtualCanvas` on native (see the module).
 * `pixi.js`'s text paths are what it is written against; the DOM's methods
 * the Rust canvas has no call for are left out, so calling one says so.
 */
export class NshCanvasRenderingContext2D {
  /** The canvas the context draws into. */
  readonly canvas: VirtualCanvas
  /** The Rust canvas: its pixels are what a texture upload copies (`WgpuDevice.copyCanvas2dToTexture`). */
  readonly native: NativeCanvas2D
  /** Kept, not applied: the canvas draws with source-over alpha. */
  globalAlpha = 1
  /** Kept, not applied: the canvas draws text and rectangles, never an image. */
  imageSmoothingEnabled = true

  private state: State = defaultState()
  /** What `save` stacked, beside the canvas's own stack. */
  private readonly stack: State[] = []
  /** The raw `font` last sent to the canvas, to skip redundant FFI calls; invalidated when the stack replaces the state. */
  private fontRaw: string | undefined

  constructor(canvas: VirtualCanvas, native: NativeCanvas2D) {
    this.canvas = canvas
    this.native = native
  }

  /**
   * Resizes the canvas and resets the context, as setting the canvas's
   * `width` or `height` does: transparent pixels, the default state, no
   * stack (`VirtualCanvas` calls it; a pooled canvas never carries one
   * text's settings over to the next).
   */
  reset(width: number, height: number): void {
    this.native.resize(width, height)
    this.state = defaultState()
    this.stack.length = 0
    this.fontRaw = undefined
  }

  /** `source-over` (the default) or `copy` (the whole destination replaced by each drawing); another value is ignored. */
  get globalCompositeOperation(): string {
    return this.state.composite
  }

  set globalCompositeOperation(op: string) {
    const value = String(op)
    if (!COMPOSITE_OPS.has(value))
      return
    this.native.setGlobalCompositeOperation(value)
    this.state.composite = value
  }

  // --- Text settings ------------------------------------------------------------------------------------------

  /** The `font` shorthand as the canvas holds it (`400 24px "Arial"`): an invalid one assigned is ignored, the previous kept. */
  get font(): string {
    return this.state.font
  }

  set font(font: string) {
    const value = String(font)
    if (value === this.fontRaw || value === this.state.font)
      return
    this.native.setFont(value)
    this.fontRaw = value
    // The canvas's own answer tells which font is in force.
    this.state.font = this.native.font
  }

  /** `alphabetic`, `top`, `hanging`, `middle`, `ideographic` or `bottom`; another value assigned is ignored. */
  get textBaseline(): string {
    return this.state.textBaseline
  }

  set textBaseline(baseline: string) {
    if (!TEXT_BASELINES.has(baseline))
      return
    this.native.setTextBaseline(baseline)
    this.state.textBaseline = baseline
  }

  /** `start`, `end`, `left`, `right` or `center`; another value assigned is ignored. */
  get textAlign(): string {
    return this.state.textAlign
  }

  set textAlign(align: string) {
    if (!TEXT_ALIGNS.has(align))
      return
    this.native.setTextAlign(align)
    this.state.textAlign = align
  }

  /** `letterSpacing` as a CSS length in px (`"2px"`, `"-1.5px"`, `"normal"`); another unit is ignored, as a canvas does. `pixi.js` sets it and `textLetterSpacing` alike. */
  get letterSpacing(): string {
    return letterSpacingCss(this.state.letterSpacing)
  }

  set letterSpacing(spacing: string) {
    const px = letterSpacingPx(spacing)
    if (px === undefined)
      return
    this.native.setLetterSpacing(px)
    this.state.letterSpacing = px
  }

  /** Chrome's first name of `letterSpacing`: the same property. */
  get textLetterSpacing(): string {
    return this.letterSpacing
  }

  set textLetterSpacing(spacing: string) {
    this.letterSpacing = spacing
  }

  // --- Paints --------------------------------------------------------------------------------------------------

  /** The fill as set: a CSS color, a gradient or a pattern; what is neither (`pixi.js` assigns `null` for a text with no fill) is ignored, the previous kept, as a canvas does. An invalid color is kept by the canvas's own rule (ignored there). */
  get fillStyle(): Paint {
    return this.state.fill
  }

  set fillStyle(paint: Paint | null | undefined) {
    if (paint instanceof NshCanvasGradient) {
      this.state.fill = paint
      this.sendFill()
    }
    else if (paint instanceof NshCanvasPattern) {
      this.native.setFillPattern(paint.native)
      this.state.fill = paint
    }
    else if (typeof paint === 'string') {
      this.native.setFillColor(paint)
      this.state.fill = paint
    }
  }

  /** The stroke, as `fillStyle` takes a paint. */
  get strokeStyle(): Paint {
    return this.state.stroke
  }

  set strokeStyle(paint: Paint | null | undefined) {
    if (paint instanceof NshCanvasGradient) {
      this.state.stroke = paint
      this.sendStroke()
    }
    else if (paint instanceof NshCanvasPattern) {
      this.native.setStrokePattern(paint.native)
      this.state.stroke = paint
    }
    else if (typeof paint === 'string') {
      this.native.setStrokeColor(paint)
      this.state.stroke = paint
    }
  }

  /** For `strokeText`: positive, else ignored (the default is 1). */
  get lineWidth(): number {
    return this.state.lineWidth
  }

  set lineWidth(width: number) {
    if (!Number.isFinite(width) || width <= 0)
      return
    this.native.setLineWidth(width)
    this.state.lineWidth = width
  }

  /** `butt`, `round` or `square`; another value is ignored. */
  get lineCap(): string {
    return this.state.lineCap
  }

  set lineCap(cap: string) {
    if (!LINE_CAPS.has(cap))
      return
    this.native.setLineCap(cap)
    this.state.lineCap = cap
  }

  /** `miter`, `round` or `bevel`; another value is ignored. */
  get lineJoin(): string {
    return this.state.lineJoin
  }

  set lineJoin(join: string) {
    if (!LINE_JOINS.has(join))
      return
    this.native.setLineJoin(join)
    this.state.lineJoin = join
  }

  /** For a miter join: positive, else ignored (the default is 10). */
  get miterLimit(): number {
    return this.state.miterLimit
  }

  set miterLimit(limit: number) {
    if (!Number.isFinite(limit) || limit <= 0)
      return
    this.native.setMiterLimit(limit)
    this.state.miterLimit = limit
  }

  /** The shadow's color as set; a transparent one casts none. The four shadow settings reach the canvas together, before the next drawing. */
  get shadowColor(): string {
    return this.state.shadowColor
  }

  set shadowColor(color: string) {
    this.state.shadowColor = String(color)
    this.state.shadowPending = true
  }

  /** The shadow's blur in pixels; negative or non-finite is ignored. */
  get shadowBlur(): number {
    return this.state.shadowBlur
  }

  set shadowBlur(blur: number) {
    if (!Number.isFinite(blur) || blur < 0)
      return
    this.state.shadowBlur = blur
    this.state.shadowPending = true
  }

  /** The shadow's offset right, in device pixels; non-finite is ignored. */
  get shadowOffsetX(): number {
    return this.state.shadowOffsetX
  }

  set shadowOffsetX(offset: number) {
    if (!Number.isFinite(offset))
      return
    this.state.shadowOffsetX = offset
    this.state.shadowPending = true
  }

  /** The shadow's offset down, in device pixels; non-finite is ignored. */
  get shadowOffsetY(): number {
    return this.state.shadowOffsetY
  }

  set shadowOffsetY(offset: number) {
    if (!Number.isFinite(offset))
      return
    this.state.shadowOffsetY = offset
    this.state.shadowPending = true
  }

  /** Sends the fill gradient, as its stops are now. */
  private sendFill(): void {
    const fill = this.state.fill
    if (!(fill instanceof NshCanvasGradient))
      return
    if (fill.stopCount === 0) {
      // A gradient with no stop paints nothing, as a canvas's does.
      this.native.setFillColor('transparent')
    }
    else {
      this.native.setFillGradient(JSON.stringify(fill.toJson()))
    }
    this.state.fillSent = fill.stopsRevision
  }

  private sendStroke(): void {
    const stroke = this.state.stroke
    if (!(stroke instanceof NshCanvasGradient))
      return
    if (stroke.stopCount === 0)
      this.native.setStrokeColor('transparent')
    else
      this.native.setStrokeGradient(JSON.stringify(stroke.toJson()))
    this.state.strokeSent = stroke.stopsRevision
  }

  /** Tells the canvas the shadow, and the gradients a stop was added to, since it was last told: before a drawing, and before a `save` (the canvas stacks its own state). */
  private sync(): void {
    const state = this.state
    if (state.shadowPending) {
      this.native.setShadow(state.shadowColor, state.shadowBlur, state.shadowOffsetX, state.shadowOffsetY)
      state.shadowPending = false
    }
    if (state.fill instanceof NshCanvasGradient && state.fill.stopsRevision !== state.fillSent)
      this.sendFill()
    if (state.stroke instanceof NshCanvasGradient && state.stroke.stopsRevision !== state.strokeSent)
      this.sendStroke()
  }

  // --- The stack and the transform ----------------------------------------------------------------------------

  /** Saves the drawing state: the canvas's own (the transform, the text settings, the paints, the stroke, the shadow) and this side's, after telling it what was pending. */
  save(): void {
    this.sync()
    this.native.save()
    this.stack.push({ ...this.state })
  }

  /** Restores the state last saved; nothing when none was. */
  restore(): void {
    const saved = this.stack.pop()
    if (saved === undefined)
      return
    this.native.restore()
    this.state = saved
    this.fontRaw = undefined
  }

  /** The transform as the identity again (the rest of the state kept). */
  resetTransform(): void {
    this.native.resetTransform()
  }

  scale(sx: number, sy: number): void {
    this.native.scale(sx, sy)
  }

  translate(x: number, y: number): void {
    this.native.translate(x, y)
  }

  /** Rotates the transform by `angle` radians, clockwise. */
  rotate(angle: number): void {
    this.native.rotate(angle)
  }

  /** Multiplies the transform by the matrix `[a c e; b d f]`. */
  transform(a: number, b: number, c: number, d: number, e: number, f: number): void {
    this.native.transform(a, b, c, d, e, f)
  }

  /** `setTransform(a, b, c, d, e, f)`, or `setTransform(matrix)` with a `DOMMatrix2DInit` (`a`..`f`, or `m11`.. as the DOM aliases them); none: the identity. */
  setTransform(a?: number | DOMMatrix2DInit, b = 0, c = 0, d = 1, e = 0, f = 0): void {
    if (typeof a === 'object' && a !== null) {
      const m = a as Record<string, number | undefined>
      const component = (primary: string, alias: string, fallback: number): number => m[primary] ?? m[alias] ?? fallback
      this.native.setTransform(component('a', 'm11', 1), component('b', 'm12', 0), component('c', 'm21', 0), component('d', 'm22', 1), component('e', 'm41', 0), component('f', 'm42', 0))
      return
    }
    this.native.setTransform(a ?? 1, b, c, d, e, f)
  }

  // --- Drawing ------------------------------------------------------------------------------------------------

  /** Clears a rectangle to transparent, under the transform. */
  clearRect(x: number, y: number, w: number, h: number): void {
    this.native.clearRect(x, y, w, h)
  }

  /** Fills a rectangle with `fillStyle`, casting the shadow. */
  fillRect(x: number, y: number, w: number, h: number): void {
    this.sync()
    this.native.fillRect(x, y, w, h)
  }

  /** Strokes a rectangle with `strokeStyle` and the line settings, casting the shadow. */
  strokeRect(x: number, y: number, w: number, h: number): void {
    this.sync()
    this.native.strokeRect(x, y, w, h)
  }

  /** Starts a new current path, replacing any before. */
  beginPath(): void {
    this.native.beginPath()
  }

  /** Starts a new subpath at `(x, y)`. */
  moveTo(x: number, y: number): void {
    this.native.moveTo(x, y)
  }

  /** Adds a line from the current point to `(x, y)`. */
  lineTo(x: number, y: number): void {
    this.native.lineTo(x, y)
  }

  /** Adds a closed rectangle to the current path. */
  rect(x: number, y: number, w: number, h: number): void {
    this.native.rect(x, y, w, h)
  }

  /** Closes the current subpath. */
  closePath(): void {
    this.native.closePath()
  }

  /** Fills the current path with `fillStyle`, casting the shadow; the path stays current. */
  fill(): void {
    this.sync()
    this.native.fill()
  }

  /** Strokes the current path with `strokeStyle` and the line settings, casting the shadow; the path stays current. */
  stroke(): void {
    this.sync()
    this.native.stroke()
  }

  /** Fills `text` at `(x, y)` with `fillStyle`, casting the shadow. (`maxWidth` is not supported: a canvas would condense the text to it.) */
  fillText(text: string, x: number, y: number, maxWidth?: number): void {
    if (maxWidth !== undefined && maxWidth < Number.POSITIVE_INFINITY) {
      throw new Error('nsh-pixijs: CanvasRenderingContext2D.fillText maxWidth is not supported on native (the canvas draws the text as it is)')
    }
    this.sync()
    this.native.fillText(String(text), x, y)
  }

  /** Strokes `text` at `(x, y)` with `strokeStyle` and the line settings, casting the shadow. */
  strokeText(text: string, x: number, y: number, maxWidth?: number): void {
    if (maxWidth !== undefined && maxWidth < Number.POSITIVE_INFINITY) {
      throw new Error('nsh-pixijs: CanvasRenderingContext2D.strokeText maxWidth is not supported on native (the canvas draws the text as it is)')
    }
    this.sync()
    this.native.strokeText(String(text), x, y)
  }

  /** Measures `text` as `fillText` would draw it, in user space: the advance and the ink and font boxes. */
  measureText(text: string): NshTextMetrics {
    const values = this.native.measureTextValues(String(text))
    return {
      width: values[0]!,
      actualBoundingBoxAscent: values[1]!,
      actualBoundingBoxDescent: values[2]!,
      actualBoundingBoxLeft: values[3]!,
      actualBoundingBoxRight: values[4]!,
      fontBoundingBoxAscent: values[5]!,
      fontBoundingBoxDescent: values[6]!,
    }
  }

  /** A linear gradient from `(x0, y0)` to `(x1, y1)`, in user space, with no stop yet. */
  createLinearGradient(x0: number, y0: number, x1: number, y1: number): NshCanvasGradient {
    return new NshCanvasGradient({ kind: 'linear', x0, y0, x1, y1 })
  }

  /** A radial gradient from the circle at `(x0, y0)` of radius `r0` to the one at `(x1, y1)` of radius `r1`, with no stop yet. */
  createRadialGradient(x0: number, y0: number, r0: number, x1: number, y1: number, r1: number): NshCanvasGradient {
    if (r0 < 0 || r1 < 0) {
      throw new RangeError(`createRadialGradient: a radius is not negative (got ${r0} and ${r1})`)
    }
    return new NshCanvasGradient({
      kind: 'radial',
      x0,
      y0,
      r0,
      x1,
      y1,
      r1,
    })
  }

  /**
   * The pixels of a rectangle of the canvas, in device pixels (not under
   * the transform), as `getImageData` reads them: straight RGBA, rows from
   * the top, transparent black outside the canvas. A negative extent is
   * normalized, as the DOM does; an empty one throws (its `IndexSizeError`).
   */
  getImageData(sx: number, sy: number, sw: number, sh: number): NshImageData {
    let left = whole(sx)
    let top = whole(sy)
    let width = whole(sw)
    let height = whole(sh)
    if (width < 0) {
      left += width
      width = -width
    }
    if (height < 0) {
      top += height
      height = -height
    }
    if (width === 0 || height === 0) {
      throw new RangeError(`getImageData: the rectangle is ${width} × ${height}, and has no pixels`)
    }
    const data = new Uint8ClampedArray(width * height * 4)
    const canvasWidth = this.native.width
    const canvasHeight = this.native.height
    const x0 = Math.max(left, 0)
    const y0 = Math.max(top, 0)
    const x1 = Math.min(left + width, canvasWidth)
    const y1 = Math.min(top + height, canvasHeight)
    if (x0 < x1 && y0 < y1) {
      const copyWidth = x1 - x0
      const copyHeight = y1 - y0
      const rgba = this.native.rgbaRect(x0, y0, copyWidth, copyHeight)
      const dstX0 = x0 - left
      const dstY0 = y0 - top
      if (copyWidth === width && copyHeight === height && dstX0 === 0 && dstY0 === 0) {
        data.set(rgba)
      }
      else {
        for (let y = 0; y < copyHeight; y++) {
          const from = y * copyWidth * 4
          data.set(rgba.subarray(from, from + copyWidth * 4), ((dstY0 + y) * width + dstX0) * 4)
        }
      }
    }
    return {
      data,
      width,
      height,
      colorSpace: 'srgb',
    }
  }

  /** Creates blank `ImageData` of `sw` × `sh` pixels (or, given an `ImageData`, of its size), transparent black. */
  createImageData(sw: number, sh: number | NshImageData): NshImageData {
    const width = whole(typeof sh === 'number'
      ? sw
      : sh.width)
    const height = whole(typeof sh === 'number'
      ? sh
      : sh.height)
    if (width <= 0 || height <= 0)
      throw new RangeError(`createImageData: ${width} × ${height} has no pixels`)
    return {
      data: new Uint8ClampedArray(width * height * 4),
      width,
      height,
      colorSpace: 'srgb',
    }
  }

  /**
   * Writes pixels of an `ImageData` into the canvas at device pixel `(dx, dy)`,
   * without the transform, shadow or compositing; the optional dirty rectangle
   * selects a sub-rectangle of the image. What falls outside the canvas is
   * clipped.
   */
  putImageData(image: NshImageData, dx: number, dy: number, dirtyX = 0, dirtyY = 0, dirtyWidth?: number, dirtyHeight?: number): void {
    const data = image.data
    const imageWidth = whole(image.width)
    const imageHeight = whole(image.height)
    if (data === undefined || imageWidth <= 0 || imageHeight <= 0)
      return
    let left = whole(dirtyX)
    let top = whole(dirtyY)
    let width = dirtyWidth === undefined
      ? imageWidth - left
      : whole(dirtyWidth)
    let height = dirtyHeight === undefined
      ? imageHeight - top
      : whole(dirtyHeight)
    if (width < 0) {
      left += width
      width = -width
    }
    if (height < 0) {
      top += height
      height = -height
    }
    const x0 = Math.max(left, 0)
    const y0 = Math.max(top, 0)
    const x1 = Math.min(left + width, imageWidth)
    const y1 = Math.min(top + height, imageHeight)
    if (x0 >= x1 || y0 >= y1)
      return
    const regionWidth = x1 - x0
    const regionHeight = y1 - y0
    const region = new Uint8Array(regionWidth * regionHeight * 4)
    for (let y = 0; y < regionHeight; y++) {
      const from = ((y0 + y) * imageWidth + x0) * 4
      region.set(data.subarray(from, from + regionWidth * 4), y * regionWidth * 4)
    }
    this.native.putImageData(dx + x0, dy + y0, regionWidth, regionHeight, region)
  }

  /**
   * Draws a source image into the canvas: `(source, dx, dy)`,
   * `(source, dx, dy, dw, dh)` or
   * `(source, sx, sy, sw, sh, dx, dy, dw, dh)`. The source is a
   * `VirtualCanvas` or an `ImageBitmap` (the wrapper of `bootstrap.ts`, or
   * the `NativeImageBitmap` itself). The destination is under the current
   * transform, scaled bilinearly, casting the shadow.
   */
  drawImage(source: unknown, ...args: number[]): void {
    let nativeCanvas: NativeCanvas2D | undefined
    let bitmap: NativeImageBitmap | undefined
    let createdBitmap: NativeImageBitmap | undefined
    let sourceWidth: number
    let sourceHeight: number
    if (isVirtualCanvas(source)) {
      nativeCanvas = source.nativeCanvas2D
      if (nativeCanvas === undefined) {
        // A WebGPU-backed canvas (PixiJS's `extract` copies a texture into one
        // and draws it into a 2D canvas): its pixels are read back from the
        // surface and drawn as a straight-RGBA bitmap.
        const pixels = source.readPixels()
        if (pixels === undefined || pixels.width === 0 || pixels.height === 0) {
          throw new TypeError('CanvasRenderingContext2D.drawImage: the VirtualCanvas has no 2D or WebGPU pixels to copy from')
        }
        bitmap = createdBitmap = NativeImageBitmap.fromRgba(pixels.width, pixels.height, pixels.data)
        sourceWidth = pixels.width
        sourceHeight = pixels.height
      }
      else {
        sourceWidth = nativeCanvas.width
        sourceHeight = nativeCanvas.height
      }
    }
    else {
      bitmap = bitmapOf(source)
      if (bitmap === undefined) {
        throw new TypeError(`CanvasRenderingContext2D.drawImage: the source is a VirtualCanvas, an ImageBitmap or a NativeImageBitmap, not ${describeSource(source)}`)
      }
      sourceWidth = bitmap.width
      sourceHeight = bitmap.height
    }
    if (args.length !== 2 && args.length !== 4 && args.length !== 8) {
      throw new TypeError(`CanvasRenderingContext2D.drawImage: 3, 5 or 9 arguments in all (the source and 2, 4 or 8 numbers), not ${args.length + 1}`)
    }
    let sx: number
    let sy: number
    let sw: number
    let sh: number
    let dx: number
    let dy: number
    let dw: number
    let dh: number
    if (args.length === 8) {
      [sx, sy, sw, sh, dx, dy, dw, dh] = args as [number, number, number, number, number, number, number, number]
    }
    else if (args.length === 4) {
      [sx, sy, sw, sh, dx, dy, dw, dh] = [
        0,
        0,
        sourceWidth,
        sourceHeight,
        ...args,
      ]
    }
    else {
      sx = 0
      sy = 0
      sw = sourceWidth
      sh = sourceHeight
      dx = args[0]!
      dy = args[1]!
      dw = sourceWidth
      dh = sourceHeight
    }
    this.sync()
    try {
      if (nativeCanvas === this.native)
        this.native.drawSelf(sx, sy, sw, sh, dx, dy, dw, dh)
      else if (nativeCanvas !== undefined)
        this.native.drawCanvas2d(nativeCanvas, sx, sy, sw, sh, dx, dy, dw, dh)
      else
        this.native.drawImageBitmap(bitmap!, sx, sy, sw, sh, dx, dy, dw, dh)
    }
    finally {
      createdBitmap?.close()
    }
  }

  /**
   * `createPattern(image, repetition)`: a pattern of a `VirtualCanvas`, an
   * `ImageBitmap` (decoded pixels), or an `ImageData`, tiled as `repeat`,
   * `repeat-x`, `repeat-y` or `no-repeat`; `null` for another repetition.
   */
  createPattern(image?: unknown, repetition?: string | null): NshCanvasPattern | null {
    const repeat = repetition === null || repetition === undefined
      ? 'repeat'
      : String(repetition)
    if (repeat !== 'repeat' && repeat !== 'repeat-x' && repeat !== 'repeat-y' && repeat !== 'no-repeat')
      return null
    let native: NativeCanvasPattern
    if (isVirtualCanvas(image)) {
      const nativeCanvas = image.nativeCanvas2D
      if (nativeCanvas !== undefined) {
        native = NativeCanvasPattern.fromCanvas2d(nativeCanvas, repeat)
      }
      else {
        const pixels = image.readPixels()
        if (pixels === undefined || pixels.width === 0 || pixels.height === 0)
          throw new TypeError('CanvasRenderingContext2D.createPattern: the VirtualCanvas has no 2D or WebGPU pixels')
        const bitmap = NativeImageBitmap.fromRgba(pixels.width, pixels.height, pixels.data)
        try {
          native = new NativeCanvasPattern(bitmap, repeat)
        }
        finally {
          bitmap.close()
        }
      }
    }
    else {
      const bitmap = bitmapOf(image)
      if (bitmap !== undefined) {
        native = new NativeCanvasPattern(bitmap, repeat)
      }
      else {
        const data = (image as { data?: unknown } | null)?.data
        const width = (image as { width?: unknown } | null)?.width
        const height = (image as { height?: unknown } | null)?.height
        if (data instanceof Uint8ClampedArray && typeof width === 'number' && typeof height === 'number' && width > 0 && height > 0) {
          const bitmap = NativeImageBitmap.fromRgba(width, height, new Uint8Array(data.buffer, data.byteOffset, data.byteLength))
          try {
            native = new NativeCanvasPattern(bitmap, repeat)
          }
          finally {
            bitmap.close()
          }
        }
        else {
          throw new TypeError(`CanvasRenderingContext2D.createPattern: the image is a VirtualCanvas, an ImageBitmap or an ImageData, not ${describeSource(image)}`)
        }
      }
    }
    return new NshCanvasPattern(native)
  }
}

/** Whether `source` is a `VirtualCanvas` (`adapter.ts`): an event target with a 2D context and a Rust canvas behind it (checked structurally to avoid a cycle with `adapter.ts`). */
function isVirtualCanvas(source: unknown): source is VirtualCanvas {
  return typeof source === 'object' && source !== null && 'getContext' in source && 'nativeCanvas2D' in source
}

/** The `NativeImageBitmap` behind an `ImageBitmap` (its `native`) or a `NativeImageBitmap` itself; `undefined` for anything else. */
function bitmapOf(source: unknown): NativeImageBitmap | undefined {
  if (source instanceof NativeImageBitmap)
    return source
  if (typeof source === 'object' && source !== null) {
    const native = (source as { native?: unknown }).native
    if (native instanceof NativeImageBitmap)
      return native
  }
  return undefined
}

/** What a source `drawImage` was given, for its `TypeError`. */
function describeSource(source: unknown): string {
  if (source === null)
    return 'null'
  if (typeof source !== 'object')
    return typeof source
  const name = (source as { constructor?: { name?: string } }).constructor?.name
  return name && name !== 'Object'
    ? name
    : 'an object that is neither'
}

/** The DOM's `DOMMatrix2DInit`, as `setTransform` takes it: the components, or their `m` aliases. */
interface DOMMatrix2DInit {
  a?: number
  b?: number
  c?: number
  d?: number
  e?: number
  f?: number
  m11?: number
  m12?: number
  m21?: number
  m22?: number
  m41?: number
  m42?: number
}
