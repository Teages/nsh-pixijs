// The Canvas 2D context of native (`NshCanvasRenderingContext2D` over the Rust
// `NativeCanvas2D`) in QuickJS, and `pixi.js`'s text on it: what the macOS E2E
// of `pixi-view.test.tsx` sees as pixels in a screenshot is measured here,
// where the pixels can be read back (`getImageData`).
//
// A headless run's test engine has the native module (and the machine's
// fonts); under `--target` the native module runs in the app alone, and these
// tests skip, as the runtime isolation test's surface test does.

import type { NshTextMetrics } from '../src/canvas2d'
import { createImageBitmap, ensurePixiRuntime, FontFace, getInstalledFontFamilies, Image, registerFont, registerPixi } from 'nsh-pixijs'
import { NativeCanvas2D } from 'nsh-pixijs/native'
import { beforeAll, expect, test } from 'nsh/test'
import * as PIXI from 'pixi.js'
import { VirtualCanvas } from '../src/adapter'
import { NshCanvasGradient, NshCanvasPattern, NshCanvasRenderingContext2D } from '../src/canvas2d'
import { GRADIENT_TEXT } from './pixi-scene'
import 'pixi.js/unsafe-eval'

registerPixi(PIXI)

const {
  BitmapFont,
  BitmapFontManager,
  BitmapText,
  CanvasTextGenerator,
  CanvasTextMetrics,
  DOMAdapter,
  FillGradient,
  Text,
  TextStyle,
} = PIXI

/** A 2 × 2 PNG: red, green on the top row, blue, a transparent texel on the bottom. */
const QUAD_PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAE0lEQVR42mP4z8DwHwyBNAgwAABIyQj4xTT9BQAAAABJRU5ErkJggg=='

/** Whether this engine has the native module: a headless run's does; under `--target` it runs in the app alone. */
let native = false

beforeAll(async () => {
  try {
    new NativeCanvas2D(1, 1).dispose()
  }
  catch (error) {
    if (String(error).includes('--target'))
      return
    throw error
  }
  native = true
  await ensurePixiRuntime()
})

/** A canvas of `width` × `height` with its 2D context, as `pixi.js`'s pool makes one. */
function canvasOf(width: number, height: number): { canvas: VirtualCanvas, context: NshCanvasRenderingContext2D } {
  const canvas = DOMAdapter.get().createCanvas(width, height) as unknown as VirtualCanvas
  const context = canvas.getContext('2d')!
  return { canvas, context }
}

/** The pixels of a rectangle of `image` (an `NshImageData`), as `[r, g, b, a]` tuples. */
function pixelsOf(image: { data: Uint8ClampedArray, width: number, height: number }, x0 = 0, y0 = 0, width = image.width - x0, height = image.height - y0): number[][] {
  const out: number[][] = []
  for (let y = y0; y < y0 + height; y++) {
    for (let x = x0; x < x0 + width; x++) {
      const i = (y * image.width + x) * 4
      out.push([
        image.data[i],
        image.data[i + 1],
        image.data[i + 2],
        image.data[i + 3],
      ])
    }
  }
  return out
}

/** How many pixels of `image`'s rectangle pass `is`. */
function count(image: { data: Uint8ClampedArray, width: number, height: number }, is: (p: number[]) => boolean, x0?: number, y0?: number, width?: number, height?: number): number {
  return pixelsOf(image, x0, y0, width, height).filter(is).length
}

/** Opaque ink. */
const ink = (p: number[]) => p[3]! > 128

/** Whether `p` is `color` within `tolerance` a channel (opaque). */
function nearColor(p: number[], color: [number, number, number], tolerance = 6): boolean {
  return p[3]! === 255 && Math.abs(p[0]! - color[0]) <= tolerance && Math.abs(p[1]! - color[1]) <= tolerance && Math.abs(p[2]! - color[2]) <= tolerance
}

test('the context measures Latin and CJK text with the machine\'s fonts, and getImageData reads the glyphs it draws back', () => {
  if (!native)
    return
  expect(NativeCanvas2D.hasSystemFonts()).toBe(true)
  const families = getInstalledFontFamilies()
  expect(families.length).toBeGreaterThan(0)
  expect([...families].sort()).toEqual(families)
  expect(families).toEqual(NativeCanvas2D.fontFamilies())

  const { canvas, context } = canvasOf(240, 120)
  expect(canvas.width).toBe(240)
  expect(context.canvas).toBe(canvas)
  expect(context.native.width).toBe(240)
  expect(context.native.height).toBe(120)
  expect(canvas.getContext('2d')).toBe(context)
  expect(canvas.nativeCanvas2D).toBe(context.native)
  // The defaults, as a canvas's.
  expect(context.font).toBe('10px sans-serif')
  expect(context.textBaseline).toBe('alphabetic')
  expect(context.textAlign).toBe('start')
  expect(context.fillStyle).toBe('#000000')
  expect(context.strokeStyle).toBe('#000000')
  expect(context.lineWidth).toBe(1)
  expect(context.letterSpacing).toBe('0px')
  expect(context.shadowColor).toBe('rgba(0,0,0,0)')
  expect(context.shadowBlur).toBe(0)

  // The font is kept as the canvas writes it out; an invalid one is ignored.
  context.font = '24px Arial'
  expect(context.font).toBe('400 24px "Arial"')
  context.font = 'nonsense'
  expect(context.font).toBe('400 24px "Arial"')
  const latin = context.measureText('Hello')
  expect(latin.width).toBeGreaterThan(40)
  expect(latin.width).toBeLessThan(75)
  expect(latin.actualBoundingBoxAscent).toBeGreaterThan(12)
  expect(latin.actualBoundingBoxDescent).toBeGreaterThanOrEqual(0)
  expect(latin.fontBoundingBoxAscent).toBeGreaterThan(latin.actualBoundingBoxAscent)
  expect(latin.fontBoundingBoxDescent).toBeGreaterThan(0)
  // CJK: a full em per glyph, from the font the canvas falls back to by script.
  const cjk = context.measureText('你好')
  expect(cjk.width).toBeGreaterThanOrEqual(44)
  expect(cjk.width).toBeLessThanOrEqual(52)
  expect(cjk.actualBoundingBoxAscent).toBeGreaterThan(10)
  expect(context.measureText('').width).toBe(0)

  // The text settings read back; another value is ignored.
  context.textBaseline = 'top'
  expect(context.textBaseline).toBe('top')
  context.textBaseline = 'middle-ish'
  expect(context.textBaseline).toBe('top')
  context.textAlign = 'center'
  expect(context.textAlign).toBe('center')
  context.textAlign = 'justify'
  expect(context.textAlign).toBe('center')
  // `pixi.js` assigns `null` for a text with no fill: the paint is kept, as a canvas keeps it.
  context.fillStyle = '#ffffff'
  context.fillStyle = null
  expect(context.fillStyle).toBe('#ffffff')
  context.strokeStyle = undefined
  expect(context.strokeStyle).toBe('#000000')
  expect(context.imageSmoothingEnabled).toBe(true)

  // Drawn: Latin on one line, CJK below it, read back as straight RGBA (white, not premultiplied gray).
  context.textBaseline = 'alphabetic'
  context.fillText('Hello', 10, 50)
  context.fillText('你好', 10, 100)
  const image = context.getImageData(0, 0, 240, 120)
  expect(image.width).toBe(240)
  expect(image.height).toBe(120)
  expect(image.data.length).toBe(240 * 120 * 4)
  const white = (p: number[]) => p[3]! > 200 && p[0]! > 250 && p[1]! > 250 && p[2]! > 250
  expect(count(image, white)).toBeGreaterThan(200)
  expect(count(image, ink, 0, 20, 120, 40)).toBeGreaterThan(100)
  expect(count(image, ink, 0, 70, 120, 40)).toBeGreaterThan(150)
  expect(count(image, ink, 200, 0, 40, 120)).toBe(0)
  // A sub-rectangle, and the canvas's own pixels through it; outside the canvas, transparent black.
  context.fillRect(230, 110, 10, 10)
  const corner = context.getImageData(230, 110, 20, 20)
  expect(corner.width).toBe(20)
  expect(corner.height).toBe(20)
  expect(pixelsOf(corner, 0, 0, 1, 1)).toEqual([
    [255, 255, 255, 255],
  ])
  expect(pixelsOf(corner, 15, 15, 1, 1)).toEqual([
    [0, 0, 0, 0],
  ])
  // `getImageData` of a `NativeCanvas2D` and its context agree.
  expect(Array.from(corner.data.subarray(0, 4))).toEqual([255, 255, 255, 255])
  expect(() => context.getImageData(0, 0, 0, 10)).toThrow(RangeError)
})

test('a stroke, a shadow and gradients reach the canvas as pixi.js sets them, the gradients from their stops at assignment and at drawing', () => {
  if (!native)
    return
  const { context } = canvasOf(200, 100)
  context.font = '32px Arial'
  context.textBaseline = 'alphabetic'

  // `strokeText` draws the outline: the counter of an O stays transparent.
  context.strokeStyle = '#ff0000'
  context.lineWidth = 3
  context.lineJoin = 'round'
  context.lineCap = 'butt'
  context.miterLimit = 2
  expect(context.lineWidth).toBe(3)
  expect(context.lineJoin).toBe('round')
  expect(context.lineCap).toBe('butt')
  expect(context.miterLimit).toBe(2)
  context.lineWidth = -1
  expect(context.lineWidth).toBe(3)
  context.strokeText('O', 20, 60)
  const red = (p: number[]) => p[3]! > 128 && p[0]! > 200 && p[1]! < 60 && p[2]! < 60
  expect(count(context.getImageData(0, 0, 200, 100), red)).toBeGreaterThan(100)
  // The counter of the O (its middle) stays transparent.
  expect(pixelsOf(context.getImageData(32, 49, 1, 1), 0, 0, 1, 1)).toEqual([
    [0, 0, 0, 0],
  ])

  // The shadow: the four settings are read back as set, reach the canvas together, and offset the silhouette.
  context.shadowColor = 'rgba(255,0,0,1)'
  context.shadowBlur = 0
  context.shadowOffsetX = 40
  context.shadowOffsetY = 0
  expect(context.shadowColor).toBe('rgba(255,0,0,1)')
  expect(context.shadowOffsetX).toBe(40)
  expect(context.shadowOffsetY).toBe(0)
  expect(context.shadowBlur).toBe(0)
  context.shadowBlur = -3
  expect(context.shadowBlur).toBe(0)
  context.fillStyle = '#00ff00'
  context.fillText('I', 20, 100)
  const green = (p: number[]) => p[3]! > 128 && p[1]! > 200 && p[0]! < 60 && p[2]! < 60
  const shadowed = context.getImageData(0, 60, 200, 40)
  expect(count(shadowed, green, 0, 0, 30, 40)).toBeGreaterThan(20)
  expect(count(shadowed, red, 50, 0, 30, 40)).toBeGreaterThan(20)
  expect(count(shadowed, ink, 0, 5, 200, 1)).toBe(0)
  // A shadow with zero blur and zero offset is not drawn (HTML Canvas 2D): a translucent fill keeps its own alpha.
  context.shadowColor = 'rgba(0,0,0,1)'
  context.shadowBlur = 0
  context.shadowOffsetX = 0
  context.shadowOffsetY = 0
  context.clearRect(0, 0, 200, 100)
  context.fillStyle = 'rgba(255,0,0,0.25)'
  context.fillRect(20, 20, 20, 20)
  expect(pixelsOf(context.getImageData(20, 20, 1, 1), 0, 0, 1, 1)).toEqual([
    [255, 0, 0, 64],
  ])
  context.shadowColor = 'rgba(0,0,0,0)'
  context.fillStyle = '#000000'
  context.fillText('I', 100, 100)
  expect(count(context.getImageData(100, 60, 30, 40), ink)).toBeGreaterThan(20)
  expect(count(context.getImageData(140, 60, 30, 40), ink)).toBe(0)

  // A linear gradient: pixi.js adds its stops before assigning it.
  const linear = context.createLinearGradient(0, 0, 100, 0)
  expect(linear instanceof NshCanvasGradient).toBe(true)
  linear.addColorStop(0, '#ffff00')
  linear.addColorStop(1, '#ff00ff')
  expect(linear.toJson()).toEqual({
    kind: 'linear',
    x0: 0,
    y0: 0,
    x1: 100,
    y1: 0,
    stops: [
      { offset: 0, color: '#ffff00' },
      { offset: 1, color: '#ff00ff' },
    ],
  })
  expect(() => linear.addColorStop(1.5, '#ffffff')).toThrow(RangeError)
  context.fillStyle = linear
  expect(context.fillStyle).toBe(linear)
  context.clearRect(0, 0, 200, 100)
  context.fillRect(0, 0, 100, 100)
  const ramp = context.getImageData(0, 0, 100, 100)
  // The ends of the ramp, at the pixel centers.
  expect(nearColor(pixelsOf(ramp, 0, 50, 1, 1)[0]!, [255, 254, 1])).toBe(true)
  expect(nearColor(pixelsOf(ramp, 99, 50, 1, 1)[0]!, [255, 1, 254])).toBe(true)
  expect(nearColor(pixelsOf(ramp, 50, 50, 1, 1)[0]!, [255, 127, 128])).toBe(true)
  expect(count(ramp, p => p[3] !== 255)).toBe(0)

  // A gradient with no stop paints nothing; a stop added after the assignment paints at the next drawing.
  const late = context.createLinearGradient(0, 0, 100, 0)
  context.fillStyle = late
  context.clearRect(0, 0, 200, 100)
  context.fillRect(0, 0, 100, 50)
  expect(count(context.getImageData(0, 0, 100, 50), p => p[3] !== 0)).toBe(0)
  late.addColorStop(0, '#00ff00')
  context.fillRect(0, 0, 100, 50)
  expect(count(context.getImageData(0, 0, 100, 50), green)).toBeGreaterThan(1000)
  context.fillStyle = '#ffffff'
  context.fillRect(0, 0, 100, 50)
  expect(pixelsOf(context.getImageData(50, 25, 1, 1), 0, 0, 1, 1)).toEqual([
    [255, 255, 255, 255],
  ])

  // A radial gradient: the first stop inside the inner circle, the last outside the outer one.
  const radial = context.createRadialGradient(50, 50, 10, 50, 50, 50)
  radial.addColorStop(0, '#0000ff')
  radial.addColorStop(1, '#ffffff')
  expect(radial.toJson()).toEqual({
    kind: 'radial',
    x0: 50,
    y0: 50,
    r0: 10,
    x1: 50,
    y1: 50,
    r1: 50,
    stops: [
      { offset: 0, color: '#0000ff' },
      { offset: 1, color: '#ffffff' },
    ],
  })
  context.fillStyle = radial
  context.clearRect(0, 0, 200, 100)
  context.fillRect(0, 0, 100, 100)
  const disc = context.getImageData(0, 0, 100, 100)
  expect(pixelsOf(disc, 50, 50, 1, 1)).toEqual([
    [0, 0, 255, 255],
  ])
  expect(pixelsOf(disc, 2, 2, 1, 1)).toEqual([
    [255, 255, 255, 255],
  ])
  expect(pixelsOf(disc, 50, 20, 1, 1)[0]![0]).toBeGreaterThan(100)
  expect(() => context.createRadialGradient(0, 0, -1, 0, 0, 1)).toThrow(RangeError)

  // What the canvas has no call for says so (and drawImage refuses no source).
  expect(() => (context.drawImage as (...args: unknown[]) => void)()).toThrow(/drawImage/)
  expect(() => context.createPattern()).toThrow(/createPattern/)
  expect(() => context.fillText('a', 0, 0, 10)).toThrow(/maxWidth/)
})

test('a resize resets the context as a browser does, and save and restore stack the settings', () => {
  if (!native)
    return
  const { canvas, context } = canvasOf(100, 50)
  context.font = '20px Arial'
  context.fillStyle = '#123456'
  context.shadowBlur = 4
  context.shadowOffsetX = 2
  context.letterSpacing = '3px'
  context.save()
  context.font = '30px Arial'
  context.fillStyle = 'red'
  context.shadowBlur = 1
  context.restore()
  expect(context.font).toBe('400 20px "Arial"')
  expect(context.fillStyle).toBe('#123456')
  expect(context.shadowBlur).toBe(4)
  expect(context.shadowOffsetX).toBe(2)
  expect(context.letterSpacing).toBe('3px')
  context.restore()
  expect(context.font).toBe('400 20px "Arial"')
  // The shadow settings that were pending at the `save` are what the restore brings back.
  context.shadowOffsetY = 7
  context.save()
  context.shadowOffsetY = 0
  context.restore()
  expect(context.shadowOffsetY).toBe(7)
  context.fillText('Hello', 5, 30)
  expect(count(context.getImageData(0, 0, 100, 50), p => p[3]! > 100 && p[1]! < 60)).toBeGreaterThan(100)

  // Setting a size, even the same one, resets: the defaults, no stack, transparent pixels.
  canvas.width = 100
  expect(context.font).toBe('10px sans-serif')
  expect(context.fillStyle).toBe('#000000')
  expect(context.shadowBlur).toBe(0)
  expect(context.shadowOffsetX).toBe(0)
  expect(context.shadowOffsetY).toBe(0)
  expect(context.letterSpacing).toBe('0px')
  expect(context.textBaseline).toBe('alphabetic')
  expect(context.native.width).toBe(100)
  expect(context.native.height).toBe(50)
  expect(count(context.getImageData(0, 0, 100, 50), p => p[3] !== 0)).toBe(0)
  context.restore()
  expect(context.fillStyle).toBe('#000000')
  canvas.height = 80.9
  expect(canvas.height).toBe(80)
  expect(context.native.height).toBe(80)
  // A size no canvas has pixels for (the DOM's `unsigned long` of -1): the canvas keeps it, and has no pixels, as a browser's does.
  canvas.width = -1
  expect(canvas.width).toBe(4294967295)
  expect(context.native.width).toBe(0)
  context.fillText('Hello', 5, 30)
  expect(context.getImageData(0, 0, 10, 10).data.every(byte => byte === 0)).toBe(true)
  canvas.width = 100
  expect(context.native.width).toBe(100)
  // The transform is the identity again, and the stack empty: a `restore` after a `save` of nothing is harmless.
  context.scale(2, 2)
  context.translate(5, 5)
  context.resetTransform()
  context.setTransform(1, 0, 0, 1, 0, 0)
  context.setTransform({ a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 })
  context.save()
  context.restore()
  context.font = '20px Arial'
  context.fillText('Hello', 5, 30)
  expect(count(context.getImageData(0, 0, 100, 80), ink, 0, 0, 100, 50)).toBeGreaterThan(100)
})

test('letterSpacing in its CSS forms reaches the canvas, as pixi.js sets it', () => {
  if (!native)
    return
  const { context } = canvasOf(200, 50)
  context.font = '20px Arial'
  const plain = context.measureText('Hello').width
  context.letterSpacing = '2px'
  expect(context.letterSpacing).toBe('2px')
  expect(context.textLetterSpacing).toBe('2px')
  expect(context.native.letterSpacing).toBe(2)
  // After every glyph, the last one too, as browsers do (pixi.js takes the last one off).
  expect(context.measureText('Hello').width).toBeCloseTo(plain + 10, 5)
  context.textLetterSpacing = '-1px'
  expect(context.letterSpacing).toBe('-1px')
  expect(context.measureText('Hello').width).toBeCloseTo(plain - 5, 5)
  context.letterSpacing = 'normal'
  expect(context.letterSpacing).toBe('0px')
  context.letterSpacing = '1em'
  expect(context.letterSpacing).toBe('0px')
  context.letterSpacing = '2'
  expect(context.letterSpacing).toBe('0px')
  context.letterSpacing = '0'
  expect(context.letterSpacing).toBe('0px')
  context.letterSpacing = '-1.5px'
  expect(context.letterSpacing).toBe('-1.5px')
  expect(context.native.letterSpacing).toBe(-1.5)
})

test('pixi.js\'s CanvasTextMetrics measures and wraps on the context, with letter spacing as pixi.js computes it', () => {
  if (!native)
    return
  expect(DOMAdapter.get().getCanvasRenderingContext2D()).toBe(NshCanvasRenderingContext2D)
  expect('letterSpacing' in NshCanvasRenderingContext2D.prototype).toBe(true)
  expect('textLetterSpacing' in NshCanvasRenderingContext2D.prototype).toBe(true)
  expect(CanvasTextMetrics.experimentalLetterSpacingSupported).toBe(true)

  const font = CanvasTextMetrics.measureFont('400 20px "Arial"')
  expect(font.ascent).toBeGreaterThan(10)
  expect(font.descent).toBeGreaterThan(2)
  expect(font.fontSize).toBe(font.ascent + font.descent)
  expect(CanvasTextMetrics.measureFont('400 20px "Arial"')).toBe(font)

  const style = new TextStyle({
    fontFamily: 'Arial',
    fontSize: 16,
    fontWeight: 'bold',
    lineHeight: 18,
    wordWrap: true,
    wordWrapWidth: 100,
  })
  const measured = CanvasTextMetrics.measureText(GRADIENT_TEXT, style)
  expect(measured.lines).toEqual(['Gradient', 'wraps'])
  expect(measured.lineWidths).toHaveLength(2)
  expect(measured.lineWidths[0]!).toBeLessThanOrEqual(100)
  expect(measured.height).toBeCloseTo(Math.max(18, measured.fontProperties.fontSize) + 18, 5)
  expect(measured.lineHeight).toBe(18)
  expect(measured.width).toBeCloseTo(Math.max(...measured.lineWidths), 5)
  expect(CanvasTextMetrics.measureText(GRADIENT_TEXT, style)).toBe(measured)
  expect(CanvasTextMetrics.measureText(`${GRADIENT_TEXT}\nagain`, style).lines).toEqual(['Gradient', 'wraps', 'again'])

  // pixi.js adds the spacing between the glyphs by hand (its experimental native spacing is off)...
  const plainStyle = new TextStyle({ fontFamily: 'Arial', fontSize: 20 })
  const spacedStyle = new TextStyle({ fontFamily: 'Arial', fontSize: 20, letterSpacing: 5 })
  const plain = CanvasTextMetrics.measureText('Hello', plainStyle).width
  expect(CanvasTextMetrics.measureText('Hello', spacedStyle).width).toBeCloseTo(plain + 20, 5)
  // ...and with it on, the context's advance counts one spacing too many, which pixi.js takes off: the same width.
  CanvasTextMetrics.experimentalLetterSpacing = true
  try {
    expect(CanvasTextMetrics.measureText('Hello', spacedStyle).width).toBeCloseTo(plain + 20, 5)
  }
  finally {
    CanvasTextMetrics.experimentalLetterSpacing = false
  }
  CanvasTextMetrics.clearMetrics()
})

test('pixi.js\'s Text constructs and measures in QuickJS, with a FillGradient and word wrapping, and an installed BitmapFont bakes its glyphs through the canvas', () => {
  if (!native)
    return
  const titleStyle = new TextStyle({
    fontFamily: 'Arial',
    fontSize: 20,
    fontWeight: 'bold',
    lineHeight: 26,
    fill: 0xFFFFFF,
    stroke: { color: 0x402020, width: 4 },
    dropShadow: {
      color: 0x000000,
      alpha: 0.6,
      blur: 2,
      distance: 3,
      angle: Math.PI / 2,
    },
  })
  const title = new Text({ text: '你好 PixiJS', style: titleStyle })
  const bounds = title.getLocalBounds()
  expect(bounds.width).toBeGreaterThan(90)
  // The line height (or the font's box with the stroke, the taller), and the shadow's distance below.
  const fontBox = CanvasTextMetrics.measureFont(titleStyle._fontString)
  expect(bounds.height).toBeCloseTo(Math.max(26, fontBox.fontSize + 4) + 3, 5)
  // The canvas `pixi.js` drew it into: a `VirtualCanvas` with the Rust canvas behind its 2D context, holding the
  // white glyphs, the stroke and the shadow.
  const { canvasAndContext, frame } = CanvasTextGenerator.getCanvasAndContext({ text: '你好 PixiJS', style: title.style, resolution: 1 })
  const canvas = canvasAndContext.canvas as unknown as VirtualCanvas
  const context = canvas.getContext('2d') as NshCanvasRenderingContext2D
  expect(canvas instanceof VirtualCanvas).toBe(true)
  expect(canvasAndContext.context).toBe(context)
  // The canvas's frame is the measured box, rounded up to pixels.
  expect(frame.width).toBe(Math.ceil(bounds.width))
  expect(frame.height).toBe(Math.ceil(bounds.height))
  const drawn = context.getImageData(0, 0, frame.width, frame.height)
  const white = (p: number[]) => p[3]! > 200 && p[0]! > 200 && p[1]! > 200 && p[2]! > 200
  const stroke = (p: number[]) => p[3]! > 200 && Math.abs(p[0]! - 64) <= 30 && Math.abs(p[1]! - 32) <= 30 && Math.abs(p[2]! - 32) <= 30
  const shadow = (p: number[]) => p[3]! > 40 && p[0]! < 60 && p[1]! < 60 && p[2]! < 60
  expect(count(drawn, white)).toBeGreaterThan(100)
  expect(count(drawn, stroke)).toBeGreaterThan(50)
  expect(count(drawn, shadow)).toBeGreaterThan(10)
  expect(count(drawn, white, 0, 0, 40, drawn.height)).toBeGreaterThan(20)
  CanvasTextGenerator.returnCanvasAndContext(canvasAndContext)

  // A plain text of the same size takes the pooled canvas back: cleared, and drawn in its own fill alone.
  const plain = CanvasTextGenerator.getCanvasAndContext({
    text: '你好 PixiJS',
    style: new TextStyle({
      fontFamily: 'Arial',
      fontSize: 20,
      fontWeight: 'bold',
      lineHeight: 26,
      fill: 0xFF0000,
    }),
    resolution: 1,
  })
  expect(plain.canvasAndContext.canvas).toBe(canvas)
  const redrawn = (plain.canvasAndContext.context as NshCanvasRenderingContext2D).getImageData(0, 0, plain.frame.width, plain.frame.height)
  expect(count(redrawn, white)).toBe(0)
  expect(count(redrawn, stroke)).toBe(0)
  expect(count(redrawn, p => p[3]! > 200 && p[0]! > 200 && p[1]! < 60 && p[2]! < 60)).toBeGreaterThan(100)
  CanvasTextGenerator.returnCanvasAndContext(plain.canvasAndContext)

  // A `FillGradient` text, word-wrapped onto two lines.
  const gradient = new Text({
    text: GRADIENT_TEXT,
    style: {
      fontFamily: 'Arial',
      fontSize: 16,
      fontWeight: 'bold',
      lineHeight: 18,
      wordWrap: true,
      wordWrapWidth: 100,
      fill: new FillGradient({
        start: { x: 0, y: 0 },
        end: { x: 1, y: 0 },
        colorStops: [
          { offset: 0, color: 0xFFFF00 },
          { offset: 1, color: 0xFF00FF },
        ],
      }),
    },
  })
  expect(gradient.getLocalBounds().height).toBeGreaterThanOrEqual(36)
  expect(gradient.getLocalBounds().width).toBeGreaterThan(50)

  // A live text: its key changes with its text, and its canvas is drawn again, with the new glyph.
  const tapsStyle = new TextStyle({
    fontFamily: 'Arial',
    fontSize: 14,
    fontWeight: 'bold',
    lineHeight: 16,
    fill: 0xFFFFFF,
  })
  const taps = new Text({ text: 'Taps: 0', style: tapsStyle })
  const before = taps.styleKey
  taps.text = 'Taps: 1'
  expect(taps.styleKey).not.toBe(before)
  expect(taps.styleKey.startsWith('Taps: 1:')).toBe(true)
  const inkOf = (text: string): number => {
    const { canvasAndContext, frame } = CanvasTextGenerator.getCanvasAndContext({ text, style: tapsStyle, resolution: 1 })
    const n = count((canvasAndContext.context as NshCanvasRenderingContext2D).getImageData(0, 0, frame.width, frame.height), ink)
    CanvasTextGenerator.returnCanvasAndContext(canvasAndContext)
    return n
  }
  // A 1 has less ink than a 0's ring.
  expect(inkOf('Taps: 1')).toBeLessThan(inkOf('Taps: 0'))

  // A bitmap font installed at run time: its glyphs are baked through the same canvas, white for the tint.
  BitmapFont.install({
    name: 'QuickJSDemo',
    style: { fontFamily: 'Arial', fontSize: 16, fill: 0xFFFFFF },
    chars: [
      ['a', 'z'],
      ['A', 'Z'],
      ['0', '9'],
      ' ',
      ':',
    ],
  })
  const bitmapStyle = new TextStyle({ fontFamily: 'QuickJSDemo', fontSize: 16, fill: 0x00FFFF })
  const font = BitmapFontManager.getFont('Bitmap 123', bitmapStyle)
  expect(font).toBe(BitmapFontManager.getFont('Bitmap 123', bitmapStyle))
  expect(font.applyFillAsTint).toBe(true)
  expect(font.pages).toHaveLength(1)
  const page = font.pages[0] as unknown as { canvasAndContext: { canvas: unknown, context: unknown } }
  const pageCanvas = page.canvasAndContext.canvas as VirtualCanvas
  expect(pageCanvas instanceof VirtualCanvas).toBe(true)
  const pageContext = pageCanvas.getContext('2d') as NshCanvasRenderingContext2D
  expect(pageContext.native.width).toBe(512)
  const baked = pageContext.getImageData(0, 0, 512, 512)
  expect(count(baked, white)).toBeGreaterThan(100)
  // White alone: pixi.js resets the shadow to black with zero blur and zero offset, which draws no shadow fringe.
  expect(count(baked, p => p[3]! > 0 && !(p[0] === p[1] && p[1] === p[2]))).toBe(0)
  expect(count(baked, p => p[3]! > 0 && !(p[0] === 255 && p[1] === 255 && p[2] === 255))).toBe(0)
  for (const char of 'Bitmap 123') {
    expect(font.chars[char]).toBeDefined()
    expect(font.chars[char]!.xAdvance).toBeGreaterThan(char === ' '
      ? 2
      : 5)
    if (char !== ' ')
      expect(font.chars[char]!.texture).toBeDefined()
  }
  const bitmapText = new BitmapText({ text: 'Bitmap 123', style: bitmapStyle })
  const bitmapBounds = bitmapText.getLocalBounds()
  expect(bitmapBounds.width).toBeGreaterThan(60)
  expect(bitmapBounds.height).toBeGreaterThan(10)
  expect(bitmapBounds.height).toBeLessThanOrEqual(24)

  BitmapFont.uninstall('QuickJSDemo')
  title.destroy()
  gradient.destroy()
  taps.destroy()
  bitmapText.destroy()
})

test('a TextMetrics as the DOM\'s has its seven fields, and a font registers from bytes or throws', () => {
  if (!native)
    return
  const { context } = canvasOf(10, 10)
  const metrics: NshTextMetrics = context.measureText('|ÉqÅM')
  expect(Object.keys(metrics).sort()).toEqual([
    'actualBoundingBoxAscent',
    'actualBoundingBoxDescent',
    'actualBoundingBoxLeft',
    'actualBoundingBoxRight',
    'fontBoundingBoxAscent',
    'fontBoundingBoxDescent',
    'width',
  ])
  for (const value of Object.values(metrics))
    expect(Number.isFinite(value)).toBe(true)
  // No font in these bytes: the canvas says so, and nothing is registered.
  const families = getInstalledFontFamilies().length
  expect(() => registerFont(new Uint8Array([1, 2, 3, 4]))).toThrow(/font/)
  expect(getInstalledFontFamilies()).toHaveLength(families)
})

test('rotate, transform, strokeRect and the current path draw as a canvas does', () => {
  if (!native)
    return
  const { context } = canvasOf(60, 60)

  // strokeRect: the border takes the stroke, the middle stays transparent.
  context.strokeStyle = '#ff0000'
  context.lineWidth = 4
  context.strokeRect(10, 10, 20, 20)
  const bordered = context.getImageData(0, 0, 60, 60)
  expect(count(bordered, p => nearColor(p, [255, 0, 0], 30))).toBeGreaterThan(40)
  expect(pixelsOf(context.getImageData(20, 20, 1, 1), 0, 0, 1, 1)).toEqual([
    [0, 0, 0, 0],
  ])

  // A closed path filled: inside the triangle painted, outside transparent.
  context.clearRect(0, 0, 60, 60)
  context.fillStyle = '#00ff00'
  context.beginPath()
  context.moveTo(5, 5)
  context.lineTo(25, 5)
  context.lineTo(15, 25)
  context.closePath()
  context.fill()
  const triangle = context.getImageData(0, 0, 60, 60)
  expect(nearColor(pixelsOf(triangle, 15, 10, 1, 1)[0]!, [0, 255, 0])).toBe(true)
  expect(pixelsOf(triangle, 2, 2, 1, 1)[0]![3]).toBe(0)

  // A path stroked, and a rectangle path filled.
  context.clearRect(0, 0, 60, 60)
  context.strokeStyle = '#0000ff'
  context.lineWidth = 3
  context.beginPath()
  context.moveTo(5, 50)
  context.lineTo(55, 50)
  context.stroke()
  expect(count(context.getImageData(0, 0, 60, 60), p => nearColor(p, [0, 0, 255], 30))).toBeGreaterThan(60)
  context.clearRect(0, 0, 60, 60)
  context.fillStyle = '#ffff00'
  context.beginPath()
  context.rect(5, 5, 10, 10)
  context.fill()
  expect(nearColor(pixelsOf(context.getImageData(0, 0, 60, 60), 10, 10, 1, 1)[0]!, [255, 255, 0])).toBe(true)

  // rotate: a horizontal bar drawn under a quarter turn is vertical.
  context.clearRect(0, 0, 60, 60)
  context.save()
  context.translate(30, 30)
  context.rotate(Math.PI / 2)
  context.fillStyle = '#ff00ff'
  context.fillRect(-8, -4, 16, 8)
  context.restore()
  const rotated = context.getImageData(0, 0, 60, 60)
  expect(nearColor(pixelsOf(rotated, 30, 34, 1, 1)[0]!, [255, 0, 255])).toBe(true)
  expect(pixelsOf(rotated, 30, 18, 1, 1)[0]![3]).toBe(0)
  expect(pixelsOf(rotated, 18, 30, 1, 1)[0]![3]).toBe(0)

  // transform: scaled 2× and moved 10, 10.
  context.clearRect(0, 0, 60, 60)
  context.save()
  context.transform(2, 0, 0, 2, 10, 10)
  context.fillStyle = '#00ffff'
  context.fillRect(0, 0, 5, 5)
  context.restore()
  const scaled = context.getImageData(0, 0, 60, 60)
  expect(nearColor(pixelsOf(scaled, 15, 15, 1, 1)[0]!, [0, 255, 255])).toBe(true)
  expect(pixelsOf(scaled, 8, 8, 1, 1)[0]![3]).toBe(0)
})

test('drawImage draws another VirtualCanvas (3, 5 and 9 arguments) and an ImageBitmap, and refuses unsupported sources', async () => {
  if (!native)
    return
  const source = canvasOf(10, 10)
  source.context.fillStyle = '#ff0000'
  source.context.fillRect(0, 0, 5, 10)
  source.context.fillStyle = '#0000ff'
  source.context.fillRect(5, 0, 5, 10)
  const dest = canvasOf(30, 30)

  // 9 arguments: the red left half cropped and scaled 2× into the middle.
  dest.context.drawImage(source.canvas, 0, 0, 5, 10, 10, 10, 10, 20)
  let image = dest.context.getImageData(0, 0, 30, 30)
  expect(nearColor(pixelsOf(image, 15, 20, 1, 1)[0]!, [255, 0, 0], 10)).toBe(true)
  expect(pixelsOf(image, 21, 20, 1, 1)[0]![3]).toBe(0)

  // 5 arguments: the whole source at its own size at (0, 0).
  dest.context.clearRect(0, 0, 30, 30)
  dest.context.drawImage(source.canvas, 0, 0, 10, 10)
  image = dest.context.getImageData(0, 0, 30, 30)
  expect(nearColor(pixelsOf(image, 2, 5, 1, 1)[0]!, [255, 0, 0], 5)).toBe(true)
  expect(nearColor(pixelsOf(image, 7, 5, 1, 1)[0]!, [0, 0, 255], 5)).toBe(true)

  // 3 arguments: the whole source at (5, 5).
  dest.context.clearRect(0, 0, 30, 30)
  dest.context.drawImage(source.canvas, 5, 5)
  image = dest.context.getImageData(0, 0, 30, 30)
  expect(nearColor(pixelsOf(image, 7, 10, 1, 1)[0]!, [255, 0, 0], 5)).toBe(true)
  expect(nearColor(pixelsOf(image, 12, 10, 1, 1)[0]!, [0, 0, 255], 5)).toBe(true)

  // An ImageBitmap (the 2 × 2 PNG decoded in Rust), texel for texel.
  const bitmap = await createImageBitmap(new Blob([
    Uint8Array.from(atob(QUAD_PNG), char => char.charCodeAt(0)),
  ]))
  const bitmapDest = canvasOf(10, 10)
  bitmapDest.context.drawImage(bitmap, 0, 0)
  const quad = bitmapDest.context.getImageData(0, 0, 10, 10)
  expect(pixelsOf(quad, 0, 0, 1, 1)).toEqual([
    [255, 0, 0, 255],
  ])
  expect(pixelsOf(quad, 1, 0, 1, 1)).toEqual([
    [0, 255, 0, 255],
  ])
  expect(pixelsOf(quad, 0, 1, 1, 1)).toEqual([
    [0, 0, 255, 255],
  ])
  expect(pixelsOf(quad, 1, 1, 1, 1)[0]![3]).toBe(0)

  // Anything else is a TypeError naming drawImage, as is a wrong argument count.
  expect(() => (dest.context.drawImage as (...args: unknown[]) => void)()).toThrow(TypeError)
  expect(() => dest.context.drawImage({} as never, 0, 0)).toThrow(/drawImage/)
  expect(() => dest.context.drawImage(source.canvas, 1)).toThrow(/drawImage/)
})

test('drawImage copies a VirtualCanvas onto itself, keeping both the original and copied pixels', () => {
  if (!native)
    return
  const { canvas, context } = canvasOf(30, 10)
  context.fillStyle = '#ff0000'
  context.fillRect(0, 0, 10, 10)
  expect(() => context.drawImage(canvas, 0, 0, 10, 10, 12, 0, 10, 10)).not.toThrow()
  const image = context.getImageData(0, 0, 30, 10)
  expect(nearColor(pixelsOf(image, 5, 5, 1, 1)[0]!, [255, 0, 0])).toBe(true)
  expect(nearColor(pixelsOf(image, 17, 5, 1, 1)[0]!, [255, 0, 0])).toBe(true)
  expect(pixelsOf(image, 11, 5, 1, 1)[0]![3]).toBe(0)
})

test('globalCompositeOperation copy replaces the whole destination, and sequential trimmed Text fits do not inherit earlier ink', () => {
  if (!native)
    return
  // copy replaces every destination pixel: outside the drawn source is transparent, and
  // the transparent half of the source clears what was painted there before.
  const source = canvasOf(4, 4)
  source.context.fillStyle = '#00ff00'
  source.context.fillRect(0, 0, 2, 4)
  const dest = canvasOf(6, 4)
  dest.context.fillStyle = '#ff0000'
  dest.context.fillRect(0, 0, 6, 4)
  expect(dest.context.globalCompositeOperation).toBe('source-over')
  dest.context.globalCompositeOperation = 'copy'
  expect(dest.context.globalCompositeOperation).toBe('copy')
  dest.context.drawImage(source.canvas, 0, 0, 4, 4, 1, 0, 4, 4)
  const copied = dest.context.getImageData(0, 0, 6, 4)
  expect(pixelsOf(copied, 0, 0, 1, 1)[0]![3]).toBe(0)
  expect(nearColor(pixelsOf(copied, 1, 2, 1, 1)[0]!, [0, 255, 0])).toBe(true)
  expect(nearColor(pixelsOf(copied, 2, 2, 1, 1)[0]!, [0, 255, 0])).toBe(true)
  expect(pixelsOf(copied, 4, 2, 1, 1)[0]![3]).toBe(0)
  expect(pixelsOf(copied, 5, 2, 1, 1)[0]![3]).toBe(0)
  // The operation is part of the saved state and reset with the canvas.
  dest.context.globalCompositeOperation = 'source-over'
  dest.context.save()
  dest.context.globalCompositeOperation = 'copy'
  dest.context.restore()
  expect(dest.context.globalCompositeOperation).toBe('source-over')
  dest.context.globalCompositeOperation = 'copy'
  dest.context.globalCompositeOperation = 'multiply'
  expect(dest.context.globalCompositeOperation).toBe('copy')
  dest.canvas.width = 6
  expect(dest.context.globalCompositeOperation).toBe('source-over')

  // Two sequential trimmed texts share PixiJS's scratch canvas; the second one's
  // copy draw must clear the first trim's ink and stroke border.
  const style = new TextStyle({
    fontFamily: 'Arial',
    fontSize: 32,
    fontWeight: 'bold',
    fill: 0xFFFFFF,
    trim: true,
  })
  const wide = new Text({ text: 'WWWWWWWW', style })
  const narrow = new Text({ text: 'I', style })
  expect(wide.width).toBeGreaterThan(100)
  expect(narrow.width).toBeGreaterThan(0)
  expect(narrow.width).toBeLessThan(wide.width / 2)
  wide.destroy()
  narrow.destroy()

  const wideCanvas = CanvasTextGenerator.getCanvasAndContext({ text: 'WWWWWWWW', style, resolution: 1 })
  // `frame` is PixiJS's shared temp rectangle: read it before the next trim overwrites it.
  const wideFrameWidth = wideCanvas.frame.width
  const wideFrameHeight = wideCanvas.frame.height
  CanvasTextGenerator.returnCanvasAndContext(wideCanvas.canvasAndContext)
  const narrowCanvas = CanvasTextGenerator.getCanvasAndContext({ text: 'I', style, resolution: 1 })
  expect(narrowCanvas.frame.width).toBeLessThan(wideFrameWidth / 2)
  expect(narrowCanvas.frame.width).toBeLessThan(20)
  expect(narrowCanvas.frame.height).toBeLessThanOrEqual(wideFrameHeight)
  CanvasTextGenerator.returnCanvasAndContext(narrowCanvas.canvasAndContext)
})

test('Image dispatches load and error events to onload/onerror and addEventListener listeners', async () => {
  if (!native)
    return
  const loaded = new Image()
  let onloadEvent: Event | undefined
  let loadListenerEvent: Event | undefined
  loaded.onload = (event) => {
    onloadEvent = event
  }
  loaded.addEventListener('load', (event) => {
    loadListenerEvent = event
  })
  loaded.src = `data:image/png;base64,${QUAD_PNG}`
  await loaded.decode()
  await Promise.resolve()
  expect(loaded.complete).toBe(true)
  expect(loaded.width).toBe(2)
  expect(loaded.height).toBe(2)
  expect(onloadEvent?.type).toBe('load')
  expect(loadListenerEvent?.type).toBe('load')

  const failed = new Image()
  let onerrorEvent: Event | undefined
  let errorListenerEvent: Event | undefined
  failed.onerror = (event) => {
    onerrorEvent = event
  }
  failed.addEventListener('error', (event) => {
    errorListenerEvent = event
  })
  failed.src = 'data:image/png;base64,AQIDBA=='
  await expect(failed.decode()).rejects.toThrow()
  await Promise.resolve()
  expect(failed.complete).toBe(true)
  expect(onerrorEvent?.type).toBe('error')
  expect(errorListenerEvent?.type).toBe('error')
})

test('createImageBitmap and Image decode encoded bytes asynchronously', async () => {
  if (!native)
    return
  const png = Uint8Array.from(atob(QUAD_PNG), char => char.charCodeAt(0))

  // Encoded bytes as an ArrayBuffer, a view and a Blob all decode off-thread.
  const fromBuffer = await createImageBitmap(png.buffer)
  expect(fromBuffer.width).toBe(2)
  expect(fromBuffer.height).toBe(2)
  const fromView = await createImageBitmap(png)
  expect(fromView.width).toBe(2)
  expect(fromView.height).toBe(2)
  const fromBlob = await createImageBitmap(new Blob([png]))
  expect(fromBlob.width).toBe(2)
  expect(fromBlob.height).toBe(2)
  const invalidBytes = new Uint8Array([1, 2, 3])
  await expect(createImageBitmap(new Blob([invalidBytes]))).rejects.toThrow(/PNG/)

  // The network fetch path of `Image` awaits the async decoder too.
  const originalFetch = globalThis.fetch
  let fetched = false
  globalThis.fetch = (async () => {
    fetched = true
    return {
      ok: true,
      status: 200,
      statusText: 'OK',
      arrayBuffer: async () => png.buffer.slice(png.byteOffset, png.byteOffset + png.byteLength),
    } as unknown as Response
  }) as typeof fetch
  try {
    const loaded = new Image()
    let loadedEvent: Event | undefined
    loaded.onload = (event) => {
      loadedEvent = event
    }
    loaded.src = 'https://example.test/quad.png'
    await loaded.decode()
    await Promise.resolve()
    expect(fetched).toBe(true)
    expect(loaded.complete).toBe(true)
    expect(loaded.width).toBe(2)
    expect(loaded.height).toBe(2)
    expect(loadedEvent?.type).toBe('load')

    globalThis.fetch = (async () => ({
      ok: true,
      status: 200,
      statusText: 'OK',
      arrayBuffer: async () => new Uint8Array([1, 2, 3]).buffer,
    }) as unknown as Response) as typeof fetch
    const failed = new Image()
    let errorEvent: Event | undefined
    failed.onerror = (event) => {
      errorEvent = event
    }
    failed.src = 'https://example.test/broken.png'
    await expect(failed.decode()).rejects.toThrow(/PNG/)
    await Promise.resolve()
    expect(failed.complete).toBe(true)
    expect(errorEvent?.type).toBe('error')
  }
  finally {
    globalThis.fetch = originalFetch
  }
})

test('pixi.js Text with style.trim finds its ink through drawImage and strokeRect', () => {
  if (!native)
    return
  const style = new TextStyle({
    fontFamily: 'Arial',
    fontSize: 32,
    fontWeight: 'bold',
    fill: 0xFFFFFF,
    trim: true,
  })
  const { canvasAndContext, frame } = CanvasTextGenerator.getCanvasAndContext({
    text: 'Trim',
    style,
    resolution: 1,
  })
  const canvas = canvasAndContext.canvas as unknown as VirtualCanvas
  const context = canvas.getContext('2d') as NshCanvasRenderingContext2D
  expect(frame.width).toBeGreaterThan(10)
  expect(frame.height).toBeGreaterThan(10)
  expect(frame.width).toBeLessThanOrEqual(canvas.width)
  expect(frame.height).toBeLessThanOrEqual(canvas.height)
  // The trimmed frame is the ink's box: it has ink, and the canvas around it has none.
  const inked = context.getImageData(frame.x, frame.y, Math.ceil(frame.width), Math.ceil(frame.height))
  expect(count(inked, ink)).toBeGreaterThan(80)
  expect(frame.x * canvas.height * 4 + (canvas.width - frame.x - frame.width) * canvas.height * 4).toBeLessThan(canvas.width * canvas.height * 4)
  const trimmed = new Text({ text: 'Trim', style })
  expect(trimmed.width).toBeGreaterThan(10)
  trimmed.destroy()
  CanvasTextGenerator.returnCanvasAndContext(canvasAndContext)
})

test('createPattern tiles a VirtualCanvas and an ImageBitmap, setTransform moves a tile, and putImageData writes straight pixels', async () => {
  if (!native)
    return
  // A 2 × 1 solid red canvas pattern fills a whole rect exactly.
  const source = canvasOf(2, 1)
  source.context.fillStyle = '#ff0000'
  source.context.fillRect(0, 0, 2, 1)
  const filled = canvasOf(6, 4)
  const pattern = filled.context.createPattern(source.canvas, 'repeat')
  expect(pattern instanceof NshCanvasPattern).toBe(true)
  expect(filled.context.createPattern(source.canvas, 'bogus')).toBeNull()
  filled.context.fillStyle = pattern!
  filled.context.fillRect(0, 0, 6, 4)
  const filledPixels = filled.context.getImageData(0, 0, 6, 4)
  expect(count(filledPixels, p => nearColor(p, [255, 0, 0]))).toBe(24)

  // A 4 × 1 tile (blue left half, transparent right half) translated by 2:
  // the blue columns land at x = 2..4, leaving x = 0 transparent.
  const tile = canvasOf(4, 1)
  tile.context.fillStyle = '#0000ff'
  tile.context.fillRect(0, 0, 2, 1)
  const shifted = canvasOf(4, 4)
  const moved = shifted.context.createPattern(tile.canvas, 'repeat')!
  moved.setTransform({ a: 1, b: 0, c: 0, d: 1, e: 2, f: 0 })
  shifted.context.fillStyle = moved
  shifted.context.fillRect(0, 0, 4, 4)
  const shiftedPixels = shifted.context.getImageData(0, 0, 4, 4)
  expect(pixelsOf(shiftedPixels, 0, 1, 1, 1)[0]![3]).toBe(0)
  expect(nearColor(pixelsOf(shiftedPixels, 3, 1, 1, 1)[0]!, [0, 0, 255])).toBe(true)

  // A pattern from a decoded ImageBitmap fills ink too.
  const bitmap = await createImageBitmap(new Blob([
    Uint8Array.from(atob(QUAD_PNG), c => c.charCodeAt(0)),
  ]))
  const bitmapPattern = filled.context.createPattern(bitmap, 'repeat')
  expect(bitmapPattern instanceof NshCanvasPattern).toBe(true)
  const bitmapCanvas = canvasOf(4, 4)
  bitmapCanvas.context.fillStyle = bitmapPattern!
  bitmapCanvas.context.fillRect(0, 0, 4, 4)
  expect(count(bitmapCanvas.context.getImageData(0, 0, 4, 4), p => p[3]! > 128)).toBeGreaterThan(0)

  // createImageData makes a blank straight-RGBA image; putImageData replaces
  // device pixels with it (ignoring the transform) and clips outside pixels.
  const target = canvasOf(4, 4)
  target.context.fillStyle = '#00ff00'
  target.context.fillRect(0, 0, 4, 4)
  const image = target.context.createImageData(2, 2)
  expect([image.width, image.height, image.data.length]).toEqual([2, 2, 16])
  for (let i = 0; i < 4; i++)
    image.data.set([255, 0, 0, 128], i * 4)
  target.context.scale(4, 4)
  target.context.putImageData(image, 1, 1)
  const written = target.context.getImageData(0, 0, 4, 4)
  expect(nearColor(pixelsOf(written, 0, 0, 1, 1)[0]!, [0, 255, 0])).toBe(true)
  expect(pixelsOf(written, 1, 1, 1, 1)[0]).toEqual([255, 0, 0, 128])
  expect(pixelsOf(written, 2, 2, 1, 1)[0]).toEqual([255, 0, 0, 128])
  expect(nearColor(pixelsOf(written, 3, 3, 1, 1)[0]!, [0, 255, 0])).toBe(true)

  // A dirty rectangle writes only that sub-rectangle, offset by the dirty origin.
  const blue = target.context.createImageData(2, 2)
  for (let i = 0; i < 16; i += 4)
    blue.data.set([0, 0, 255, 255], i)
  // (scale is still 4: putImageData ignores it.)
  target.context.putImageData(blue, 0, 0, 1, 1, 1, 1)
  const dirty = target.context.getImageData(0, 0, 4, 4)
  expect(nearColor(pixelsOf(dirty, 1, 1, 1, 1)[0]!, [0, 0, 255])).toBe(true)
  expect(pixelsOf(dirty, 0, 0, 1, 1)[0]).toEqual([0, 255, 0, 255])

  // Clipping: a 2 × 2 image written at (-1, -1) lands only its bottom right texel at (0, 0).
  const clipped = canvasOf(2, 2)
  clipped.context.putImageData(blue, -1, -1)
  const edge = clipped.context.getImageData(0, 0, 2, 2)
  expect(nearColor(pixelsOf(edge, 0, 0, 1, 1)[0]!, [0, 0, 255])).toBe(true)
  expect(pixelsOf(edge, 1, 0, 1, 1)[0]![3]).toBe(0)
  expect(pixelsOf(edge, 0, 1, 1, 1)[0]![3]).toBe(0)
})

test('FontFace and registerFont take a family alias and quoted families, rejecting bytes that are no font', async () => {
  if (!native)
    return
  const bytes = new Uint8Array([1, 2, 3, 4])
  const families = getInstalledFontFamilies().length

  // registerFont's optional family alias reaches the Rust registration (CSS quotes stripped too): no font in these bytes throws.
  expect(() => registerFont(bytes, '"Nsh Alias"')).toThrow(/font/)
  expect(() => registerFont(bytes, '')).toThrow(TypeError)
  expect(() => registerFont(bytes, '""')).toThrow(TypeError)

  // A FontFace of bytes takes a quoted family; loading it rejects and leaves the face in "error".
  const fromBytes = new FontFace('\'Nsh Face Alias\'', bytes)
  expect(fromBytes.status).toBe('unloaded')
  await expect(fromBytes.load()).rejects.toThrow(/font/)
  expect(fromBytes.status).toBe('error')
  await expect(fromBytes.loaded).rejects.toThrow(/font/)

  // A FontFace of a data: URL decodes the bytes (base64 here) and reaches the same registration.
  const fromData = new FontFace('"Nsh Data Alias"', 'data:font/ttf;base64,AQIDBA==')
  await expect(fromData.load()).rejects.toThrow(/font/)
  expect(fromData.status).toBe('error')

  // A data: URL without a comma is refused before anything is registered.
  const malformed = new FontFace('Nsh Bad URL', 'data:font/ttf;base64')
  await expect(malformed.load()).rejects.toThrow(TypeError)
  expect(malformed.status).toBe('error')
  expect(getInstalledFontFamilies()).toHaveLength(families)
})

test('Intl.Segmenter segments grapheme clusters and PixiJS uses it', () => {
  if (!native)
    return
  const Segmenter = (Intl as unknown as {
    Segmenter: new (locales?: string | string[], options?: { granularity?: string }) => {
      segment: (input: string) => Iterable<{ segment: string, index: number, input: string }> & { containing: (index: number) => { segment: string } | undefined }
      resolvedOptions: () => { locale: string, granularity: string }
    }
  }).Segmenter
  expect(typeof Segmenter).toBe('function')
  const segmenter = new Segmenter(undefined, { granularity: 'grapheme' })
  const split = (text: string) => [
    ...segmenter.segment(text),
  ].map(part => part.segment)
  expect(split('🔥')).toEqual(['🔥'])
  expect(split('🫱🏿‍🫲🏻')).toEqual(['🫱🏿‍🫲🏻'])
  expect(split('👨🏾‍⚕️')).toEqual(['👨🏾‍⚕️'])
  expect(split('🇹🇼')).toEqual(['🇹🇼'])
  expect(split('e\u0301')).toEqual(['e\u0301'])
  expect(split('a\r\nb')).toEqual(['a', '\r\n', 'b'])
  expect(split('abc')).toEqual(['a', 'b', 'c'])
  expect(split('你好')).toEqual(['你', '好'])
  const segments = segmenter.segment('a🤝🏿b')
  expect([...segments].map(part => part.index)).toEqual([0, 1, 5])
  expect(segments.containing(3)?.segment).toBe('🤝🏿')
  expect(segmenter.resolvedOptions()).toEqual({ locale: 'en-US', granularity: 'grapheme' })
  expect(CanvasTextMetrics.graphemeSegmenter('👨🏾‍⚕️🇹🇼')).toEqual(['👨🏾‍⚕️', '🇹🇼'])
})

test('font-variant small-caps is parsed, measured and drawn as smaller capitals', () => {
  if (!native)
    return
  const plain = canvasOf(200, 64)
  plain.context.font = '36px Arial'
  const upperH = plain.context.measureText('H').width
  const lowerH = plain.context.measureText('h').width
  plain.context.font = 'small-caps 36px Arial'
  expect(plain.context.font).toContain('small-caps')
  const capsH = plain.context.measureText('h').width
  expect(capsH).toBeGreaterThan(0)
  expect(capsH).toBeGreaterThan(upperH * 0.65)
  expect(capsH).toBeLessThan(upperH * 0.75)
  expect(capsH).toBeLessThan(lowerH)
  expect(plain.context.measureText('H').width).toBeCloseTo(upperH, 5)
  expect(plain.context.measureText('hello').width).toBeLessThan(plain.context.measureText('HELLO').width)

  const normalStyle = new TextStyle({ fontFamily: 'Arial', fontSize: 36 })
  const capsStyle = new TextStyle({ fontFamily: 'Arial', fontSize: 36, fontVariant: 'small-caps' })
  expect(CanvasTextMetrics.measureText('hello', capsStyle).width)
    .not
    .toBe(CanvasTextMetrics.measureText('hello', normalStyle).width)

  const drawnNormal = canvasOf(160, 64)
  drawnNormal.context.font = '40px Arial'
  drawnNormal.context.fillStyle = '#ffffff'
  drawnNormal.context.fillText('hello', 4, 46)
  const drawnCaps = canvasOf(160, 64)
  drawnCaps.context.font = 'small-caps 40px Arial'
  drawnCaps.context.fillStyle = '#ffffff'
  drawnCaps.context.fillText('hello', 4, 46)
  const normalInk = count(drawnNormal.context.getImageData(0, 0, 160, 64), ink)
  const capsInk = count(drawnCaps.context.getImageData(0, 0, 160, 64), ink)
  expect(capsInk).toBeGreaterThan(0)
  expect(capsInk).not.toBe(normalInk)
})

test('measureText reads the seven metrics from measureTextValues, matches the JSON form, and tracks baseline, align and letter spacing', () => {
  if (!native)
    return
  const { context } = canvasOf(200, 80)
  context.font = '24px Arial'
  const text = 'Hello, world!'
  const keys = [
    'width',
    'actualBoundingBoxAscent',
    'actualBoundingBoxDescent',
    'actualBoundingBoxLeft',
    'actualBoundingBoxRight',
    'fontBoundingBoxAscent',
    'fontBoundingBoxDescent',
  ] as const
  const measure = (input: string): NshTextMetrics => {
    const values = context.native.measureTextValues(input)
    expect(values).toHaveLength(keys.length)
    const metrics = context.measureText(input)
    const legacy = JSON.parse(context.native.measureText(input)) as Record<(typeof keys)[number], number>
    keys.forEach((key, index) => {
      expect(metrics[key]).toBe(values[index])
      expect(metrics[key]).toBeCloseTo(legacy[key], 3)
    })
    return metrics
  }

  const base = measure(text)
  expect(base.width).toBeGreaterThan(40)
  // A repeated call is a cache hit with the same seven numbers.
  expect(measure(text)).toEqual(base)
  expect(context.native.measureTextValues(text)).toEqual(context.native.measureTextValues(text))
  expect(measure('').width).toBe(0)

  // `textBaseline` shifts the ascent/descent and font box by the font's ascent.
  context.textBaseline = 'top'
  const top = measure(text)
  expect(top.width).toBeCloseTo(base.width, 5)
  expect(top.actualBoundingBoxAscent).toBeLessThan(base.actualBoundingBoxAscent)
  expect(top.actualBoundingBoxDescent).toBeGreaterThan(base.actualBoundingBoxDescent)
  expect(top.fontBoundingBoxAscent).toBeLessThan(base.fontBoundingBoxAscent)
  expect(top.actualBoundingBoxAscent).toBeCloseTo(base.actualBoundingBoxAscent - base.fontBoundingBoxAscent, 2)
  context.textBaseline = 'alphabetic'
  expect(measure(text)).toEqual(base)

  // `textAlign` moves the left and right ink edges by half or a whole advance.
  context.textAlign = 'center'
  const centered = measure(text)
  expect(centered.width).toBeCloseTo(base.width, 5)
  expect(centered.actualBoundingBoxLeft).toBeCloseTo(base.actualBoundingBoxLeft + base.width / 2, 2)
  expect(centered.actualBoundingBoxRight).toBeCloseTo(base.actualBoundingBoxRight - base.width / 2, 2)
  context.textAlign = 'right'
  const right = measure(text)
  expect(right.actualBoundingBoxLeft).toBeCloseTo(base.actualBoundingBoxLeft + base.width, 2)
  expect(right.actualBoundingBoxRight).toBeCloseTo(base.actualBoundingBoxRight - base.width, 2)
  context.textAlign = 'start'

  // `letterSpacing` adds one advance per glyph (the last included) and shifts the ink right.
  context.letterSpacing = '2px'
  const spaced = measure(text)
  expect(spaced.width).toBeCloseTo(base.width + 2 * text.length, 2)
  expect(spaced.actualBoundingBoxLeft).toBeCloseTo(base.actualBoundingBoxLeft, 2)
  expect(spaced.actualBoundingBoxRight).toBeCloseTo(base.actualBoundingBoxRight + 2 * (text.length - 1), 2)
})

test('rgbaRect returns straight RGBA of a sub-rectangle and getImageData clips, normalizes and pads outside requests', () => {
  if (!native)
    return
  const { context } = canvasOf(8, 4)
  const red = [255, 0, 0, 255]
  const halfRed = [255, 0, 0, 128]
  const blue = [0, 0, 255, 255]
  const green = [0, 255, 0, 255]
  const clear = [0, 0, 0, 0]
  context.fillStyle = '#ff0000'
  context.fillRect(0, 0, 2, 2)
  context.fillStyle = 'rgba(255,0,0,0.5)'
  context.fillRect(2, 0, 2, 2)
  context.fillStyle = '#0000ff'
  context.fillRect(4, 0, 2, 2)
  context.fillStyle = '#00ff00'
  context.fillRect(0, 2, 8, 2)

  // Every inside sub-rectangle: the fast path reads the same straight RGBA as the canvas.
  const rects: [number, number, number, number][] = [
    [0, 0, 2, 2],
    [2, 0, 2, 2],
    [4, 0, 2, 2],
    [0, 0, 8, 4],
    [1, 1, 6, 2],
    [2, 0, 2, 1],
  ]
  for (const [x, y, w, h] of rects)
    expect(Array.from(context.getImageData(x, y, w, h).data)).toEqual(Array.from(context.native.rgbaRect(x, y, w, h)))
  // Straight alpha, not premultiplied: 50% red keeps RGB 255.
  expect(Array.from(context.native.rgbaRect(2, 0, 1, 1))).toEqual(halfRed)
  expect(pixelsOf(context.getImageData(2, 0, 1, 1), 0, 0, 1, 1)).toEqual([halfRed])
  // Empty and fully out-of-bounds rectangles are empty.
  expect(Array.from(context.native.rgbaRect(0, 0, 0, 4))).toEqual([])
  expect(Array.from(context.native.rgbaRect(0, 0, 4, 0))).toEqual([])
  expect(Array.from(context.native.rgbaRect(8, 0, 4, 4))).toEqual([])
  expect(Array.from(context.native.rgbaRect(0, 4, 4, 4))).toEqual([])
  expect(Array.from(context.native.rgbaRect(100, 100, 4, 4))).toEqual([])

  // A full-inside request equals the whole canvas and the Rust readback.
  const full = context.getImageData(0, 0, 8, 4)
  expect([full.width, full.height, full.data.length]).toEqual([8, 4, 8 * 4 * 4])
  expect(Array.from(full.data)).toEqual(Array.from(context.native.rgba()))
  expect(pixelsOf(full, 2, 0, 1, 1)).toEqual([halfRed])
  expect(pixelsOf(full, 4, 0, 1, 1)).toEqual([blue])
  expect(pixelsOf(full, 0, 3, 1, 1)).toEqual([green])
  expect(pixelsOf(full, 6, 0, 1, 1)).toEqual([clear])

  // Partial overlap with a negative origin: transparent padding top and left.
  expect(pixelsOf(context.getImageData(-1, -1, 3, 3))).toEqual([
    clear,
    clear,
    clear,
    clear,
    red,
    red,
    clear,
    red,
    red,
  ])
  // A clipped strip: a transparent top row, then the two in-canvas rows copied into the offset.
  expect(pixelsOf(context.getImageData(1, -1, 4, 3))).toEqual([
    clear,
    clear,
    clear,
    clear,
    red,
    halfRed,
    halfRed,
    blue,
    red,
    halfRed,
    halfRed,
    blue,
  ])

  // Negative width and height normalize to the same rectangle as positive ones.
  const normalized = context.getImageData(3, 3, -2, -2)
  expect([normalized.width, normalized.height]).toEqual([2, 2])
  expect(Array.from(normalized.data)).toEqual(Array.from(context.getImageData(1, 1, 2, 2).data))
  expect(pixelsOf(normalized)).toEqual([
    red,
    halfRed,
    green,
    green,
  ])

  // Fully outside requests stay transparent black.
  for (const [x, y, w, h] of [
    [20, 20, 4, 4],
    [-10, -10, 4, 4],
    [8, 0, 2, 2],
    [0, 4, 2, 2],
  ] as const) {
    const outside = context.getImageData(x, y, w, h)
    expect([outside.width, outside.height]).toEqual([w, h])
    expect(outside.data.every(byte => byte === 0)).toBe(true)
  }

  // A partial bottom-right overlap: the visible 2 × 2 lands at the top-left, the rest is transparent.
  const clipped = context.getImageData(6, 2, 4, 4)
  expect(pixelsOf(clipped)).toEqual([
    green,
    green,
    clear,
    clear,
    green,
    green,
    clear,
    clear,
    clear,
    clear,
    clear,
    clear,
    clear,
    clear,
    clear,
    clear,
  ])
  const nativeCorner = Array.from(context.native.rgbaRect(6, 2, 2, 2))
  expect(Array.from(clipped.data.subarray(0, 2 * 4))).toEqual(nativeCorner.slice(0, 8))
  expect(Array.from(clipped.data.subarray(4 * 4, 4 * 4 + 2 * 4))).toEqual(nativeCorner.slice(8, 16))
})

test('font caching skips redundant native calls and save, restore and reset invalidate it', () => {
  if (!native)
    return
  const calls = {
    setFont: 0,
    fontReads: 0,
    save: 0,
    restore: 0,
    resize: 0,
  }
  const resized: [number, number][] = []
  const stack: string[] = []
  let current = '10px sans-serif'
  const tracker = {
    calls,
    resized,
    setFont(value: string) {
      calls.setFont++
      const match = /^(\d+)px Arial$/.exec(value)
      if (match !== null)
        current = `400 ${match[1]}px "Arial"`
    },
    get font() {
      calls.fontReads++
      return current
    },
    save() {
      calls.save++
      stack.push(current)
    },
    restore() {
      calls.restore++
      const restored = stack.pop()
      if (restored !== undefined)
        current = restored
    },
    resize(width: number, height: number) {
      calls.resize++
      resized.push([width, height])
    },
  }
  const context = new NshCanvasRenderingContext2D({} as unknown as VirtualCanvas, tracker as unknown as NativeCanvas2D)
  expect(context.font).toBe('10px sans-serif')
  expect(calls).toEqual({
    setFont: 0,
    fontReads: 0,
    save: 0,
    restore: 0,
    resize: 0,
  })

  // First assignment sets and reads the canonical font back; the same raw or canonical font is a no-op.
  context.font = '16px Arial'
  expect(context.font).toBe('400 16px "Arial"')
  expect([calls.setFont, calls.fontReads]).toEqual([1, 1])
  context.font = '16px Arial'
  const canonical = context.font
  context.font = canonical
  expect([calls.setFont, calls.fontReads]).toEqual([1, 1])
  expect(context.font).toBe('400 16px "Arial"')

  // An invalid font reaches native once (which keeps the previous font); the repeated raw value is cached.
  context.font = 'nonsense'
  expect([calls.setFont, calls.fontReads]).toEqual([2, 2])
  expect(context.font).toBe('400 16px "Arial"')
  context.font = 'nonsense'
  expect([calls.setFont, calls.fontReads]).toEqual([2, 2])

  // Save, change, restore: the cache is cleared, so the changed raw string reaches native again and updates the state.
  context.save()
  expect(calls.save).toBe(1)
  context.font = '20px Arial'
  expect(context.font).toBe('400 20px "Arial"')
  expect([calls.setFont, calls.fontReads]).toEqual([3, 3])
  context.restore()
  expect(calls.restore).toBe(1)
  expect(context.font).toBe('400 16px "Arial"')
  context.font = '20px Arial'
  expect([calls.setFont, calls.fontReads]).toEqual([4, 4])
  expect(context.font).toBe('400 20px "Arial"')

  // Reset resizes and clears the cache: a raw string from before the reset must reach native again.
  context.reset(20, 20)
  expect(calls.resize).toBe(1)
  expect(resized).toEqual([
    [20, 20],
  ])
  expect(context.font).toBe('10px sans-serif')
  context.font = '20px Arial'
  expect([calls.setFont, calls.fontReads]).toEqual([5, 5])
  expect(context.font).toBe('400 20px "Arial"')

  // On a real context, save/restore and the canvas resize keep the measured font consistent.
  const real = canvasOf(200, 64)
  real.context.font = '16px Arial'
  const base = real.context.measureText('Hello').width
  expect(base).toBeGreaterThan(0)
  real.context.save()
  real.context.font = '32px Arial'
  expect(real.context.measureText('Hello').width).toBeGreaterThan(base * 1.5)
  expect(real.context.font).toBe('400 32px "Arial"')
  real.context.restore()
  expect(real.context.font).toBe('400 16px "Arial"')
  expect(real.context.measureText('Hello').width).toBeCloseTo(base, 5)
  real.context.font = '16px Arial'
  expect(real.context.measureText('Hello').width).toBeCloseTo(base, 5)
  real.canvas.width = 100
  expect(real.context.font).toBe('10px sans-serif')
  real.context.font = '16px Arial'
  expect(real.context.measureText('Hello').width).toBeCloseTo(base, 5)
})

test('clearRect clears full, integer, fractional, rotated, negative and clipped rectangles', () => {
  if (!native)
    return
  const opaqueRed = [255, 0, 0, 255]
  const clear = [0, 0, 0, 0]

  // Full-canvas clear, including an oversized rectangle that clips to the canvas.
  {
    const { context } = canvasOf(8, 8)
    context.fillStyle = '#ff0000'
    context.fillRect(0, 0, 8, 8)
    expect(count(context.getImageData(0, 0, 8, 8), p => p[3] === 255)).toBe(64)
    context.clearRect(0, 0, 8, 8)
    expect(context.getImageData(0, 0, 8, 8).data.every(byte => byte === 0)).toBe(true)
    context.fillRect(0, 0, 8, 8)
    context.clearRect(-5, -5, 100, 100)
    expect(context.getImageData(0, 0, 8, 8).data.every(byte => byte === 0)).toBe(true)
  }

  // An integer sub-rectangle under translate/scale clears exact device pixels and keeps its neighbors.
  {
    const { context } = canvasOf(10, 10)
    context.fillStyle = '#ff0000'
    context.fillRect(0, 0, 10, 10)
    context.save()
    context.translate(1, 1)
    context.scale(2, 2)
    context.clearRect(1, 1, 2, 2)
    context.restore()
    const image = context.getImageData(0, 0, 10, 10)
    expect(pixelsOf(image, 3, 3, 1, 1)).toEqual([clear])
    expect(pixelsOf(image, 6, 6, 1, 1)).toEqual([clear])
    expect(pixelsOf(image, 2, 3, 1, 1)).toEqual([opaqueRed])
    expect(pixelsOf(image, 3, 2, 1, 1)).toEqual([opaqueRed])
    expect(pixelsOf(image, 7, 3, 1, 1)).toEqual([opaqueRed])
    expect(pixelsOf(image, 3, 7, 1, 1)).toEqual([opaqueRed])
    expect(pixelsOf(image, 7, 7, 1, 1)).toEqual([opaqueRed])
    expect(count(image, p => p[3] === 0)).toBe(16)
    expect(count(image, p => p[3] === 255)).toBe(84)
  }

  // A fractional edge keeps partial coverage: affected pixels land strictly between transparent and opaque.
  {
    const { context } = canvasOf(4, 4)
    context.fillStyle = '#ff0000'
    context.fillRect(0, 0, 4, 4)
    context.clearRect(1.5, 0, 1, 4)
    const image = context.getImageData(0, 0, 4, 4)
    const leftEdge = pixelsOf(image, 1, 1, 1, 1)[0]!
    const rightEdge = pixelsOf(image, 2, 1, 1, 1)[0]!
    expect(leftEdge[3]).toBeGreaterThan(1)
    expect(leftEdge[3]).toBeLessThan(254)
    expect(rightEdge[3]).toBeGreaterThan(1)
    expect(rightEdge[3]).toBeLessThan(254)
    expect(pixelsOf(image, 0, 1, 1, 1)).toEqual([opaqueRed])
    expect(pixelsOf(image, 3, 1, 1, 1)).toEqual([opaqueRed])
    expect(count(image, p => p[3]! > 1 && p[3]! < 254)).toBeGreaterThan(0)
  }

  // A rotated clear reaches the rotated rectangle through the mask fallback.
  {
    const { context } = canvasOf(8, 8)
    context.fillStyle = '#ff0000'
    context.fillRect(0, 0, 8, 8)
    context.save()
    context.translate(4, 4)
    context.rotate(Math.PI / 4)
    context.clearRect(-2, -2, 4, 4)
    context.restore()
    const image = context.getImageData(0, 0, 8, 8)
    expect(pixelsOf(image, 4, 4, 1, 1)).toEqual([clear])
    expect(pixelsOf(image, 0, 0, 1, 1)).toEqual([opaqueRed])
    expect(count(image, p => p[3] === 0)).toBeGreaterThan(0)
    expect(count(image, p => p[3] === 255)).toBeGreaterThan(0)
  }

  // Negative width or height clears nothing.
  {
    const { context } = canvasOf(6, 6)
    context.fillStyle = '#ff0000'
    context.fillRect(0, 0, 6, 6)
    context.clearRect(2, 2, -2, -2)
    context.clearRect(2, 2, 2, -2)
    context.clearRect(2, 2, -2, 2)
    const image = context.getImageData(0, 0, 6, 6)
    expect(count(image, p => p[3] === 255)).toBe(36)
  }

  // Out-of-bounds clears clip to the intersection with the canvas.
  {
    const { context } = canvasOf(6, 6)
    context.fillStyle = '#ff0000'
    context.fillRect(0, 0, 6, 6)
    context.clearRect(-2, -2, 4, 4)
    let image = context.getImageData(0, 0, 6, 6)
    expect(count(image, p => p[3] === 0)).toBe(4)
    expect(pixelsOf(image, 0, 0, 1, 1)).toEqual([clear])
    expect(pixelsOf(image, 1, 1, 1, 1)).toEqual([clear])
    expect(pixelsOf(image, 2, 2, 1, 1)).toEqual([opaqueRed])
    expect(pixelsOf(image, 0, 2, 1, 1)).toEqual([opaqueRed])
    context.clearRect(4, 4, 10, 10)
    image = context.getImageData(0, 0, 6, 6)
    expect(count(image, p => p[3] === 0)).toBe(8)
    expect(pixelsOf(image, 4, 4, 1, 1)).toEqual([clear])
    expect(pixelsOf(image, 5, 5, 1, 1)).toEqual([clear])
    expect(pixelsOf(image, 3, 5, 1, 1)).toEqual([opaqueRed])
  }
})

test('repeated text drawing hits the glyph cache with bit-identical pixels for fill, stroke, bold and transforms', () => {
  if (!native)
    return
  const render = (font: string, transform: boolean, stroke: boolean) => {
    const { context } = canvasOf(240, 100)
    context.font = font
    context.fillStyle = '#ffffff'
    context.strokeStyle = '#ff0000'
    context.lineWidth = 2
    if (transform)
      context.scale(1.5, 1.25)
    if (stroke)
      context.strokeText('Cache WAVE 你好', 4, 64)
    else
      context.fillText('Cache WAVE 你好', 4, 64)
    return Array.from(context.getImageData(0, 0, 240, 100).data)
  }
  for (const [font, transform, stroke] of [
    ['32px Arial', false, false],
    ['32px Arial', true, false],
    ['32px Arial', false, true],
    ['700 32px Arial', false, false],
    ['italic 32px Arial', true, false],
  ] as const) {
    const first = render(font, transform, stroke)
    expect(first.some((value, index) => index % 4 === 3 && value > 0)).toBe(true)
    expect(render(font, transform, stroke)).toEqual(first)
  }
  const { context } = canvasOf(160, 60)
  context.font = '32px Arial'
  const metrics = context.measureText('Cache WAVE')
  expect(context.measureText('Cache WAVE')).toEqual(metrics)
  context.font = '40px Arial'
  expect(context.measureText('Cache WAVE').width).toBeGreaterThan(metrics.width)
  context.font = '32px Arial'
  expect(context.measureText('Cache WAVE')).toEqual(metrics)
})

test('drawImage crops an ImageBitmap before premultiplying, matching a premultiplied canvas draw', async () => {
  if (!native)
    return
  // A 2 × 2 RGBA PNG: red, green / half-transparent blue, transparent.
  const ALPHA_QUAD_PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAFElEQVR4nGP4z8DwHwyBdAOQYAAAPVcFfLGro8IAAAAASUVORK5CYII='
  const bitmap = await createImageBitmap(new Blob([
    Uint8Array.from(atob(ALPHA_QUAD_PNG), char => char.charCodeAt(0)),
  ]))
  const reference = canvasOf(2, 2)
  reference.context.fillStyle = '#ff0000'
  reference.context.fillRect(0, 0, 1, 1)
  reference.context.fillStyle = '#00ff00'
  reference.context.fillRect(1, 0, 1, 1)
  reference.context.fillStyle = 'rgba(0,0,255,0.5)'
  reference.context.fillRect(0, 1, 1, 1)
  expect(pixelsOf(reference.context.getImageData(0, 1, 1, 1), 0, 0, 1, 1)).toEqual([
    [0, 0, 255, 128],
  ])

  const setup = (context: NshCanvasRenderingContext2D) => {
    context.translate(1.5, 0.5)
    context.shadowColor = 'rgba(0,0,255,1)'
    context.shadowBlur = 2
  }
  const cases: [number, number, number, number, number, number, number, number][] = [
    [0, 0, 1, 1, 0, 0, 6, 6],
    [-1, -1, 2, 2, 0, 0, 8, 8],
    [0.5, 0.25, 1.5, 1.5, 1, 1, 8, 6],
    [0, 0, 2, 2, 1, 1, 10, 10],
  ]
  for (const [sx, sy, sw, sh, dx, dy, dw, dh] of cases) {
    const fromBitmap = canvasOf(24, 24)
    setup(fromBitmap.context)
    fromBitmap.context.drawImage(bitmap, sx, sy, sw, sh, dx, dy, dw, dh)
    const fromCanvas = canvasOf(24, 24)
    setup(fromCanvas.context)
    fromCanvas.context.drawImage(reference.canvas, sx, sy, sw, sh, dx, dy, dw, dh)
    expect(Array.from(fromBitmap.context.getImageData(0, 0, 24, 24).data))
      .toEqual(Array.from(fromCanvas.context.getImageData(0, 0, 24, 24).data))
  }
})
