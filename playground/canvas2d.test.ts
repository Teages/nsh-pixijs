// The Canvas 2D context of native (`NshCanvasRenderingContext2D` over the Rust
// `NativeCanvas2D`) in QuickJS, and `pixi.js`'s text on it: what the macOS E2E
// of `pixi-view.test.tsx` sees as pixels in a screenshot is measured here,
// where the pixels can be read back (`getImageData`).
//
// A headless run's test engine has the native module (and the machine's
// fonts); under `--target` the native module runs in the app alone, and these
// tests skip, as the probe's surface test does.

import type { NshTextMetrics } from 'nsh-pixijs'
import { ensurePixiRuntime, getInstalledFontFamilies, NshCanvasGradient, NshCanvasRenderingContext2D, registerFont, VirtualCanvas } from 'nsh-pixijs'
import { NativeCanvas2D } from 'nsh-pixijs/native'
import { beforeAll, expect, test } from 'nsh/test'
import { BitmapFont, BitmapFontManager, BitmapText, CanvasTextGenerator, CanvasTextMetrics, DOMAdapter, FillGradient, Text, TextStyle } from 'pixi.js'
import { GRADIENT_TEXT } from './pixi-scene'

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

  // What the canvas has no call for says so.
  expect(() => context.drawImage()).toThrow(/drawImage/)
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
  expect(measured.height).toBe(36)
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
  // White, with the gray fringe of the shadow pixi.js sets under the glyphs (black, unblurred, unoffset): nothing but grayscale.
  expect(count(baked, p => p[3]! > 0 && !(p[0] === p[1] && p[1] === p[2]))).toBe(0)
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
