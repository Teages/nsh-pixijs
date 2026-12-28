// `<PixiView>` on a real GPU: on a host (`nsh test --target macos`) PixiJS v8
// initializes on the surface's device through the WebGPU proxy, its frames
// present, a screenshot shows the scene upright and drawn (Graphics, the
// blurred PNG sprite, the masked stripes, and the texts: a `Text` in Latin
// and CJK with a stroke and a drop shadow, a `BitmapText` of a font
// installed at run time, a word-wrapped `Text` in a `FillGradient`, and a
// live `Text`), and a press on the interactive circle reaches PixiJS's own
// hit testing and re-renders the live text. Headless, the GPU view draws
// nothing: the test then ends at the first screenshot.
//
// The macOS host stops presenting a surface right after an app's third
// screenshot (the frame after it is the last it draws), so each app the test
// opens is captured at most three times: the one that tells a headless run
// from a host, one the assertions read in memory, and the one for the eye,
// saved to a file, last. The scene as built is one app's; the presses and
// the live text, a second app's.

import type { App } from 'nsh/test'
import type { ScreenRegion } from './pixi-scene'
// eslint-disable-next-line unicorn/prefer-node-protocol -- NSH's test typings declare the module as 'zlib'
import { inflateSync } from 'zlib'
import { expect, open, test } from 'nsh/test'
import { TEXT_REGIONS } from './pixi-scene'

interface Rgba {
  r: number
  g: number
  b: number
  a: number
}

/** A decoded PNG screenshot: 8-bit RGB or RGBA, non-interlaced, as the platform writes them. */
interface Screenshot {
  readonly width: number
  readonly height: number
  /** The pixel at `(x, y)`, from the top left. */
  pixel: (x: number, y: number) => Rgba
}

/** A view's box in the window, in points (what `app.layout` gives). */
interface ViewBox {
  x: number
  y: number
  width: number
  height: number
}

/**
 * Waits until `ready` (polled every 250 ms: the host draws a frame for each
 * query, and a tight poll of them has the GPU behind) or `timeout` passes.
 */
async function settleUntil(app: App, ready: () => boolean, timeout: number): Promise<void> {
  const until = Date.now() + timeout
  while (!ready()) {
    if (Date.now() > until)
      throw new Error(`not ready after ${timeout} ms`)
    await app.wait(250)
  }
}

/** The PixiJS surface's frame counts, as the caption under the view reports them: `[submitted, presented]`. */
function surfaceFrames(app: App): [number, number] {
  const caption = app.texts().find(text => text.startsWith('pixi surface '))
  const match = /^pixi surface \d+: submitted (\d+), presented (\d+)$/.exec(caption ?? '')
  if (match === null)
    throw new Error(`no surface caption under the view; the texts are ${JSON.stringify(app.texts().slice(0, 8))}`)
  return [
    Number(match[1]),
    Number(match[2]),
  ]
}

/**
 * A screenshot taken once the view blitted a frame at least as new as the
 * one submitted now: the surface presents as PixiJS submits, and the view
 * blits it a frame or two behind, so a screenshot taken at once could show
 * the frame before a change. `path`: also saved there.
 */
async function presentedScreenshot(app: App, path?: string): Promise<Uint8Array> {
  const [submitted] = surfaceFrames(app)
  await settleUntil(app, () => surfaceFrames(app)[1] >= submitted, 15000)
  return app.screenshot(path)
}

/**
 * Opens the app on a drawn target: `undefined` on a headless run (nothing is
 * drawn, a screenshot is refused). On a host, it waits until PixiJS
 * initialized on the surface's device with the WebGPU renderer and built the
 * scene, and until its frames present, and gives the app and the view's box.
 */
async function openDrawnApp(): Promise<{ app: App, view: ViewBox } | undefined> {
  const app = await open('./App.tsx')
  // Headless runs draw nothing (a screenshot is refused): `nsh test --target macos` is where this runs.
  const drawn = await app.screenshot().then(png => png.length > 0, () => false)
  if (!drawn)
    return undefined

  // 1. The application initialized on the surface's device with the WebGPU renderer, and the scene was built.
  await settleUntil(app, () => app.texts().some(text => /^renderer webgpu: \d+×\d+ @[\d.]+x, 10 stage children$/.test(text)), 30000)
  const status = app.texts().find(text => text.startsWith('renderer '))!
  expect(status).toMatch(/^renderer webgpu: /)
  const [, screenW, screenH, resolution] = /^renderer webgpu: (\d+)×(\d+) @([\d.]+)x, 10 stage children$/.exec(status)!
  const view = app.layout('id:pixi')!
  expect(view).not.toBeNull()
  expect(view.hidden).toBe(false)
  // The screen is the view's box in points, at the target's scale.
  expect(Number(screenW)).toBeCloseTo(view.width, 0)
  expect(Number(screenH)).toBeCloseTo(view.height, 0)
  expect(Number(resolution)).toBeGreaterThanOrEqual(1)

  // 2. Frames are presented: PixiJS's submits present the back buffer, and the view blits it.
  await settleUntil(app, () => /^pixi surface \d+: submitted [1-9]\d*, presented [1-9]\d*$/.test(app.texts().find(text => text.startsWith('pixi surface ')) ?? ''), 15000)
  await app.wait(600)
  const [submitted, presented] = surfaceFrames(app)
  // Dozens of frames in a moment (the ticker renders every display frame), with at most the one in flight.
  expect(submitted).toBeGreaterThan(20)
  expect(presented).toBeGreaterThan(20)
  expect(presented).toBeLessThanOrEqual(submitted)
  expect(submitted - presented).toBeLessThanOrEqual(2)
  return { app, view }
}

/** The screenshot's pixels per point of the view. */
function scaleOf(shot: Screenshot, app: App): number {
  const window = app.window('main').state()
  expect(window).not.toBeNull()
  const scale = shot.width / window!.contentBounds.size.width
  expect(scale).toBeGreaterThan(0.5)
  return scale
}

/** Decodes a PNG: its chunks, the IDAT stream inflated, each row unfiltered. */
function decodePng(png: Uint8Array): Screenshot {
  const view = new DataView(png.buffer, png.byteOffset, png.byteLength)
  const signature = [137, 80, 78, 71, 13, 10, 26, 10]
  expect(Array.from(png.subarray(0, 8))).toEqual(signature)
  let width = 0
  let height = 0
  let channels = 0
  const idat: Uint8Array[] = []
  for (let at = 8; at + 12 <= png.length;) {
    const length = view.getUint32(at)
    const type = String.fromCharCode(...png.subarray(at + 4, at + 8))
    const data = png.subarray(at + 8, at + 8 + length)
    if (type === 'IHDR') {
      width = view.getUint32(at + 8)
      height = view.getUint32(at + 12)
      const depth = png[at + 16]
      const colorType = png[at + 17]
      const interlace = png[at + 20]
      expect(depth).toBe(8)
      expect(interlace).toBe(0)
      channels = colorType === 6
        ? 4
        : colorType === 2
          ? 3
          : -1
      expect(channels).toBeGreaterThan(0)
    }
    else if (type === 'IDAT') {
      idat.push(data)
    }
    at += 12 + length
  }
  const raw = inflateSync(concat(idat))
  const stride = width * channels
  expect(raw.byteLength).toBe((stride + 1) * height)
  const pixels = new Uint8Array(stride * height)
  const bpp = channels
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)]
    const row = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1))
    const out = pixels.subarray(y * stride, (y + 1) * stride)
    const above = y > 0
      ? pixels.subarray((y - 1) * stride, y * stride)
      : undefined
    for (let i = 0; i < stride; i++) {
      const a = i >= bpp
        ? out[i - bpp]
        : 0
      const b = above?.[i] ?? 0
      const c = above && i >= bpp
        ? above[i - bpp]
        : 0
      switch (filter) {
        case 0:
          out[i] = row[i]
          break
        case 1:
          out[i] = row[i] + a
          break
        case 2:
          out[i] = row[i] + b
          break
        case 3:
          out[i] = row[i] + ((a + b) >> 1)
          break
        case 4: {
          const p = a + b - c
          const pa = Math.abs(p - a)
          const pb = Math.abs(p - b)
          const pc = Math.abs(p - c)
          out[i] = row[i] + (pa <= pb && pa <= pc
            ? a
            : pb <= pc
              ? b
              : c)
          break
        }
        default: throw new Error(`unknown PNG filter ${filter}`)
      }
    }
  }
  return {
    width,
    height,
    pixel: (x, y) => {
      const i = y * stride + x * channels
      return {
        r: pixels[i],
        g: pixels[i + 1],
        b: pixels[i + 2],
        a: channels === 4
          ? pixels[i + 3]
          : 255,
      }
    },
  }
}

function concat(parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((sum, part) => sum + part.byteLength, 0))
  let at = 0
  for (const part of parts) {
    out.set(part, at)
    at += part.byteLength
  }
  return out
}

/** Whether `got` is within `tolerance` of `want` in every channel. */
function near(got: Rgba, want: Rgba, tolerance: number): boolean {
  return Math.abs(got.r - want.r) <= tolerance && Math.abs(got.g - want.g) <= tolerance && Math.abs(got.b - want.b) <= tolerance && Math.abs(got.a - want.a) <= tolerance
}

function hex(value: number): Rgba {
  return {
    r: (value >> 16) & 0xFF,
    g: (value >> 8) & 0xFF,
    b: value & 0xFF,
    a: 255,
  }
}

// --- The texts ------------------------------------------------------------------------------------------------

/** The pixels of a region of the view (in fractions of it), row by row from the top left. */
function regionRows(shot: Screenshot, view: ViewBox, scale: number, region: ScreenRegion): Rgba[][] {
  const x0 = Math.round((view.x + region.x * view.width) * scale)
  const x1 = Math.round((view.x + (region.x + region.width) * view.width) * scale)
  const y0 = Math.round((view.y + region.y * view.height) * scale)
  const y1 = Math.round((view.y + (region.y + region.height) * view.height) * scale)
  const rows: Rgba[][] = []
  for (let y = y0; y < y1; y++) {
    const row: Rgba[] = []
    for (let x = x0; x < x1; x++)
      row.push(shot.pixel(x, y))
    rows.push(row)
  }
  return rows
}

const BACKGROUND = hex(0x1099BB)

/** A pixel a text drew: visibly not the background. */
function isInk(p: Rgba): boolean {
  return Math.max(Math.abs(p.r - BACKGROUND.r), Math.abs(p.g - BACKGROUND.g), Math.abs(p.b - BACKGROUND.b)) > 40
}

/** The title's fill (white), as its glyph interiors show it. */
function isWhite(p: Rgba): boolean {
  return p.r >= 200 && p.g >= 200 && p.b >= 200
}

/** The title's stroke (`TEXT_COLORS.titleStroke`, a dark brown). */
function isTitleStroke(p: Rgba): boolean {
  const stroke = hex(0x402020)
  return Math.abs(p.r - stroke.r) <= 30 && Math.abs(p.g - stroke.g) <= 30 && Math.abs(p.b - stroke.b) <= 30
}

/** The title's drop shadow: the background darkened (bluish, and darker than the stroke ever blends to). */
function isShadow(p: Rgba): boolean {
  return p.r <= 24 && p.g <= 130 && p.b >= p.g
}

/** The `BitmapText`'s cyan tint over the font's white glyphs. */
function isCyan(p: Rgba): boolean {
  return p.g >= 200 && p.b >= 200 && p.r <= 100
}

/** A yellow-dominant ink pixel: the gradient's left end. */
function isYellow(p: Rgba): boolean {
  return isInk(p) && p.r >= 150 && p.g >= p.b + 40 && p.r >= p.b + 60
}

/** A magenta-dominant ink pixel: the gradient's right end. */
function isMagenta(p: Rgba): boolean {
  return isInk(p) && p.r >= 150 && p.b >= p.g + 40 && p.r >= p.g + 40
}

/** The tap label's yellow fill (`TEXT_COLORS.tapsOdd`), solid: unlike the gradient's, it is not blended thin. */
function isTapYellow(p: Rgba): boolean {
  return p.r >= 220 && p.g >= 190 && p.b <= 130
}

function count(rows: Rgba[][], is: (p: Rgba) => boolean): number {
  let n = 0
  for (const row of rows) {
    for (const p of row) {
      if (is(p))
        n++
    }
  }
  return n
}

/** The columns of `rows` from `from` to `to` (in fractions of its width). */
function columns(rows: Rgba[][], from: number, to: number): Rgba[][] {
  return rows.map(row => row.slice(Math.floor(row.length * from), Math.ceil(row.length * to)))
}

/** How many bands of consecutive rows have ink (a text's lines). */
function inkBands(rows: Rgba[][]): number {
  let bands = 0
  let inBand = false
  for (const row of rows) {
    const ink = row.some(isInk)
    if (ink && !inBand)
      bands++
    inBand = ink
  }
  return bands
}

/** What the screenshot shows of each text's region. */
interface TextPixels {
  title: { white: number, stroke: number, shadow: number }
  cjk: { white: number }
  bitmap: { cyan: number }
  gradient: { lines: number, yellowLeft: number, magentaLeft: number, yellowRight: number, magentaRight: number }
  taps: { white: number, yellow: number }
}

function textPixels(shot: Screenshot, view: ViewBox, scale: number): TextPixels {
  const region = (name: keyof typeof TEXT_REGIONS) => regionRows(shot, view, scale, TEXT_REGIONS[name])
  const gradient = region('gradient')
  return {
    title: {
      white: count(region('title'), isWhite),
      stroke: count(region('title'), isTitleStroke),
      shadow: count(region('title'), isShadow),
    },
    cjk: {
      white: count(region('cjk'), isWhite),
    },
    bitmap: {
      cyan: count(region('bitmap'), isCyan),
    },
    gradient: {
      lines: inkBands(gradient),
      yellowLeft: count(columns(gradient, 0, 1 / 3), isYellow),
      magentaLeft: count(columns(gradient, 0, 1 / 3), isMagenta),
      yellowRight: count(columns(gradient, 2 / 3, 1), isYellow),
      magentaRight: count(columns(gradient, 2 / 3, 1), isMagenta),
    },
    taps: {
      white: count(region('taps'), isWhite),
      yellow: count(region('taps'), isTapYellow),
    },
  }
}

/** The texts that never change: every one drawn, each in its own way. */
function expectTextsDrawn(texts: TextPixels, shown: string): void {
  // The title: white glyph interiors, the dark stroke around them, and the drop shadow below (the background
  // darkened), in the whole title and in its first two glyphs, the CJK ones.
  if (texts.title.white < 100 || texts.title.stroke < 100 || texts.title.shadow < 50)
    throw new Error(`the title's white fill, dark stroke and drop shadow are not all drawn: ${JSON.stringify(texts.title)}; ${shown}`)
  if (texts.cjk.white < 30)
    throw new Error(`the title's CJK glyphs are not drawn: ${JSON.stringify(texts.cjk)}; ${shown}`)
  // The BitmapText: the font's glyphs, baked through the canvas, tinted cyan.
  if (texts.bitmap.cyan < 50)
    throw new Error(`the BitmapText's cyan glyphs are not drawn: ${JSON.stringify(texts.bitmap)}; ${shown}`)
  // The gradient text: two lines of ink, yellow at the left of the widest one and magenta at its right.
  const g = texts.gradient
  if (g.lines !== 2 || g.yellowLeft < 20 || g.magentaLeft > 4 || g.magentaRight < 20 || g.yellowRight > 4)
    throw new Error(`the word-wrapped gradient text is not two lines from yellow to magenta: ${JSON.stringify(g)}; ${shown}`)
}

/** The tap label, in white for an even count or in yellow for an odd one. */
function expectTapLabel(taps: TextPixels['taps'], fill: 'white' | 'yellow', text: string, shown: string): void {
  const ok = fill === 'white'
    ? taps.white >= 30 && taps.yellow <= 4
    : taps.yellow >= 10 && taps.white <= 4
  if (!ok)
    throw new Error(`the tap label is not drawn in ${fill} for "${text}": ${JSON.stringify(taps)}; ${shown}`)
}

test('on macOS, PixiJS v8 renders through the WebGPU proxy into the surface, upright, with its text, and hears a press on its own', async () => {
  // --- The scene as built ----------------------------------------------------------------------------------------

  const first = await openDrawnApp()
  if (first === undefined)
    return
  const { app, view } = first

  // 3. The screenshot shows the scene, upright and drawn: the red Graphics at the top left, the
  //    background where the stripes are masked out, the stripes inside the mask, the blurred
  //    sprite's core, the circle at the bottom right.
  const shot = decodePng(await presentedScreenshot(app))
  const scale = scaleOf(shot, app)
  const at = (fx: number, fy: number) => shot.pixel(Math.round((view.x + fx * view.width) * scale), Math.round((view.y + fy * view.height) * scale))
  const pixels = {
    red: at(0.18, 0.32),
    maskedOut: at(0.22, 0.45),
    striped: at(0.22, 0.71),
    sprite: at(0.5, 0.25),
    circle: at(0.75, 0.71),
  }
  const background = hex(0x1099BB)
  const shown = JSON.stringify({ pixels, scale, view })
  if (!near(pixels.red, hex(0xE02020), 36))
    throw new Error(`the red Graphics is not at the top left (upright, drawn): ${shown}`)
  if (!near(pixels.maskedOut, background, 24))
    throw new Error(`the background is not shown beside the masked stripes (the stencil mask works): ${shown}`)
  if (!(near(pixels.striped, hex(0xF8F8F8), 36) || near(pixels.striped, hex(0x101010), 36)))
    throw new Error(`no stripe inside the mask: ${shown}`)
  // The core is orange under the blur's mix with the white ring around it (e.g. 224, 198, 166): warm, and
  // neither the blue background, a white stripe, the red rect nor the green circle.
  if (!(pixels.sprite.r > 180 && pixels.sprite.g > 120 && pixels.sprite.b < pixels.sprite.r - 40))
    throw new Error(`the blurred sprite's orange core is not at the top center: ${shown}`)
  if (!near(pixels.circle, hex(0x22DD44), 40))
    throw new Error(`the interactive circle is not at the bottom right: ${shown}`)
  expect(app.texts().some(text => text.includes('error:'))).toBe(false)

  // 3b. The texts are drawn, each in its own way: the Rust canvas `pixi.js` drew them into, copied to their
  //     textures by the device (the title in Latin and CJK with its stroke and drop shadow, the `BitmapText`
  //     in the font installed at run time, the gradient text on two wrapped lines), and the tap label in white.
  const texts = textPixels(shot, view, scale)
  expectTextsDrawn(texts, shown)
  expectTapLabel(texts.taps, 'white', 'Taps: 0', shown)
  expect(app.texts()).toContain('PixiJS taps: 0')
  // (The app closes with the test; `quit` is headless only.)

  // --- The press, and the live text --------------------------------------------------------------------------------

  const second = await openDrawnApp()
  if (second === undefined)
    return
  const live = second.app
  const liveView = second.view
  expect(live.texts()).toContain('PixiJS taps: 0')

  // 4. A press on the circle reaches PixiJS's EventSystem (pointerdown, hit-tested by PixiJS), and the NSH
  //    text over the view counts it.
  await live.press('id:pixi', {
    position: { x: 0.75 * liveView.width, y: 0.71 * liveView.height },
  })
  await settleUntil(live, () => live.texts().includes('PixiJS taps: 1'), 5000)
  //    The PixiJS label re-rendered with the press: its canvas from the pool again, its texture uploaded again,
  //    now "Taps: 1" in the odd count's yellow, and no more white; the other texts are as they were.
  const shotAfterTap = decodePng(await presentedScreenshot(live))
  const liveScale = scaleOf(shotAfterTap, live)
  const liveShown = JSON.stringify({ scale: liveScale, view: liveView })
  const textsAfterTap = textPixels(shotAfterTap, liveView, liveScale)
  expectTextsDrawn(textsAfterTap, liveShown)
  expectTapLabel(textsAfterTap.taps, 'yellow', 'Taps: 1', liveShown)
  expect(live.texts().some(text => text.includes('error:'))).toBe(false)

  //    A press elsewhere hits nothing.
  await live.press('id:pixi', {
    position: { x: 0.5 * liveView.width, y: 0.45 * liveView.height },
  })
  await live.wait(300)
  expect(live.texts()).toContain('PixiJS taps: 1')

  //    A second press on the circle counts again, and the label re-renders in white. The picture for the eye
  //    (`.nsh/` is ignored) is this one, saved last: the host stops presenting after it.
  await live.press('id:pixi', {
    position: { x: 0.72 * liveView.width, y: 0.74 * liveView.height },
  })
  await settleUntil(live, () => live.texts().includes('PixiJS taps: 2'), 5000)
  expect(live.texts().some(text => text.includes('error:'))).toBe(false)
  const shotAfterTwo = decodePng(await presentedScreenshot(live, '.nsh/pixi-macos.png'))
  const textsAfterTwo = textPixels(shotAfterTwo, liveView, liveScale)
  expectTextsDrawn(textsAfterTwo, liveShown)
  expectTapLabel(textsAfterTwo.taps, 'white', 'Taps: 2', liveShown)
}, 180_000)
