// PixiJS v8 scenes rendered headless: on the surface's device through the
// WebGPU proxy (`createHeadlessPixiApp`), with no window, and read back
// from the surface as pixels. What the macOS E2E of `pixi-view.test.tsx`
// sees in a screenshot of a host is asserted here pixel by pixel, in every
// `nsh test` run: on a machine's GPU (Metal) and on a CI runner's software
// one (Mesa's lavapipe), where the Rust tests and this run alike.
//
// Each scene is a screen of 128 × 128 over `0x1099bb`; what is asserted is
// exact where the GPU draws exact (a filled rect, a sprite's texel) and by
// counts of ink where it does not (text, in the machine's fonts: DejaVu and
// Noto on CI, Arial and PingFang on macOS).

import type { HeadlessPixiApp } from 'nsh-pixijs'
import type { Application, Texture as PixiTexture, WebGPURenderer } from 'pixi.js'
import type { VirtualCanvas } from '../src/adapter'
import { createHeadlessPixiApp, createImageBitmap, registerPixi } from 'nsh-pixijs'
import { afterAll, expect, test } from 'nsh/test'
import * as PIXI from 'pixi.js'
import 'pixi.js/unsafe-eval'

registerPixi(PIXI)

const {
  autoDetectRenderer,
  BitmapFont,
  BitmapText,
  BlurFilter,
  CanvasSource,
  ColorMatrixFilter,
  Container,
  DOMAdapter,
  FillGradient,
  FillPattern,
  Graphics,
  Mesh,
  MeshGeometry,
  Sprite,
  Text,
  Texture,
  TilingSprite,
} = PIXI

const SIZE = 128
const BACKGROUND = 0x1099BB

/** A 2 × 2 PNG: red, green on the top row, blue, a transparent texel on the bottom. */
const QUAD_PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAE0lEQVR42mP4z8DwHwyBNAgwAABIyQj4xTT9BQAAAABJRU5ErkJggg=='

interface Rgba {
  r: number
  g: number
  b: number
  a: number
}

/** A box of the screen, its edges in pixels (`x1`, `y1` excluded). */
interface Box {
  x0: number
  y0: number
  x1: number
  y1: number
}

function rgba(r: number, g: number, b: number, a = 255): Rgba {
  return { r, g, b, a }
}

const BG = rgba(0x10, 0x99, 0xBB)
const RED = rgba(255, 0, 0)
const GREEN = rgba(0, 255, 0)
const BLUE = rgba(0, 0, 255)

/** The pixel at `(x, y)`, from the top left, of `width`-wide RGBA bytes. */
function pixel(pixels: Uint8Array, width: number, x: number, y: number): Rgba {
  const at = (y * width + x) * 4
  return {
    r: pixels[at]!,
    g: pixels[at + 1]!,
    b: pixels[at + 2]!,
    a: pixels[at + 3]!,
  }
}

/** Whether `got` is within `tolerance` of `want` in every channel. */
/** `expect(near(...), shown).toBe(true)` prints nothing: this throws with `got` and `want` in the message. */
function expectNear(got: Rgba, want: Rgba, tolerance = 2): void {
  if (!near(got, want, tolerance))
    throw new Error(`${JSON.stringify(got)} is not within ${tolerance} of ${JSON.stringify(want)}`)
}

function near(got: Rgba, want: Rgba, tolerance = 2): boolean {
  return Math.abs(got.r - want.r) <= tolerance && Math.abs(got.g - want.g) <= tolerance && Math.abs(got.b - want.b) <= tolerance && Math.abs(got.a - want.a) <= tolerance
}

/** A pixel text drew: visibly not the background. */
function isInk(p: Rgba): boolean {
  return Math.max(Math.abs(p.r - BG.r), Math.abs(p.g - BG.g), Math.abs(p.b - BG.b)) > 40
}

function pngBytes(base64: string): Uint8Array {
  return Uint8Array.from(atob(base64), char => char.charCodeAt(0))
}

/** The 2 × 2 PNG as a texture, decoded in Rust by `createImageBitmap`. */
async function quadTexture(): Promise<PixiTexture> {
  const bitmap = await createImageBitmap(new Blob([
    pngBytes(QUAD_PNG),
  ]))
  return Texture.from(bitmap)
}

/** The apps the tests made, destroyed together at the end. */
const apps: HeadlessPixiApp<Application>[] = []

afterAll(() => {
  for (const app of apps.reverse())
    app.destroy()
  apps.length = 0
})

/** A headless app of the screen's size over the background, kept until the file's tests end. */
async function headless(options: { background?: number, backgroundAlpha?: number } = {}): Promise<HeadlessPixiApp<Application>> {
  const app = await createHeadlessPixiApp<Application>({
    width: SIZE,
    height: SIZE,
    background: options.background ?? BACKGROUND,
    backgroundAlpha: options.backgroundAlpha ?? 1,
  })
  apps.push(app)
  return app
}

test('Graphics: a filled rect, a rounded rect, a circle, a stroke and a polygon, each exactly where and in what color they are drawn', async () => {
  const { app, surface, device, renderAndReadback } = await headless()
  expect(surface.isReady).toBe(true)
  expect(surface.width).toBe(SIZE)
  expect(surface.height).toBe(SIZE)
  expect(surface.format).toBe('Rgba8Unorm')
  expect(device.preferredFormat()).toBe('rgba8unorm')
  expect(surface.presentedWidth).toBe(0)

  const shapes = new Graphics()
    .rect(8, 8, 40, 24)
    .fill(0xFF0000)
    .roundRect(64, 8, 40, 40, 8)
    .fill(0x00FF00)
    .circle(32, 88, 20)
    .fill(0x0000FF)
    .rect(80, 80, 40, 40)
    .stroke({ width: 4, color: 0xFFFF00 })
    .poly([60, 120, 70, 100, 80, 120])
    .fill(0xFF00FF)
  app.stage.addChild(shapes)
  const px = renderAndReadback()

  // The frame read back is the surface's: 128 × 128 × 4, the last one presented.
  expect(px.length).toBe(SIZE * SIZE * 4)
  expect(surface.presentedWidth).toBe(SIZE)
  expect(surface.presentedHeight).toBe(SIZE)
  // Every fill exact: solid colors over whole pixels, with no antialiasing.
  expect(pixel(px, SIZE, 20, 20)).toEqual(RED)
  expect(pixel(px, SIZE, 8, 8)).toEqual(RED)
  expect(pixel(px, SIZE, 47, 31)).toEqual(RED)
  expect(pixel(px, SIZE, 66, 10)).toEqual(GREEN)
  expect(pixel(px, SIZE, 64, 8)).toEqual(BG) // the rounded corner
  expect(pixel(px, SIZE, 32, 88)).toEqual(BLUE)
  expect(pixel(px, SIZE, 50, 88)).toEqual(BLUE)
  expect(pixel(px, SIZE, 14, 70)).toEqual(BG) // beside the circle
  // The stroke, 2 pixels either side of the rect's path at x = 80: yellow on it, the background inside.
  expect(pixel(px, SIZE, 80, 100)).toEqual(rgba(255, 255, 0))
  expect(pixel(px, SIZE, 79, 80)).toEqual(rgba(255, 255, 0))
  expect(pixel(px, SIZE, 100, 100)).toEqual(BG)
  // The triangle.
  expect(pixel(px, SIZE, 70, 117)).toEqual(rgba(255, 0, 255))
  expect(pixel(px, SIZE, 60, 101)).toEqual(BG)
  expect(pixel(px, SIZE, 2, 2)).toEqual(BG)
})

test('a PNG Sprite decoded by createImageBitmap: upright, scaled, tinted, translucent and rotated', async () => {
  const { app, renderAndReadback } = await headless()
  const sprite = new Sprite(await quadTexture())
  sprite.position.set(14, 14)
  sprite.scale.set(50)
  app.stage.addChild(sprite)
  const px = renderAndReadback()
  // Upright (the image's top row on top), each texel a 50 × 50 block, the
  // transparent texel showing the background under it.
  expect(pixel(px, SIZE, 20, 20)).toEqual(RED)
  expect(pixel(px, SIZE, 100, 20)).toEqual(GREEN)
  expect(pixel(px, SIZE, 20, 100)).toEqual(BLUE)
  expect(pixel(px, SIZE, 100, 100)).toEqual(BG)
  expect(pixel(px, SIZE, 13, 13)).toEqual(BG)
  expect(pixel(px, SIZE, 114, 114)).toEqual(BG)

  // Tinted and half transparent: the red texel tinted blue at half over the background.
  sprite.tint = 0x0000FF
  sprite.alpha = 0.5
  const tinted = renderAndReadback()
  expect(near(pixel(tinted, SIZE, 20, 20), rgba(0 + 8, 77, 94), 2)).toBe(true)
  expect(near(pixel(tinted, SIZE, 20, 100), rgba(8, 77, 221), 2)).toBe(true)

  // Rotated a quarter turn about its center: the top left texel ends top right.
  sprite.tint = 0xFFFFFF
  sprite.alpha = 1
  sprite.anchor.set(0.5)
  sprite.position.set(64, 64)
  sprite.rotation = Math.PI / 2
  const turned = renderAndReadback()
  expect(pixel(turned, SIZE, 100, 30)).toEqual(RED)
  expect(pixel(turned, SIZE, 100, 100)).toEqual(GREEN)
  expect(pixel(turned, SIZE, 30, 30)).toEqual(BLUE)
  expect(pixel(turned, SIZE, 30, 100)).toEqual(BG)
})

test('TilingSprite tiles a texture and Mesh draws a textured, tinted quad', async () => {
  const { app, renderAndReadback } = await headless()
  const texture = await quadTexture()

  // The 2 × 2 texture tiled 16 × 16 times over 64 × 64 pixels: a 4-pixel checker.
  const tiling = new TilingSprite({ texture, width: 64, height: 64 })
  tiling.position.set(64, 0)
  app.stage.addChild(tiling)
  let px = renderAndReadback()
  expect(pixel(px, SIZE, 67, 2)).toEqual(GREEN)
  expect(pixel(px, SIZE, 70, 2)).toEqual(RED)
  expect(pixel(px, SIZE, 66, 3)).toEqual(BLUE)
  expect(pixel(px, SIZE, 67, 3)).toEqual(BG)
  expect(pixel(px, SIZE, 126, 64)).toEqual(BG)
  expect(pixel(px, SIZE, 63, 63)).toEqual(BG)
  // The tiles moved by one pixel: what was at (67, 2) is now at (66, 2).
  tiling.tilePosition.set(1, 0)
  px = renderAndReadback()
  expect(pixel(px, SIZE, 66, 2)).toEqual(GREEN)
  expect(pixel(px, SIZE, 67, 2)).toEqual(RED)

  // A mesh quad of the texture over the bottom left, tinted cyan.
  const geometry = new MeshGeometry({
    positions: new Float32Array([0, 64, 64, 64, 64, 128, 0, 128]),
    uvs: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
  })
  const mesh = new Mesh({ geometry, texture, tint: 0x00FFFF })
  app.stage.addChild(mesh)
  px = renderAndReadback()
  // Tint cyan over red is black (0, 0, 0); over green and blue, the channel kept; the transparent texel shows the background.
  // (The texture is sampled bilinearly and no pixel center lands on a texel's, 16 and 48
  // pixels into the quad: the nearest pixel is each texel within a few units.)
  expectNear(pixel(px, SIZE, 15, 79), rgba(0, 0, 0), 8)
  expectNear(pixel(px, SIZE, 47, 79), GREEN, 8)
  expectNear(pixel(px, SIZE, 15, 111), BLUE, 8)
  expectNear(pixel(px, SIZE, 47, 111), BG, 8)
})

test('BlurFilter softens an edge and ColorMatrixFilter recolors: filters render through their render textures', async () => {
  const { app, renderAndReadback } = await headless()
  const red = new Graphics().rect(32, 32, 64, 64).fill(0xFF0000)
  app.stage.addChild(red)
  const sharp = renderAndReadback()
  expect(pixel(sharp, SIZE, 30, 64)).toEqual(BG)
  expect(pixel(sharp, SIZE, 33, 64)).toEqual(RED)

  // Blurred: the center stays red, the edge is soft on both sides.
  red.filters = [
    new BlurFilter({ strength: 8, quality: 3 }),
  ]
  const blurred = renderAndReadback()
  const center = pixel(blurred, SIZE, 64, 64)
  expect(center.r).toBeGreaterThan(240)
  expect(center.g).toBeLessThan(10)
  const outside = pixel(blurred, SIZE, 27, 64)
  expect(outside.r).toBeGreaterThan(BG.r + 8)
  expect(outside.b).toBeLessThan(BG.b - 8)
  const inside = pixel(blurred, SIZE, 34, 64)
  expect(inside.g).toBeGreaterThan(8)
  expect(pixel(blurred, SIZE, 2, 2)).toEqual(BG)

  // The color matrix swaps red and blue: the rect is blue, exactly, and the
  // background (outside the rect, transparent in the filter's input) is untouched.
  const swap = new ColorMatrixFilter()
  swap.matrix = [
    0,
    0,
    1,
    0,
    0,
    0,
    1,
    0,
    0,
    0,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    0,
  ]
  red.filters = [swap]
  const recolored = renderAndReadback()
  expect(near(pixel(recolored, SIZE, 64, 64), BLUE, 1)).toBe(true)
  expect(near(pixel(recolored, SIZE, 2, 2), BG, 1)).toBe(true)
})

test('a Graphics mask (stencil) and a sprite mask (alpha) show a container only through the mask', async () => {
  const { app, renderAndReadback } = await headless()
  const stripes = new Graphics()
  for (let y = 0, i = 0; y < SIZE; y += 16, i++) {
    stripes.rect(0, y, SIZE, 16).fill(i % 2 === 0
      ? 0xF8F8F8
      : 0x101010)
  }
  const circle = new Graphics().circle(64, 64, 48).fill(0xFFFFFF)
  stripes.mask = circle
  app.stage.addChild(stripes, circle)
  const px = renderAndReadback()
  expect(pixel(px, SIZE, 64, 64)).toEqual(rgba(0xF8, 0xF8, 0xF8))
  expect(pixel(px, SIZE, 24, 64)).toEqual(rgba(0xF8, 0xF8, 0xF8))
  expect(pixel(px, SIZE, 64, 90)).toEqual(rgba(0x10, 0x10, 0x10))
  expect(pixel(px, SIZE, 8, 64)).toEqual(BG) // 56 from the center: outside the circle
  expect(pixel(px, SIZE, 64, 8)).toEqual(BG)
  expect(pixel(px, SIZE, 90, 90)).toEqual(rgba(0x10, 0x10, 0x10))

  // An alpha mask (a `Sprite`'s): the 2 × 2 texture's alpha over a white rect; under its
  // transparent texel the rect is hidden. (A sprite mask reads its red channel by default:
  // `setMask` names the alpha one.)
  const white = new Graphics().rect(0, 0, SIZE, SIZE).fill(0xFFFFFF)
  const mask = new Sprite(await quadTexture())
  mask.scale.set(64)
  white.setMask({ mask, channel: 'alpha' })
  app.stage.removeChildren()
  app.stage.addChild(white, mask)
  const masked = renderAndReadback()
  expect(pixel(masked, SIZE, 20, 20)).toEqual(rgba(255, 255, 255))
  expect(pixel(masked, SIZE, 100, 20)).toEqual(rgba(255, 255, 255))
  expect(pixel(masked, SIZE, 20, 100)).toEqual(rgba(255, 255, 255))
  expect(pixel(masked, SIZE, 100, 100)).toEqual(BG)
})

test('blend modes: normal, add, multiply and screen blend two rects where they overlap', async () => {
  const { app, renderAndReadback } = await headless()
  const base = new Graphics().rect(16, 16, 48, 48).fill(0xC86400)
  const top = new Graphics().rect(40, 40, 48, 48).fill(0x64C800)
  app.stage.addChild(base, top)
  // Where the top rect is alone it blends with the background (16, 153, 187); in the overlap with the base (200, 100, 0).
  const blend = (mode: 'normal' | 'add' | 'multiply' | 'screen', alone: Rgba, overlap: Rgba, tolerance = 1) => {
    top.blendMode = mode
    const px = renderAndReadback()
    expect(pixel(px, SIZE, 20, 20)).toEqual(rgba(200, 100, 0))
    expect(near(pixel(px, SIZE, 84, 84), alone, tolerance)).toBe(true)
    return pixel(px, SIZE, 52, 52)
  }
  expect(near(blend('normal', rgba(100, 200, 0), rgba(100, 200, 0)), rgba(100, 200, 0), 1)).toBe(true)
  expect(near(blend('add', rgba(116, 255, 187), rgba(255, 255, 0)), rgba(255, 255, 0), 1)).toBe(true)
  expect(near(blend('multiply', rgba(6, 120, 0), rgba(78, 78, 0), 2), rgba(78, 78, 0), 2)).toBe(true)
  expect(near(blend('screen', rgba(110, 233, 187), rgba(222, 222, 0), 2), rgba(222, 222, 0), 2)).toBe(true)
})

test('a RenderGroup renders its children with the group\'s transform and alpha, one inside another', async () => {
  const { app, renderAndReadback } = await headless()
  const group = new Container({ isRenderGroup: true })
  group.position.set(16, 16)
  group.alpha = 0.5
  const red = new Graphics().rect(0, 0, 48, 48).fill(0xFF0000)
  const inner = new Container({ isRenderGroup: true })
  inner.position.set(16, 16)
  const green = new Graphics().rect(0, 0, 16, 16).fill(0x00FF00)
  inner.addChild(green)
  group.addChild(red, inner)
  app.stage.addChild(group)
  expect(group.isRenderGroup).toBe(true)
  const px = renderAndReadback()
  // The red at half over the background, where the group puts it (16 + 4, 16 + 4).
  expectNear(pixel(px, SIZE, 20, 20), rgba(136, 77, 94), 2)
  expect(pixel(px, SIZE, 14, 14)).toEqual(BG)
  expect(pixel(px, SIZE, 66, 66)).toEqual(BG)
  // The inner group's green at (32, 32), at half over the half red.
  expectNear(pixel(px, SIZE, 40, 40), rgba(68, 166, 47), 2)
  expectNear(pixel(px, SIZE, 30, 40), rgba(136, 77, 94), 2)
})

test('Text in Latin and CJK with a stroke and a FillGradient, word-wrapped, and a BitmapFont installed at run time with a BitmapText', async () => {
  const { app, renderAndReadback } = await headless()
  const title = new Text({
    text: '你好 PixiJS',
    style: {
      fontFamily: 'Arial',
      fontSize: 20,
      fontWeight: 'bold',
      lineHeight: 26,
      fill: 0xFFFFFF,
      stroke: { color: 0x402020, width: 4 },
    },
  })
  title.position.set(4, 4)
  const gradient = new Text({
    text: 'Gradient wraps',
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
  gradient.position.set(4, 70)
  expect(gradient.width).toBeGreaterThan(40)
  BitmapFont.install({
    name: 'HeadlessBitmap',
    style: { fontFamily: 'Arial', fontSize: 16, fill: 0xFFFFFF },
    chars: [
      ['a', 'z'],
      ['A', 'Z'],
      ['0', '9'],
      ' ',
    ],
  })
  const bitmap = new BitmapText({
    text: 'Bitmap 123',
    style: { fontFamily: 'HeadlessBitmap', fontSize: 16, fill: 0x00FFFF },
  })
  bitmap.position.set(4, 108)
  app.stage.addChild(title, gradient, bitmap)
  const px = renderAndReadback()

  // The title: white glyph interiors, the dark stroke around them, the CJK ones included (the first two glyphs).
  const isWhite = (p: Rgba) => p.r >= 200 && p.g >= 200 && p.b >= 200
  const isStroke = (p: Rgba) => Math.abs(p.r - 0x40) <= 30 && Math.abs(p.g - 0x20) <= 30 && Math.abs(p.b - 0x20) <= 30
  /** How many pixels of a box of the screen (x0..x1, y0..y1) pass `is`. */
  function countIn(pixels: Uint8Array, box: Box, is: (p: Rgba) => boolean): number {
    let n = 0
    for (let y = box.y0; y < box.y1; y++) {
      for (let x = box.x0; x < box.x1; x++) {
        if (is(pixel(pixels, SIZE, x, y)))
          n++
      }
    }
    return n
  }
  const titleRows: Box = { x0: 0, y0: 4, x1: 128, y1: 66 }
  const cjkBox = { x0: 0, y0: 4, x1: 44, y1: 66 }
  expect(countIn(px, titleRows, isWhite)).toBeGreaterThan(150)
  expect(countIn(px, titleRows, isStroke)).toBeGreaterThan(80)
  expect(countIn(px, cjkBox, isWhite)).toBeGreaterThan(20)
  expect(countIn(px, cjkBox, isStroke)).toBeGreaterThan(10)

  // The gradient text: two wrapped lines of ink, yellow at the left of the widest, magenta at its right, and no yellow at the right.
  const isYellow = (p: Rgba) => isInk(p) && p.r >= 150 && p.g >= p.b + 40
  const isMagenta = (p: Rgba) => isInk(p) && p.r >= 150 && p.b >= p.g + 40
  const gradientBox: Box = {
    x0: 0,
    y0: 70,
    x1: 4 + Math.ceil(gradient.width),
    y1: 106,
  }
  const lines = (() => {
    const rows: boolean[] = []
    for (let y = gradientBox.y0; y < gradientBox.y1; y++)
      rows.push(Array.from({ length: gradientBox.x1 - gradientBox.x0 }, (_, i) => pixel(px, SIZE, gradientBox.x0 + i, y)).some(isInk))
    let bands = 0
    let inBand = false
    for (const ink of rows) {
      if (ink && !inBand)
        bands++
      inBand = ink
    }
    return bands
  })()
  expect(lines).toBe(2)
  const textWidth = Math.ceil(gradient.width)
  const leftBox: Box = { ...gradientBox, x1: gradientBox.x0 + Math.floor(Math.min(30, textWidth / 3)) }
  const rightBox: Box = { ...gradientBox, x0: gradientBox.x0 + Math.floor(Math.max(textWidth - 30, textWidth * 2 / 3)) }
  expect(countIn(px, leftBox, isYellow)).toBeGreaterThan(10)
  expect(countIn(px, rightBox, isMagenta)).toBeGreaterThan(10)
  expect(countIn(px, rightBox, isYellow)).toBe(0)
  expect(countIn(px, leftBox, isMagenta)).toBe(0)

  // The BitmapText: the font's glyphs, baked through the canvas, tinted cyan.
  const isCyan = (p: Rgba) => p.g >= 200 && p.b >= 200 && p.r <= 100
  expect(countIn(px, { x0: 0, y0: 108, x1: 128, y1: 128 }, isCyan)).toBeGreaterThan(50)
  expect(countIn(px, titleRows, isCyan)).toBe(0)
})

test('resize() on a headless surface: the next frame is of the new size, at the new resolution, without rebuilding the app', async () => {
  const { app, surface, canvas, renderAndReadback, resize } = await headless()
  const corner = new Graphics().rect(0, 0, 32, 32).fill(0xFF0000)
  const center = new Graphics().circle(0, 0, 16).fill(0x00FF00)
  center.position.set(64, 64)
  app.stage.addChild(corner, center)
  const first = renderAndReadback()
  expect(first.length).toBe(SIZE * SIZE * 4)
  expect(pixel(first, SIZE, 10, 10)).toEqual(RED)
  expect(pixel(first, SIZE, 64, 64)).toEqual(GREEN)
  expect(pixel(first, SIZE, 100, 100)).toEqual(BG)

  // 100 × 75: a width whose row, 400 bytes, is not a multiple of the copy's
  // 256-byte alignment; the readback strips the padding.
  resize(100, 75)
  center.position.set(50, 37)
  const small = renderAndReadback()
  expect(small.length).toBe(100 * 75 * 4)
  expect(surface.width).toBe(100)
  expect(surface.height).toBe(75)
  expect(surface.scale).toBe(1)
  expect(surface.presentedWidth).toBe(100)
  expect(surface.presentedHeight).toBe(75)
  expect(app.renderer.width).toBe(100)
  expect(app.renderer.height).toBe(75)
  expect(app.screen.width).toBe(100)
  expect(app.screen.height).toBe(75)
  expect(pixel(small, 100, 10, 10)).toEqual(RED)
  expect(pixel(small, 100, 50, 37)).toEqual(GREEN)
  expect(pixel(small, 100, 99, 74)).toEqual(BG)
  expect(pixel(small, 100, 0, 74)).toEqual(BG)

  // The same app at 2 pixels a point: the surface is 200 × 150.
  resize(100, 75, 2)
  expect(canvas.resolution).toBe(2)
  const at2x = renderAndReadback()
  expect(at2x.length).toBe(200 * 150 * 4)
  expect(surface.width).toBe(200)
  expect(surface.height).toBe(150)
  expect(app.renderer.width).toBe(100)
  expect(app.renderer.resolution).toBe(2)
  expect(pixel(at2x, 200, 20, 20)).toEqual(RED)
  expect(pixel(at2x, 200, 100, 74)).toEqual(GREEN)
  expect(pixel(at2x, 200, 199, 149)).toEqual(BG)

  // Back to 128 × 128 at 1: the renderer is the same one.
  const renderer = app.renderer
  resize(128, 128, 1)
  center.position.set(64, 64)
  const back = renderAndReadback()
  expect(app.renderer).toBe(renderer)
  expect(back.length).toBe(SIZE * SIZE * 4)
  expect(pixel(back, SIZE, 64, 64)).toEqual(GREEN)
  expect(pixel(back, SIZE, 10, 10)).toEqual(RED)
  expect(app.renderer.width).toBe(128)
  expect(app.renderer.resolution).toBe(1)
})

test('the readback is straight RGBA by default, and the premultiplied buffer with unpremultiply false', async () => {
  const { app, surface, device, renderAndReadback } = await headless({ background: 0x000000, backgroundAlpha: 0 })
  expect(surface.format).toBe('Rgba8Unorm')
  app.stage.addChild(new Graphics().rect(0, 0, SIZE, SIZE).fill({ color: 0xFF0000, alpha: 0.5 }))
  const straight = renderAndReadback()
  const raw = renderAndReadback(false)
  // What the GPU holds: red at half, premultiplied, over a transparent clear.
  expect(near(pixel(raw, SIZE, 64, 64), rgba(128, 0, 0, 128), 1)).toBe(true)
  // Straight: the color back, the alpha kept.
  expect(near(pixel(straight, SIZE, 64, 64), rgba(255, 0, 0, 128), 1)).toBe(true)
  expect(near(pixel(device.readbackRgba(), SIZE, 64, 64), pixel(straight, SIZE, 64, 64), 1)).toBe(true)
  expect(near(pixel(device.readbackRgba(false), SIZE, 64, 64), pixel(raw, SIZE, 64, 64), 1)).toBe(true)
  expect(pixel(straight, SIZE, 2, 2)).toEqual(pixel(straight, SIZE, 126, 126))
})

test('a destroyed device is not handed out again: a renderer that hears the device is lost is not restored into it in a loop', async () => {
  // A second renderer asks `navigator.gpu` for a device: it gets a proxy of its own over the same
  // host, as in a browser. Destroying the first application destroys its device (`pixi.js` destroys
  // a device it asked for); the adapter then refuses a new one at once instead of handing the
  // destroyed one back in a restore loop, and the second renderer's own device stays usable.
  const { app, destroy } = await createHeadlessPixiApp<Application>()
  const other = await autoDetectRenderer({ preference: 'webgpu', width: 16, height: 16 }) as WebGPURenderer
  const device = (app.renderer as WebGPURenderer).gpu.device
  const otherDevice = other.gpu.device
  expect(otherDevice).not.toBe(device)
  destroy()
  await expect(device.lost).resolves.toMatchObject({ reason: 'destroyed' })
  const started = Date.now()
  await new Promise(resolve => setTimeout(resolve, 0))
  expect(Date.now() - started).toBeLessThan(1000)
  await expect(other.gpu.adapter.requestDevice()).rejects.toThrow(/destroyed/u)
  expect(other.gpu.device).toBe(otherDevice)
  other.destroy()
})

test('Texture.from takes a VirtualCanvas as CanvasSource, and extract reads WebGPU canvases back', async () => {
  const { app, renderAndReadback } = await headless()
  const canvas = DOMAdapter.get().createCanvas(32, 32) as unknown as VirtualCanvas
  const context = canvas.getContext('2d')!
  context.fillStyle = '#ff0000'
  context.fillRect(0, 0, 16, 16)
  const texture = Texture.from(canvas as unknown as Parameters<typeof Texture.from>[0])
  expect(texture.source instanceof CanvasSource).toBe(true)
  const sprite = new Sprite(texture)
  sprite.width = 64
  sprite.height = 64
  app.stage.addChild(sprite)
  const px = renderAndReadback()
  expect(pixel(px, SIZE, 8, 8)).toEqual(RED)
  expect(pixel(px, SIZE, 40, 8)).toEqual(BG)
  expect(pixel(px, SIZE, 8, 40)).toEqual(BG)

  const renderer = app.renderer as unknown as WebGPURenderer
  const source = new Graphics().rect(0, 0, 16, 16).fill(0x00FF00)
  const { pixels, width, height } = renderer.extract.pixels(source)
  expect([width, height]).toEqual([16, 16])
  expect(pixel(pixels as unknown as Uint8Array, width, 8, 8)).toEqual(GREEN)

  // The extracted canvas is WebGPU-backed: drawing it into a 2D canvas reads it back.
  const extracted = renderer.extract.canvas(source) as unknown as VirtualCanvas
  expect([extracted.width, extracted.height]).toEqual([16, 16])
  const twoD = DOMAdapter.get().createCanvas(16, 16) as unknown as VirtualCanvas
  const twoDContext = twoD.getContext('2d')!
  twoDContext.drawImage(extracted, 0, 0)
  const image = twoDContext.getImageData(0, 0, 16, 16)
  expect(pixel(image.data as unknown as Uint8Array, 16, 8, 8)).toEqual(GREEN)

  // `extract.image` decodes the PNG data URL synchronously for a data URL (its size is known at once).
  const extractedImage = await renderer.extract.image(source) as unknown as { width: number, height: number }
  expect([extractedImage.width, extractedImage.height]).toEqual([16, 16])
  const extractedTexture = renderer.extract.texture(source)
  expect([extractedTexture.width, extractedTexture.height]).toEqual([16, 16])
})

test('Graphics.svg parses SVG markup and Text with a FillPattern paints the pattern', async () => {
  const { app, renderAndReadback } = await headless()
  const svg = new Graphics().svg('<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16"><rect width="16" height="16" fill="#00ff00"/></svg>')
  expect(svg.context.instructions.length).toBeGreaterThan(0)
  app.stage.addChild(svg)
  expect(pixel(renderAndReadback(), SIZE, 8, 8)).toEqual(GREEN)

  const pattern = new FillPattern(await quadTexture(), 'repeat')
  const text = new Text({
    text: 'MMMM',
    style: {
      fontFamily: 'Arial',
      fontSize: 40,
      fontWeight: 'bold',
      fill: pattern,
    },
  })
  expect(text.width).toBeGreaterThan(20)
  app.stage.removeChildren()
  app.stage.addChild(text)
  const px = renderAndReadback()
  let red = 0
  let green = 0
  let blue = 0
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const p = pixel(px, SIZE, x, y)
      if (p.r > 150 && p.g < 120 && p.b < 120)
        red++
      else if (p.g > 150 && p.r < 120 && p.b < 120)
        green++
      else if (p.b > 150 && p.r < 120 && p.g < 120)
        blue++
    }
  }
  expect(red).toBeGreaterThan(5)
  expect(green).toBeGreaterThan(5)
  expect(blue).toBeGreaterThan(5)
})

test('an unbound DOMAdapter canvas makes a WebGPU context, takes another device, and resizes its own texture', async () => {
  const { app } = await headless()
  const canvas = DOMAdapter.get().createCanvas(16, 16) as unknown as VirtualCanvas
  const context = canvas.getContext('webgpu')!
  expect(context).toBeTruthy()
  expect(canvas.getContext('2d')).toBeNull()
  const device = (app.renderer as WebGPURenderer).gpu.device
  context.configure({ device, format: 'bgra8unorm', usage: 0x11 })
  const texture = context.getCurrentTexture()
  expect([texture.width, texture.height, texture.format]).toEqual([16, 16, 'bgra8unorm'])
  canvas.width = 32
  canvas.height = 8
  const resized = context.getCurrentTexture()
  expect([resized.width, resized.height]).toEqual([32, 8])
})

test('Text with style.trim and a radial FillGradient renders on the GPU, as does a radially filled Graphics', async () => {
  const { app, renderAndReadback } = await headless()
  const textGradient = new FillGradient({
    type: 'radial',
    center: { x: 0.5, y: 0.5 },
    innerRadius: 0,
    outerRadius: 0.5,
    colorStops: [
      { offset: 0, color: 0xFFFF00 },
      { offset: 1, color: 0xFF0000 },
    ],
    textureSpace: 'local',
  })
  const text = new Text({
    text: 'Trim',
    style: {
      fontFamily: 'Arial',
      fontSize: 40,
      fontWeight: 'bold',
      fill: textGradient,
      trim: true,
    },
  })
  text.position.set(16, 12)
  const shapeGradient = new FillGradient({
    type: 'radial',
    center: { x: 0.5, y: 0.5 },
    innerRadius: 0,
    outerRadius: 0.5,
    colorStops: [
      { offset: 0, color: 0x00FF00 },
      { offset: 1, color: 0x0000FF },
    ],
    textureSpace: 'local',
  })
  const circle = new Graphics().circle(96, 96, 28).fill(shapeGradient)
  app.stage.addChild(text, circle)
  const px = renderAndReadback()

  // The trimmed text's ink is inside its box, with the radial gradient from yellow to red on it.
  let textInk = 0
  let warm = 0
  for (let y = 10; y < 76; y++) {
    for (let x = 14; x < 114; x++) {
      const p = pixel(px, SIZE, x, y)
      if (isInk(p)) {
        textInk++
        if (p.r > 180 && p.g > 10 && p.b < 120)
          warm++
      }
    }
  }
  expect(textInk).toBeGreaterThan(100)
  expect(warm).toBeGreaterThan(60)
  // Nothing of the text leaks to the right of its box, or above it.
  expect(pixel(px, SIZE, 4, 4)).toEqual(BG)
  expect(pixel(px, SIZE, 126, 4)).toEqual(BG)

  // The Graphics circle: green at the center, blue toward its edge, the background outside.
  const center = pixel(px, SIZE, 96, 96)
  expect(center.g).toBeGreaterThan(150)
  expect(center.b).toBeLessThan(100)
  const edge = pixel(px, SIZE, 96 + 22, 96)
  expect(edge.b).toBeGreaterThan(120)
  expect(pixel(px, SIZE, 124, 124)).toEqual(BG)
})
