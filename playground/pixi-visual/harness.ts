// The engine side of the PixiJS visual regression runner: upstream's
// `tests/visual/visuals.test.ts` and `tester.ts` (pixijs/pixijs v8.24.0),
// run on a headless surface. `scripts/pixi-visual/run.mjs` fetches the
// upstream scenes, rewrites their imports to the `pixi.js` package, and
// generates a test entry that hands them here, with the assets (as `data:`
// URLs: the headless test host has no network stack, so upstream's local
// `http://127.0.0.1:8080` server is answered from memory) and the reference
// snapshots (`<id>-webgpu.png`, as base64).
//
// Each scene is a test, named as upstream's: the scene renders into a
// headless surface (upstream extracts the stage to a canvas; here the stage
// is the application's, read back from the surface) and its pixels are
// compared to the snapshot with `pixelmatch` 5's algorithm at upstream's
// `threshold: 0.2`, passing while at most `pixelMatch` (100) differ. A
// failing test's error carries a `PIXI_VISUAL` line with the result as JSON
// (the rendered frame as a base64 PNG for a mismatch), which the runner
// reads back from `nsh test --reporter json`.

import type { HeadlessPixiApp } from 'nsh-pixijs'
import type { Application, Container as PixiContainer, Renderer } from 'pixi.js'
import type { TestScene } from './types'
// eslint-disable-next-line unicorn/prefer-node-protocol -- NSH's test typings declare the module as 'zlib'
import { deflateSync, inflateSync } from 'zlib'
import { createHeadlessPixiApp, ensurePixiRuntime, registerPixi } from 'nsh-pixijs'
import { beforeAll, test } from 'nsh/test'
import * as PIXI from 'pixi.js'
import 'pixi.js/unsafe-eval'

registerPixi(PIXI)

const { Assets, Container, DOMAdapter, Graphics, TexturePool } = PIXI

/** A scene to run: its id (upstream's rule), its category (its directory under `scenes/`), its path there, and the scene. */
export interface VisualScene {
  id: string
  category: string
  path: string
  scene: TestScene
}

export interface VisualRunInput {
  scenes: VisualScene[]
  /** The assets by their path under the server's `tests/` (`visual/assets/bunny.png`, `utils/assets/textures/bunny.png`): `data:` URLs. */
  assets: Record<string, string>
  /** The reference snapshots (`<id>-webgpu.png`) by scene id: base64 PNGs. */
  snapshots: Record<string, string>
}

/** What a failing scene's error carries, after `PIXI_VISUAL`: the runner reads it. */
export interface VisualResult {
  id: string
  /** `mismatch`: more pixels differ than allowed; `error`: the scene threw, or nothing rendered. */
  kind: 'mismatch' | 'error'
  /** The pixels that differ, for a mismatch. */
  match?: number
  /** The pixels that may differ (`pixelMatch`, 100). */
  limit?: number
  /** The rendered frame as a base64 PNG. */
  actual?: string
  /** What threw. */
  error?: string
}

export const RESULT_MARK = 'PIXI_VISUAL'

/** Upstream's `rendererOptions` and `pixelMatch` default (`tester.ts`, `visuals.test.ts`). */
const RENDERER_OPTIONS = { width: 128, height: 128, backgroundColor: 0x1099BB }
const PIXEL_MATCH = 100
const THRESHOLD = 0.2
/** Upstream's local asset server (`tests/utils/basePath.ts`, `visuals.test.ts`): answered from memory here. */
const SERVER = 'http://127.0.0.1:8080/tests/'

class VisualFailure extends Error {
  constructor(readonly result: VisualResult) {
    super(`${RESULT_MARK} ${JSON.stringify(result)}`)
    this.name = 'VisualFailure'
  }
}

/**
 * Prepares the engine for the scenes' modules: what `PixiView`'s
 * initialization does (`ensurePixiRuntime`: the `document`, `navigator`
 * and WebGPU globals the scenes may read as they are imported, as a browser
 * has them), then the asset serving. Await it before importing the scenes.
 */
export async function prepareVisualRuntime(assets: Record<string, string>): Promise<void> {
  await ensurePixiRuntime()
  serveAssetsFrom(assets)
}

/**
 * Declares a test per scene, named as upstream's. `prepareVisualRuntime`
 * is run again before the first, for an entry that did not await it.
 */
export function runVisualScenes(input: VisualRunInput): void {
  beforeAll(() => prepareVisualRuntime(input.assets))

  for (const entry of input.scenes) {
    const { id, scene } = entry
    test(`[webgpu-${id}.png] - "${scene.it}" (${entry.path})`, async () => {
      if (scene.skip)
        return
      await runScene(entry, input)
    }, 120_000)
  }
}

/**
 * As upstream's `renderTest` for the `webgpu` renderer: the scene over the
 * background in a fresh renderer of the scene's options, read back and
 * compared to the snapshot.
 */
async function runScene(entry: VisualScene, input: VisualRunInput): Promise<void> {
  const { id, scene } = entry
  TexturePool.clear()
  // Reset assets each time, as upstream does, with the asset server as the base of relative names.
  Assets.reset()

  const options = scene.options ?? {}
  const width = options.width ?? RENDERER_OPTIONS.width
  const height = options.height ?? RENDERER_OPTIONS.height
  const resolution = options.resolution ?? 1
  const limit = scene.pixelMatch ?? PIXEL_MATCH

  let headless: HeadlessPixiApp<Application> | undefined
  try {
    headless = await createHeadlessPixiApp<Application>({
      ...RENDERER_OPTIONS,
      ...options,
      width,
      height,
    })
    // After the app published its device as `navigator.gpu`: PixiJS's format
    // detection (compressed textures, video) asks the adapter for its features
    // while `Assets.init` runs, and caches the answer for the whole run.
    await Assets.init({ basePath: `${SERVER}visual/assets/` })
    const renderer = headless.app.renderer as unknown as Renderer
    const stage = new Container()
    const sceneContainer = new Container()
    const background = new Graphics().rect(0, 0, width, height)
    stage.addChild(background, sceneContainer)
    background.fill(renderer.background.color)
    await scene.create(sceneContainer, renderer)
    await waitForPendingHTMLText(stage, renderer)
    headless.app.stage.addChild(stage)
    // A scene may change the renderer's resolution or screen, as upstream's
    // extract then renders with it: the surface follows.
    if (renderer.resolution !== resolution || renderer.width !== width || renderer.height !== height)
      headless.resize(renderer.width, renderer.height, renderer.resolution)
    const frameWidth = Math.round(renderer.width * renderer.resolution)
    const frameHeight = Math.round(renderer.height * renderer.resolution)

    const actual = headless.renderAndReadback()
    if (actual.length !== frameWidth * frameHeight * 4) {
      throw new Error(`the frame is ${actual.length / 4} pixels, not ${frameWidth} × ${frameHeight}`)
    }
    const reference = input.snapshots[id]
    if (reference === undefined)
      throw new Error(`no snapshot ${id}-webgpu.png to compare with`)
    const expected = decodePng(base64ToBytes(reference))
    if (expected.width !== frameWidth || expected.height !== frameHeight) {
      throw new Error(`the snapshot is ${expected.width} × ${expected.height} pixels, the scene renders ${frameWidth} × ${frameHeight}`)
    }
    const match = await pixelmatch(expected.data, actual, frameWidth, frameHeight, THRESHOLD)
    if (match > limit) {
      throw new VisualFailure({
        id,
        kind: 'mismatch',
        match,
        limit,
        actual: bytesToBase64(encodePng(frameWidth, frameHeight, actual)),
      })
    }
  }
  catch (error) {
    if (error instanceof VisualFailure)
      throw error
    throw new VisualFailure({
      id,
      kind: 'error',
      error: describe(error),
    })
  }
  finally {
    headless?.destroy()
  }
}

/** Upstream's `waitForPendingHTMLText`: every HTMLText's in-flight texture, awaited. */
async function waitForPendingHTMLText(container: PixiContainer, renderer: Renderer): Promise<void> {
  const promises: Promise<unknown>[] = []
  const visit = (c: PixiContainer): void => {
    if (c.renderPipeId === 'htmlText') {
      const gpuData = (c as unknown as { _gpuData: Record<number, { texturePromise?: Promise<unknown> }> })._gpuData[renderer.uid]
      if (gpuData?.texturePromise)
        promises.push(gpuData.texturePromise.catch(() => undefined))
    }
    c.children.forEach(visit)
  }
  visit(container)
  await Promise.all(promises)
}

/** What threw, as the engine says it: its name and message, and the first frames of its stack. */
function describe(error: unknown): string {
  const text = error instanceof Error
    ? `${error.name}: ${error.message}`
    : String(error)
  const stack = error instanceof Error && typeof error.stack === 'string'
    ? error.stack.split('\n').slice(1, 8).join('\n')
    : ''
  return stack
    ? `${text}\n${stack}`
    : text
}

// --- Assets --------------------------------------------------------------------------------------

/** The asset under upstream's server that `url` names, if any: its key in the asset map. */
function assetKey(url: string): string | undefined {
  if (!url.startsWith(SERVER))
    return undefined

  return url.slice(SERVER.length).split(/[?#]/, 1)[0]
}

/**
 * Serves the assets from memory, as upstream's local server would: a
 * `fetch` of a URL under the server answers the asset's `data:` URL (which
 * NSH's `fetch` reads locally), both PixiJS's (through `DOMAdapter.fetch`)
 * and the font loader's (`FontFace` fetches a URL itself through the
 * global). Anything else goes to the real `fetch`.
 */
function serveAssetsFrom(assets: Record<string, string>): void {
  const dataUrl = (url: string): string | undefined => {
    const key = assetKey(url)

    return key === undefined
      ? undefined
      : assets[key]
  }
  // The adapter's fetch: every image, JSON and text PixiJS loads.
  const adapter = DOMAdapter.get()
  const adapterFetch = adapter.fetch
  DOMAdapter.set({
    ...adapter,
    fetch: (url, options) => {
      const data = dataUrl(typeof url === 'string'
        ? url
        : String(url))

      return data === undefined
        ? adapterFetch(url, options)
        : fetch(data, options)
    },
  })
  // The global's: the fonts `FontFace` fetches by URL.
  const nativeFetch = globalThis.fetch
  const overridden: typeof fetch = (input, init) => {
    const url = typeof input === 'string'
      ? input
      : input instanceof URL
        ? input.href
        : input.url
    const data = dataUrl(url)

    return data === undefined
      ? nativeFetch(input, init)
      : nativeFetch(data, init)
  }
  globalThis.fetch = overridden
}

// --- PNG -----------------------------------------------------------------------------------------

/** A decoded PNG: 8-bit RGB or RGBA, non-interlaced, as RGBA rows from the top. */
export interface PngImage {
  readonly width: number
  readonly height: number
  readonly data: Uint8Array
}

/** Decodes a PNG: its chunks, the IDAT stream inflated, each row unfiltered (`pixi-view.test.tsx`'s decoder, in one pass). */
export function decodePng(png: Uint8Array): PngImage {
  const view = new DataView(png.buffer, png.byteOffset, png.byteLength)
  if (png.length < 8 || png[0] !== 137 || png[1] !== 80 || png[2] !== 78 || png[3] !== 71) {
    throw new Error('not a PNG')
  }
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
      const depth = png[at + 16]!
      const colorType = png[at + 17]!
      const interlace = png[at + 20]!
      if (depth !== 8 || interlace !== 0 || (colorType !== 6 && colorType !== 2)) {
        throw new Error(`a PNG in 8-bit RGB or RGBA, non-interlaced, not depth ${depth}, color type ${colorType}, interlace ${interlace}`)
      }
      channels = colorType === 6
        ? 4
        : 3
    }
    else if (type === 'IDAT') {
      idat.push(data)
    }
    at += 12 + length
  }
  if (width === 0 || height === 0 || channels === 0)
    throw new Error('a PNG with an IHDR and its size')
  const raw = inflateSync(concat(idat))
  const stride = width * channels
  if (raw.byteLength !== (stride + 1) * height) {
    throw new Error(`a PNG whose IDAT is ${(stride + 1) * height} bytes, not ${raw.byteLength}`)
  }
  const pixels = new Uint8Array(stride * height)
  const bpp = channels
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)]!
    const row = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1))
    const out = pixels.subarray(y * stride, (y + 1) * stride)
    const above = y > 0
      ? pixels.subarray((y - 1) * stride, y * stride)
      : undefined
    for (let i = 0; i < stride; i++) {
      const a = i >= bpp
        ? out[i - bpp]!
        : 0
      const b = above === undefined
        ? 0
        : above[i]!
      const c = above !== undefined && i >= bpp
        ? above[i - bpp]!
        : 0
      switch (filter) {
        case 0:out[i] = row[i]!
          break
        case 1:out[i] = row[i]! + a
          break
        case 2:out[i] = row[i]! + b
          break
        case 3:out[i] = row[i]! + ((a + b) >> 1)
          break
        case 4: {
          const p = a + b - c
          const pa = Math.abs(p - a)
          const pb = Math.abs(p - b)
          const pc = Math.abs(p - c)
          out[i] = row[i]! + (pa <= pb && pa <= pc
            ? a
            : pb <= pc
              ? b
              : c)
          break
        }
        default:throw new Error(`unknown PNG filter ${filter}`)
      }
    }
  }
  if (channels === 4)
    return { width, height, data: pixels }
  const rgba = new Uint8Array(width * height * 4)
  for (let i = 0, j = 0; i < pixels.length; i += 3, j += 4) {
    rgba[j] = pixels[i]!
    rgba[j + 1] = pixels[i + 1]!
    rgba[j + 2] = pixels[i + 2]!
    rgba[j + 3] = 255
  }
  return { width, height, data: rgba }
}

/** Encodes RGBA rows as a PNG (8-bit RGBA, filter 0 rows, zlib): what a browser's `toDataURL` writes for an opaque or straight-alpha canvas. */
export function encodePng(width: number, height: number, rgba: Uint8Array): Uint8Array {
  if (rgba.length !== width * height * 4)
    throw new Error(`the frame is ${rgba.length} bytes, not ${width} × ${height} × 4`)
  const stride = width * 4
  const raw = new Uint8Array((stride + 1) * height)
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0
    raw.set(rgba.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1)
  }
  const chunk = (type: string, data: Uint8Array): Uint8Array => {
    const out = new Uint8Array(data.length + 12)
    const view = new DataView(out.buffer)
    view.setUint32(0, data.length)
    out.set(type.split('').map(c => c.charCodeAt(0)), 4)
    out.set(data, 8)
    view.setUint32(data.length + 8, crc32(out.subarray(4, data.length + 8)))
    return out
  }
  const ihdr = new Uint8Array(13)
  const header = new DataView(ihdr.buffer)
  header.setUint32(0, width)
  header.setUint32(4, height)
  ihdr[8] = 8
  ihdr[9] = 6
  return concat([
    Uint8Array.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk('IHDR', ihdr),
    chunk('IDAT', deflateSync(raw)),
    chunk('IEND', new Uint8Array(0)),
  ])
}

const CRC_TABLE = (() => {
  const table = new Uint32Array(256)
  for (let n = 0; n < 256; n++) {
    let c = n
    for (let k = 0; k < 8; k++) {
      c = c & 1
        ? 0xEDB88320 ^ (c >>> 1)
        : c >>> 1
    }
    table[n] = c
  }
  return table
})()

function crc32(bytes: Uint8Array): number {
  let c = 0xFFFFFFFF
  for (let i = 0; i < bytes.length; i++)
    c = CRC_TABLE[(c ^ bytes[i]!) & 0xFF]! ^ (c >>> 8)
  return (c ^ 0xFFFFFFFF) >>> 0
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

function base64ToBytes(base64: string): Uint8Array {
  return Uint8Array.from(atob(base64), char => char.charCodeAt(0))
}

function bytesToBase64(bytes: Uint8Array): string {
  let binary = ''
  const chunk = 0x2000
  for (let i = 0; i < bytes.length; i += chunk)
    binary += String.fromCharCode(...bytes.subarray(i, Math.min(i + chunk, bytes.length)))
  return btoa(binary)
}

// --- pixelmatch 5.3.0 ----------------------------------------------------------------------------

/**
 * `pixelmatch` 5.3.0's count of the pixels of two equally sized RGBA images
 * that differ past `threshold` (upstream's `0.2`): the YIQ color distance
 * over `35215 × threshold²`, with anti-aliased edges left out of the count.
 * A row at a time, letting the engine breathe every few: a call into JS has
 * a budget of 2 s here, and a large image with many differences takes longer.
 */
export async function pixelmatch(img1: Uint8Array, img2: Uint8Array, width: number, height: number, threshold: number): Promise<number> {
  const len = width * height
  if (img1.length !== len * 4 || img2.length !== len * 4)
    throw new Error(`images of ${width} × ${height} pixels, not ${img1.length} and ${img2.length} bytes`)
  const a32 = new Uint32Array(img1.buffer, img1.byteOffset, len)
  const b32 = new Uint32Array(img2.buffer, img2.byteOffset, len)
  let identical = true
  for (let i = 0; i < len; i++) {
    if (a32[i] !== b32[i]) {
      identical = false
      break
    }
  }
  if (identical)
    return 0

  // The maximum acceptable squared distance between two colors.
  const maxDelta = 35215 * threshold * threshold
  let diff = 0
  let yielded = Date.now()
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const pos = (y * width + x) * 4
      const delta = colorDelta(img1, img2, pos, pos, false)
      if (Math.abs(delta) > maxDelta) {
        if (!antialiased(img1, x, y, width, height, img2) && !antialiased(img2, x, y, width, height, img1))
          diff++
      }
    }
    if (Date.now() - yielded > 250 && y + 1 < height) {
      await new Promise<void>(resolve => setTimeout(resolve, 0))
      yielded = Date.now()
    }
  }
  return diff
}

/** Whether a pixel is likely part of an anti-aliased edge ("Anti-aliased Pixel and Intensity Slope Detector", V. Vysniauskas, 2009). */
function antialiased(img: Uint8Array, x1: number, y1: number, width: number, height: number, img2: Uint8Array): boolean {
  const x0 = Math.max(x1 - 1, 0)
  const y0 = Math.max(y1 - 1, 0)
  const x2 = Math.min(x1 + 1, width - 1)
  const y2 = Math.min(y1 + 1, height - 1)
  const pos = (y1 * width + x1) * 4
  let zeroes = x1 === x0 || x1 === x2 || y1 === y0 || y1 === y2
    ? 1
    : 0
  let min = 0
  let max = 0
  let minX = 0
  let minY = 0
  let maxX = 0
  let maxY = 0
  for (let x = x0; x <= x2; x++) {
    for (let y = y0; y <= y2; y++) {
      if (x === x1 && y === y1)
        continue
      const delta = colorDelta(img, img, pos, (y * width + x) * 4, true)
      if (delta === 0) {
        zeroes++
        if (zeroes > 2)
          return false
      }
      else if (delta < min) {
        min = delta
        minX = x
        minY = y
      }
      else if (delta > max) {
        max = delta
        maxX = x
        maxY = y
      }
    }
  }
  if (min === 0 || max === 0)
    return false
  return (hasManySiblings(img, minX, minY, width, height) && hasManySiblings(img2, minX, minY, width, height))
    || (hasManySiblings(img, maxX, maxY, width, height) && hasManySiblings(img2, maxX, maxY, width, height))
}

/** Whether a pixel has 3 or more adjacent pixels of the same color. */
function hasManySiblings(img: Uint8Array, x1: number, y1: number, width: number, height: number): boolean {
  const x0 = Math.max(x1 - 1, 0)
  const y0 = Math.max(y1 - 1, 0)
  const x2 = Math.min(x1 + 1, width - 1)
  const y2 = Math.min(y1 + 1, height - 1)
  const pos = (y1 * width + x1) * 4
  let zeroes = x1 === x0 || x1 === x2 || y1 === y0 || y1 === y2
    ? 1
    : 0
  for (let x = x0; x <= x2; x++) {
    for (let y = y0; y <= y2; y++) {
      if (x === x1 && y === y1)
        continue
      const pos2 = (y * width + x) * 4
      if (img[pos] === img[pos2] && img[pos + 1] === img[pos2 + 1] && img[pos + 2] === img[pos2 + 2] && img[pos + 3] === img[pos2 + 3])
        zeroes++
      if (zeroes > 2)
        return true
    }
  }
  return false
}

/** The squared YIQ distance between two pixels (semi-transparent ones blended with white), negative where the second is darker; the brightness difference alone with `yOnly`. */
function colorDelta(img1: Uint8Array, img2: Uint8Array, k: number, m: number, yOnly: boolean): number {
  let r1 = img1[k]!
  let g1 = img1[k + 1]!
  let b1 = img1[k + 2]!
  let a1 = img1[k + 3]!
  let r2 = img2[m]!
  let g2 = img2[m + 1]!
  let b2 = img2[m + 2]!
  let a2 = img2[m + 3]!
  if (a1 === a2 && r1 === r2 && g1 === g2 && b1 === b2)
    return 0
  if (a1 < 255) {
    a1 /= 255
    r1 = blend(r1, a1)
    g1 = blend(g1, a1)
    b1 = blend(b1, a1)
  }
  if (a2 < 255) {
    a2 /= 255
    r2 = blend(r2, a2)
    g2 = blend(g2, a2)
    b2 = blend(b2, a2)
  }
  const y1 = rgb2y(r1, g1, b1)
  const y2 = rgb2y(r2, g2, b2)
  const y = y1 - y2
  if (yOnly)
    return y
  const i = rgb2i(r1, g1, b1) - rgb2i(r2, g2, b2)
  const q = rgb2q(r1, g1, b1) - rgb2q(r2, g2, b2)
  const delta = 0.5053 * y * y + 0.299 * i * i + 0.1957 * q * q
  return y1 > y2
    ? -delta
    : delta
}

function rgb2y(r: number, g: number, b: number): number {
  return r * 0.29889531 + g * 0.58662247 + b * 0.11448223
}

function rgb2i(r: number, g: number, b: number): number {
  return r * 0.59597799 - g * 0.27417610 - b * 0.32180189
}

function rgb2q(r: number, g: number, b: number): number {
  return r * 0.21147017 - g * 0.52261711 + b * 0.31114694
}

/** A semi-transparent color blended with white. */
function blend(c: number, a: number): number {
  return 255 + (c - 255) * a
}
