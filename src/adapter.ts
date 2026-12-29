// The `DOMAdapter` of `pixi.js` on native (`nshPixiAdapter`): the nine calls
// it makes on a browser's DOM, answered by NSH's engine. The canvas it hands
// out is a `VirtualCanvas`: an `EventTarget` (the `EventSystem` listens on
// the renderer's canvas) whose `'webgpu'` context is the surface's back
// buffer, and whose `'2d'` context is the Rust canvas of `canvas2d.ts`
// (`NshCanvasRenderingContext2D` over `NativeCanvas2D`), where `pixi.js`
// draws its text for a texture upload.

import type { FontFaceSet } from './fonts'
import type { GpuCanvasContext, WebGPUDevice } from './gpu/webgpu-proxy'
import { NativeCanvas2D, NativeImageBitmap, PixiSurface, WgpuDevice } from 'nsh-pixijs/native'
import { NshCanvasRenderingContext2D } from './canvas2d'
import { nshFontFaceSet } from './fonts'
import { nshGpuBackend } from './gpu/backend'
import { createWebGPUDevice, GpuError } from './gpu/webgpu-proxy'
import { parseXML } from './xml'

/**
 * The `DOMAdapter` calls `pixi.js` v8 makes, answered on native without
 * importing the package: `nshPixiAdapter` is handed to the app's registered
 * `pixi.js` module by `ensurePixiRuntime` (`bootstrap.ts`).
 */
export interface NshPixiAdapter {
  createCanvas: (width?: number, height?: number) => HTMLCanvasElement
  createImage: () => HTMLImageElement
  getCanvasRenderingContext2D: () => { prototype: NshCanvasRenderingContext2D }
  getWebGLRenderingContext: () => null
  getNavigator: () => { userAgent: string, gpu: GPU | null }
  getBaseUrl: () => string
  getFontFaceSet: () => FontFaceSet | null
  fetch: (url: string | URL | Request, options?: RequestInit) => Promise<Response>
  parseXML: (xml: string) => Document
}

/**
 * A canvas without pixels of its own: what `pixi.js` renders into is the
 * surface's back buffer, through the `'webgpu'` context of the `device` it
 * is made for (the `PixiView`'s; a canvas of `createCanvas` has none, and
 * says so when asked for a context). It is an `EventTarget`, where the
 * bridge of `events.ts` dispatches the pointer events the `EventSystem`
 * listens for, and its box is the size of the surface's view in points
 * (`clientWidth` × `clientHeight`), at `resolution` pixels a point:
 * `getBoundingClientRect()` and the events' client coordinates are in those
 * points, which is the space `pixi.js` maps them to its screen by.
 *
 * Its `'2d'` context (`getContext('2d')`, what `pixi.js` asks of the canvases
 * `CanvasPool` makes for text) is a Rust canvas: drawn into synchronously,
 * and copied to a texture by the device without the pixels crossing JS.
 */
export class VirtualCanvas extends EventTarget implements HTMLCanvasElement {
  /** The pixel size, as a browser's `width` and `height` attributes keep it. */
  private pixelWidth: number
  private pixelHeight: number
  /** Pixels per point: `pixi.js` is initialized with it, and `clientWidth` is `width` by it. */
  resolution: number
  readonly style: CSSStyleDeclaration = {
    width: '',
    height: '',
    cursor: '',
    touchAction: '',
    msTouchAction: '',
    msContentZooming: '',
  }

  readonly isConnected = true
  readonly parentNode = null
  private context: GpuCanvasContext | undefined
  /** The device whose surface the canvas shows, once the `PixiView` made it. */
  private device: import('./gpu/webgpu-proxy').GpuDevice | undefined
  /** The 2D context, once asked for: the same object each time, as a browser's. */
  private twoD: NshCanvasRenderingContext2D | undefined
  /** The headless surface and device an unbound canvas makes for `getContext('webgpu')` (let go when configured with another device). */
  private lazyWebGpu: { surface: PixiSurface, bridge: WgpuDevice, webgpu: WebGPUDevice } | undefined

  constructor(options: { width?: number, height?: number, resolution?: number } | number = {}, height?: number) {
    super()
    if (typeof options === 'number') {
      this.pixelWidth = options
      this.pixelHeight = height ?? 1
      this.resolution = 1
    }
    else {
      this.pixelWidth = options.width ?? 1
      this.pixelHeight = options.height ?? 1
      this.resolution = options.resolution ?? 1
    }
  }

  /** The canvas's width in pixels. */
  get width(): number {
    return this.pixelWidth
  }

  /** Setting the size resets the canvas, as a browser's does: its 2D context is transparent again with the default state and no stack (a pooled canvas carries nothing of its last text over). */
  set width(width: number) {
    this.setSize(width, this.pixelHeight)
  }

  get height(): number {
    return this.pixelHeight
  }

  set height(height: number) {
    this.setSize(this.pixelWidth, height)
  }

  /** The size as a browser keeps the attributes (the DOM's `unsigned long`), the 2D context reset with it. */
  private setSize(width: number, height: number): void {
    this.pixelWidth = unsignedLong(width)
    this.pixelHeight = unsignedLong(height)
    if (this.twoD !== undefined) {
      const [pixelsWidth, pixelsHeight] = pixelSize(this.pixelWidth, this.pixelHeight)
      this.twoD.reset(pixelsWidth, pixelsHeight)
    }
    if (this.lazyWebGpu !== undefined) {
      // The canvas's own headless surface follows its size; a canvas configured
      // with another device draws into that device's surface instead, and its
      // lazily made surface was already let go when it rebound.
      try {
        this.lazyWebGpu.surface.resizeHeadless(Math.max(1, this.pixelWidth), Math.max(1, this.pixelHeight), 1)
      }
      catch {
        // An impossible size is refused here as a 2D canvas refuses to allocate; the last target stays.
      }
    }
  }

  /** The device whose surface the canvas shows (`undefined`: none; the context made so far is forgotten). */
  bindDevice(device: import('./gpu/webgpu-proxy').GpuDevice | undefined): void {
    this.releaseLazyWebGpu()
    this.device = device
    this.context = undefined
  }

  /** The canvas's size in points, as laid out. */
  get clientWidth(): number {
    return this.width / this.resolution
  }

  get clientHeight(): number {
    return this.height / this.resolution
  }

  /** The canvas's box: at the origin, in points (its events' client coordinates are relative to it). */
  getBoundingClientRect(): DOMRect {
    const width = this.clientWidth
    const height = this.clientHeight
    const json = () => ({
      x: 0,
      y: 0,
      width,
      height,
      top: 0,
      right: width,
      bottom: height,
      left: 0,
    })
    return {
      ...json(),
      toJSON: json,
    }
  }

  /** The `'2d'` context of the canvas (the Rust canvas text draws into), the same object each time; `null` once the canvas has a `'webgpu'` one, as a browser's. */
  getContext(contextId: '2d', options?: unknown): NshCanvasRenderingContext2D | null
  /** The `'webgpu'` context of the canvas, the same object each time; `null` once the canvas has a `'2d'` one. */
  getContext(contextId: 'webgpu'): GPUCanvasContext | null
  getContext(contextId: string, options?: unknown): unknown
  getContext(contextId: string, _options?: unknown): unknown {
    // One kind of context a canvas has, as a browser's.
    if (contextId === '2d') {
      if (this.context !== undefined)
        return null
      if (this.twoD === undefined) {
        const [pixelsWidth, pixelsHeight] = pixelSize(this.pixelWidth, this.pixelHeight)
        this.twoD = new NshCanvasRenderingContext2D(this, new NativeCanvas2D(pixelsWidth, pixelsHeight))
      }
      return this.twoD
    }
    if (contextId !== 'webgpu')
      return null
    if (this.twoD !== undefined)
      return null
    if (this.context === undefined) {
      if (this.device === undefined)
        this.context = this.createLazyWebGpuContext()
      else
        this.context = this.device.canvasContext(this)
    }
    return this.context
  }

  /**
   * A `'webgpu'` context for a canvas made without a device (what PixiJS's
   * `extract` and a second renderer ask of `DOMAdapter.createCanvas()`): it
   * gets a headless surface of the canvas's size on the process's headless
   * `wgpu` device. When `configure` later hands it a renderer's device, the
   * context rebinds to that device's surface and this one is let go.
   */
  private createLazyWebGpuContext(): GpuCanvasContext {
    if (this.lazyWebGpu === undefined) {
      const surface = PixiSurface.newHeadless(Math.max(1, this.pixelWidth), Math.max(1, this.pixelHeight), 1)
      try {
        const bridge = new WgpuDevice(surface)
        const webgpu = createWebGPUDevice(bridge, nshGpuBackend, source => imageOfCanvasSource(source), source => canvasOfSource(source))
        this.lazyWebGpu = { surface, bridge, webgpu }
      }
      catch (error) {
        surface.dispose()
        throw error
      }
    }
    const lazy = this.lazyWebGpu
    // Off-screen: the canvas keeps its own texture on whichever device configures it,
    // instead of taking over a surface's swapchain back buffer.
    return lazy.webgpu.device.canvasContext(this, () => this.releaseLazyWebGpu(), false)
  }

  /** Lets go of the headless surface and device a lazy WebGPU context made, once the context is on another device. */
  private releaseLazyWebGpu(): void {
    const lazy = this.lazyWebGpu
    if (lazy === undefined)
      return
    this.lazyWebGpu = undefined
    lazy.webgpu.device.destroy()
    lazy.surface.dispose()
  }

  /**
   * The canvas's pixels as straight RGBA rows from the top: from its Rust 2D
   * canvas, or read back from the WebGPU surface it last presented into.
   * `undefined` before it was asked for a context.
   */
  readPixels(): { data: Uint8Array, width: number, height: number } | undefined {
    if (this.twoD !== undefined) {
      const native = this.twoD.native
      return {
        data: native.rgba(),
        width: native.width,
        height: native.height,
      }
    }
    if (this.context !== undefined) {
      const frame = this.context.readbackPixels(true)
      return cropPixels(frame, this.pixelWidth, this.pixelHeight)
    }
    return undefined
  }

  /** A PNG data URL of the canvas's pixels (`extract.base64`/`log` and `toDataURL`): `data:,` when it has no pixels. */
  toDataURL(): string {
    const pixels = this.readPixels()
    if (pixels === undefined || pixels.width === 0 || pixels.height === 0)
      return 'data:,'
    const bitmap = NativeImageBitmap.fromRgba(pixels.width, pixels.height, pixels.data)
    try {
      return `data:image/png;base64,${base64(bitmap.toPng())}`
    }
    finally {
      bitmap.close()
    }
  }

  /** The 2D context, once the canvas was asked for one (`getContext('2d')`); `undefined` before. */
  get context2d(): NshCanvasRenderingContext2D | undefined {
    return this.twoD
  }

  /** The Rust canvas behind the 2D context, for a texture upload (`WgpuDevice.copyCanvas2dToTexture`); `undefined` until the canvas was asked for the context. */
  get nativeCanvas2D(): NativeCanvas2D | undefined {
    return this.twoD?.native
  }

  setPointerCapture(): void {}
  releasePointerCapture(): void {}
}

/** The first `width × height` pixels of a read-back frame, zero-padded when the frame is smaller. */
function cropPixels(frame: { data: Uint8Array, width: number, height: number }, width: number, height: number): { data: Uint8Array, width: number, height: number } {
  if (frame.width === width && frame.height === height)
    return frame
  const data = new Uint8Array(width * height * 4)
  const copyWidth = Math.min(width, frame.width)
  const copyHeight = Math.min(height, frame.height)
  for (let y = 0; y < copyHeight; y++) {
    const from = y * frame.width * 4
    data.set(frame.data.subarray(from, from + copyWidth * 4), y * width * 4)
  }
  return { data, width, height }
}

/** Base64 of `bytes`, for a `data:` URL. */
function base64(bytes: Uint8Array): string {
  let binary = ''
  const chunk = 0x2000
  for (let i = 0; i < bytes.length; i += chunk)
    binary += String.fromCharCode(...bytes.subarray(i, Math.min(i + chunk, bytes.length)))
  return btoa(binary)
}

/** The native image of a copy source for a lazily made headless device. */
function imageOfCanvasSource(source: unknown): NativeImageBitmap {
  if (source instanceof NativeImageBitmap)
    return source
  if (typeof source === 'object' && source !== null) {
    const native = (source as { native?: unknown }).native
    if (native instanceof NativeImageBitmap)
      return native
    const readPixels = (source as { readPixels?: () => { data: Uint8Array, width: number, height: number } | undefined }).readPixels
    if (typeof readPixels === 'function') {
      const pixels = readPixels.call(source)
      if (pixels !== undefined && pixels.width > 0 && pixels.height > 0)
        return NativeImageBitmap.fromRgba(pixels.width, pixels.height, pixels.data)
    }
    const data = (source as { data?: unknown }).data
    const width = (source as { width?: unknown }).width
    const height = (source as { height?: unknown }).height
    if (data instanceof Uint8ClampedArray && typeof width === 'number' && typeof height === 'number')
      return NativeImageBitmap.fromRgba(width, height, new Uint8Array(data.buffer, data.byteOffset, data.byteLength))
  }
  throw new GpuError(`copyExternalImageToTexture: the source is an ImageBitmap, an ImageData or a canvas, not ${typeof source}`, 'unsupported')
}

/** A canvas whose pixels the host can copy itself: a 2D `VirtualCanvas`; a WebGPU one is read back as an image. */
function canvasOfSource(source: unknown): NativeCanvas2D | undefined {
  if (source instanceof VirtualCanvas)
    return source.nativeCanvas2D
  return undefined
}

/** The DOM's `unsigned long` (a canvas's `width` and `height`): a whole number, modulo 2³², and 0 for what is not finite. */
function unsignedLong(value: number): number {
  return Number(value) >>> 0
}

/**
 * The pixels a canvas of `width` × `height` gets: none past what a browser's
 * canvas has at most (a side of 65535, 2²⁸ pixels), while the canvas keeps
 * the size asked for, as a browser's does when it cannot allocate.
 */
function pixelSize(width: number, height: number): [number, number] {
  return width > 65535 || height > 65535 || width * height > 2 ** 28
    ? [0, 0]
    : [width, height]
}

/** The base URL of the app: where relative asset paths resolve (`Assets`). */
function baseUrl(): string {
  try {
    return new URL('.', import.meta.url).href
  }
  catch {
    return 'file:///'
  }
}

/**
 * The `DOMAdapter` on native, set by `ensurePixiRuntime`: canvases of
 * `VirtualCanvas`, whose 2D context is the Rust canvas (`canvas2d.ts`), an
 * `Image` element over the Rust decoder (`bootstrap.ts`), no WebGL
 * context (there is none), the installed `navigator`, the app's directory
 * as the base URL, the font set of `fonts.ts` (fonts register from their
 * bytes), NSH's `fetch`, and `xml.ts` for `parseXML`.
 */
export const nshPixiAdapter: NshPixiAdapter = {
  createCanvas: (width = 1, height = 1) => new VirtualCanvas({ width, height }),
  // An image element over the Rust decoder (the global `Image` of `bootstrap.ts`): `src` fetches and decodes it, `decode()` awaits it.
  createImage: () => new Image(),
  getCanvasRenderingContext2D: () => NshCanvasRenderingContext2D,
  getWebGLRenderingContext: () => null,
  getNavigator: () => ({ userAgent: navigator.userAgent, gpu: navigator.gpu ?? null }),
  getBaseUrl: baseUrl,
  getFontFaceSet: () => nshFontFaceSet,
  fetch: (url, options) => fetch(url, options),
  // The DOM's `Document` as `pixi.js` reads one: `getElementsByTagName` and `getAttribute`.
  parseXML: (xml: string) => parseXML(xml) as unknown as Document,
}
