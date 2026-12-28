// The `DOMAdapter` of `pixi.js` on native (`nshPixiAdapter`): the nine calls
// it makes on a browser's DOM, answered by NSH's engine. The canvas it hands
// out is a `VirtualCanvas`: an `EventTarget` (the `EventSystem` listens on
// the renderer's canvas) whose `'webgpu'` context is the surface's back
// buffer, and whose `'2d'` context is the Rust canvas of `canvas2d.ts`
// (`NshCanvasRenderingContext2D` over `NativeCanvas2D`), where `pixi.js`
// draws its text for a texture upload.

import type { Adapter, ICanvas } from 'pixi.js'
import type { GpuDevice } from './gpu/webgpu-proxy'
import { NativeCanvas2D } from 'nsh-pixijs/native'
import { NshCanvasRenderingContext2D } from './canvas2d'
import { nshFontFaceSet } from './fonts'
import { parseXML } from './xml'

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
  private context: GPUCanvasContext | undefined
  /** The device whose surface the canvas shows, once the `PixiView` made it. */
  private device: GpuDevice | undefined
  /** The 2D context, once asked for: the same object each time, as a browser's. */
  private twoD: NshCanvasRenderingContext2D | undefined

  constructor(options: { width?: number, height?: number, resolution?: number } = {}) {
    super()
    this.pixelWidth = options.width ?? 1
    this.pixelHeight = options.height ?? 1
    this.resolution = options.resolution ?? 1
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
  }

  /** The device whose surface the canvas shows (`undefined`: none; the context made so far is forgotten). */
  bindDevice(device: GpuDevice | undefined): void {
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
        throw new Error('VirtualCanvas.getContext("webgpu"): this canvas was made without a device (DOMAdapter.createCanvas()); only the canvas of a PixiView has a WebGPU context')
      this.context = this.device.canvasContext(this)
    }
    return this.context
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
export const nshPixiAdapter: Adapter = {
  createCanvas: (width = 1, height = 1) => new VirtualCanvas({ width, height }) as unknown as ICanvas,
  // An image element over the Rust decoder (the global `Image` of `bootstrap.ts`): `src` fetches and decodes it, `decode()` awaits it.
  createImage: () => new Image() as unknown as ReturnType<Adapter['createImage']>,
  getCanvasRenderingContext2D: () => NshCanvasRenderingContext2D as unknown as ReturnType<Adapter['getCanvasRenderingContext2D']>,
  getWebGLRenderingContext: () => null as unknown as ReturnType<Adapter['getWebGLRenderingContext']>,
  getNavigator: () => navigator as unknown as { userAgent: string, gpu: GPU | null },
  getBaseUrl: baseUrl,
  getFontFaceSet: () => nshFontFaceSet,
  fetch: (url, options) => fetch(url, options),
  // The DOM's `Document` as `pixi.js` reads one: `getElementsByTagName` and `getAttribute`.
  parseXML: (xml: string) => parseXML(xml) as unknown as Document,
}
