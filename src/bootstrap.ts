// What `pixi.js` needs of a browser that NSH's QuickJS has not, installed
// once per engine (`ensurePixiRuntime`) and only where it is missing: a real
// browser keeps its own `navigator`, `document`, events and WebGPU globals.
//
// The app imports `pixi.js/unsafe-eval` (every renderer's constructor
// refuses an engine without `new Function` until it is imported) and hands
// its `pixi.js` module to `registerPixi()`; `ensurePixiRuntime` installs the
// shims below and wires the module's `DOMAdapter` and `CanvasTextMetrics`.
//
// What is installed: WebGPU's bitmask constants (`GPUBufferUsage`, ...),
// which `pixi.js` reads as globals; a `navigator` with `userAgent` and the
// `gpu` of the `PixiView`
// initializing; a `document` that is an `EventTarget` (the `EventSystem`
// listens on it) and makes canvases; the global `addEventListener`/
// `removeEventListener` (it listens on the global for `pointerup`, and
// `ResizePlugin` removes from it); the `PointerEvent`, `MouseEvent` and
// `WheelEvent` classes, extending the engine's `Event`, so the events the
// bridge of `events.ts` dispatches are `instanceof PointerEvent` as the
// `EventSystem` checks; `ImageData`; `ImageBitmap` over the Rust decoder
// `NativeImageBitmap` (the pixels never cross JS), and `createImageBitmap`;
// the canvas 2D context class of `canvas2d.ts` (the bundled `DOMAdapter`
// names `CanvasRenderingContext2D` as a global) and the `FontFace` and
// `FontFaceSet` of `fonts.ts`. Last, the `DOMAdapter` of `adapter.ts` takes
// the browser's place.

/// <reference path="./globals.d.ts" />
/// <reference path="./gpu/webgpu.d.ts" />
import type { NativeImageBitmap } from 'nsh-pixijs/native'
import type { PixiModule } from './pixi'
import { nshPixiAdapter, VirtualCanvas } from './adapter'
import { NshCanvasRenderingContext2D } from './canvas2d'
import { hasBrowserDom } from './env'
import { FontFace, FontFaceSet } from './fonts'
import { nshGpuBackend } from './gpu/backend'
import { WEBGPU_CONSTANTS } from './gpu/constants'
import { getRegisteredPixi, onPixiRegistered } from './pixi'
import { Segmenter } from './segmenter'
import { createXmlDivElement, parseXML } from './xml'

// --- Events ------------------------------------------------------------------------------------------------

/**
 * A mouse event as the DOM's (`MouseEvent`), over the engine's `Event`: where
 * the pointer is, which button, which modifier keys.
 */
export class MouseEvent extends Event {
  readonly screenX: number
  readonly screenY: number
  readonly clientX: number
  readonly clientY: number
  readonly pageX: number
  readonly pageY: number
  readonly ctrlKey: boolean
  readonly shiftKey: boolean
  readonly altKey: boolean
  readonly metaKey: boolean
  /** The button that changed: 0 left, 1 middle, 2 right, 3 back, 4 forward; -1 for a move. */
  readonly button: number
  /** The buttons held: 1 left, 2 right, 4 middle, 8 back, 16 forward, or'd. */
  readonly buttons: number
  readonly relatedTarget: EventTarget | null
  readonly movementX: number
  readonly movementY: number

  constructor(type: string, init: MouseEventInit = {}) {
    super(type, init)
    this.screenX = init.screenX ?? init.clientX ?? 0
    this.screenY = init.screenY ?? init.clientY ?? 0
    this.clientX = init.clientX ?? 0
    this.clientY = init.clientY ?? 0
    this.pageX = init.pageX ?? this.clientX
    this.pageY = init.pageY ?? this.clientY
    this.ctrlKey = init.ctrlKey ?? false
    this.shiftKey = init.shiftKey ?? false
    this.altKey = init.altKey ?? false
    this.metaKey = init.metaKey ?? false
    this.button = init.button ?? 0
    this.buttons = init.buttons ?? 0
    this.relatedTarget = init.relatedTarget ?? null
    this.movementX = init.movementX ?? 0
    this.movementY = init.movementY ?? 0
  }
}

/**
 * A pointer event as the DOM's (`PointerEvent`): a mouse event with the
 * pointer behind it. The bridge of `events.ts` dispatches the ones `pixi.js`
 * hears.
 */
export class PointerEvent extends MouseEvent {
  readonly pointerId: number
  readonly width: number
  readonly height: number
  readonly isPrimary: boolean
  readonly pointerType: string
  readonly pressure: number
  readonly tangentialPressure: number
  readonly tiltX: number
  readonly tiltY: number
  readonly twist: number
  /** The propagation path, when given: the canvas for an event dispatched at the global, as if it had bubbled from it. */
  private readonly path: EventTarget[] | undefined

  constructor(type: string, init: PointerEventInit = {}) {
    super(type, init)
    this.pointerId = init.pointerId ?? 1
    this.width = init.width ?? 1
    this.height = init.height ?? 1
    this.isPrimary = init.isPrimary ?? true
    this.pointerType = init.pointerType ?? 'mouse'
    this.pressure = init.pressure ?? 0.5
    this.tangentialPressure = init.tangentialPressure ?? 0
    this.tiltX = init.tiltX ?? 0
    this.tiltY = init.tiltY ?? 0
    this.twist = init.twist ?? 0
    this.path = init.path
  }

  override composedPath(): EventTarget[] {
    return this.path ?? super.composedPath()
  }
}

/** A wheel event as the DOM's (`WheelEvent`): how far the wheel turned, in `deltaMode` units. */
export class WheelEvent extends MouseEvent {
  readonly deltaX: number
  readonly deltaY: number
  readonly deltaZ: number
  /** 0 pixels, 1 lines, 2 pages. */
  readonly deltaMode: number

  constructor(type: string, init: WheelEventInit = {}) {
    super(type, init)
    this.deltaX = init.deltaX ?? 0
    this.deltaY = init.deltaY ?? 0
    this.deltaZ = init.deltaZ ?? 0
    this.deltaMode = init.deltaMode ?? 0
  }
}

// --- Images ----------------------------------------------------------------------------------------------------

/** `ImageData`: raw RGBA pixels, `width` × `height`. */
export class ImageData {
  readonly data: Uint8ClampedArray
  readonly width: number
  readonly height: number
  readonly colorSpace: PredefinedColorSpace

  constructor(dataOrWidth: Uint8ClampedArray | number, widthOrHeight: number, height?: number) {
    if (typeof dataOrWidth === 'number') {
      if (!(widthOrHeight > 0) || !(dataOrWidth > 0))
        throw new RangeError(`ImageData: ${dataOrWidth} × ${widthOrHeight} has no pixels`)
      this.data = new Uint8ClampedArray(dataOrWidth * widthOrHeight * 4)
      this.width = dataOrWidth
      this.height = widthOrHeight
    }
    else {
      if (height === undefined || widthOrHeight <= 0 || height <= 0 || dataOrWidth.length !== widthOrHeight * height * 4)
        throw new RangeError(`ImageData: the data is width × height × 4 bytes (got ${dataOrWidth.length} for ${widthOrHeight} × ${height})`)
      this.data = dataOrWidth
      this.width = widthOrHeight
      this.height = height
    }
    this.colorSpace = 'srgb'
  }
}

/**
 * An `ImageBitmap` decoded in Rust (`NativeImageBitmap`): the pixels stay
 * there for the texture upload, and JS holds its size. `pixi.js` tells an
 * image resource by `instanceof ImageBitmap`.
 */
export class ImageBitmap extends EventTarget {
  private handle: NativeImageBitmap | undefined

  constructor(native?: NativeImageBitmap) {
    super()
    this.handle = native
  }

  /** The decoded Rust bitmap behind the image; throws until an `Image` has loaded. */
  get native(): NativeImageBitmap {
    if (this.handle === undefined)
      throw new Error('ImageBitmap: the image has no decoded pixels yet')
    return this.handle
  }

  /** Whether the pixels are there (an `Image` before its source loaded has none). */
  protected get decoded(): boolean {
    return this.handle !== undefined
  }

  /** Replaces the Rust bitmap with `native`, closing the previous one. */
  protected adoptNative(native: NativeImageBitmap): void {
    this.handle?.close()
    this.handle = native
  }

  /** Drops the Rust bitmap, if any. */
  protected dropNative(): void {
    this.handle?.close()
    this.handle = undefined
  }

  get width(): number {
    return this.handle?.width ?? 0
  }

  get height(): number {
    return this.handle?.height ?? 0
  }

  close(): void {
    this.dropNative()
  }
}

/**
 * An `Image` as the DOM's (`HTMLImageElement`, or `ImageLike` as `pixi.js`
 * reads it), over the Rust image decoder: setting `src` fetches the URL
 * (`data:` URLs are read locally) and decodes it into a `NativeImageBitmap`,
 * firing `onload` or `onerror` — `decode()` awaits the load. It is an
 * `ImageBitmap` too (the pixels are the decoded bitmap), so `pixi.js`'s
 * `Texture.from(image)` and `drawImage(image, ...)` take it as an image.
 */
export class Image extends ImageBitmap {
  private source = ''
  private current = ''
  private completeValue = true
  private pending: Promise<void> | undefined
  private loadSequence = 0
  private readonly attributeWidth: number
  private readonly attributeHeight: number
  /** The CORS setting kept as set (nothing is enforced without a DOM). */
  crossOrigin: string | null = null
  onload: ((event: Event) => unknown) | null = null
  onerror: ((event: Event) => unknown) | null = null

  constructor(width?: number, height?: number) {
    super()
    this.attributeWidth = width ?? 0
    this.attributeHeight = height ?? 0
  }

  /** Whether the image is loaded (or failed to load): `false` while its bytes are fetched and decoded. */
  get complete(): boolean {
    return this.completeValue
  }

  /** The URL the image currently shows. */
  get currentSrc(): string {
    return this.current
  }

  /** The image's source URL; assigning it fetches and decodes the image. */
  get src(): string {
    return this.source
  }

  set src(value: string) {
    const url = String(value)
    this.source = url
    this.current = url
    const sequence = ++this.loadSequence
    this.completeValue = false
    this.dropNative()
    if (this.tryLoadDataUrl(url, sequence))
      return
    this.pending = this.load(url, sequence)
  }

  /**
   * A `data:` URL decodes now, without waiting for a task: a tiny PNG or an
   * SVG drawn into a canvas has its size and pixels the moment `src` is set,
   * as `pixi.js`'s `extract.image` and `loadSvg` read them right after
   * assigning `src` (and as a browser's in-memory data URL effectively does).
   */
  private tryLoadDataUrl(url: string, sequence: number): boolean {
    const comma = url.indexOf(',')
    if (!url.startsWith('data:') || comma < 0)
      return false
    const header = url.slice(5, comma)
    const payload = url.slice(comma + 1)
    let bytes: Uint8Array
    try {
      if (header.endsWith(';base64')) {
        const binary = atob(payload)
        bytes = new Uint8Array(binary.length)
        for (let i = 0; i < binary.length; i++)
          bytes[i] = binary.charCodeAt(i)
      }
      else {
        bytes = new TextEncoder().encode(decodeURIComponent(payload))
      }
    }
    catch {
      return false
    }
    try {
      const bitmap = nshGpuBackend.decodeImage(bytes)
      if (sequence !== this.loadSequence) {
        bitmap.close()
        return true
      }
      this.adoptNative(bitmap)
    }
    catch {
      // Let the asynchronous path fetch and report the decode error as a load event.
      return false
    }
    this.completeValue = true
    this.pending = Promise.resolve().then(() => {
      if (sequence !== this.loadSequence)
        return
      const event = new Event('load')
      this.onload?.(event)
      this.dispatchEvent(event)
    })
    return true
  }

  /** The image's width in pixels: its decoded width once loaded, the constructor's attribute before. */
  override get width(): number {
    return this.decoded
      ? super.width
      : this.attributeWidth
  }

  /** The image's height in pixels: its decoded height once loaded, the constructor's attribute before. */
  override get height(): number {
    return this.decoded
      ? super.height
      : this.attributeHeight
  }

  get naturalWidth(): number {
    return super.width
  }

  get naturalHeight(): number {
    return super.height
  }

  /** Resolves once the image is decoded; rejects when fetching or decoding it failed. */
  decode(): Promise<void> {
    return this.pending ?? Promise.resolve()
  }

  /** Removes the image from a document: a no-op where there is none. */
  remove(): void {}

  private load(url: string, sequence: number): Promise<void> {
    const loading = (async () => {
      if (url === '')
        return
      const response = await fetch(url)
      if (!response.ok)
        throw new Error(`Image: fetching ${JSON.stringify(url)} answered ${response.status} ${response.statusText}`)
      const bitmap = await decodeImageAsync(new Uint8Array(await response.arrayBuffer()))
      if (sequence !== this.loadSequence) {
        bitmap.close()
        return
      }
      this.adoptNative(bitmap)
    })()
    loading.then(() => {
      if (sequence !== this.loadSequence)
        return
      this.completeValue = true
      const event = new Event('load')
      this.onload?.(event)
      this.dispatchEvent(event)
    }, () => {
      if (sequence !== this.loadSequence)
        return
      this.completeValue = true
      const event = new Event('error')
      this.onerror?.(event)
      this.dispatchEvent(event)
    })
    return loading
  }
}

/** What `createImageBitmap` takes: an image's encoded bytes, raw pixels, or a bitmap to pass on. */
export type ImageBitmapSource = ImageBitmap | Blob | ImageData | ArrayBuffer | ArrayBufferView

/** The bytes of `view`, as a `Uint8Array` of their own when the view is part of a larger buffer (what crosses to Rust is a view's own bytes). */
function bytesOf(view: ArrayBufferView): Uint8Array {
  const bytes = new Uint8Array(view.buffer, view.byteOffset, view.byteLength)
  return bytes.byteOffset === 0 && bytes.byteLength === view.buffer.byteLength
    ? bytes
    : bytes.slice()
}

/** The decoded image of `bytes`, off JS's thread when the backend supports it. */
function decodeImageAsync(bytes: Uint8Array): Promise<NativeImageBitmap> {
  const backend = nshGpuBackend
  return backend.decodeImageAsync !== undefined
    ? backend.decodeImageAsync(bytes)
    : Promise.resolve(backend.decodeImage(bytes))
}

/**
 * `createImageBitmap` over the Rust decoder: a `Blob` (fetched, or an
 * asset's), encoded bytes (PNG, JPEG or WebP) as an `ArrayBuffer` or a view,
 * an `ImageData`, or an `ImageBitmap` (the same bitmap back). Resizing and
 * premultiplication options are not supported: the image is decoded as it
 * is, unpremultiplied.
 */
export async function createImageBitmap(source: ImageBitmapSource, options?: ImageBitmapOptions): Promise<ImageBitmap> {
  if (options && (options.resizeWidth !== undefined || options.resizeHeight !== undefined)) {
    throw new Error('createImageBitmap: resizing is not supported on native; decode the image as it is')
  }
  if (source instanceof ImageBitmap)
    return source
  if (source instanceof Blob)
    return new ImageBitmap(await decodeImageAsync(await source.bytes()))
  if (source instanceof ImageData)
    return new ImageBitmap(nativeImageOf(source)!)
  if (source instanceof ArrayBuffer)
    return new ImageBitmap(await decodeImageAsync(new Uint8Array(source)))
  if (ArrayBuffer.isView(source))
    return new ImageBitmap(await decodeImageAsync(bytesOf(source)))
  throw new TypeError(`createImageBitmap: a Blob, an ArrayBuffer or a view of one, an ImageData or an ImageBitmap, not ${typeof source}`)
}

/** The `NativeImageBitmap` behind an `ImageBitmap`, the pixels of an `ImageData`, or the pixels read back from a WebGPU-backed canvas; `undefined` for anything else. */
export function nativeImageOf(source: unknown): NativeImageBitmap | undefined {
  if (source instanceof ImageBitmap)
    return source.native
  if (source instanceof ImageData)
    return nshGpuBackend.createImage(source.width, source.height, new Uint8Array(source.data.buffer, source.data.byteOffset, source.data.byteLength))
  if (typeof source === 'object' && source !== null) {
    const readPixels = (source as { readPixels?: () => { data: Uint8Array, width: number, height: number } | undefined }).readPixels
    if (typeof readPixels === 'function') {
      const pixels = readPixels.call(source)
      if (pixels !== undefined && pixels.width > 0 && pixels.height > 0)
        return nshGpuBackend.createImage(pixels.width, pixels.height, pixels.data)
    }
  }
  return undefined
}

// --- The globals ------------------------------------------------------------------------------------------------------

/** The `navigator` installed, to give it the `gpu` of the `PixiView` initializing; `undefined` in a browser. */
let nativeNavigator: Navigator | undefined

/**
 * The `navigator.gpu` is the `GPU` of the `PixiView` initializing last: the
 * adapter of its device, and the surface's format as the preferred canvas
 * format, which `pixi.js` asks for while the view initializes. In a browser
 * `navigator.gpu` is the browser's, and this does nothing.
 */
export function setNavigatorGpu(gpu: GPU | undefined): void {
  if (nativeNavigator === undefined)
    return
  const navigator = nativeNavigator as { gpu?: GPU }
  navigator.gpu = gpu
}

/** Defines `name` on the global when it is undefined; what is there stays. */
function defineGlobal(name: string, value: unknown): void {
  const globe = globalThis as Record<string, unknown>
  if (typeof globe[name] !== 'undefined')
    return
  Object.defineProperty(globalThis, name, {
    value,
    configurable: true,
    writable: true,
    enumerable: false,
  })
}

/**
 * A `video` element as `pixi.js` probes one: no format plays (no codecs
 * here), and the properties a video source reads are present. `pixi.js`
 * probes video formats while `Assets` detects its parsers, and a throw there
 * would fail every load.
 */
class VideoElement extends EventTarget {
  src = ''
  crossOrigin: string | null = null
  preload = ''
  muted = false
  loop = false
  autoplay = false
  playsInline = false
  width = 0
  height = 0
  videoWidth = 0
  videoHeight = 0
  readyState = 0
  currentTime = 0
  duration = 0
  readonly style: Record<string, string> = {}

  canPlayType(_type: string): string {
    return ''
  }

  load(): void {}
  play(): Promise<void> { return Promise.resolve() }
  pause(): void {}
}

/** A document for `pixi.js`: an `EventTarget` it listens on, that makes canvases and the elements it parses with. */
function makeDocument(): Document {
  const document = new EventTarget() as Document & EventTarget
  return Object.assign(document, {
    createElement: (tagName: string) => {
      const tag = tagName.toLowerCase()
      if (tag === 'canvas')
        return nshPixiAdapter.createCanvas(1, 1)
      if (tag === 'div')
        return createXmlDivElement()
      if (tag === 'video')
        return new VideoElement()
      throw new Error(`document.createElement(${JSON.stringify(tagName)}): only canvases, divs and videos are made on native (there is no DOM)`)
    },
  })
}

/** A `DOMParser` over `parseXML`: `parseFromString` answers the same document `parseXML` builds. */
class XmlDomParser {
  parseFromString(text: string, _type?: string): Document {
    return parseXML(String(text)) as unknown as Document
  }
}

/** Whether the native shims were installed (`ensurePixiRuntime` ran on native). */
let installed = false
/** Whether `Intl.Segmenter` was installed here (QuickJS lacks it), so `CanvasTextMetrics.graphemeSegmenter` is replaced. */
let installedSegmenter = false
/** The target behind the global `addEventListener` on native: where the bridge dispatches a `pointerup`, as a browser's window gets it; `undefined` in a browser. */
let globalTarget: EventTarget | undefined

/**
 * Points the app's `pixi.js` module at the native shims: its `DOMAdapter`
 * becomes `nshPixiAdapter` and, when our `Intl.Segmenter` fallback was
 * installed, its `CanvasTextMetrics.graphemeSegmenter` uses it.
 */
function wirePixiModule(pixi: PixiModule): void {
  pixi.DOMAdapter.set(nshPixiAdapter)
  if (!installedSegmenter || pixi.CanvasTextMetrics === undefined)
    return
  const segmenter = new Segmenter(undefined, { granularity: 'grapheme' })
  pixi.CanvasTextMetrics.graphemeSegmenter = (text: string) => {
    const segments: string[] = []
    for (const item of segmenter.segment(text))
      segments.push(item.segment)
    return segments
  }
}

// `registerPixi()` may run before or after `ensurePixiRuntime()`: wire a
// module registered after the runtime was installed.
onPixiRegistered((pixi) => {
  if (installed && !hasBrowserDom())
    wirePixiModule(pixi)
})

/**
 * Prepares the engine for `pixi.js`, once: on native (QuickJS, no DOM) it
 * installs the globals above and wires the app's `pixi.js` module
 * (`options.pixi`, else the module given to `registerPixi()`) to the
 * `DOMAdapter` and grapheme segmenter; in a browser, it does nothing. The
 * app imports `pixi.js/unsafe-eval` itself. `gpu`, when given, becomes
 * `navigator.gpu` (see `setNavigatorGpu`).
 *
 * Await it before a renderer is constructed.
 */
export async function ensurePixiRuntime(options: { gpu?: GPU, pixi?: PixiModule } = {}): Promise<void> {
  if (!hasBrowserDom() && !installed)
    install()
  if (!hasBrowserDom()) {
    const pixi = options.pixi ?? getRegisteredPixi()
    if (pixi !== undefined)
      wirePixiModule(pixi)
  }
  if (options.gpu !== undefined)
    setNavigatorGpu(options.gpu)
}

function install(): void {
  if (hasBrowserDom())
    return
  // `Intl.Segmenter` is ES2022 and absent in QuickJS: install the grapheme
  // cluster segmenter PixiJS's CanvasTextMetrics uses for wrapping and
  // bitmap fonts; `wirePixiModule` refreshes the segmenter PixiJS captured.
  const intl = (globalThis as { Intl?: { Segmenter?: unknown } & Record<string, unknown> }).Intl
  if (intl === undefined) {
    defineGlobal('Intl', { Segmenter })
    installedSegmenter = true
  }
  else if (typeof intl.Segmenter !== 'function') {
    Object.defineProperty(intl, 'Segmenter', {
      value: Segmenter,
      configurable: true,
      writable: true,
      enumerable: false,
    })
    installedSegmenter = true
  }
  for (const [name, value] of Object.entries(WEBGPU_CONSTANTS))
    defineGlobal(name, value)

  nativeNavigator = {
    userAgent: 'nsh',
    maxTouchPoints: 0,
    language: 'en-US',
    platform: '',
  } as Navigator
  defineGlobal('navigator', nativeNavigator)

  defineGlobal('document', makeDocument())

  globalTarget = new EventTarget()
  defineGlobal('addEventListener', globalTarget.addEventListener.bind(globalTarget))
  defineGlobal('removeEventListener', globalTarget.removeEventListener.bind(globalTarget))
  defineGlobal('dispatchEvent', globalTarget.dispatchEvent.bind(globalTarget))

  defineGlobal('MouseEvent', MouseEvent)
  defineGlobal('PointerEvent', PointerEvent)
  defineGlobal('WheelEvent', WheelEvent)
  defineGlobal('ImageData', ImageData)
  defineGlobal('ImageBitmap', ImageBitmap)
  defineGlobal('Image', Image)
  defineGlobal('createImageBitmap', createImageBitmap)
  defineGlobal('OffscreenCanvas', VirtualCanvas)
  defineGlobal('CanvasRenderingContext2D', NshCanvasRenderingContext2D)
  defineGlobal('DOMParser', XmlDomParser)
  defineGlobal('FontFace', FontFace)
  defineGlobal('FontFaceSet', FontFaceSet)
  installed = true
}

/** The `EventTarget` behind the global `addEventListener` on native: where a `pointerup` outside any canvas goes; `undefined` in a browser. */
export function globalEventTarget(): EventTarget | undefined {
  return globalTarget
}
