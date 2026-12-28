// What `pixi.js` needs of a browser that NSH's QuickJS has not, installed
// once per engine (`ensurePixiRuntime`) and only where it is missing: a real
// browser keeps its own `navigator`, `document`, events and WebGPU globals.
//
// What is installed: `pixi.js/unsafe-eval` (every renderer's constructor
// refuses an engine without `new Function` until it is imported); WebGPU's
// bitmask constants (`GPUBufferUsage`, ...), which `pixi.js` reads as
// globals; a `navigator` with `userAgent` and the `gpu` of the `PixiView`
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

import type { NativeImageBitmap } from 'nsh-pixijs/native'
/// <reference path="./globals.d.ts" />
/// <reference path="./gpu/webgpu.d.ts" />
import { DOMAdapter } from 'pixi.js'
import { nshPixiAdapter } from './adapter'
import { NshCanvasRenderingContext2D } from './canvas2d'
import { hasBrowserDom } from './env'
import { FontFace, FontFaceSet } from './fonts'
import { nshGpuBackend } from './gpu/backend'
import { WEBGPU_CONSTANTS } from './gpu/constants'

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
export class ImageBitmap {
  constructor(readonly native: NativeImageBitmap) {}

  get width(): number {
    return this.native.width
  }

  get height(): number {
    return this.native.height
  }

  close(): void {
    this.native.close()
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
    return new ImageBitmap(nshGpuBackend.decodeImage(await source.bytes()))
  if (source instanceof ImageData)
    return new ImageBitmap(nativeImageOf(source)!)
  if (source instanceof ArrayBuffer)
    return new ImageBitmap(nshGpuBackend.decodeImage(new Uint8Array(source)))
  if (ArrayBuffer.isView(source))
    return new ImageBitmap(nshGpuBackend.decodeImage(bytesOf(source)))
  throw new TypeError(`createImageBitmap: a Blob, an ArrayBuffer or a view of one, an ImageData or an ImageBitmap, not ${typeof source}`)
}

/** The `NativeImageBitmap` behind an `ImageBitmap`, or the image of raw pixels of an `ImageData`; `undefined` for anything else. */
export function nativeImageOf(source: unknown): NativeImageBitmap | undefined {
  if (source instanceof ImageBitmap)
    return source.native
  if (source instanceof ImageData)
    return nshGpuBackend.createImage(source.width, source.height, new Uint8Array(source.data.buffer, source.data.byteOffset, source.data.byteLength))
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

/** A document for `pixi.js`: an `EventTarget` it listens on, that makes canvases. */
function makeDocument(): Document {
  const document = new EventTarget() as Document & EventTarget
  return Object.assign(document, {
    createElement: (tagName: string) => {
      const tag = tagName.toLowerCase()
      if (tag === 'canvas')
        return nshPixiAdapter.createCanvas(1, 1)
      throw new Error(`document.createElement(${JSON.stringify(tagName)}): only canvases are made on native (there is no DOM)`)
    },
  })
}

let installing: Promise<void> | undefined
/** The target behind the global `addEventListener` on native: where the bridge dispatches a `pointerup`, as a browser's window gets it; `undefined` in a browser. */
let globalTarget: EventTarget | undefined

/**
 * Prepares the engine for `pixi.js`, once: on native (QuickJS, no DOM) it
 * imports `pixi.js/unsafe-eval`, installs the globals above and sets the
 * `DOMAdapter`; in a browser, it does nothing. `gpu`, when given, becomes
 * `navigator.gpu` (see `setNavigatorGpu`).
 *
 * Await it before a renderer is constructed.
 */
export async function ensurePixiRuntime(options: { gpu?: GPU } = {}): Promise<void> {
  if (installing === undefined) {
    installing = install().catch((error) => {
      installing = undefined
      throw error
    })
  }
  await installing
  if (options.gpu !== undefined)
    setNavigatorGpu(options.gpu)
}

async function install(): Promise<void> {
  if (hasBrowserDom())
    return
  await import('pixi.js/unsafe-eval')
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
  defineGlobal('createImageBitmap', createImageBitmap)
  defineGlobal('CanvasRenderingContext2D', NshCanvasRenderingContext2D)
  defineGlobal('FontFace', FontFace)
  defineGlobal('FontFaceSet', FontFaceSet)

  DOMAdapter.set(nshPixiAdapter)
}

/** The `EventTarget` behind the global `addEventListener` on native: where a `pointerup` outside any canvas goes; `undefined` in a browser. */
export function globalEventTarget(): EventTarget | undefined {
  return globalTarget
}
