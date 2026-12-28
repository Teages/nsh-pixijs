// The browser globals `bootstrap.ts` installs where QuickJS has none (and a
// real browser declares for itself): `navigator`, `document`, the global
// `addEventListener`/`removeEventListener`, the pointer, mouse and wheel
// event classes, `ImageData`, `ImageBitmap` and `createImageBitmap`, the
// canvas 2D context class, `FontFace` and `FontFaceSet`, each a real class so
// `instanceof` works as `pixi.js` expects, with the few DOM types around
// them (`HTMLCanvasElement`, a style object, a rect).
//
// NSH's own `globals.d.ts` declares `Event`, `EventTarget`, `Blob` and the
// rest of its engine's globals; the classes here extend those.
/* eslint-disable ts/method-signature-style, vars-on-top -- browser interfaces as the spec writes them, as methods; `declare var`s beside what they name */

declare global {
  // --- The runtime's own classes, by the names a browser gives them ---------------------------------

  const MouseEvent: typeof import('./bootstrap').MouseEvent
  const PointerEvent: typeof import('./bootstrap').PointerEvent
  const WheelEvent: typeof import('./bootstrap').WheelEvent
  const ImageData: typeof import('./bootstrap').ImageData
  const ImageBitmap: typeof import('./bootstrap').ImageBitmap
  const Image: typeof import('./bootstrap').Image
  const createImageBitmap: typeof import('./bootstrap').createImageBitmap
  const CanvasRenderingContext2D: typeof import('./canvas2d').NshCanvasRenderingContext2D
  const FontFace: typeof import('./fonts').FontFace
  const FontFaceSet: typeof import('./fonts').FontFaceSet

  // --- Window ------------------------------------------------------------------------------------------

  var navigator: Navigator

  interface Navigator {
    /** `"nsh"` on native. */
    readonly userAgent: string
    /** The WebGPU of the `PixiView` that initialized last; absent where there is none. */
    readonly gpu?: GPU
    readonly maxTouchPoints: number
    readonly language: string
    readonly platform: string
    /** Legacy IE: undefined everywhere but there. */
    readonly msPointerEnabled?: boolean
  }

  var document: Document

  /** What `bootstrap.ts` gives `pixi.js`: an `EventTarget` it listens on, whose `createElement` makes canvases. */
  interface Document extends EventTarget {
    /** A browser's; absent on native (nothing of `pixi.js` reads it without `HTMLCanvasElement`, which native has not). */
    readonly body: HTMLElement
    createElement(tagName: 'canvas'): HTMLCanvasElement
    createElement(tagName: string): HTMLElement
  }

  function addEventListener(type: string, listener: EventListenerOrEventListenerObject | null, options?: AddEventListenerOptions | boolean): void
  function removeEventListener(type: string, listener: EventListenerOrEventListenerObject | null, options?: EventListenerOptions | boolean): void
  function dispatchEvent(event: Event): boolean
  interface EventListenerOptions { capture?: boolean }

  // --- Events ---------------------------------------------------------------------------------------------

  interface EventModifierInit { altKey?: boolean, ctrlKey?: boolean, metaKey?: boolean, shiftKey?: boolean }
  interface MouseEventInit extends EventInit, EventModifierInit {
    screenX?: number
    screenY?: number
    clientX?: number
    clientY?: number
    /** The bridge's own (the DOM derives them): where the pointer is in the page. */
    pageX?: number
    pageY?: number
    button?: number
    buttons?: number
    relatedTarget?: EventTarget | null
    movementX?: number
    movementY?: number
  }
  interface PointerEventInit extends MouseEventInit {
    pointerId?: number
    width?: number
    height?: number
    pressure?: number
    tangentialPressure?: number
    tiltX?: number
    tiltY?: number
    twist?: number
    pointerType?: string
    isPrimary?: boolean
    /** The bridge's own: the propagation path of an event dispatched at the global, as if it had bubbled from its canvas. */
    path?: EventTarget[]
  }
  interface WheelEventInit extends MouseEventInit { deltaX?: number, deltaY?: number, deltaZ?: number, deltaMode?: number }

  // --- Canvas -----------------------------------------------------------------------------------------------

  interface CSSStyleDeclaration {
    [property: string]: string | number | undefined
    width: string
    height: string
    cursor: string
    touchAction: string
    msTouchAction: string
    msContentZooming: string
  }

  interface DOMRect {
    readonly x: number
    readonly y: number
    readonly width: number
    readonly height: number
    readonly top: number
    readonly right: number
    readonly bottom: number
    readonly left: number
    toJSON(): { x: number, y: number, width: number, height: number, top: number, right: number, bottom: number, left: number }
  }

  /** The canvas `adapter.ts`'s `VirtualCanvas` is on native, and a browser's `<canvas>` on the web. */
  interface HTMLCanvasElement extends EventTarget {
    width: number
    height: number
    readonly style: CSSStyleDeclaration
    readonly parentNode: HTMLElement | null
    readonly clientWidth: number
    readonly clientHeight: number
    readonly isConnected: boolean
    getContext(contextId: '2d', options?: unknown): import('./canvas2d').NshCanvasRenderingContext2D | null
    getContext(contextId: 'webgpu'): GPUCanvasContext | null
    getContext(contextId: string, options?: unknown): unknown
    getBoundingClientRect(): DOMRect
    setPointerCapture(pointerId: number): void
    releasePointerCapture(pointerId: number): void
  }

  /** A browser's constructor (undefined on native: `hasBrowserDom` tells the two by it). */
  var HTMLCanvasElement: { readonly prototype: HTMLCanvasElement, new(width?: number, height?: number): HTMLCanvasElement }

  interface HTMLElement extends EventTarget {
    readonly style: CSSStyleDeclaration
    readonly parentNode: HTMLElement | null
    appendChild<T extends EventTarget>(node: T): T
    removeChild<T extends EventTarget>(node: T): T
    contains(node: EventTarget | null): boolean
    setAttribute(name: string, value: string): void
  }

  /** A browser's `OffscreenCanvas` (NSH exports another of the name for its 2D drawing). */
  interface OffscreenCanvas {
    width: number
    height: number
    getContext(contextId: string, options?: unknown): unknown
  }
  interface HTMLVideoElement extends HTMLElement { videoWidth: number, videoHeight: number }
  interface VideoFrame { readonly codedWidth: number, readonly codedHeight: number, readonly displayWidth: number, readonly displayHeight: number, close(): void }

  type PredefinedColorSpace = 'srgb' | 'display-p3'

  interface ImageData { readonly data: Uint8ClampedArray, readonly width: number, readonly height: number, readonly colorSpace: PredefinedColorSpace }
  interface ImageBitmap { readonly width: number, readonly height: number, close(): void }
  interface HTMLImageElement extends ImageBitmap {
    src: string
    crossOrigin: string | null
    readonly complete: boolean
    readonly currentSrc: string
    readonly naturalWidth: number
    readonly naturalHeight: number
    decode(): Promise<void>
    remove(): void
  }
  interface ImageBitmapOptions { premultiplyAlpha?: 'default' | 'premultiply' | 'none', colorSpaceConversion?: 'none' | 'default', resizeWidth?: number, resizeHeight?: number, resizeQuality?: 'pixelated' | 'low' | 'medium' | 'high' }
}

export {}
