// A PixiJS `Application` with no view, drawn on a headless surface's device
// through the WebGPU proxy and read back from the surface as pixels: a
// scene renders and its pixels are checked with no window, in `nsh test`
// (QuickJS on the machine's GPU, or Mesa's lavapipe where there is none).
//
// `createHeadlessPixiApp` does what `PixiView` does for its view, minus the
// view: a `PixiSurface.newHeadless` (bound to the process's headless
// device), the `WgpuDevice` of it, the `VirtualCanvas` whose `'webgpu'`
// context is the surface's back buffer, and a `WebGPURenderer` initialized
// on the device through the proxy, with the `Application` plugins around
// it. The ticker does not run (`autoStart` is `false`): `renderAndReadback`
// renders one frame and reads it back.

/// <reference path="./globals.d.ts" />
/// <reference path="./gpu/webgpu.d.ts" />
import type { WebGPUDevice } from './gpu/webgpu-proxy'
import type { PixiApplicationLike, PixiApplicationOptions, PixiModule } from './pixi'
import { PixiSurface, WgpuDevice } from 'nsh-pixijs/native'
import { VirtualCanvas } from './adapter'
import { ensurePixiRuntime, nativeImageOf } from './bootstrap'
import { nshGpuBackend } from './gpu/backend'
import { createWebGPUDevice, GpuError } from './gpu/webgpu-proxy'
import { resolvePixi } from './pixi'

/**
 * What `createHeadlessPixiApp` takes: the `Application.init` options over
 * the defaults (`preference: 'webgpu'`, the screen's size and resolution,
 * the canvas, the device and its format). `width` and `height` are 128
 * points, `resolution` 1; the rest (`background`, `backgroundAlpha`,
 * `antialias`, `eventMode`, ...) is PixiJS's own. `canvas`, `preference`,
 * `gpu`, `format`, `resizeTo`, `autoDensity` and `autoStart` are the
 * headless app's own.
 */
export type HeadlessPixiAppOptions<TApp extends PixiApplicationLike = PixiApplicationLike> = Partial<Omit<PixiApplicationOptions, 'canvas' | 'preference' | 'gpu' | 'format' | 'resizeTo' | 'autoDensity' | 'autoStart' | 'width' | 'height' | 'resolution'>> & {
  /** The screen's width in points (`128`). */
  width?: number
  /** The screen's height in points (`128`). */
  height?: number
  /** Pixels a point (`1`): the surface is `width × resolution` by `height × resolution` pixels. */
  resolution?: number
  /** The `pixi.js` module to use (`registerPixi()`'s module when left out). */
  pixi?: PixiModule<TApp>
}

/** A PixiJS application rendering into a headless surface. */
export interface HeadlessPixiApp<TApp extends PixiApplicationLike = PixiApplicationLike> {
  /** The application: its `stage` is the scene's; `app.render()` draws a frame, as `renderAndReadback` does before reading it. */
  readonly app: TApp
  /** The surface drawn into: its size in pixels, its format and its frame counts. */
  readonly surface: PixiSurface
  /** The device the renderer draws through (the bridge to the headless device); `readbackRgba` on it is what `renderAndReadback` reads. */
  readonly device: WgpuDevice
  /** The canvas the renderer draws into: its `'webgpu'` context is the surface's back buffer, its `'2d'` one the Rust canvas `pixi.js` draws text into. */
  readonly canvas: VirtualCanvas
  /** Renders one frame (`app.render()`) and reads it back: `width × height × 4` bytes of RGBA, rows from the top, straight (unpremultiplied) unless `unpremultiply` is `false`. */
  renderAndReadback: (unpremultiply?: boolean) => Uint8Array
  /** Resizes the surface and the renderer to `width` × `height` points at `resolution` pixels a point (as before when left out): the next frame is of that size, and `app.render()`'s too. */
  resize: (width: number, height: number, resolution?: number) => void
  /** Destroys the application (its renderer and what it made), the device and the surface. */
  destroy: () => void
}

/**
 * A PixiJS application rendering into a headless surface of `width` ×
 * `height` points at `resolution` pixels a point (128 × 128 at 1), on the
 * process's headless GPU device (the machine's adapter's, or a fallback
 * one's: Mesa's lavapipe where there is no GPU). Resolves once the renderer
 * initialized; rejects when no GPU answers (`PixiSurface.newHeadless`
 * throws then) or the renderer could not be made.
 *
 * The renderer is made directly, not through `Application.init`, as
 * `PixiView` makes it (see there); its options are PixiJS's own defaults
 * (`antialias` off, `resolution` 1) where `options` says nothing else.
 */
export async function createHeadlessPixiApp<TApp extends PixiApplicationLike = PixiApplicationLike>(options: HeadlessPixiAppOptions<TApp> = {}): Promise<HeadlessPixiApp<TApp>> {
  const pixi = resolvePixi(options.pixi)
  const width = options.width ?? 128
  const height = options.height ?? 128
  const resolution = options.resolution ?? 1
  // The surface is in pixels, as the canvas's drawing buffer is (`width × resolution`); whole ones, as PixiJS rounds a resized canvas's.
  const surface = PixiSurface.newHeadless(Math.round(width * resolution), Math.round(height * resolution), resolution)
  const canvas = new VirtualCanvas({ resolution })
  // The bridge satisfies the proxy's `HostGpuDevice` as it is; it is kept as the `WgpuDevice` it is, for the readback.
  const bridge = new WgpuDevice(surface)
  let webgpu: WebGPUDevice | undefined

  try {
    webgpu = createWebGPUDevice(bridge, nshGpuBackend, (source) => {
      const image = nativeImageOf(source)
      if (image === undefined) {
        throw new GpuError(`copyExternalImageToTexture: the source is an ImageBitmap or an ImageData on native, not ${typeof source}`, 'unsupported')
      }
      return image
    }, (source) => {
      // A canvas `pixi.js` drew text into (a `Text`'s, a `BitmapFont` page's): its Rust canvas, copied to the texture without the pixels crossing JS.
      // A WebGPU-backed canvas (one `extract` made) has no Rust 2D canvas: `imageOf` reads its pixels back as a bitmap.
      if (!(source instanceof VirtualCanvas))
        return undefined
      return source.nativeCanvas2D
    })
    const gpu = webgpu
    await ensurePixiRuntime({ gpu: gpu.gpu, pixi })
    canvas.bindDevice(webgpu.device)
    const { width: _width, height: _height, resolution: _resolution, pixi: _pixi, ...rest } = options
    const initOptions = {
      ...rest,
      ...rest.webgpu ?? {},
      preference: 'webgpu',
      canvas,
      width,
      height,
      resolution,
      format: surface.webgpuFormat,
      gpu: { adapter: gpu.adapter, device: gpu.device },
      resizeTo: undefined,
      autoDensity: false,
      autoStart: false,
    }

    const app = new pixi.Application()
    const renderer = new pixi.WebGPURenderer()
    try {
      await renderer.init(initOptions)
    }
    catch (error) {
      (renderer as unknown as { destroy?: (options?: unknown) => void }).destroy?.()
      throw error
    }
    app.renderer = renderer as unknown as TApp['renderer']
    // What `Application.init` does once the renderer is there: the application plugins (`ResizePlugin`, `TickerPlugin`, and any added).
    for (const plugin of pixi.Application._plugins ?? [])
      plugin.init.call(app, initOptions)

    let scale = resolution
    return {
      app,
      surface,
      device: bridge,
      canvas,
      renderAndReadback: (unpremultiply = true) => {
        app.render()
        return bridge.readbackRgba(unpremultiply)
      },
      resize: (nextWidth, nextHeight, nextResolution = scale) => {
        scale = nextResolution
        canvas.resolution = nextResolution
        surface.resizeHeadless(Math.round(nextWidth * nextResolution), Math.round(nextHeight * nextResolution), nextResolution)
        app.renderer?.resize(nextWidth, nextHeight, nextResolution)
      },
      destroy: () => {
        try {
          app.ticker?.stop()
          app.destroy()
        }
        catch (error) {
          console.warn('[nsh-pixijs] headless app: destroying the application threw', error)
        }
        gpu.device.destroy()
        canvas.bindDevice(undefined)
        surface.dispose()
      },
    }
  }
  catch (error) {
    webgpu?.device.destroy()
    surface.dispose()
    throw error
  }
}
