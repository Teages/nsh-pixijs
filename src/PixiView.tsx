// `<PixiView>`: a view whose box a PixiJS v8 `Application` renders into.
//
// On native, the box is a `PixiSurfaceView` showing a `PixiSurface`'s back
// buffer, which the application draws into from JS's thread through the
// WebGPU proxy over the device the view published (`gpu/webgpu-proxy.ts`):
// the frames present as the application submits them, and the view blits
// them. The view's presses, mouse, wheel and touches reach PixiJS's
// `EventSystem` through `events.ts`. In a browser, there is no surface: the
// application runs on a real `<canvas>` of its own, WebGPU first (WebGL as
// `pixi.js` falls back), put over the view's box.
//
// `onReady(app)` gets the application once it initialized, and may return a
// cleanup, run before the application is destroyed; `onError` gets what
// threw. The children are laid out over the box (native views, drawn over
// the surface). The application is made again when the view's device is
// opened anew (NSH closes a surface's device after a while without GPU
// views), calling `onReady` again.

import type { JSX, ViewProps, ViewRef } from 'nsh'
/// <reference path="./globals.d.ts" />
/// <reference path="./gpu/webgpu.d.ts" />
import type { HostGpuDevice } from './gpu/backend'
import type { GpuDevice } from './gpu/webgpu-proxy'
import type { PixiApplicationLike, PixiApplicationOptions, PixiModule } from './pixi'
import { cleanup, effect, gpuView, signal, untracked, View } from 'nsh'
import { PixiSurface } from 'nsh-pixijs/native'
import { VirtualCanvas } from './adapter'
import { ensurePixiRuntime, nativeImageOf } from './bootstrap'
import { hasBrowserDom } from './env'
import { PixiEventBridge } from './events'
import { nshGpuBackend } from './gpu/backend'
import { createWebGPUDevice, GpuError } from './gpu/webgpu-proxy'
import { resolvePixi } from './pixi'

/** What the surface's view reports once its target is known, and again when it changes. */
export interface PixiSurfaceReady {
  /** The target's width in pixels. */
  width: number
  /** The target's height in pixels. */
  height: number
  /** The target's pixels per point. */
  scale: number
  /** The target's texture format (`"Rgba8Unorm"`, `"Bgra8Unorm"`). */
  format: string
}

/** The GPU view showing a surface: its `surfaceId` prop names the `PixiSurface`, and it emits `ready` with its target. */
export const PixiSurfaceView = gpuView<{ surfaceId: number }, { ready: PixiSurfaceReady }>(
  'nsh-pixijs/surface',
  {
    props: ['surfaceId'],
    events: ['ready'],
  },
)

/** What `onReady` may return: nothing, or a cleanup to run before the application is destroyed. */
export type PixiReadyResult = void | (() => void) | Promise<void | (() => void)>

export interface PixiViewProps<TApp extends PixiApplicationLike = PixiApplicationLike> extends Pick<ViewProps, 'class' | 'style' | 'testID'> {
  /**
   * The `Application.init` options, over the defaults (`preference: 'webgpu'`,
   * `antialias: true`, the view's size and resolution, the canvas, and on
   * native the device and its format): `background`, `backgroundAlpha`,
   * `eventMode`, ... `canvas`, `preference`, `gpu`, `width`, `height`,
   * `resolution` and `format` are the view's own.
   */
  options?: Partial<PixiApplicationOptions>
  /** The application initialized (again, if the view's device was reopened): build the scene. May return a cleanup. */
  onReady?: (app: TApp) => PixiReadyResult
  /** What threw: initializing, or rendering (the render loop stops then; `app.start()` starts it again). */
  onError?: (err: unknown) => void
  /** In a browser: where the application's `<canvas>` is put, over the view's box (`document.body`; `false`: nowhere, mount `app.canvas` yourself). */
  webContainer?: HTMLElement | false
  /** A surface of your own for the view to show, to read its frame counts (`submittedFrames`, `presentedFrames`); one is made here otherwise. */
  surface?: PixiSurface
  /** The `pixi.js` module for this view (`registerPixi()`'s module when left out). */
  pixi?: PixiModule<TApp>
  /** Laid out over the box. */
  children?: JSX.Element
}

/** The view's box, in points. */
interface Box {
  width: number
  height: number
}

/** The box and the target, both known: what an application is made for. */
interface Target extends Box {
  ready: PixiSurfaceReady
}

/** A running application on the view: what the component resizes and destroys. */
interface Session {
  /** The texture format the application draws in: another one means another application. */
  readonly format: string
  resize: (width: number, height: number, scale: number) => void
  destroy: () => void
}

const NO_BOX: Box = { width: 0, height: 0 }

/** Both the box and (on native) the target are known, with somewhere to draw. */
function targetOf(box: Box, ready: PixiSurfaceReady | undefined, native: boolean): Target | undefined {
  if (box.width < 1 || box.height < 1)
    return undefined
  if (native) {
    if (ready === undefined)
      return undefined
    const scale = ready.scale > 0
      ? ready.scale
      : 1
    // Derive logical dimensions from the GPU surface's exact pixel target so
    // PixiJS's MSAA render target never mismatches the surface backbuffer size.
    const width = ready.width > 0
      ? ready.width / scale
      : box.width
    const height = ready.height > 0
      ? ready.height / scale
      : box.height
    if (width < 1 || height < 1)
      return undefined
    return {
      width,
      height,
      ready: { ...ready, scale },
    }
  }
  return { ...box, ready: ready ?? {
    width: 0,
    height: 0,
    scale: 1,
    format: '',
  } }
}

/**
 * A view a PixiJS v8 application renders into (see the module).
 */
export function PixiView<TApp extends PixiApplicationLike = PixiApplicationLike>(props: PixiViewProps<TApp>) {
  const native = !hasBrowserDom()
  const surface = native
    ? (props.surface ?? new PixiSurface())
    : undefined
  const canvas = new VirtualCanvas({ resolution: 1 })
  const bridge = new PixiEventBridge(canvas)
  const ready = signal<PixiSurfaceReady | undefined>()
  const box = signal<Box>(NO_BOX)
  const restarts = signal(0)
  /** On native, the target's format once reported: a change means another application. */
  const surfaceFormat = signal<string | undefined>()
  /** Set once there is a box (and, on native, a reported target): the session starts then. */
  const readyToStart = signal(false)
  /** The application, once ready: for a test or a parent to read. */
  const app = signal<TApp | undefined>()
  let session: Session | undefined
  let lastTarget: Target | undefined
  let frame: ViewRef | undefined

  const report = (error: unknown) => {
    app.set(undefined)
    props.onError?.(error)
  }

  // The canvas's client points are the view's points.
  effect(() => {
    const size = box()
    bridge.setViewSize(size.width, size.height)
  })

  // The size follows the box (and the target's scale) without making another
  // application: the running one is resized.
  effect(() => {
    const target = targetOf(box(), native
      ? ready()
      : undefined, native)
    if (target === undefined)
      return
    lastTarget = target
    if (session === undefined)
      return
    session.resize(target.width, target.height, target.ready.scale)
  })

  // The application's lifetime: made on mount (once there is something to
  // draw into), made again when the device is reopened or the format changes.
  effect(() => {
    restarts()
    const format = native
      ? surfaceFormat()
      : ''
    if (!readyToStart())
      return
    if (native && format === undefined)
      return
    const target = untracked(() => targetOf(box(), native
      ? ready()
      : undefined, native)) ?? lastTarget
    if (target === undefined)
      return
    session = native
      ? startNative(target)
      : startWeb(target)
    cleanup(() => {
      session?.destroy()
      session = undefined
      app.set(undefined)
    })
  })

  cleanup(() => {
    if (props.surface === undefined)
      surface?.dispose()
  })

  /** Runs the application's renders on its ticker, behind the device check (native) and an error report. */
  function renderLoop(application: TApp, check: () => boolean, retryOnMismatch: () => boolean, pixi: PixiModule<TApp>): () => void {
    let stoppedOnError = false
    let rendering = false
    const renderFrame = () => {
      if (rendering || stoppedOnError)
        return
      rendering = true
      try {
        for (let attempt = 0; attempt < 2; attempt += 1) {
          if (!check())
            return
          application.render()
          if (!retryOnMismatch())
            return
        }
      }
      catch (error) {
        stoppedOnError = true
        application.ticker?.stop()
        report(error)
      }
      finally {
        rendering = false
      }
    }
    application.ticker?.remove(application.render, application)
    application.ticker?.add(renderFrame, undefined, pixi.UPDATE_PRIORITY?.LOW ?? -25)
    return renderFrame
  }

  /**
   * Initializes `application` with `options` on a `WebGPURenderer` of its
   * own, wires its render loop and gives it to `onReady`; the cleanup
   * `onReady` returned, once it did.
   *
   * The renderer is made directly, not through `Application.init`:
   * `autoDetectRenderer` asks `isWebGPUSupported()` first, whose answer is
   * cached for the engine, and anything that asked before the runtime
   * installed `navigator.gpu` (a probe, an app's own check at startup)
   * cached `false` for good. On native there is WebGPU and nothing else.
   */
  async function bringUp(application: TApp, options: Partial<PixiApplicationOptions>, check: () => boolean, retryOnMismatch: () => boolean, inBrowser: boolean, pixi: PixiModule<TApp>): Promise<{ cleanup?: () => void, renderFrame: () => void }> {
    if (inBrowser) {
      await application.init(options)
    }
    else {
      const { webgpu, ...rest } = options as Partial<PixiApplicationOptions> & { webgpu?: Record<string, unknown> }
      const renderer = new pixi.WebGPURenderer()
      await renderer.init({
        ...rest,
        ...(webgpu ?? {}),
      })
      application.renderer = renderer as unknown as TApp['renderer']
      // What `Application.init` does once the renderer is there: the application plugins (`ResizePlugin`, `TickerPlugin`, and any added).
      for (const plugin of pixi.Application._plugins ?? [])
        plugin.init.call(application, options)
    }
    const renderFrame = renderLoop(application, check, retryOnMismatch, pixi)
    const result = await props.onReady?.(application)
    return {
      cleanup: typeof result === 'function'
        ? result
        : undefined,
      renderFrame,
    }
  }

  /** Starts the application's ticker (`Application.start()`, absent from the structural contract). */
  function startApplication(application: TApp): void {
    const start = (application as { start?: () => void }).start
    start?.call(application)
  }

  /** A session's end: the ticker stops, `onReady`'s cleanup runs, and the application goes (a renderer that failed to initialize is destroyed alone). */
  function shutDown(application: TApp | undefined, initialized: boolean, userCleanup: (() => void) | undefined): void {
    if (application === undefined)
      return
    try {
      application.ticker?.stop()
      userCleanup?.()
      if (initialized)
        application.destroy()
      else
        (application as unknown as { renderer?: { destroy?: (options?: unknown) => void } }).renderer?.destroy?.()
    }
    catch (error) {
      console.warn('[nsh-pixijs] PixiView: destroying the application threw', error)
    }
  }

  /** The native application: on the surface's device, presented by the view. */
  function startNative(target: Target): Session {
    let finished = false
    let initialized = false
    let autoRender = true
    let instance: TApp | undefined
    let userCleanup: (() => void) | undefined
    let renderNow: (() => void) | undefined
    let device: GpuDevice | undefined
    let size = { width: target.width, height: target.height, scale: target.ready.scale }
    const host: HostGpuDevice = nshGpuBackend.createDevice(surface!)
    const format = surface!.webgpuFormat || target.ready.format.toLowerCase()
    const finish = () => {
      if (finished)
        return
      finished = true
      try {
        shutDown(instance, initialized, userCleanup)
      }
      finally {
        instance = undefined
        renderNow = undefined
        device?.destroy()
        canvas.bindDevice(undefined)
      }
    }

    void (async () => {
      try {
        const pixi = resolvePixi(props.pixi)
        const webgpu = createWebGPUDevice(host, nshGpuBackend, (source) => {
          const image = nativeImageOf(source)
          if (image === undefined)
            throw new GpuError(`copyExternalImageToTexture: the source is an ImageBitmap or an ImageData on native, not ${typeof source}`, 'unsupported')
          return image
        }, (source) => {
          // A canvas `pixi.js` drew text into (a `Text`'s, a `BitmapFont` page's): its Rust canvas, copied to the texture without the pixels crossing JS.
          // A WebGPU-backed canvas (one `extract` made) has no Rust 2D canvas: `imageOf` reads its pixels back as a bitmap.
          if (!(source instanceof VirtualCanvas))
            return undefined
          return source.nativeCanvas2D
        })
        device = webgpu.device
        await ensurePixiRuntime({ gpu: webgpu.gpu, pixi })
        if (finished)
          return
        canvas.bindDevice(device)
        canvas.resolution = target.ready.scale
        const options = {
          antialias: true,
          ...props.options,
          canvas,
          preference: 'webgpu',
          width: target.width,
          height: target.height,
          resolution: target.ready.scale,
          format,
          gpu: { adapter: webgpu.adapter, device },
          resizeTo: undefined,
          autoDensity: false,
        } as Partial<PixiApplicationOptions>
        // The ticker does not start on its own: the render loop goes on it first (with the device check).
        const starting = options.autoStart
        autoRender = starting !== false
        options.autoStart = false
        const application = new pixi.Application()
        instance = application
        const { cleanup: cleanupFn, renderFrame } = await bringUp(application, options, () => {
          if (!host.isCurrent) {
            // NSH opened a device again: what was made with the old one is no longer usable, and the application is made again.
            console.warn('[nsh-pixijs] the surface\'s device was reopened: the PixiJS application is made again')
            restarts.set(restarts() + 1)
            return false
          }
          // Synchronize against the live Rust surface target right before rendering
          // so MSAA render targets stay pixel-exact even before the async `ready`
          // event arrives on JS.
          const sw = surface!.width
          const sh = surface!.height
          if (sw > 0 && sh > 0) {
            const surfaceScale = surface!.scale
            const sc = surfaceScale > 0
              ? surfaceScale
              : (size.scale > 0
                  ? size.scale
                  : 1)
            if (canvas.width !== sw || canvas.height !== sh || size.scale !== sc) {
              const nextWidth = sw / sc
              const nextHeight = sh / sc
              size = { width: nextWidth, height: nextHeight, scale: sc }
              canvas.resolution = sc
              application.renderer.resize(nextWidth, nextHeight, sc)
            }
          }
          return true
        }, () => device?.takeSurfaceSizeMismatch() ?? false, false, pixi)
        if (finished) {
          cleanupFn?.()
          try {
            application.destroy()
          }
          catch (error) {
            console.warn('[nsh-pixijs] PixiView: destroying the application threw', error)
          }
          return
        }
        initialized = true
        renderNow = renderFrame
        if (size.width !== target.width || size.height !== target.height || size.scale !== target.ready.scale) {
          canvas.resolution = size.scale
          application.renderer.resize(size.width, size.height, size.scale)
        }
        userCleanup = cleanupFn
        app.set(application)
        if (autoRender)
          startApplication(application)
      }
      catch (error) {
        if (finished)
          return
        finish()
        report(error)
      }
    })()

    return {
      format: target.ready.format,
      resize: (width, height, scale) => {
        const nextScale = scale > 0
          ? scale
          : 1
        const same = size.width === width && size.height === height && size.scale === nextScale
        size = { width, height, scale: nextScale }
        if (instance === undefined || same)
          return
        canvas.resolution = nextScale
        instance.renderer?.resize(width, height, nextScale)
        if (autoRender && initialized && !finished)
          renderNow?.()
      },
      destroy: finish,
    }
  }

  /** In a browser: a real `<canvas>` over the box, WebGPU first. */
  function startWeb(target: Target): Session {
    let finished = false
    let initialized = false
    let autoRender = true
    let instance: TApp | undefined
    let userCleanup: (() => void) | undefined
    let renderNow: (() => void) | undefined
    let size = { width: target.width, height: target.height }
    const element = document.createElement('canvas')
    const container = props.webContainer === false
      ? undefined
      : props.webContainer ?? document.body

    const finish = () => {
      if (finished)
        return
      finished = true
      try {
        shutDown(instance, initialized, userCleanup)
      }
      finally {
        instance = undefined
        renderNow = undefined
        element.parentNode?.removeChild(element)
      }
    }

    /** Puts the canvas over the view's box, as the platform laid it out (the NSH root taken to be at the viewport's origin). */
    const place = () => {
      if (container === undefined)
        return
      element.style.position = 'fixed'
      element.style.width = `${size.width}px`
      element.style.height = `${size.height}px`
      frame?.measure().then((measured) => {
        if (finished || measured === null)
          return
        element.style.left = `${measured.pagePosition.x}px`
        element.style.top = `${measured.pagePosition.y}px`
      })
      if (element.parentNode !== container)
        container.appendChild(element)
    }

    void (async () => {
      try {
        const pixi = resolvePixi(props.pixi)
        await ensurePixiRuntime({ pixi })
        if (finished)
          return
        place()
        const options = {
          antialias: true,
          ...props.options,
          canvas: element,
          preference: 'webgpu',
          width: target.width,
          height: target.height,
          resizeTo: undefined,
        } as Partial<PixiApplicationOptions>
        const starting = options.autoStart
        autoRender = starting !== false
        options.autoStart = false
        const application = new pixi.Application()
        instance = application
        const { cleanup: cleanupFn, renderFrame } = await bringUp(application, options, () => true, () => false, true, pixi)
        if (finished) {
          cleanupFn?.()
          try {
            application.destroy()
          }
          catch (error) {
            console.warn('[nsh-pixijs] PixiView: destroying the application threw', error)
          }
          return
        }
        initialized = true
        renderNow = renderFrame
        if (size.width !== target.width || size.height !== target.height) {
          element.style.width = `${size.width}px`
          element.style.height = `${size.height}px`
          application.renderer.resize(size.width, size.height)
        }
        userCleanup = cleanupFn
        app.set(application)
        if (autoRender)
          startApplication(application)
      }
      catch (error) {
        if (finished)
          return
        finish()
        report(error)
      }
    })()

    return {
      format: '',
      resize: (width, height) => {
        const same = size.width === width && size.height === height
        size = { width, height }
        place()
        if (instance === undefined || same)
          return
        instance.renderer?.resize(width, height)
        if (autoRender && initialized && !finished)
          renderNow?.()
      },
      destroy: finish,
    }
  }

  /** Records the latest valid target, and starts the session once there is one to start. */
  function noteTarget(): void {
    const target = targetOf(box(), native
      ? ready()
      : undefined, native)
    if (target === undefined)
      return
    lastTarget = target
    if (!readyToStart())
      readyToStart.set(true)
  }

  /** The view's box changed. */
  function onBox(next: Box): void {
    box.set(next)
    noteTarget()
  }

  /** On native, the view reported its target (and its format, again on a change). */
  function onSurfaceReady(next: PixiSurfaceReady): void {
    ready.set(next)
    if (surfaceFormat() !== next.format)
      surfaceFormat.set(next.format)
    noteTarget()
  }

  /** The `testID` names the surface (what is pressed), so it is the view's. */
  return (
    <View class={props.class} style={props.style} ref={(node) => { frame = node }}>
      {native
        ? (
            <PixiSurfaceView
              surfaceId={surface!.id}
              testID={props.testID}
              style={{
                position: 'absolute',
                top: 0,
                left: 0,
                right: 0,
                bottom: 0,
              }}
              onReady={onSurfaceReady}
              onLayout={e => onBox({ width: e.bounds.size.width, height: e.bounds.size.height })}
              {...bridge.handlers}
            />
          )
        : (
            <View
              testID={props.testID}
              style={{
                position: 'absolute',
                top: 0,
                left: 0,
                right: 0,
                bottom: 0,
              }}
              onLayout={e => onBox({ width: e.bounds.size.width, height: e.bounds.size.height })}
            />
          )}
      {props.children}
    </View>
  )
}
