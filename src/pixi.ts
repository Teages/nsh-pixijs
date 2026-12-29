// Dependency-injection contract for `pixi.js`.
//
// An installed NSH module (`~/.nsh/nshms/nsh-pixijs-*`) has no `node_modules/`
// of its own, and neither `tsgo` nor `nsh-bundler` walks from an installed nshm
// into the consuming app's `node_modules/`. Keeping `src/` free of bare
// `'pixi.js'` imports means any app can install `nsh-pixijs` from crates.io or
// GitHub, install its own `pixi.js`, and pass it in once with `registerPixi()`
// (or per view/app via the `pixi` prop/option).

/** Minimal structural shape of a PixiJS v8 renderer used by `nsh-pixijs`. */
export interface PixiRendererLike {
  readonly name: string
  readonly resolution: number
  readonly canvas: unknown
  readonly events?: unknown
  init: (options?: any) => Promise<void>
  resize: (width: number, height: number, resolution?: number) => void
  render: (container: any) => void
  destroy: (options?: any) => void
}

/** Minimal structural shape of a PixiJS v8 ticker used by `<PixiView>`. */
export interface PixiTickerLike {
  add: (fn: () => void, context?: unknown, priority?: number) => unknown
  remove: (fn: () => void, context?: unknown) => unknown
  stop: () => void
  start: () => void
}

/** Minimal structural shape of a PixiJS v8 `Application` instance. */
export interface PixiApplicationLike {
  renderer: PixiRendererLike
  stage: unknown
  readonly screen: { readonly width: number, readonly height: number }
  readonly ticker?: PixiTickerLike
  init: (options?: any) => Promise<void>
  render: () => void
  destroy: (rendererDestroyOptions?: any, options?: any) => void
}

/** Minimal structural shape of a PixiJS v8 application plugin. */
export interface PixiApplicationPluginLike {
  init: (this: any, options?: any) => void
}

/** Constructor shape of `pixi.js`'s `Application` class. */
export interface PixiApplicationConstructor<TApp extends PixiApplicationLike = PixiApplicationLike> {
  new (): TApp
  readonly _plugins?: readonly PixiApplicationPluginLike[]
}

/**
 * The subset of `pixi.js` that `nsh-pixijs` needs at runtime.
 *
 * Pass the whole namespace as `PIXI` (`registerPixi(PIXI)`), or only the four
 * symbols below to keep tree-shaking tight:
 * `{ Application, WebGPURenderer, DOMAdapter, CanvasTextMetrics }`.
 */
export interface PixiModule<TApp extends PixiApplicationLike = PixiApplicationLike> {
  readonly Application: PixiApplicationConstructor<TApp>
  readonly WebGPURenderer: new () => PixiRendererLike
  readonly DOMAdapter: {
    set: (adapter: any) => void
  }
  readonly CanvasTextMetrics?: {
    graphemeSegmenter?: (text: string) => string[]
  }
  readonly UPDATE_PRIORITY?: {
    readonly LOW: number
  }
}

/** Structural `Application.init` options accepted by `<PixiView>` and `createHeadlessPixiApp`. */
export interface PixiApplicationOptions {
  background?: number | string
  backgroundColor?: number | string
  backgroundAlpha?: number
  antialias?: boolean
  clearBeforeRender?: boolean
  depth?: boolean
  powerPreference?: 'low-power' | 'high-performance'
  roundPixels?: boolean
  autoStart?: boolean
  sharedTicker?: boolean
  eventMode?: string
  eventFeatures?: Record<string, boolean>
  hello?: boolean
  webgpu?: Record<string, unknown>
  [key: string]: unknown
}

let registeredPixi: PixiModule | undefined
const onRegisterHooks = new Set<(pixi: PixiModule) => void>()

/**
 * Registers the app's `pixi.js` module with `nsh-pixijs`.
 *
 * Call once at app startup (alongside `import 'pixi.js/unsafe-eval'`) before
 * mounting `<PixiView>` or calling `createHeadlessPixiApp()`. Safe to call
 * before or after `ensurePixiRuntime()`.
 */
export function registerPixi<TApp extends PixiApplicationLike>(pixi: PixiModule<TApp>): void {
  registeredPixi = pixi as PixiModule
  for (const hook of onRegisterHooks)
    hook(registeredPixi)
}

/** Returns the registered `pixi.js` module, if any. */
export function getRegisteredPixi(): PixiModule | undefined {
  return registeredPixi
}

/**
 * Resolves the `pixi.js` module from an explicit override or `registerPixi()`,
 * throwing a clear setup error if neither was provided.
 */
export function resolvePixi<TApp extends PixiApplicationLike = PixiApplicationLike>(
  override?: PixiModule<TApp>,
): PixiModule<TApp> {
  const pixi = (override ?? registeredPixi) as PixiModule<TApp> | undefined
  if (pixi === undefined) {
    throw new Error(
      'nsh-pixijs: PixiJS module is not registered. Call registerPixi(PIXI) at app startup (after importing \'pixi.js/unsafe-eval\') or pass the `pixi` prop/option.',
    )
  }
  return pixi
}

/**
 * Subscribes `bootstrap.ts` so late `registerPixi()` still wires `DOMAdapter` and `CanvasTextMetrics`.
 * @internal
 */
export function onPixiRegistered(hook: (pixi: PixiModule) => void): void {
  onRegisterHooks.add(hook)
}
