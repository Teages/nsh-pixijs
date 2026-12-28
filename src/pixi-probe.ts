// What `pixi.js` finds to work with in NSH's QuickJS, which has no DOM:
// a probe an app or a test runs once, recording what works and exactly what
// throws, so the integration knows what to give PixiJS (a `DOMAdapter`, a
// `navigator.gpu`...) before any renderer is written against it.
//
// It runs in three stages, each recording what the stage before could not
// reach: as bundled; after `pixi.js/unsafe-eval` (NSH's QuickJS has no
// `new Function`, which every renderer's constructor checks); and with a
// stand-in `DOMAdapter` and canvas, to see what else a renderer asks of a
// browser.

// `pixi.js` ships no types for its `unsafe-eval` entry: `pixi-unsafe-eval.d.ts` declares it.
/// <reference path="./pixi-unsafe-eval.d.ts" />
import type { Adapter } from 'pixi.js'
import {
  Application,
  Color,
  Container,
  DOMAdapter,
  Graphics,
  isMobile,
  Rectangle,
  Sprite,
  Text,
  Texture,
  unsafeEvalSupported,
  VERSION,
  WebGPURenderer,
} from 'pixi.js'

/** One probe's outcome. */
export interface PixiProbeCheck {
  /** What was probed (`"DOMAdapter.get().createCanvas()"`). */
  name: string
  /** Whether it ran to the end without throwing (a rejected promise threw). */
  ok: boolean
  /** What it saw: the value it returned, or the error's `name: message`. */
  detail: string
  /** The error's stack, as the engine wrote it (when it threw). */
  stack?: string
  /** How long it took, in milliseconds. */
  ms: number
}

/** A browser global PixiJS touches, and whether this engine has it. */
export interface PixiProbeGlobal {
  name: string
  present: boolean
}

/** A stage of the probe and its checks. */
export interface PixiProbeStage {
  /** The stage: what it runs with (`"as bundled"`, `"with pixi.js/unsafe-eval"`). */
  name: string
  /** Its checks, in the order they ran. */
  checks: PixiProbeCheck[]
}

/** All the probes' outcomes. */
export interface PixiProbeReport {
  /** The `VERSION` of the `pixi.js` bundled. */
  version: string
  /** The browser globals PixiJS assumes, and which of them are missing here. */
  globals: PixiProbeGlobal[]
  /** The stages, in order. */
  stages: PixiProbeStage[]
  /** Every check, in order. */
  checks: PixiProbeCheck[]
  /** How many checks ran without throwing. */
  passed: number
  /** How many threw. */
  failed: number
}

/**
 * The globals a browser gives PixiJS and NSH's QuickJS, having no DOM, may
 * not: the ones `pixi.js` reads (`document`, `navigator`, the canvas and
 * context constructors, `window`, `addEventListener` on the global), with
 * the general-purpose ones it also uses (`fetch`, `Blob`, `URL`,
 * `AbortController`) for comparison.
 */
const BROWSER_GLOBALS = [
  'window',
  'self',
  'document',
  'navigator',
  'location',
  'screen',
  'history',
  'addEventListener',
  'removeEventListener',
  'PointerEvent',
  'Image',
  'DOMParser',
  'HTMLCanvasElement',
  'OffscreenCanvas',
  'ImageBitmap',
  'createImageBitmap',
  'CanvasRenderingContext2D',
  'WebGLRenderingContext',
  'WebGL2RenderingContext',
  'GPUCanvasContext',
  'GPU',
  'HTMLElement',
  'HTMLVideoElement',
  'FontFace',
  'FontFaceSet',
  'Worker',
  'Audio',
  'requestAnimationFrame',
  'requestIdleCallback',
  'matchMedia',
  'ResizeObserver',
  'IntersectionObserver',
  'MutationObserver',
  'indexedDB',
  'localStorage',
  'fetch',
  'Blob',
  'URL',
  'AbortController',
  'TextEncoder',
  'structuredClone',
  'MessageChannel',
  'WebAssembly',
  'DOMException',
  'Event',
  'EventTarget',
  'crypto',
  'performance',
] as const

/** How long an async probe may take before it counts as hung. */
const ASYNC_TIMEOUT_MS = 2000

function has(name: string): boolean {
  try {
    return typeof (globalThis as Record<string, unknown>)[name] !== 'undefined'
  }
  catch {
    return false
  }
}

/** The globals, with `navigator.gpu` after `navigator`: what PixiJS's WebGPU path reads. */
function probeGlobals(): PixiProbeGlobal[] {
  const globals: PixiProbeGlobal[] = []
  for (const name of BROWSER_GLOBALS) {
    globals.push({
      name,
      present: has(name),
    })
    if (name === 'navigator') {
      const navigator = (globalThis as Record<string, any>).navigator
      globals.push({
        name: 'navigator.gpu',
        present: typeof navigator === 'object' && navigator !== null && !!navigator.gpu,
      })
    }
  }
  return globals
}

function errorText(error: unknown): Pick<PixiProbeCheck, 'detail' | 'stack'> {
  if (error instanceof Error) {
    return { detail: `${error.name}: ${error.message}`, stack: error.stack }
  }
  return { detail: `thrown: ${String(error)}` }
}

function describe(value: unknown): string {
  if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean' || value == null) {
    return String(value)
  }
  if (Array.isArray(value)) {
    return `[${value.map(describe).join(', ')}]`
  }
  if (typeof value === 'object' && value !== null) {
    const named = value as { constructor?: { name?: string } }
    return named.constructor?.name === 'Object'
      ? `{${Object.keys(value).join(', ')}}`
      : (named.constructor?.name ?? 'object')
  }
  return String(value)
}

/** Runs `probe`, recording what it returns or throws. */
function check(name: string, probe: () => unknown): PixiProbeCheck {
  const started = performance.now()
  try {
    return {
      name,
      ok: true,
      detail: describe(probe()),
      ms: performance.now() - started,
    }
  }
  catch (error) {
    return {
      name,
      ok: false,
      ...errorText(error),
      ms: performance.now() - started,
    }
  }
}

/**
 * Runs `probe`, a promise, recording what it resolves to or rejects with;
 * a probe still pending after `ASYNC_TIMEOUT_MS` is recorded as hung.
 */
async function checkAsync(name: string, probe: () => PromiseLike<unknown>): Promise<PixiProbeCheck> {
  const started = performance.now()
  let timer: number | undefined
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(
      () => reject(new Error(`no result after ${ASYNC_TIMEOUT_MS} ms`)),
      ASYNC_TIMEOUT_MS,
    )
  })
  try {
    const value = await Promise.race([
      Promise.resolve().then(probe),
      timeout,
    ])
    return {
      name,
      ok: true,
      detail: describe(value),
      ms: performance.now() - started,
    }
  }
  catch (error) {
    return {
      name,
      ok: false,
      ...errorText(error),
      ms: performance.now() - started,
    }
  }
  finally {
    if (timer !== undefined)
      clearTimeout(timer)
  }
}

/**
 * A 2D context stand-in: every method a no-op answering what PixiJS reads
 * (`measureText`, `getLineDash`, `getImageData`), for the one probe of what
 * the canvas renderer asks after a context.
 */
function fakeContext(): Record<string, unknown> {
  const answers: Record<string, unknown> = {
    canvas: null,
    measureText: () => ({
      width: 8,
      actualBoundingBoxAscent: 8,
      actualBoundingBoxDescent: 2,
      fontBoundingBoxAscent: 8,
      fontBoundingBoxDescent: 2,
    }),
    getLineDash: () => [],
    getImageData: () => ({
      data: new Uint8ClampedArray(4),
      width: 1,
      height: 1,
    }),
    createLinearGradient: () => ({
      addColorStop() {},
    }),
    createPattern: () => null,
    isPointInPath: () => false,
  }
  return new Proxy(answers, {
    get: (target, key) => typeof key === 'string' && key in target
      ? target[key]
      : () => undefined,
  })
}

/**
 * A canvas stand-in: what a `DOMAdapter` of NSH's would hand out. It has
 * no contexts unless asked for one (NSH draws with the GPU, not a 2D or
 * WebGL context).
 */
class FakeCanvas {
  width: number
  height: number
  readonly style: Record<string, string> = {}
  private readonly context2d: boolean
  constructor(width = 8, height = 8, context2d = false) {
    this.width = width
    this.height = height
    this.context2d = context2d
  }

  getContext(name: string): Record<string, unknown> | null {
    return this.context2d && name === '2d'
      ? fakeContext()
      : null
  }

  addEventListener(): void {}
  removeEventListener(): void {}
  getBoundingClientRect(): { x: number, y: number, width: number, height: number, top: number, left: number } {
    return {
      x: 0,
      y: 0,
      width: this.width,
      height: this.height,
      top: 0,
      left: 0,
    }
  }
}

/**
 * The stand-in `DOMAdapter` for an engine with no DOM: canvases of NSH's own,
 * a navigator without WebGPU, no contexts, no fonts.
 */
const stubAdapter = {
  createCanvas: (width = 8, height = 8) => new FakeCanvas(width, height),
  createImage: () => new FakeCanvas(),
  getCanvasRenderingContext2D: () => null,
  getWebGLRenderingContext: () => null,
  getNavigator: () => ({ userAgent: 'nsh-quickjs', gpu: undefined }),
  getBaseUrl: () => 'file:///',
  getFontFaceSet: () => undefined,
  fetch: (url: string, options?: RequestInit) => fetch(url, options),
  parseXML: (_xml: string) => {
    throw new Error('parseXML: no DOMParser')
  },
}

/**
 * The probes that need nothing but the module: the scene graph and the
 * environment as bundled.
 */
function bundledChecks(): PixiProbeCheck[] {
  const container = new Container()
  const graphics = new Graphics()
  const texture = new Texture()
  const sprite = new Sprite(texture)
  return [
    check('import \'pixi.js\': VERSION', () => VERSION),
    check('DOMAdapter.get()', () => DOMAdapter.get()),
    check('new Container()', () => `${container.constructor.name}, ${container.children.length} children`),
    check('container.position / rotation / scale / getBounds()', () => {
      container.position.set(10, 20)
      container.rotation = Math.PI / 4
      container.scale.set(2, 3)
      container.updateLocalTransform()
      const bounds = container.getBounds()
      return `localTransform [${container.localTransform.toString()}], bounds ${bounds.width}x${bounds.height} at ${bounds.x},${bounds.y}`
    }),
    check('new Graphics().rect().fill().circle().stroke()', () => {
      graphics.rect(0, 0, 50, 50).fill(0xFF0000).circle(25, 25, 10).stroke({ width: 2, color: 0x00FF00 })
      return `${graphics.context.instructions.length} instructions, bounds ${JSON.stringify(graphics.bounds)}`
    }),
    check('new Texture() / new Sprite(texture) / addChild', () => {
      sprite.anchor.set(0.5, 0.5)
      container.addChild(sprite)
      return `Texture ${texture.width}x${texture.height}, Sprite anchor ${sprite.anchor.x},${sprite.anchor.y}, ${container.children.length} child`
    }),
    check('new Color().toHex() / new Rectangle()', () => `${new Color(0xFF8800).toHex()}, ${new Rectangle(0, 0, 10, 20)}`),
    check('unsafeEvalSupported() (new Function)', () => unsafeEvalSupported()),
    check('isMobile (from globalThis.navigator)', () => `apple.phone ${isMobile.apple.phone}, android.phone ${isMobile.android.phone}, phone ${isMobile.phone}, tablet ${isMobile.tablet}`),
    check('new Text({ text }).getLocalBounds() (measures with a 2D context)', () => {
      const text = new Text({ text: 'hi' })
      return `${text.constructor.name}, bounds ${JSON.stringify(text.getLocalBounds())}`
    }),
    check('DOMAdapter.get().createCanvas(8, 8)', () => {
      const canvas = DOMAdapter.get().createCanvas(8, 8)
      return `${canvas.constructor.name} ${canvas.width}x${canvas.height}`
    }),
    check('DOMAdapter.get().getNavigator()', () => DOMAdapter.get().getNavigator().constructor.name),
    check('DOMAdapter.get().getWebGLRenderingContext()', () => `${DOMAdapter.get().getWebGLRenderingContext()}`),
    check('DOMAdapter.get().getCanvasRenderingContext2D()', () => `${DOMAdapter.get().getCanvasRenderingContext2D()}`),
    check('DOMAdapter.get().createImage()', () => DOMAdapter.get().createImage().constructor.name),
    check('DOMAdapter.get().getBaseUrl()', () => DOMAdapter.get().getBaseUrl()),
    check('DOMAdapter.get().getFontFaceSet()', () => `${DOMAdapter.get().getFontFaceSet()?.constructor.name ?? 'undefined'}`),
    check('DOMAdapter.get().parseXML(\'<a/>\')', () => DOMAdapter.get().parseXML('<a/>').constructor.name),
  ]
}

/**
 * The renderers as bundled: what their constructors and `init` ask of
 * the environment before any DOM is touched.
 */
async function bundledRendererChecks(): Promise<PixiProbeCheck[]> {
  return [
    await checkAsync('new WebGPURenderer().init({ width, height })', () => new WebGPURenderer().init({ width: 8, height: 8 })),
    await checkAsync('new Application().init({ preference: \'webgpu\' })', () => new Application().init({ preference: 'webgpu', width: 8, height: 8 })),
    await checkAsync('new Application().init({ preference: \'webgl\' })', () => new Application().init({ preference: 'webgl', width: 8, height: 8 })),
    await checkAsync('new Application().init({ preference: \'canvas\' })', () => new Application().init({ preference: 'canvas', width: 8, height: 8 })),
    await checkAsync('new Application().init({}) (auto-detect)', () => new Application().init({ width: 8, height: 8 })),
  ]
}

/**
 * Once `pixi.js/unsafe-eval` is imported: the renderers construct, and
 * `init` gets as far as the canvas and the navigator.
 */
async function unsafeEvalChecks(canvas: FakeCanvas): Promise<PixiProbeCheck[]> {
  return [
    await checkAsync('import(\'pixi.js/unsafe-eval\')', async () => {
      await import('pixi.js/unsafe-eval')
      return `installed; unsafeEvalSupported() is still ${unsafeEvalSupported()}`
    }),
    check('new WebGPURenderer() (constructor)', () => `${new WebGPURenderer().constructor.name} made`),
    await checkAsync('new WebGPURenderer().init({ width, height })', () => new WebGPURenderer().init({ width: 8, height: 8 })),
    await checkAsync('new WebGPURenderer().init({ canvas })', () => new WebGPURenderer().init({ canvas: canvas as any })),
    await checkAsync('new Application().init({ preference: \'canvas\' })', () => new Application().init({ preference: 'canvas', width: 8, height: 8 })),
    await checkAsync('new Application().init({ preference: \'canvas\', canvas })', () => new Application().init({ preference: 'canvas', canvas: canvas as any })),
    await checkAsync('new Application().init({ preference: \'webgpu\', canvas })', () => new Application().init({ preference: 'webgpu', canvas: canvas as any })),
  ]
}

/**
 * With a stand-in `DOMAdapter` and one of its canvases: how far
 * `Application.init` gets before it asks for a browser's DOM directly.
 */
async function stubChecks(canvas: FakeCanvas): Promise<PixiProbeCheck[]> {
  const init = (view: FakeCanvas, options: Record<string, unknown>) => new Application().init({ canvas: view as any, ...options })
  const withContext = new FakeCanvas(8, 8, true)
  return [
    check('DOMAdapter.set(stub)', () => {
      setStandInAdapter(stubAdapter as any)
      return `DOMAdapter.get() is {${Object.keys(DOMAdapter.get()).join(', ')}}`
    }),
    await checkAsync('new Application().init({ preference: \'canvas\', canvas })', () => init(canvas, { preference: 'canvas' })),
    await checkAsync('new Application().init({ preference: \'webgpu\', canvas })', () => init(canvas, { preference: 'webgpu' })),
    await checkAsync('new Application().init({ preference: \'webgl\', canvas })', () => init(canvas, { preference: 'webgl' })),
    await checkAsync('new Application().init({ canvas }) (auto-detect)', () => init(canvas, {})),
    check('DOMAdapter.set(stub whose canvases answer getContext(\'2d\'))', () => {
      setStandInAdapter({
        ...stubAdapter,
        createCanvas: (width = 8, height = 8) => new FakeCanvas(width, height, true),
      } as any)
      return 'set'
    }),
    await checkAsync('new Application().init({ preference: \'canvas\', canvas with a 2D context })', () => init(withContext, { preference: 'canvas' })),
    await checkAsync('new Application().init({ preference: \'canvas\', canvas with a 2D context, eventMode: \'none\' })', () => init(withContext, { preference: 'canvas', eventMode: 'none' })),
  ]
}

/** The names of the globals `report` found missing. */
export function missingGlobals(report: PixiProbeReport): string[] {
  return report.globals.filter(g => !g.present).map(g => g.name)
}

/** The checks whose name contains `part`, in order. */
export function findChecks(report: PixiProbeReport, part: string): PixiProbeCheck[] {
  return report.checks.filter(check => check.name.includes(part))
}

/** The one check whose name contains `part`; throws when there is not exactly one. */
export function findCheck(report: PixiProbeReport, part: string): PixiProbeCheck {
  const found = findChecks(report, part)
  if (found.length !== 1) {
    throw new Error(`${found.length} checks contain ${JSON.stringify(part)}, not one:\n${found.map(check => `  ${check.name}`).join('\n')}`)
  }
  return found[0]
}

/** The stand-in adapters the probe set, to put back what it found if its own is still there once it is done. */
let standInAdapter: Adapter | undefined

/** `DOMAdapter.set(adapter)`, remembered as the probe's own. */
function setStandInAdapter(adapter: Adapter): void {
  DOMAdapter.set(adapter)
  standInAdapter = adapter
}

/**
 * Runs every probe against the bundled `pixi.js` in this engine, each in
 * its own `try`/`catch`: nothing here throws, and a probe that hangs (a
 * renderer waiting on a canvas that never has a size) is recorded after
 * two seconds. The report is plain data, for a component to show or a test
 * to assert on.
 *
 * It leaves `pixi.js/unsafe-eval` installed (what an NSH integration does
 * anyway). The stand-in `DOMAdapter` of its last stage is put back to the
 * one it found, unless an integration (`ensurePixiRuntime`) set its own
 * meanwhile: with a `PixiView` mounting as the probe runs (the playground's
 * app), the canvases `pixi.js` makes for its text stay the integration's.
 */
export async function runPixiProbe(): Promise<PixiProbeReport> {
  const canvas = new FakeCanvas()
  const adapterBefore = DOMAdapter.get()
  standInAdapter = undefined
  try {
    const stages: PixiProbeStage[] = [
      {
        name: 'as bundled',
        checks: [
          ...bundledChecks(),
          ...(await bundledRendererChecks()),
        ],
      },
      { name: 'with pixi.js/unsafe-eval', checks: await unsafeEvalChecks(canvas) },
      { name: 'with a stub DOMAdapter', checks: await stubChecks(canvas) },
    ]
    const checks = stages.flatMap(stage => stage.checks)
    const passed = checks.filter(check => check.ok).length
    return {
      version: VERSION,
      globals: probeGlobals(),
      stages,
      checks,
      passed,
      failed: checks.length - passed,
    }
  }
  finally {
    if (standInAdapter !== undefined && DOMAdapter.get() === standInAdapter)
      DOMAdapter.set(adapterBefore)
  }
}
