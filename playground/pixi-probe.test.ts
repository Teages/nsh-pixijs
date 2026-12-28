import type { PixiProbeReport } from 'nsh-pixijs'
import { findCheck, missingGlobals, runPixiProbe } from 'nsh-pixijs'
import { PixiSurface } from 'nsh-pixijs/native'
import { beforeAll, expect, test } from 'nsh/test'

// The probe changes `pixi.js` for its engine (it installs
// `pixi.js/unsafe-eval` and a stand-in `DOMAdapter`), so it runs once here
// and its report is what the tests read.
let report: PixiProbeReport

beforeAll(async () => {
  report = await runPixiProbe()
})

/** The checks of stage `name`, as `name: detail` (`✓`/`✗` in front). */
function lines(name: string): string[] {
  const stage = report.stages.find(stage => stage.name === name)
  if (stage === undefined) {
    throw new Error(`no stage ${name}; the stages are ${report.stages.map(stage => stage.name).join(', ')}`)
  }
  return stage.checks.map(check => `${check.ok ? '✓' : '✗'} ${check.name}: ${check.detail}`)
}

test('pixi.js 8 bundles into nsh and its scene graph runs in QuickJS as bundled', () => {
  // Every check was recorded, none threw out of the probe.
  expect(report.checks).toHaveLength(report.passed + report.failed)
  expect(report.stages.map(stage => stage.name)).toEqual(['as bundled', 'with pixi.js/unsafe-eval', 'with a stub DOMAdapter'])
  // The module imported and evaluated: its version is what the bundle has.
  expect(report.version).toMatch(/^8\.\d+\.\d+$/)
  expect(findCheck(report, 'VERSION').detail).toBe(report.version)
  // Containers, graphics, sprites, textures, colors and maths are plain data:
  // they work with no DOM at all.
  expect(lines('as bundled').filter(line => line.startsWith('✓'))).toEqual([
    '✓ import \'pixi.js\': VERSION: 8.24.0',
    '✓ DOMAdapter.get(): {createCanvas, createImage, getCanvasRenderingContext2D, getWebGLRenderingContext, getNavigator, getBaseUrl, getFontFaceSet, fetch, parseXML}',
    '✓ new Container(): Container, 0 children',
    '✓ container.position / rotation / scale / getBounds(): localTransform [[pixi.js:Matrix a=1.4142135623730951 b=1.414213562373095 c=-2.1213203435596424 d=2.121320343559643 tx=10 ty=20]], bounds 0x0 at 0,0',
    '✓ new Graphics().rect().fill().circle().stroke(): 2 instructions, bounds {"minX":0,"minY":0,"maxX":50,"maxY":50,"matrix":{"array":null,"a":1,"b":0,"c":0,"d":1,"tx":0,"ty":0}}',
    '✓ new Texture() / new Sprite(texture) / addChild: Texture 1x1, Sprite anchor 0.5,0.5, 1 child',
    '✓ new Color().toHex() / new Rectangle(): #ff8800, [pixi.js/math:Rectangle x=0 y=0 width=10 height=20]',
    '✓ unsafeEvalSupported() (new Function): false',
    '✓ isMobile (from globalThis.navigator): apple.phone false, android.phone false, phone false, tablet false',
  ])
})

test('what the bundled DOMAdapter and renderers ask of a browser, missing in QuickJS', () => {
  // Exactly what throws as bundled, with QuickJS's own messages: every read of
  // a DOM global is a ReferenceError naming it, and every renderer's
  // constructor refuses an engine without `new Function` before any DOM is read.
  expect(lines('as bundled').filter(line => line.startsWith('✗'))).toEqual([
    '✗ new Text({ text }).getLocalBounds() (measures with a 2D context): ReferenceError: document is not defined',
    '✗ DOMAdapter.get().createCanvas(8, 8): ReferenceError: document is not defined',
    '✗ DOMAdapter.get().getNavigator(): ReferenceError: navigator is not defined',
    '✗ DOMAdapter.get().getWebGLRenderingContext(): ReferenceError: WebGLRenderingContext is not defined',
    '✗ DOMAdapter.get().getCanvasRenderingContext2D(): ReferenceError: CanvasRenderingContext2D is not defined',
    '✗ DOMAdapter.get().createImage(): ReferenceError: Image is not defined',
    '✗ DOMAdapter.get().getBaseUrl(): ReferenceError: document is not defined',
    '✗ DOMAdapter.get().getFontFaceSet(): ReferenceError: document is not defined',
    '✗ DOMAdapter.get().parseXML(\'<a/>\'): ReferenceError: DOMParser is not defined',
    '✗ new WebGPURenderer().init({ width, height }): Error: Current environment does not allow unsafe-eval, please use pixi.js/unsafe-eval module to enable support.',
    '✗ new Application().init({ preference: \'webgpu\' }): ReferenceError: navigator is not defined',
    '✗ new Application().init({ preference: \'webgl\' }): ReferenceError: navigator is not defined',
    '✗ new Application().init({ preference: \'canvas\' }): Error: Current environment does not allow unsafe-eval, please use pixi.js/unsafe-eval module to enable support.',
    '✗ new Application().init({}) (auto-detect): ReferenceError: navigator is not defined',
  ])
  // The stacks name the adapter's own functions, in the bundle.
  expect(findCheck(report, 'createCanvas(8, 8)').stack).toContain('at createCanvas (bundle.js:')
  expect(findCheck(report, 'getNavigator()').stack).toContain('at getNavigator (bundle.js:')
  // The globals a browser has and this engine does not, and the ones it has.
  expect(missingGlobals(report)).toEqual([
    'window',
    'self',
    'document',
    'navigator',
    'navigator.gpu',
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
    'requestIdleCallback',
    'matchMedia',
    'ResizeObserver',
    'IntersectionObserver',
    'MutationObserver',
    'indexedDB',
    'localStorage',
    'structuredClone',
    'MessageChannel',
    'WebAssembly',
  ])
  expect(report.globals.filter(g => g.present).map(g => g.name)).toEqual([
    'requestAnimationFrame',
    'fetch',
    'Blob',
    'URL',
    'AbortController',
    'TextEncoder',
    'DOMException',
    'Event',
    'EventTarget',
    'crypto',
    'performance',
  ])
})

test('what unlocks the renderers: pixi.js/unsafe-eval, then a canvas, a 2D context and a navigator', () => {
  // `pixi.js/unsafe-eval` imports (a dynamic import the bundle keeps) and
  // the WebGPU renderer constructs; `init` then reads `document` for its
  // canvas, or `navigator.gpu` for the canvas given.
  expect(lines('with pixi.js/unsafe-eval')).toEqual([
    '✓ import(\'pixi.js/unsafe-eval\'): installed; unsafeEvalSupported() is still false',
    '✓ new WebGPURenderer() (constructor): WebGPURenderer made',
    '✗ new WebGPURenderer().init({ width, height }): ReferenceError: document is not defined',
    '✗ new WebGPURenderer().init({ canvas }): ReferenceError: navigator is not defined',
    '✗ new Application().init({ preference: \'canvas\' }): ReferenceError: document is not defined',
    '✗ new Application().init({ preference: \'canvas\', canvas }): TypeError: cannot read property \'imageSmoothingEnabled\' of null',
    '✗ new Application().init({ preference: \'webgpu\', canvas }): ReferenceError: navigator is not defined',
  ])
  // With a DOMAdapter of NSH's own, every preference falls through to the
  // canvas renderer (no `navigator.gpu`, no WebGL), which needs a 2D context;
  // with one, the EventSystem reads `navigator`: it wants a browser's events.
  expect(lines('with a stub DOMAdapter')).toEqual([
    '✓ DOMAdapter.set(stub): DOMAdapter.get() is {createCanvas, createImage, getCanvasRenderingContext2D, getWebGLRenderingContext, getNavigator, getBaseUrl, getFontFaceSet, fetch, parseXML}',
    '✗ new Application().init({ preference: \'canvas\', canvas }): TypeError: cannot read property \'imageSmoothingEnabled\' of null',
    '✗ new Application().init({ preference: \'webgpu\', canvas }): TypeError: cannot read property \'imageSmoothingEnabled\' of null',
    '✗ new Application().init({ preference: \'webgl\', canvas }): TypeError: cannot read property \'imageSmoothingEnabled\' of null',
    '✗ new Application().init({ canvas }) (auto-detect): TypeError: cannot read property \'imageSmoothingEnabled\' of null',
    '✓ DOMAdapter.set(stub whose canvases answer getContext(\'2d\')): set',
    '✗ new Application().init({ preference: \'canvas\', canvas with a 2D context }): TypeError: cannot read property \'msPointerEnabled\' of undefined',
    '✗ new Application().init({ preference: \'canvas\', canvas with a 2D context, eventMode: \'none\' }): TypeError: cannot read property \'msPointerEnabled\' of undefined',
  ])
  expect(findCheck(report, 'canvas with a 2D context })').stack).toContain('at _addEvents (bundle.js:')
  // The totals count every stage: 9 + 2 + 2 passed, 14 + 5 + 6 failed.
  expect(report.checks).toHaveLength(38)
  expect(report.passed).toBe(13)
  expect(report.failed).toBe(25)
})

test('a surface with no view yet is not ready, and draws nothing', () => {
  // Headless, no GPU view is drawn, so the surface never gets a device. (Under `--target`
  // the native module runs in the app alone, and this is a headless run's test.)
  let surface: PixiSurface
  let other: PixiSurface
  try {
    surface = new PixiSurface()
    other = new PixiSurface()
  }
  catch (error) {
    if (String(error).includes('--target'))
      return
    throw error
  }
  expect(typeof surface.id).toBe('number')
  expect(other.id).not.toBe(surface.id)
  expect(surface.isReady).toBe(false)
  expect(surface.deviceGeneration).toBe(0)
  expect(surface.width).toBe(0)
  expect(surface.height).toBe(0)
  expect(surface.format).toBe('')
  expect(surface.renderTestFrame(0.5)).toBe(false)
  expect(surface.submittedFrames).toBe(0)
  expect(surface.presentedFrames).toBe(0)
  surface.dispose()
})
