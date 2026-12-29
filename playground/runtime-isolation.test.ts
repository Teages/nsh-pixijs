// Importing `nsh-pixijs` must not touch the engine's globals until
// `ensurePixiRuntime()` is called, and a surface with no view yet must stay
// unready and dispose cleanly.

import { ensurePixiRuntime } from 'nsh-pixijs'
import { PixiSurface } from 'nsh-pixijs/native'
import { expect, test } from 'nsh/test'

test('importing nsh-pixijs leaves browser globals absent until ensurePixiRuntime runs', async () => {
  const names = [
    'window',
    'document',
    'navigator',
    'Image',
    'OffscreenCanvas',
    'FontFace',
    'DOMParser',
    'createImageBitmap',
    'ImageBitmap',
  ]
  for (const name of names)
    expect(typeof (globalThis as Record<string, unknown>)[name]).toBe('undefined')
  expect(typeof (globalThis as { Intl?: { Segmenter?: unknown } }).Intl?.Segmenter).toBe('undefined')

  await ensurePixiRuntime()

  // `window` is deliberately not installed: PixiJS's DOMAdapter is NSH's,
  // and a fake window would make PixiJS take browser code paths.
  for (const name of names.filter(name => name !== 'window'))
    expect(typeof (globalThis as Record<string, unknown>)[name]).not.toBe('undefined')
  expect(typeof (globalThis as { Intl?: { Segmenter?: unknown } }).Intl?.Segmenter).toBe('function')
})

test('an unmounted surface starts not ready and disposes cleanly', () => {
  // Under `--target` the native module runs in the app alone, and this is a
  // headless run's test.
  let surface: PixiSurface
  try {
    surface = new PixiSurface()
  }
  catch (error) {
    if (String(error).includes('--target'))
      return
    throw error
  }
  expect(surface.isReady).toBe(false)
  expect(surface.deviceGeneration).toBe(0)
  expect(surface.width).toBe(0)
  expect(surface.height).toBe(0)
  expect(surface.format).toBe('')
  expect(surface.submittedFrames).toBe(0)
  expect(surface.presentedFrames).toBe(0)
  surface.dispose()
})
