import { expect, open, test } from 'nsh/test'

test('presses the Rust counter', async () => {
  const app = await open('./App.tsx')
  expect(app.texts()).toContain('Pressed 0 times')
  await app.press('Pressed 0 times')
  await app.press('Pressed 1 times')
  expect(app.texts()).toContain('Pressed 2 times')
})

test('shows what pixi.js finds in QuickJS, and a surface waiting for its view', async () => {
  const app = await open('./App.tsx')
  // A headless run's: on a host (`nsh test --target macos`) the GPU view draws, and the surface is not waiting.
  const drawn = await app.screenshot().then(
    png => png.length > 0,
    () => false,
  )
  if (drawn) {
    return
  }
  // The probe runs once the app mounted; its summary names the bundle's version.
  await app.waitUntil(() => app.texts().some(text => text.startsWith('pixi.js ')))
  const texts = app.texts()
  expect(texts).toContain('pixi.js 8.24.0: 13 passed, 25 failed, 38 browser globals missing')
  // Every probe that threw is listed with the engine's own message.
  expect(texts).toContain('✗ DOMAdapter.get().createCanvas(8, 8): ReferenceError: document is not defined')
  expect(texts).toContain('✗ DOMAdapter.get().getNavigator(): ReferenceError: navigator is not defined')
  expect(texts).toContain('✗ new Application().init({ preference: \'webgpu\' }): ReferenceError: navigator is not defined')
  expect(texts.some(text => text.includes('does not allow unsafe-eval'))).toBe(true)
  // Headless, the GPU view draws nothing: the surface never gets a device.
  expect(texts.some(text => /^surface \d+: waiting for the view…; submitted 0, presented 0$/.test(text))).toBe(true)
})

test('on a host with a GPU, the surface view blits the frames JS draws into it', async () => {
  const app = await open('./App.tsx')
  // Headless runs draw nothing (a screenshot is refused) and open no device;
  // `nsh test --target macos` does both, and is where this runs.
  const drawn = await app.screenshot().then(
    png => png.length > 0,
    () => false,
  )
  if (!drawn) {
    return
  }
  // The view prepared its device and reported its target (a 120-point box,
  // at the target's scale, in `Bgra8Unorm`), JS drew frames into it and the
  // view blitted them: both counts grow past 0, with at most the one in flight.
  await app.waitUntil(
    () => app.texts().some(text => /^surface \d+: \d+×\d+ \w+ @[\d.]+x; submitted [1-9]\d*, presented [1-9]\d*$/.test(text)),
    { timeout: 15000 },
  )
  const captions = app.texts().filter(text => text.startsWith('surface '))
  expect(captions).toHaveLength(1)
  // e.g. `surface 1: 120×120 Bgra8Unorm @1x; submitted 530, presented 529`.
  const caption = /^surface \d+: (\d+)×(\d+) \w+ @([\d.]+)x; submitted (\d+), presented (\d+)$/.exec(captions[0])
  expect(caption).not.toBeNull()
  const [, width, height, scale, submitted, presented] = caption!
  expect(Number(width)).toBe(120 * Number(scale))
  expect(Number(height)).toBe(Number(width))
  expect(Number(submitted)).toBeGreaterThanOrEqual(1)
  expect(Number(presented)).toBeGreaterThanOrEqual(1)
  expect(Number(presented)).toBeLessThanOrEqual(Number(submitted))
  // A picture of it, for the eye (`.nsh/` is ignored).
  await app.screenshot('.nsh/surface-macos.png')
})
