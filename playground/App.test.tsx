import { expect, open, test } from 'nsh/test'

test('mounts the playground cleanly', async () => {
  const app = await open('./App.tsx')
  expect(app.texts()).toContain('nsh-pixijs playground')
  expect(app.texts()).toContain('PixiJS v8 on the GPU surface')
  expect(app.texts()).toContain('PixiJS taps: 0')

  // Headless, the GPU view draws nothing (a screenshot is refused): the
  // scene waits at its initial state with no surface frames.
  const drawn = await app.screenshot().then(
    png => png.length > 0,
    () => false,
  )
  if (drawn)
    return
  expect(app.texts()).toContain('renderer starting…')
  expect(app.texts().some(text => /^pixi surface \d+: submitted 0, presented 0$/.test(text))).toBe(true)
})

test('on a host with a GPU, the view presents PixiJS frames', async () => {
  const app = await open('./App.tsx')
  // Headless runs draw nothing (a screenshot is refused) and open no device;
  // `nsh test --target macos` does both, and is where this runs.
  const drawn = await app.screenshot().then(
    png => png.length > 0,
    () => false,
  )
  if (!drawn)
    return

  await app.waitUntil(() => {
    const texts = app.texts()
    return texts.some(text => /^renderer webgpu: \d+×\d+ @[\d.]+x, 10 stage children$/.test(text))
      && texts.some(text => /^pixi surface \d+: submitted [1-9]\d*, presented [1-9]\d*$/.test(text))
  }, { timeout: 15000 })
  const [submitted, presented] = /^pixi surface \d+: submitted (\d+), presented (\d+)$/.exec(
    app.texts().find(text => text.startsWith('pixi surface ')) ?? '',
  )!.slice(1).map(Number)
  expect(submitted).toBeGreaterThanOrEqual(1)
  expect(presented).toBeGreaterThanOrEqual(1)
  expect(presented).toBeLessThanOrEqual(submitted)
  await app.screenshot('.nsh/app-macos.png')
})
