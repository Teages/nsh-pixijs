// The playground's PixiJS demo: the scene of `pixi-scene.ts` in a `<PixiView>`,
// with the surface's frame counts and the renderer under it, and the circle's
// presses counted by an NSH text over the view (and by a PixiJS `Text` in the
// scene, re-rendered on every press).

import type { Application } from 'pixi.js'
import { cleanup, signal, Text, View } from 'nsh'
import { PixiView, registerPixi } from 'nsh-pixijs'
import { PixiSurface } from 'nsh-pixijs/native'
import * as PIXI from 'pixi.js'
import { buildPixiScene, SCENE_COLORS } from './pixi-scene'
import 'pixi.js/unsafe-eval'

registerPixi(PIXI)

/**
 * A PixiJS v8 scene in a `<PixiView>`: Graphics, a blurred PNG sprite, a
 * masked pattern, an interactive circle, and text (`Text` with a stroke, a
 * drop shadow, a `FillGradient` and word wrapping, a live counter, and a
 * `BitmapText`), with the surface's frame counts and the renderer under it,
 * and the circle's presses (PixiJS's own hit testing) counted by an NSH text
 * over the view.
 */
export function PixiSceneDemo() {
  const surface = new PixiSurface()
  const taps = signal(0)
  const status = signal('starting…')
  const frames = signal({ submitted: 0, presented: 0 })
  // Read every display frame (the component's own loop, not an effect's: a write from one of those runs the graph again).
  let frame = 0
  const tick = () => {
    frames.set({ submitted: surface.submittedFrames, presented: surface.presentedFrames })
    frame = requestAnimationFrame(tick)
  }
  frame = requestAnimationFrame(tick)
  cleanup(() => cancelAnimationFrame(frame))
  // The scene first, then the status over it (the renderer under it, and the stage's size).
  const onReady = async (app: Application) => {
    const dispose = await buildPixiScene(app, () => taps.set(taps() + 1))
    const renderer = app.renderer
    status.set(`${renderer.name}: ${app.screen.width}×${app.screen.height} @${renderer.resolution}x, ${app.stage.children.length} stage children`)
    return dispose
  }
  return (
    <View class="w-full max-w-[480px] items-start gap-2">
      <Text class="text-sm font-medium text-foreground">PixiJS v8 on the GPU surface</Text>
      <PixiView<Application>
        testID="pixi"
        surface={surface}
        style={{ width: '100%', height: 240, borderRadius: 12 }}
        options={{ background: SCENE_COLORS.background }}
        onReady={onReady}
        onError={error => status.set(`error: ${String(error)}`)}
      >
        <Text testID="pixi-taps" class="px-2 py-1 text-sm font-bold text-white">{`PixiJS taps: ${taps()}`}</Text>
      </PixiView>
      <Text testID="pixi-status" class="text-xs text-muted-foreground">{`renderer ${status()}`}</Text>
      <Text testID="pixi-frames" class="text-xs text-muted-foreground">{`pixi surface ${surface.id}: submitted ${frames().submitted}, presented ${frames().presented}`}</Text>
    </View>
  )
}
