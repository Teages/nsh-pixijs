// The TSX of `nsh-pixijs`: helpers written on top of the Rust in
// `ext/nsh-pixijs/src/`, exported to apps as `nsh-pixijs` (`nsh.json`
// "exports").

/// <reference path="./globals.d.ts" />
import { cleanup, effect, resource, Scroll, signal, Text, View } from 'nsh'
import { Counter, PixiSurface } from 'nsh-pixijs/native'
import { missingGlobals, runPixiProbe } from './pixi-probe'
import { PixiSurfaceView } from './PixiView'

export { nshPixiAdapter, VirtualCanvas } from './adapter'
export { createImageBitmap, ensurePixiRuntime, Image, ImageBitmap, ImageData } from './bootstrap'
export type { ImageBitmapSource } from './bootstrap'
export { NshCanvasGradient, NshCanvasPattern, NshCanvasRenderingContext2D } from './canvas2d'
export type { NshCanvasGradientJson, NshCanvasGradientStop, NshImageData, NshTextMetrics } from './canvas2d'
export { hasBrowserDom } from './env'
export { PixiEventBridge } from './events'
export type { PixiEventHandlers } from './events'
export { FontFace, FontFaceSet, getInstalledFontFamilies, hasSystemFonts, registerFont } from './fonts'
export type { FontFaceDescriptors, FontFaceSource } from './fonts'
export { nshGpuBackend } from './gpu/backend'
export type { HostGpuBackend, HostGpuDevice } from './gpu/backend'
export { GPUBufferUsage, GPUColorWrite, GPUMapMode, GPUShaderStage, GPUTextureUsage } from './gpu/constants'
export { createWebGPUDevice, GpuError } from './gpu/webgpu-proxy'
export type { GpuDevice, WebGPUDevice } from './gpu/webgpu-proxy'
export { createHeadlessPixiApp } from './headless'
export type { HeadlessPixiApp, HeadlessPixiAppOptions } from './headless'
export { findCheck, findChecks, missingGlobals, runPixiProbe } from './pixi-probe'
export type { PixiProbeCheck, PixiProbeGlobal, PixiProbeReport, PixiProbeStage } from './pixi-probe'
// PixiJS v8 on native: the view, the runtime, the adapter, the event bridge, the canvas 2D context, the fonts, the XML parser and the WebGPU proxy.
export { PixiSurfaceView, PixiView } from './PixiView'
export type { PixiReadyResult, PixiSurfaceReady, PixiViewProps } from './PixiView'
export { parseXML } from './xml'
export type { XmlDocument, XmlElement, XmlNode, XmlText } from './xml'

/**
 * A press adds one to a count kept in Rust.
 *
 * The component runs once, so its `Counter` is the press's state; `count`
 * mirrors the Rust value in a signal, and `increment` returns the new count.
 */
export function CounterButton(props: { label?: string }) {
  const counter = new Counter()
  const count = signal(counter.count)
  return (
    <View class="items-start gap-2">
      <Text class="text-sm text-muted-foreground">
        {props.label ?? 'Counter'}
      </Text>
      <View
        role="button"
        class="rounded-lg bg-primary px-4 py-2 active:bg-primary/90"
        onPress={() => count.set(counter.increment())}
      >
        <Text class="text-primary-foreground">{`Pressed ${count()} times`}</Text>
      </View>
    </View>
  )
}

/**
 * What the bundled `pixi.js` finds to work with in this engine
 * (`runPixiProbe`), run once: its version, how many probes passed, and
 * every probe that threw with the engine's own message.
 */
export function PixiProbeStatus(props: { height?: number }) {
  const report = resource(() => runPixiProbe())
  const errored = () => report.error() !== undefined
  const summary = () => {
    if (report.loading()) {
      return 'Probing pixi.js…'
    }
    if (errored()) {
      return `The probe threw: ${String(report.error())}`
    }
    const value = report()
    if (value === undefined) {
      return 'The probe reported nothing'
    }
    return `pixi.js ${value.version}: ${value.passed} passed, ${value.failed} failed, ${missingGlobals(value).length} browser globals missing`
  }
  const checks = () => (report.loading() || errored()
    ? []
    : (report()?.checks ?? []))
  return (
    <View class="w-full gap-2">
      <Text class="text-sm font-medium text-foreground">{summary()}</Text>
      <Scroll style={{ height: props.height ?? 240 }}>
        <View class="gap-1">
          <Each of={checks()} key={check => check.name}>
            {check => (
              <Text
                style={{ numberOfLines: 3 }}
                class={`text-xs font-mono ${check().ok
                  ? 'text-muted-foreground'
                  : 'text-destructive'}`}
              >
                {`${check().ok
                  ? '✓'
                  : '✗'} ${check().name}: ${check().detail}`}
              </Text>
            )}
          </Each>
        </View>
      </Scroll>
    </View>
  )
}

/**
 * A surface drawn into on every display frame, from JS's thread, and shown
 * by its GPU view: a proof that a renderer of JS's own (PixiJS's, one day)
 * and NSH's render thread can share one `wgpu` device.
 *
 * The component makes the surface, mounts the view and, on every animation
 * frame, draws the next frame into it once the view published its device
 * and target; the view blits it when woken. A caption tells how far it got.
 */
export function PixiSurfaceDemo(props: { size?: number }) {
  const size = props.size ?? 256
  const surface = new PixiSurface()
  const target = signal('waiting for the view…')
  const frames = signal({ submitted: 0, presented: 0 })
  effect(() => {
    let phase = 0
    let frame = 0
    const tick = () => {
      if (surface.isReady && surface.renderTestFrame(phase)) {
        phase = (phase + 0.004) % 1
        frames.set({ submitted: surface.submittedFrames, presented: surface.presentedFrames })
      }
      frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    cleanup(() => {
      cancelAnimationFrame(frame)
      surface.dispose()
    })
  })
  return (
    <View class="w-full items-center gap-2">
      <PixiSurfaceView
        surfaceId={surface.id}
        style={{
          width: size,
          height: size,
          borderRadius: 12,
          backgroundColor: '#000000',
        }}
        onReady={e => target.set(`${e.width}×${e.height} ${e.format} @${e.scale}x`)}
      />
      <Text class="text-xs text-muted-foreground">
        {`surface ${surface.id}: ${target()}; submitted ${frames().submitted}, presented ${frames().presented}`}
      </Text>
    </View>
  )
}
