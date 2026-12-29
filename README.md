# nsh-pixijs

PixiJS v8 integration for [Native Shell (NSH)](https://nsh.dev). A mixed Rust + TSX nshm: `<PixiView>` runs a PixiJS v8 `Application` on NSH's GPU surfaces (native) or on a real `<canvas>` in a browser. Rust in `ext/nsh-pixijs/src/` provides the GPU surface, `wgpu` bridge, image decoding and Canvas 2D text; TSX in `src/` provides the browser shims and the public API.

Requires NSH `>= 0.11` and PixiJS `^8.24.0`.

## Install

```sh
nsh add nsh-pixijs
pnpm add pixi.js@^8.24.0
```

Or install directly from GitHub: `nsh add github:Teages/nsh-pixijs`.

## Usage

`nsh-pixijs` does not import `pixi.js` itself (the installed nshm has no `node_modules/`): import `pixi.js/unsafe-eval`, then pass your app's `pixi.js` module to `registerPixi()`. The whole namespace works, or the tree-shakable subset `{ Application, WebGPURenderer, DOMAdapter, CanvasTextMetrics }` (plus optional `UPDATE_PRIORITY`). Pass the `pixi` prop/option to override the registered module per view or headless app.

Mount a PixiJS scene in a view:

```tsx
import type { Application } from 'pixi.js'
import { PixiView, registerPixi } from 'nsh-pixijs'
import * as PIXI from 'pixi.js'
import 'pixi.js/unsafe-eval'

registerPixi(PIXI)

function onReady(app: Application) {
  const graphics = new PIXI.Graphics().rect(16, 16, 96, 96).fill(0xFF8800)
  app.stage.addChild(graphics)
  return () => graphics.destroy()
}

export function Demo() {
  return <PixiView<Application> style={{ width: 240, height: 240 }} onReady={onReady} />
}
```

On native, the view shows a `PixiSurface`'s back buffer. JavaScript draws into it from its thread through the WebGPU proxy over the device the view published: the `nsh-gpu` `wgpu` bridge exposes the device to PixiJS as a `GPUDevice`-shaped object, decoded images cross as `NativeImageBitmap` for `createImageBitmap`/texture uploads, and frames present as PixiJS submits them while the GPU view blits them into the target. Presses, mouse, wheel and touch events reach PixiJS's `EventSystem`.

In a browser there is no surface: the application runs on a real `<canvas>` over the view's box, WebGPU first with PixiJS's WebGL fallback. Resizing the view resizes the running application in place; the application is recreated only when the view's device is reopened or the target format changes.

`<PixiView>` and `createHeadlessPixiApp()` call `ensurePixiRuntime()` automatically. Call it yourself only before using lower-level PixiJS or native helper APIs outside those entry points.

## Props

`PixiViewProps<TApp extends PixiApplicationLike = PixiApplicationLike>`:

| Prop | Type | Description |
| --- | --- | --- |
| `pixi` | `PixiModule<TApp>` | The `pixi.js` module for this view (`registerPixi()`'s module when left out). |
| `options` | `Partial<PixiApplicationOptions>` | `Application.init` options over the defaults (`preference: 'webgpu'`, `antialias: true`, the view's size/resolution, the canvas, and on native the device/format). `canvas`, `preference`, `gpu`, `width`, `height`, `resolution` and `format` are owned by the view. |
| `onReady` | `(app: TApp) => void \| (() => void) \| Promise<void \| (() => void)>` | Runs once the application initializes (and again if the device reopens). Build the scene here; an optional returned cleanup runs before the application is destroyed. |
| `onError` | `(err: unknown) => void` | Called when initialization or rendering throws; rendering errors stop the render loop (`app.start()` restarts it). |
| `webContainer` | `HTMLElement \| false` | Browser only: where to place the application's `<canvas>` over the view's box (default `document.body`; `false` skips placement so you can mount `app.canvas` yourself). |
| `surface` | `PixiSurface` | Optional surface for the view to show, e.g. to read `submittedFrames`/`presentedFrames`; the view creates and disposes its own otherwise. |
| `class`, `style`, `testID` | View props | Standard view styling and test identifier. |
| `children` | `JSX.Element` | View children laid out over the surface box. |

## Public API

- **PixiJS module injection**: `registerPixi`, `getRegisteredPixi`, `PixiModule`, `PixiApplicationLike`, `PixiApplicationConstructor`, `PixiApplicationOptions`, `PixiApplicationPluginLike`, `PixiRendererLike`, `PixiTickerLike`
- **View**: `PixiView`, `PixiSurfaceView`, `PixiViewProps`, `PixiReadyResult`, `PixiSurfaceReady`
- **Runtime and environment**: `ensurePixiRuntime`, `hasBrowserDom`
- **Headless testing**: `createHeadlessPixiApp`, `HeadlessPixiApp`, `HeadlessPixiAppOptions`
- **Fonts**: `registerFont`, `getInstalledFontFamilies`, `hasSystemFonts`, `FontFace`, `FontFaceSet`, `FontFaceDescriptors`, `FontFaceSource`
- **Images**: `createImageBitmap`, `Image`, `ImageBitmap`, `ImageData`, `ImageBitmapSource`

The Rust native module (`nsh-pixijs/native`) exports `PixiSurface`, `WgpuDevice`, `NativeImageBitmap`, `NativeCanvas2D` and `NativeCanvasPattern`.

## Supported capabilities

Core WebGPU rendering covers:

- **Graphics** — shapes, paths, fills, strokes, and SVG markup via `Graphics.svg`
- **Sprites** — PNG, JPEG, WebP and SVG images decoded in Rust, plus `TilingSprite`
- **Filters** — e.g. `BlurFilter`, `ColorMatrixFilter`, render targets and blend modes
- **Stencil and alpha masks**
- **Mesh** — `Mesh`, `MeshGeometry`, instanced and custom meshes
- **ParticleContainer**
- **Compressed textures** — BC, ETC2 and ASTC formats
- **3D, array and cube textures**
- **`renderer.extract`** — pixels, canvas, image, texture and base64
- **Pointer, mouse, wheel and touch events** through PixiJS's `EventSystem`
- **Text**:
  - `Text` with strokes, drop shadows, linear and radial `FillGradient` fills, `FillPattern` fills (`createPattern`), `style.trim`, word wrap, letter spacing and live updates
  - `BitmapText`, including `BitmapFont.install()`
  - system fonts plus fonts loaded at runtime from WOFF, WOFF2, TTF and OTF bytes through `registerFont` and `FontFace`
  - variable font `wght`, `small-caps`, synthetic bold, and `Intl.Segmenter` grapheme splitting for composite emoji

### Text on native

PixiJS draws its text into a canvas 2D and uploads the canvas as a texture. On native that canvas is a `VirtualCanvas` whose `'2d'` context is `NshCanvasRenderingContext2D` (`src/canvas2d.ts`) over the Rust `NativeCanvas2D` (`ext/nsh-pixijs/src/canvas2d.rs`): glyphs are shaped and drawn in Rust with the machine's fonts (CJK falls back by script, as browsers do), and `GPUQueue.copyExternalImageToTexture` hands the Rust canvas to `WgpuDevice.copyCanvas2dToTexture`, so no pixels cross JS unless you ask for a readback. The pool of canvases PixiJS reuses for texts is backed the same way, and a canvas returned to the pool carries nothing of its last text over.

The machine's installed families are available to `fontFamily` (`getInstalledFontFamilies()`, `hasSystemFonts()`). Register your own bytes with `registerFont(bytes, family?)` or `FontFace` (`new FontFace(family, bytes)` then `load()`, which `Assets.load` of a `.ttf` uses through PixiJS's `loadWebFont`).

## Headless testing

`createHeadlessPixiApp` renders a PixiJS application with no view — in `nsh test`, CI, or any script — into a headless `PixiSurface` through the WebGPU proxy:

```ts
import { createHeadlessPixiApp, registerPixi } from 'nsh-pixijs'
import * as PIXI from 'pixi.js'
import 'pixi.js/unsafe-eval'

registerPixi(PIXI)

const app = await createHeadlessPixiApp({ width: 128, height: 128, background: 0x1099BB })
const pixels = app.renderAndReadback() // width × height × 4 bytes RGBA, rows from the top
app.destroy()
```

Pass `pixi: PIXI` (or the smaller subset) to `createHeadlessPixiApp` to skip global registration; generic `createHeadlessPixiApp<Application>(...)` types `app` as PixiJS's `Application`.

It returns `{ app, surface, device, canvas, renderAndReadback, resize, destroy }`. `renderAndReadback(unpremultiply = true)` renders a frame and returns straight-alpha RGBA bytes; `resize(width, height, resolution)` resizes the surface and renderer. The ticker does not auto-start. The headless app uses the machine's GPU adapter, falling back to Mesa's lavapipe where there is no GPU.

## Limitations

- `HTMLText` and DOM-dependent SVG features require a browser DOM.
- Remote URL loading (`fetch`, `Image.src`, `FontFace` URLs, `Assets` URLs) requires a host with a network stack; `data:` URLs are decoded locally.
- `createImageBitmap` does not support `resize`/`premultiply` options on native: images decode as they are, unpremultiplied.
- Compressed-texture support depends on the GPU adapter reporting those features.

## Visual compatibility

`pnpm test:visual` fetches PixiJS v8.24.0's official visual test scenes and reference WebGPU snapshots, renders each scene on a headless surface, and compares pixels with `pixelmatch` at upstream's threshold. Results on v8.24.0: **376/440 passed**, with **10 of 12 non-text categories at 100%** (all non-text GPU rendering passes; the other two are `container` at 17/19 due to text labels, and `mesh` at 14/15 due to a remote asset URL). The remaining failures are 62 text/font rasterization differences and 2 scenes (`mesh/meshrope` and `text/text-pattern-gradient`) that fetch remote URLs (the headless test host has no network stack).

## Development

Contributor setup, repository layout, invariants, checks, and the CI/release process are documented in [AGENTS.md](./AGENTS.md).

## License

[MIT](./LICENSE)
