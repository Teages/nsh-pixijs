# nsh-pixijs

PixiJS v8 integration for [Native Shell (NSH)](https://nsh.dev).

This repository is an NSH module (nshm) with a mixed Rust + TSX layout: Rust in `ext/nsh-pixijs/src/` and TSX in `src/`. It provides `<PixiView>` and the native plumbing that runs a PixiJS v8 `Application` on NSH's GPU surfaces or in a browser.

## Installation and quickstart

From an NSH app:

```sh
nsh add nsh-pixijs
pnpm add pixi.js@^8.24.0
```

Then render a PixiJS scene in a view:

```tsx
import type { Application } from 'pixi.js'
import { PixiView } from 'nsh-pixijs'
import { Graphics } from 'pixi.js'

function onReady(app: Application) {
  const graphics = new Graphics().rect(16, 16, 96, 96).fill(0xFF8800)
  app.stage.addChild(graphics)
  return () => graphics.destroy()
}

export function Demo() {
  return <PixiView style={{ width: 240, height: 240 }} onReady={onReady} />
}
```

`<PixiView>` mounts a PixiJS v8 `Application` into the view's box. Pass `options` (the `Application.init` options it does not own), `onReady(app)` to build the scene (and optionally return a cleanup), `onError`, and `surface` when you want to read the surface's frame counts.

On native, the view shows a `PixiSurface`'s back buffer. JS draws into it from its own thread through the WebGPU proxy (`src/gpu/webgpu-proxy.ts`) over the device the view published: the `nsh-gpu` `wgpu` bridge exposes that device to PixiJS as a `GPUDevice`-shaped object, and decoded images cross as `NativeImageBitmap` for `createImageBitmap` and texture uploads. Frames present as PixiJS submits them, and the GPU view blits them into the target. Presses, mouse, wheel and touch events reach PixiJS's `EventSystem`, so hit testing and pointer interaction work as in a browser.

In a browser there is no surface: the application runs on a real `<canvas>` placed over the view's box, WebGPU first (with PixiJS's WebGL fallback). Resizing the view resizes the running application in place; the application is recreated only when the view's device is reopened or the target format changes.

## Supported capabilities

Core WebGPU rendering covers:

- **Graphics** (shapes, paths, fills, strokes, SVG markup via `Graphics.svg`)
- **Sprites** (PNG, JPEG, WebP and SVG images decoded in Rust, plus TilingSprite)
- **Filters** (e.g. `BlurFilter`, `ColorMatrixFilter`, render targets and blend modes)
- **Stencil and alpha masks**
- **Mesh** (`Mesh`, `MeshGeometry`, instanced and custom meshes)
- **ParticleContainer**
- **Compressed textures** (BC, ETC2 and ASTC formats)
- **3D, array and cube textures**
- **`renderer.extract`** (pixels, canvas, image, texture and base64)
- **Pointer, mouse, wheel and touch events** through PixiJS's `EventSystem`
- **Text**:
  - `Text` with strokes, drop shadows, linear and radial `FillGradient` fills, `FillPattern` fills (`createPattern`), `style.trim`, word wrap, letter spacing and live updates
  - `BitmapText`, including `BitmapFont.install()`
  - system fonts plus fonts loaded at runtime from WOFF, WOFF2, TTF and OTF bytes through `registerFont` and `FontFace`
  - variable font `wght`, `small-caps`, synthetic bold, and `Intl.Segmenter` grapheme splitting for composite emoji
- **Headless rendering and testing** with `createHeadlessPixiApp`: renders into a headless surface and reads pixels back as RGBA

### Text on native

`pixi.js` draws its text into a canvas 2D and uploads the canvas as a texture. On native, that canvas is a `VirtualCanvas` whose `'2d'` context is `NshCanvasRenderingContext2D` (`src/canvas2d.ts`) over the Rust `NativeCanvas2D` (`ext/nsh-pixijs/src/canvas2d.rs`): the glyphs are shaped and drawn in Rust with the machine's fonts (CJK falls back by script, as browsers do), and `GPUQueue.copyExternalImageToTexture` hands the Rust canvas to `WgpuDevice.copyCanvas2dToTexture`, so no pixel crosses JS unless you ask for a readback. The pool of canvases `pixi.js` reuses for texts is backed the same way, and a canvas handed back to the pool carries nothing of its last text over.

The machine's installed families are available to `fontFamily` (`getInstalledFontFamilies()`, `hasSystemFonts()`). Your own fonts register from their bytes with `registerFont(bytes, family?)`, or through `FontFace` (`new FontFace(family, bytes)` then `load()`, which `Assets.load` of a `.ttf` uses through PixiJS's `loadWebFont`).

### Known limitations on native

- `HTMLText` and DOM-dependent SVG features require a browser DOM.
- Remote URL loading (`fetch`, `Image.src`, `FontFace` URLs, `Assets` URLs) requires a host with a network stack; data URLs are decoded locally.
- `createImageBitmap` does not support resize/premultiply options on native: images decode as they are, unpremultiplied.
- Compressed-texture features depend on the GPU adapter reporting them.

## Public API

`nsh-pixijs` exports:

- **View**: `PixiView`, `PixiSurfaceView` and types `PixiViewProps`, `PixiReadyResult`, `PixiSurfaceReady`
- **Runtime and environment**: `ensurePixiRuntime`, `hasBrowserDom`
- **Headless rendering and testing**: `createHeadlessPixiApp` and types `HeadlessPixiApp`, `HeadlessPixiAppOptions`
- **Fonts**: `registerFont`, `getInstalledFontFamilies`, `hasSystemFonts`, `FontFace`, `FontFaceSet` and types `FontFaceDescriptors`, `FontFaceSource`
- **Images**: `createImageBitmap`, `Image`, `ImageBitmap`, `ImageData` and type `ImageBitmapSource`

`ensurePixiRuntime()` installs PixiJS's native browser shims once per engine. It is called automatically by `<PixiView>` and `createHeadlessPixiApp`; call it yourself before constructing a renderer outside those.

## Repository layout

```text
Cargo.toml                        the package: nsh-core, nsh-gpu and the [lib] path into ext/
nsh.json                          the manifest: name, version, and the TSX export
src/index.tsx                     the public TSX entry
src/PixiView.tsx                  <PixiView>: PixiJS Application on a surface (native) or a canvas (browser)
src/bootstrap.ts                  the native browser-global shims pixi.js needs in QuickJS
src/env.ts                        hasBrowserDom(): a browser's engine, or NSH's QuickJS
src/events.ts                     pointer/mouse/wheel/touch events to PixiJS's EventSystem
src/adapter.ts                    the DOM adapter and VirtualCanvas for native
src/canvas2d.ts                   NshCanvasRenderingContext2D, NshCanvasGradient and NshCanvasPattern over the Rust NativeCanvas2D
src/fonts.ts                      FontFace, FontFaceSet, registerFont, getInstalledFontFamilies, hasSystemFonts
src/headless.ts                   createHeadlessPixiApp for headless rendering and pixel readback
src/segmenter.ts                  Intl.Segmenter fallback for QuickJS
src/xml.ts                        DOMParser stand-in for pixi.js
src/globals.d.ts                  ambient declarations for the native globals and modules
src/pixi-unsafe-eval.d.ts         ambient declaration for pixi.js/unsafe-eval
src/gpu/                          the WebGPU proxy, descriptor serializers, constants and host backend seam
ext/nsh-pixijs/src/lib.rs         the Rust native module nsh-pixijs/native: PixiSurface, WgpuDevice, NativeImageBitmap, NativeCanvas2D, NativeCanvasPattern
ext/nsh-pixijs/src/canvas2d.rs    NativeCanvas2D: text drawn in Rust for a canvas 2D, and the fonts it names
ext/nsh-pixijs/src/surface.rs     PixiSurface and the GPU view that presents/blits it
ext/nsh-pixijs/src/gpu/           the wgpu bridge: WgpuDevice, descriptor conversion, command encoding, tests
ext/nsh-pixijs/src/image_decode.rs NativeImageBitmap: Rust image decoding for JS
scripts/pixi-visual/              the PixiJS visual regression runner (fetch.mjs, run.mjs)
playground/                       the development app, wired to this package by path, with unit tests and the visual harness
```

The two manifests describe one package: `Cargo.toml`'s `name` and `version` match `nsh.json`, and `nsh-core` matches its `"nsh"` requirement. `nsh-gpu` is required as `0.11` too: each of its releases pins the matching `nsh-core`, so an app's workspace resolves the pair of its own NSH version (0.11.0 with `nsh 0.11.0`, as the playground does). `nsh.json` exports the TSX entry `src/index.tsx` as `nsh-pixijs`, while the Rust module is registered as `nsh-pixijs/native`.

## Development

`playground/` is the development app, wired to this checkout by path. Run the NSH commands from there:

```sh
cd playground
nsh check
nsh run
nsh test
nsh build
```

`nsh run` shows the PixiJS demo scene in its `<PixiView>`: animated graphics, a blurred PNG sprite, a masked pattern, an interactive circle, live text and a `BitmapText`. `nsh test` runs headless: the canvas 2D tests read pixels back with `getImageData`, while headless GPU tests create a `HeadlessPixiApp` and read back rendered frames. `nsh test --target macos` runs the tests in the macOS host, where `<PixiView>` and the demo's GPU surface draw, present frames, and receive pointer interaction.

## Checks

Rust checks run from the repository root:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

Type checking, tests, and bundling run in the playground:

```sh
nsh check playground
nsh test playground
nsh build playground
```

Lint and format the TSX (and other supported files) with pnpm:

```sh
pnpm install
pnpm lint
pnpm fmt
```

CI runs the Rust checks, the linter, `nsh check` and `nsh build` against a throwaway app that imports `nsh-pixijs`, and the playground's check, build, and test.

## Visual compatibility

`pnpm test:visual` fetches PixiJS v8.24.0's official visual test scenes and reference WebGPU snapshots, renders each scene on a headless surface, and compares pixels with `pixelmatch` at upstream's threshold. Results on v8.24.0: **376/440 passed**, with **10 of 12 non-text categories at 100%** (all non-text GPU rendering passes: the other two are `container` at 17/19 due to text labels, and `mesh` at 14/15 due to a remote asset URL). The remaining failures are 62 text/font rasterization differences and 2 scenes (`mesh/meshrope` and `text/text-pattern-gradient`) that fetch remote URLs (the headless test host has no network stack).

## License

Published under [MIT License](./LICENSE).
