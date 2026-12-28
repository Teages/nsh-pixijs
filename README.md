# nsh-pixijs

PixiJS v8 integration for [Native Shell (NSH)](https://nsh.dev).

This repository is an NSH module (nshm) with a mixed Rust + TSX layout: Rust in `ext/nsh-pixijs/src/` and TSX
in `src/`. It provides `<PixiView>` and the native plumbing that lets a PixiJS v8 `Application` render into an NSH
view.

## `<PixiView>`

`<PixiView>` mounts a PixiJS v8 `Application` into the view's box. Pass `options` (the `Application.init` options
it does not own), `onReady(app)` to build the scene (and optionally return a cleanup), `onError`, and a `surface`
when you want to read the surface's frame counts.

On native, the view shows a `PixiSurface`'s back buffer. JS draws into it from its own thread through the WebGPU
proxy (`src/gpu/webgpu-proxy.ts`) over the device the view published: the `nsh-gpu` `wgpu` bridge exposes that
device to PixiJS as a `GPUDevice`-shaped object, and decoded images cross as `NativeImageBitmap` (PNG, JPEG, WebP
in Rust) for `createImageBitmap` and texture uploads. Frames present as PixiJS submits them, and the GPU view blits
them into the target. Presses, mouse, wheel and touch events reach PixiJS's `EventSystem`, so hit testing and
pointer interaction work as in a browser.

In a browser there is no surface: the application runs on a real `<canvas>` placed over the view's box, WebGPU
first (with PixiJS's WebGL fallback). Resizing the view resizes the running application in place; the application
is recreated only when the view's device is reopened or the target format changes.

## Current scope

Core WebGPU rendering is covered:

- **Graphics**
- **Sprites** (including PNG/JPEG/WebP images via `NativeImageBitmap`)
- **Filters** (e.g. `BlurFilter`)
- **Stencil Masks**
- **Pointer Events** (pressed, mouse, wheel and touch through PixiJS's `EventSystem`)
- **Text**: `Text` (fills, strokes, drop shadows, `FillGradient` fills, word wrapping, letter spacing, live
  updates) and `BitmapText`, including fonts installed at run time with `BitmapFont.install()`

### Text

`pixi.js` draws its text into a canvas 2D and uploads the canvas as a texture. On native, that canvas is a
`VirtualCanvas` whose `'2d'` context is `NshCanvasRenderingContext2D` (`src/canvas2d.ts`) over the Rust
`NativeCanvas2D` (`ext/nsh-pixijs/src/canvas2d.rs`): the glyphs are shaped and drawn in Rust with the machine's
fonts (CJK falls back by script, as browsers do), and `GPUQueue.copyExternalImageToTexture` hands the Rust canvas
to `WgpuDevice.copyCanvas2dToTexture`, so no pixel crosses JS. The pool of canvases `pixi.js` reuses for texts is
backed the same way, and a canvas handed back to the pool carries nothing of its last text over.

Fonts: the machine's installed families are there for `fontFamily` to name (`getInstalledFontFamilies()`); a font
of your own registers from its bytes with `registerFont(bytes)` (`nsh-pixijs`), or through the `FontFace` that
`bootstrap.ts` installs on native (`new FontFace(family, bytes)` then `load()`, which `Assets.load` of a `.ttf`
does through `pixi.js`'s `loadWebFont`).

Not supported on native: a `Text` with `style.trim` (it copies its canvas with `drawImage`, which the Rust canvas
has no call for) and a text filled with a `FillPattern` (`createPattern`); both say so by throwing.

## Layout

```text
Cargo.toml                      the package: nsh-core, nsh-gpu and the [lib] path into ext/
nsh.json                        the manifest: name, version, and the TSX export
src/index.tsx                   the TSX entry: CounterButton, PixiProbeStatus, PixiSurfaceDemo, PixiView
src/PixiView.tsx                <PixiView>: PixiJS Application on a surface (native) or a canvas (browser)
src/bootstrap.ts                the native browser-global shims pixi.js needs in QuickJS
src/env.ts                      hasBrowserDom(): a browser's engine, or NSH's QuickJS
src/events.ts                   pointer/mouse/wheel/touch events to PixiJS's EventSystem
src/adapter.ts                  the DOM adapter and VirtualCanvas for native
src/canvas2d.ts                 NshCanvasRenderingContext2D and NshCanvasGradient: a canvas 2D over the Rust NativeCanvas2D
src/fonts.ts                    FontFace, FontFaceSet, registerFont, getInstalledFontFamilies
src/xml.ts                      DOMParser stand-in for pixi.js
src/gpu/                        the WebGPU proxy, descriptor serializers, and host backend seam
src/pixi-probe.ts               runPixiProbe(): what pixi.js asks of a browser environment
ext/nsh-pixijs/src/lib.rs       the Rust: #[native_module("nsh-pixijs/native")]: Counter, PixiSurface, WgpuDevice, NativeImageBitmap, NativeCanvas2D
ext/nsh-pixijs/src/canvas2d.rs  NativeCanvas2D: text drawn in Rust for a canvas 2D, and the fonts it names
ext/nsh-pixijs/src/surface.rs   PixiSurface and the GPU view that presents/blits it
ext/nsh-pixijs/src/gpu/         the wgpu bridge: WgpuDevice, descriptor conversion, command encoding, tests
ext/nsh-pixijs/src/image_decode.rs  NativeImageBitmap: Rust image decoding for JS
playground/                     the development app, wired to this package by path
```

The two manifests describe one package: `Cargo.toml`'s `name` and `version` match `nsh.json`, and `nsh-core` matches
its `"nsh"` requirement. `nsh-gpu` is required as `0.11` too: each of its releases pins the matching `nsh-core`, so an
app's workspace resolves the pair of its own NSH version (0.11.0 with `nsh 0.11.0`, as the playground does). `nsh.json` exports the TSX entry `src/index.tsx` as `nsh-pixijs`, while the Rust module is
registered as `nsh-pixijs/native` and imported from TSX under that specifier.

## Development

`playground/` is the development app, wired to this checkout by path. Run the NSH commands from there:

```sh
cd playground
nsh check
nsh run
nsh test
nsh build
```

`nsh run` shows the PixiJS scene in its `<PixiView>` alongside the probe's findings. `nsh test` runs headless
(no GPU device: the surface's view draws nothing; the canvas 2D and `pixi.js`'s text are measured there, pixels
read back with `getImageData`); `nsh test --target macos` runs the tests in the macOS host, where the `<PixiView>`
test draws the scene with its texts and checks its pixels and pointer interaction, and the live text's re-render.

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

CI runs the Rust checks, the linter, `nsh check` and `nsh build` against a throwaway app, and the playground's check,
build, and test.

## License

Published under [MIT License](./LICENSE).
