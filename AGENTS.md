# AGENTS.md

Development guide for `nsh-pixijs` — a mixed Rust + TSX [nshm](https://nsh.dev/docs/nshm) that runs PixiJS v8 on NSH's GPU surfaces (native) or a real canvas (browser). Rust lives in `ext/nsh-pixijs/src/`, TSX in `src/` (exported from `src/index.tsx` via root `nsh.json`), and the two talk through the `nsh-pixijs/native` native module.

## Layout

- `Cargo.toml` — Rust package manifest. `[package]` `name` and `version` match `nsh.json` (`name = "nsh-pixijs"`); `[lib] path = "ext/nsh-pixijs/src/lib.rs"`; `nsh-core` and `nsh-gpu` pin the NSH `0.12` line. Its `exclude` list keeps dev-only files out of `cargo package` while shipping `Cargo.toml`, `nsh.json`, `LICENSE`, `README.md`, `ext/`, `src/`, and `nsh-api/`.
- `nsh.json` — nshm manifest (`name`, `version`, `nsh: ">=0.12"`, `exports: { "nsh-pixijs": "src/index.tsx" }`). Apps install it with `nsh add github:Teages/nsh-pixijs` (the `git archive` of a tag).
- `nsh-api/` — generated Rust API compatibility record (`types/nsh-pixijs/native.d.ts`, `since.txt`) written by `nsh compat record`. Never hand-edit. It is committed, shipped in the crate/archive, and checked by `nsh compat check`.
- `ext/nsh-pixijs/src/` — Rust native module `nsh-pixijs/native`:
  - `lib.rs` — module wiring and `#[native_module("nsh-pixijs/native")]` registrations (`PixiSurface`, `WgpuDevice`, `NativeImageBitmap`, `NativeCanvas2D`, `NativeCanvasPattern`, `nsh-pixijs/surface` GPU renderer)
  - `surface.rs` — `PixiSurface`, `PixiGpuRenderer`, frame submission/presentation
  - `canvas2d.rs` — `NativeCanvas2D`/`NativeCanvasPattern`: text shaping/rasterization, gradients, patterns, fonts
  - `image_decode.rs` — `NativeImageBitmap` PNG/JPEG/WebP decoding
  - `gpu/` — `WgpuDevice` bridge, descriptor conversion (`convert.rs`), command encoding (`commands.rs`), tests (`tests.rs`)
  - `test_support.rs` — shared GPU test harness, compiled only under `#[cfg(all(test, not(target_arch = "wasm32")))]`
- `src/` — TSX runtime and public API:
  - `index.tsx` — public exports (also references `pixi-unsafe-eval.d.ts` so consumer apps get `import 'pixi.js/unsafe-eval'` types)
  - `pixi.ts` — dependency-injection contract (`registerPixi`, `getRegisteredPixi`, `resolvePixi`, `onPixiRegistered`, `PixiModule`, `PixiApplicationLike`); the app's `pixi.js` module is passed in, never imported by `src/`
  - `PixiView.tsx` — generic `<PixiView<TApp>>` and `<PixiSurfaceView>`
  - `bootstrap.ts` — native browser shims installed lazily by `ensurePixiRuntime()`, plus `wirePixiModule()` (`DOMAdapter`, `CanvasTextMetrics.graphemeSegmenter`)
  - `adapter.ts` — structural `NshPixiAdapter` (the `DOMAdapter` calls) and `VirtualCanvas`
  - `canvas2d.ts` — `NshCanvasRenderingContext2D`, gradients, patterns over Rust `NativeCanvas2D`
  - `fonts.ts` — `FontFace`, `FontFaceSet`, `registerFont`, system font helpers
  - `events.ts` — pointer/mouse/wheel/touch bridge into PixiJS `EventSystem`
  - `xml.ts` — `DOMParser` stand-in; `segmenter.ts` — `Intl.Segmenter` fallback
  - `headless.ts` — `createHeadlessPixiApp` for headless rendering and pixel readback
  - `gpu/` — WebGPU proxy (`webgpu-proxy.ts`), host backend seam (`backend.ts`), descriptor serializers (`serialize.ts`), constants, ambient types
  - `env.ts` — `hasBrowserDom()`
- `playground/` — development app wired to `..` via `playground/nsh.json` + `playground/nsh.lock`; holds the interactive demo (`App.tsx`, `pixi-demo.tsx`, `pixi-scene.ts`), unit/visual tests (`*.test.ts` / `App.test.tsx`), and the visual harness (`playground/pixi-visual/`). Keep the demo interactive and free of test-only clutter.
- `scripts/pixi-visual/` — the PixiJS official visual regression runner (`fetch.mjs`, `run.mjs`), invoked by `pnpm test:visual`.
- `.github/workflows/ci.yml` — Ubuntu-only CI (`rust`, `lint`, `nshm`, `playground`).
- `.github/workflows/release.yml` + `.github/release/` (`core.ts`, `core.test.ts`, `update-pr.ts`, `tag-release.ts`) — Draft `release/vX.Y.Z` PR release flow (see Releases below).
- `.gitattributes` — marks all dev-only paths `export-ignore` so `git archive` (used by `nsh add github:Teages/nsh-pixijs`) ships only `Cargo.toml`, `nsh.json`, `LICENSE`, `ext/`, `src/`, and `nsh-api/`.
- `renovate.json` — Renovate config (shared `local>Teages/renovate-config`, grouped `node`/`pnpm` rules).

## Invariants

1. **Rust + TSX dual-manifest version parity**: `Cargo.toml` `[package].version`, `nsh.json.version`, and `package.json.version` must always agree. Releases bump all three together; never bump only one by hand. `Cargo.toml` `name` matches `nsh.json` `name`, `Cargo.toml` `nsh-core` matches `nsh.json`'s `"nsh"` requirement, and `nsh.json` exports `src/index.tsx` while Rust registers `nsh-pixijs/native`.
2. **`nsh-api/` is generated**: never hand-edit `nsh-api/**`; `eslint.config.js` ignores it. Feature/perf PRs must NOT bump manifest versions by hand; `.github/release/update-pr.ts` bumps `Cargo.toml`, `nsh.json`, and `package.json` together and runs `nsh compat record` when opening/updating the `release/vX.Y.Z` PR. Run `bash scripts/compat-check.sh` locally (strict `nsh compat check` runs automatically on `release/v*` PRs); `cargo package` / `git archive` must keep shipping `nsh-api/` (do not add it to `Cargo.toml` `exclude` or `.gitattributes` `export-ignore`).
3. **No import-time global pollution / Web DOM untouched**: importing `nsh-pixijs` must not install browser globals (verified by `playground/runtime-isolation.test.ts`). `ensurePixiRuntime()` installs native shims lazily and only where missing; on a real browser (`hasBrowserDom()`) it must leave the browser's own DOM/WebGPU globals alone. Call it from `<PixiView>` / `createHeadlessPixiApp`, or explicitly before using lower-level pieces. Do not install a fake `window`.
4. **Rust test helpers stay test-only**: anything only tests use in `ext/nsh-pixijs/src/` (such as `test_support`) must be behind `#[cfg(test)]` (and not break the `wasm32-unknown-unknown` check). Native API surface consumed by TSX must be registered in `lib.rs` so `nsh compat record` / declarations pick it up.
5. **One `nsh` command per app directory at a time**: `playground/` owns `.nsh/`; never run multiple `nsh` commands (or `nsh check`/`nsh build`/`nsh test`/`nsh run`) concurrently in the same app directory — parallel runs overwrite `.nsh/`. Use separate copies for parallel app checks.
6. **Ubuntu CI font portability**: headless GPU tests run on Ubuntu with `mesa-vulkan-drivers` (Mesa lavapipe fallback) and deterministic fonts (`fonts-dejavu-core`, `fonts-noto-cjk`, `fonts-noto-color-emoji`). Pixel tests must not assume macOS fonts or Metal-specific behavior; assert exact pixels where deterministic and ink counts/regions for text, as `playground/headless-visual.test.ts` does. On native, fonts are shaped in Rust (`cosmic-text`/`swash`/`tiny-skia`) with script fallback.
7. **Package boundaries**: App-level and consumer tests (`playground/App.tsx`, `playground/pixi-demo.tsx`, `playground/pixi-scene.ts`, `playground/App.test.tsx`, `playground/pixi-view.test.tsx`, `playground/runtime-isolation.test.ts`) import the public `nsh-pixijs` and `nsh-pixijs/native` package specifiers. Internal unit tests (`canvas2d.test.ts`, `events-xml.test.ts`, `webgpu-proxy.test.ts`, and `VirtualCanvas` checks in `headless-visual.test.ts`) may import non-public internals directly from `../src/*` rather than widening `src/index.tsx`. Keep `src/` browser-agnostic.
8. **Zero bare npm imports in `src/`**: `src/` must not contain any bare `'pixi.js'` or `'pixi.js/unsafe-eval'` import (only comments and `src/pixi-unsafe-eval.d.ts`'s ambient declaration): an installed nshm has no `node_modules/`, and neither `tsgo` nor `nsh-bundler` walks into a consumer app's dependencies. Apps (and `playground/`, `playground/pixi-visual/`) import `'pixi.js/unsafe-eval'`, then call `registerPixi(PIXI)` (or pass `{ pixi }` per `<PixiView>` / `createHeadlessPixiApp`). `ensurePixiRuntime()` wires `DOMAdapter` and `CanvasTextMetrics.graphemeSegmenter` whenever the module is registered, before or after it runs. `pixi.js` is a `devDependency` only (used by playground/visual tests), never a runtime dependency of the nshm.

## Commands

`package.json` enforces `pnpm 12.26.0` and Node `^26` via `devEngines` — use `pnpm`, not `npm`. Node runs `.github/release/*.ts` directly (native type stripping).

```sh
pnpm install                   # runs `prepare`: nsh check playground (needs `nsh` CLI and Rust)
pnpm lint                      # ESLint across src, playground, configs, YAML/Markdown, plus `node --test .github/release/*.test.ts`
pnpm fmt                       # ESLint autofix
pnpm check                     # nsh check playground
pnpm build                     # cd playground && nsh build
pnpm test                      # nsh test playground (headless GPU + Canvas2D tests)
pnpm test:visual               # scripts/pixi-visual: fetch upstream scenes and compare pixels
```

Rust checks from the repository root:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo check --target wasm32-unknown-unknown
nsh compat check
```

Other useful commands:

```sh
nsh compat record                    # regenerate nsh-api/ after native API changes
nsh check playground                 # type/check the playground app
cd playground && nsh build           # build the playground
nsh test playground                  # headless test run
nsh test playground --target macos   # macOS host: <PixiView> GPU surface, presentation, pointer interaction
nsh test playground --filter <name>  # run matching tests only
cd playground && nsh run             # launch the interactive demo
DRY_RUN=true GITHUB_REPOSITORY=Teages/nsh-pixijs node .github/release/update-pr.ts
```

## Lockfiles, Archives & Manifests

- `playground/nsh.json` and `playground/nsh.lock` pin `{ "nsh-pixijs": { "path": ".." } }`. If either entry is edited or removed, regenerate inside `playground/` with `nsh add --path ..` and commit `nsh.lock`.
- Root `pnpm-lock.yaml` is committed and must match `package.json`; CI uses `pnpm install --frozen-lockfile --ignore-scripts` (the `prepare` script needs Rust/`nsh` and is covered by the `playground` job). `Cargo.lock` is local/ignored.
- `.gitattributes` marks every dev-only path `export-ignore`; `git archive` ships only `Cargo.toml`, `nsh.json`, `LICENSE`, `ext/`, `src/`, `nsh-api/`. Add any new dev-only top-level path there (and to `Cargo.toml` `exclude` if it should also stay out of `cargo package`).
- `nsh-api/` must remain in the archive and crate. Verify with `git check-attr export-ignore ...` and `cargo package --list --allow-dirty`.

## CI & Release Flow

- CI (`.github/workflows/ci.yml`) has four Ubuntu-only jobs with SHA-pinned actions:
  - `rust`: Mesa + deterministic fonts; Rust stable with `rustfmt`, `clippy`, `wasm32-unknown-unknown`; runs `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, `cargo check --target wasm32-unknown-unknown`, `bash scripts/compat-check.sh` (strict `nsh compat check` on `release/v*` PRs; staged compatibility check against the published baseline for unreleased additive native APIs on regular PRs).
  - `lint`: `pnpm install --frozen-lockfile --ignore-scripts`, then `pnpm lint` (ESLint + release-logic tests).
  - `nshm`: installs Rust + `nsh` + pnpm, exports a clean `git archive HEAD` of the repo (no `node_modules/`, mirroring crates.io/GitHub installs) to `$RUNNER_TEMP/nshm-pkg`, creates a throwaway TS app with `nsh init`, installs the nshm via `nsh add --path "$RUNNER_TEMP/nshm-pkg"`, adds `pixi.js@^8.24.0`, writes an `App.tsx` that calls `registerPixi(PIXI)` with `import 'pixi.js/unsafe-eval'`, and runs `nsh check && nsh build`.
  - `playground`: Mesa + fonts; `nsh check playground`, `cd playground && nsh build`, `nsh test playground`.
- Releases run from CI (`.github/workflows/release.yml`); never tag or bump by hand:
  - A push to `main` or `workflow_dispatch` (optional `prerelease` / `version` inputs) runs `.github/release/update-pr.ts`, which derives the next version from Conventional Commits and opens/updates a Draft `release/vX.Y.Z` PR. It bumps `nsh.json`, `Cargo.toml`, and `package.json` together; when the Cargo version changes and `nsh` is on PATH it runs `nsh compat record` and stages `nsh-api/` too. Write release notes above the `<!-- release:changelog:start -->` marker on that PR; anything above the marker survives updates and is published.
  - Merging the `release/vX.Y.Z` PR runs `.github/release/tag-release.ts`, which verifies BOTH `nsh.json` and `Cargo.toml` match the release branch version, tags `vX.Y.Z`, and publishes the GitHub Release from the PR notes + changelog. Then `publish-crate` runs in the `cratesio` GitHub Environment and publishes the crate to crates.io via OIDC Trusted Publishing (`rust-lang/crates-io-auth-action`, idempotently skipping if the version is already published).
  - `.github/release/core.test.ts` covers the pure logic (`core.ts`, including the `Cargo.toml`/`package.json` bumps) and runs under `pnpm lint` and `node --test .github/release/*.test.ts`.
- Before merging any change, run: `pnpm lint`, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, `cargo check --target wasm32-unknown-unknown`, `nsh compat check`, `nsh check playground`, `nsh test playground`, `pnpm build`, and verify zero bare `pixi.js` imports in `src/` (`rg -n "from ['\"]pixi\.js|import\(['\"]pixi\.js" src/`). Follow Conventional Commits (`feat:`, `fix:`, `perf:`, `refactor:`, `docs:`, `test:`, `ci:`, `chore:`, `build:`).
