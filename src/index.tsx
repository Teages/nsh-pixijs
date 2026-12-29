// The TSX of `nsh-pixijs`: the public API written on top of the Rust in
// `ext/nsh-pixijs/src/` and the native WebGPU/canvas plumbing in `src/`,
// exported to apps as `nsh-pixijs` (`nsh.json` "exports").

/// <reference path="./globals.d.ts" />
/// <reference path="./pixi-unsafe-eval.d.ts" />

// Runtime, images & environment
export { createImageBitmap, ensurePixiRuntime, Image, ImageBitmap, ImageData } from './bootstrap'
export type { ImageBitmapSource } from './bootstrap'

export { hasBrowserDom } from './env'
// Fonts
export { FontFace, FontFaceSet, getInstalledFontFamilies, hasSystemFonts, registerFont } from './fonts'
export type { FontFaceDescriptors, FontFaceSource } from './fonts'

// Headless rendering and testing
export { createHeadlessPixiApp } from './headless'
export type { HeadlessPixiApp, HeadlessPixiAppOptions } from './headless'

// PixiJS module injection
export { getRegisteredPixi, registerPixi } from './pixi'
export type { PixiApplicationConstructor, PixiApplicationLike, PixiApplicationOptions, PixiApplicationPluginLike, PixiModule, PixiRendererLike, PixiTickerLike } from './pixi'

// View
export { PixiSurfaceView, PixiView } from './PixiView'
export type { PixiReadyResult, PixiSurfaceReady, PixiViewProps } from './PixiView'
