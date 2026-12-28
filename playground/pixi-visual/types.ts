// The shape of an upstream visual test scene: `tests/visual/types.ts` of
// pixijs/pixijs at v8.24.0, with the renderer types as the `pixi.js` package
// names them. The runner (`scripts/pixi-visual/run.mjs`) rewrites the
// upstream `*.scene.ts` files to import `pixi.js` and hands them to
// `harness.ts`, which runs each as upstream's `tests/visual/visuals.test.ts`
// and `tester.ts` do.

import type { Container, Renderer, RendererOptions } from 'pixi.js'

/** The renderers a scene may run on; the runner runs `webgpu` only. */
export type RenderType = 'webgl1' | 'webgl2' | 'webgpu' | 'canvas'
export type RenderTypeFlags = Record<RenderType, boolean>

export interface TestScene {
  /** What the scene shows, as the test's name says. */
  it: string
  /** Builds the scene in `scene` (the stage's second child, over the background): what the snapshot shows. */
  create: (scene: Container, renderer: Renderer) => Promise<void>
  /** The snapshot's id instead of the scene file's name (`graphics-basic-scene-ts` for `graphics-basic.scene.ts`). */
  id?: string
  /** The renderer's options over upstream's defaults (128 × 128 over `0x1099bb`). */
  options?: Partial<RendererOptions>
  /** The pixels that may differ from the snapshot in CI (100). */
  pixelMatch?: number
  /** The same for local runs, where the fonts differ (CI's limit when left out). */
  pixelMatchLocal?: number
  /** Not run (passes trivially upstream). */
  skip?: boolean
  /** Not run in CI. */
  skipCI?: boolean
  /** Run alone, upstream: the runner ignores it. */
  only?: boolean
  /** The renderers the scene runs on: a list, or a flag per renderer (the others as given). */
  renderers?: Partial<RenderTypeFlags> | RenderType[]
  /** The renderers the scene does not run on. */
  excludeRenderers?: RenderType[]
}
