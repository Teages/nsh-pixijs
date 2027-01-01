// The seam between the WebGPU proxy (`webgpu-proxy.ts`) and the host that
// draws: the Rust bridge `WgpuDevice` (`nsh-pixijs/native`, the device a
// surface's view published) is the implementation, but the proxy is written
// against `HostGpuDevice` alone, so another backend (a mock in the tests, or
// an engine's own device one day) can stand in.
//
// `HostGpuDevice` is `WgpuDevice`'s shape, member for member: the Rust class
// satisfies it as it is (`nshGpuBackend` hands it back unconverted), and a
// test's recording fake implements it as plain functions.

import type { NativeCanvas2D, PixiSurface } from 'nsh-pixijs/native'
import { NativeImageBitmap, WgpuDevice } from 'nsh-pixijs/native'

/**
 * What a renderer's WebGPU device does on the host: every resource is made
 * by a JSON descriptor in WebGPU's own shape and named by an id, commands
 * cross as the binary command stream (or legacy JSON arrays of ops on hosts
 * without the binary finish methods), and nothing panics on bad input (it
 * throws).
 *
 * `Image` is the host's decoded image (`NativeImageBitmap`), `Canvas` its
 * canvas 2D (`NativeCanvas2D`), each copied to a texture without its pixels
 * crossing JS.
 */
export interface HostGpuDevice<Image = NativeImageBitmap, Canvas = NativeCanvas2D> {
  /** The surface the device is for (`PixiSurface.id`). */
  readonly surfaceId: number
  /** The device generation: once the surface's is another, NSH reopened the device and what was made here is stale. */
  readonly deviceGeneration: number
  /** Whether the surface still has the device this was made for. */
  readonly isCurrent: boolean
  /** The device's limits as a `GPUSupportedLimits` object (JSON). */
  limitsJson: () => string
  /** The device's features as WebGPU names them, as a JSON array. */
  featuresJson: () => string
  /** The surface's texture format as WebGPU names it; empty until the view's first frame. */
  preferredFormat: () => string
  /** The surface's back buffer as `{ textureId, width, height, format }` (JSON). */
  acquireSurfaceTexture: () => string
  /** Makes the back buffer the frame the view shows next; `false` with nothing to present. */
  present: () => boolean
  /** The pixels of a texture of the device, read back as RGBA (a WebGPU-backed canvas's own texture); `WgpuDevice` has it. */
  readbackTextureRgba?: (textureId: number, unpremultiply?: boolean | null) => Uint8Array

  createBuffer: (size: number, usage: number, mappedAtCreation: boolean, label?: string | null) => number
  writeBuffer: (bufferId: number, offset: number, data: Uint8Array) => void
  destroyBuffer: (id: number) => void
  createTexture: (descJson: string) => number
  createTextureView: (textureId: number, descJson?: string | null) => number
  destroyTexture: (id: number) => void
  destroyTextureView: (id: number) => void
  writeTexture: (destJson: string, data: Uint8Array, layoutJson: string, sizeJson: string) => void
  copyImageBitmapToTexture: (bitmap: Image, destJson: string, optionsJson: string) => void
  /** `copyExternalImageToTexture` of a canvas 2D: its (premultiplied) pixels to `dest.texture` (`GPUImageCopyTexture` JSON) as `options` say (`srcOrigin`, `copySize`, `flipY`, `premultipliedAlpha`), read when called. */
  copyCanvas2dToTexture: (canvas: Canvas, destJson: string, optionsJson: string) => void
  createSampler: (descJson: string) => number
  destroySampler: (id: number) => void
  createShaderModule: (code: string, label?: string | null) => number
  destroyShaderModule: (id: number) => void
  createBindGroupLayout: (descJson: string) => number
  createPipelineLayout: (descJson: string) => number
  createBindGroup: (descJson: string) => number
  destroyBindGroup: (id: number) => void
  destroyBindGroupLayout: (id: number) => void
  destroyPipelineLayout: (id: number) => void
  createRenderPipeline: (descJson: string) => number
  renderPipelineGetBindGroupLayout: (pipelineId: number, index: number) => number
  createComputePipeline: (descJson: string) => number
  computePipelineGetBindGroupLayout: (pipelineId: number, index: number) => number
  destroyRenderPipeline: (id: number) => void
  destroyComputePipeline: (id: number) => void
  finishRenderBundle: (descJson: string, opsJson: string) => number
  /** Binary command stream counterpart (`commands_binary.rs`); present on `WgpuDevice`. */
  finishRenderBundleBinary?: (descJson: string, ops: Uint8Array) => number
  destroyRenderBundle: (id: number) => void
  finishCommandEncoder: (opsJson: string) => number
  /** Binary command stream counterpart (`commands_binary.rs`); present on `WgpuDevice`. */
  finishCommandEncoderBinary?: (ops: Uint8Array) => number
  submit: (commandIds: number[], presentAfter: boolean) => void
  pushErrorScope: (filter: string) => void
  popErrorScope: () => string | null
  /** Frees the bridge now (else when it is collected); the object throws after. */
  dispose: () => void
}

/**
 * The host a `PixiView` renders through: the device of a surface, images
 * for its textures, and the present that shows a frame.
 */
export interface HostGpuBackend<Image = NativeImageBitmap> {
  /** The device `surface`'s view published; throws until a GPU view of the surface is mounted. */
  createDevice: (surface: PixiSurface) => HostGpuDevice<Image>
  /** The image of encoded `bytes` (PNG, JPEG or WebP), decoded. */
  decodeImage: (bytes: Uint8Array) => Image
  /** The image of encoded `bytes`, decoded off JS's thread when the host can; falls back to `decodeImage`. */
  decodeImageAsync?: (bytes: Uint8Array) => Promise<Image>
  /** An image of raw RGBA `data`, `width` × `height`. */
  createImage: (width: number, height: number, data: Uint8Array) => Image
  /** Makes the back buffer the device last acquired the frame the view shows next. */
  present: (device: HostGpuDevice<Image>) => boolean
}

/** The `nsh-gpu` bridge: `WgpuDevice` on the device a surface's view published, and `NativeImageBitmap`. */
export const nshGpuBackend: HostGpuBackend = {
  createDevice: surface => new WgpuDevice(surface),
  decodeImage: bytes => new NativeImageBitmap(bytes),
  decodeImageAsync: bytes => NativeImageBitmap.decodeAsync(bytes),
  createImage: (width, height, data) => NativeImageBitmap.fromRgba(width, height, data),
  present: device => device.present(),
}
