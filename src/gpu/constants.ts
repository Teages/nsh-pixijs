// WebGPU's global bitmask constants, as a browser's `lib.dom` declares them:
// `GPUBufferUsage.COPY_DST`, `GPUTextureUsage.RENDER_ATTACHMENT`,
// `GPUShaderStage.FRAGMENT`, `GPUColorWrite.ALL` and `GPUMapMode.READ`. They
// are plain objects of frozen numbers, the same bits the Rust bridge reads
// (`ext/nsh-pixijs/src/gpu/convert.rs`), so what PixiJS composes here is what
// `wgpu` gets there.
//
// `ensurePixiRuntime` installs them as globals only where they are undefined
// (QuickJS has none of them; a browser has its own, which stay).

/** `GPUBufferUsage`: `MAP_READ` is 1, `COPY_DST` 8, `QUERY_RESOLVE` 512. */
export const GPUBufferUsage = Object.freeze({
  MAP_READ: 0x0001,
  MAP_WRITE: 0x0002,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
  INDIRECT: 0x0100,
  QUERY_RESOLVE: 0x0200,
})

/** `GPUTextureUsage`: `COPY_SRC` is 1, `RENDER_ATTACHMENT` 16. */
export const GPUTextureUsage = Object.freeze({
  COPY_SRC: 0x01,
  COPY_DST: 0x02,
  TEXTURE_BINDING: 0x04,
  STORAGE_BINDING: 0x08,
  RENDER_ATTACHMENT: 0x10,
})

/** `GPUShaderStage`: `VERTEX` is 1, `FRAGMENT` 2, `COMPUTE` 4. */
export const GPUShaderStage = Object.freeze({
  VERTEX: 0x1,
  FRAGMENT: 0x2,
  COMPUTE: 0x4,
})

/** `GPUColorWrite`: `RED` is 1, `ALPHA` 8, `ALL` every channel. */
export const GPUColorWrite = Object.freeze({
  RED: 0x1,
  GREEN: 0x2,
  BLUE: 0x4,
  ALPHA: 0x8,
  ALL: 0xF,
})

/** `GPUMapMode`. */
export const GPUMapMode = Object.freeze({
  READ: 0x1,
  WRITE: 0x2,
})

/** Every usage bit WebGPU defines for a buffer (the first ten; `wgpu` adds its own beyond them). */
export const BUFFER_USAGE_MASK = 0x3FF

/** Every usage bit WebGPU defines for a texture (the first five). */
export const TEXTURE_USAGE_MASK = 0x1F

/** The constants by their global names. */
export const WEBGPU_CONSTANTS = Object.freeze({
  GPUBufferUsage,
  GPUTextureUsage,
  GPUShaderStage,
  GPUColorWrite,
  GPUMapMode,
})

export type WebGPUConstantName = keyof typeof WEBGPU_CONSTANTS
