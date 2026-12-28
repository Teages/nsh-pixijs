// The descriptors and commands of the WebGPU proxy as the Rust bridge
// reads them (`ext/nsh-pixijs/src/gpu/convert.rs` and `commands.rs`): JSON
// in WebGPU's own shape and camelCase, where a resource PixiJS passes as an
// object (`GPUTexture`, `GPUBuffer`, a shader module, a layout) is its id,
// and every field is one of the bridge's own. The bridge's serde descriptors
// refuse a key they do not know (`deny_unknown_fields`), so each serializer
// below copies the fields it knows and nothing else: PixiJS hands whole
// objects through at times (a `TextureStyle` as a `GPUSamplerDescriptor`,
// a colour attachment spread from a render target's), and those carry more.
//
// `undefined` fields are left out (JSON drops them too, but not `null`, and
// `null` means something to the bridge: an empty slot, no view of a mip).

/// <reference path="./webgpu.d.ts" />

/** Where a proxied resource keeps the id the bridge knows it by. */
export const ID = Symbol('nsh-pixijs.id')

/** Where a proxied resource keeps what it is. */
export const KIND = Symbol('nsh-pixijs.kind')

/** The id of `resource`: a proxied resource, or a number already. */
export function idOf(resource: object | number, what: string): number {
  if (typeof resource === 'number')
    return resource
  const id = (resource as Record<symbol, unknown>)[ID]
  if (typeof id !== 'number') {
    throw new TypeError(`${what}: expected a WebGPU object of this device, got ${describe(resource)}`)
  }
  return id
}

function describe(value: unknown): string {
  if (value === null || value === undefined)
    return String(value)
  const type = typeof value
  if (type === 'object' || type === 'function')
    return (value as { constructor?: { name?: string } }).constructor?.name ?? type
  return `${type} ${String(value)}`
}

function label(desc: { label?: unknown }): string | undefined {
  return typeof desc.label === 'string'
    ? desc.label
    : undefined
}

/** `record`, without the fields whose value is `undefined`. */
function defined<T extends Record<string, any>>(record: T): Partial<T> {
  const out: Partial<T> = {}
  for (const key in record) {
    if (record[key] !== undefined)
      out[key] = record[key]
  }
  return out
}

/** The numbers of `record` that are defined. */
function compact(record: Record<string, number | undefined>): Record<string, number> {
  const out: Record<string, number> = {}
  for (const key in record) {
    if (record[key] !== undefined)
      out[key] = record[key]
  }
  return out
}

/** A `GPUExtent3D` as `{ width, height, depthOrArrayLayers }`. */
export function extent(size: GPUExtent3D): Record<string, number> {
  if (typeof size === 'number')
    return { width: size }
  if (typeof size === 'object' && size !== null && Symbol.iterator in size) {
    const [width, height, depthOrArrayLayers] = [...size]
    if (!Number.isInteger(width) || width <= 0 || (height !== undefined && !Number.isInteger(height)))
      throw new TypeError(`an extent is one to three whole numbers, not [${[...size].join(', ')}]`)
    return compact({ width, height, depthOrArrayLayers })
  }
  const { width, height, depthOrArrayLayers } = size as { width: number, height?: number, depthOrArrayLayers?: number }
  if (!Number.isInteger(width) || width <= 0)
    throw new TypeError(`an extent's width is a whole number above zero, not ${describe(width)}`)
  return compact({ width, height, depthOrArrayLayers })
}

/** A `GPUOrigin3D` as `{ x, y, z }`. */
export function origin(at: GPUOrigin3D | undefined): Record<string, number> {
  if (at === undefined)
    return {}
  if (typeof at === 'object' && at !== null && Symbol.iterator in at) {
    const [x, y, z] = [...at]
    return compact({ x, y, z })
  }
  const { x, y, z } = at as { x?: number, y?: number, z?: number }
  return compact({ x, y, z })
}

/** A `GPUColor` as `{ r, g, b, a }` (alpha 1 when left out). */
export function color(value: GPUColor): Record<string, number> {
  if (typeof value === 'object' && value !== null && Symbol.iterator in value) {
    const [r, g, b, a = 1] = [...value]
    return { r, g, b, a }
  }
  const { r, g, b, a = 1 } = value as { r: number, g: number, b: number, a?: number }
  return { r, g, b, a }
}

/** `GPUTextureDescriptor`. */
export function textureDescriptor(desc: GPUTextureDescriptor): string {
  return JSON.stringify(defined({
    label: label(desc),
    size: extent(desc.size),
    mipLevelCount: desc.mipLevelCount ?? 1,
    sampleCount: desc.sampleCount ?? 1,
    dimension: desc.dimension ?? '2d',
    format: desc.format,
    usage: desc.usage,
    viewFormats: desc.viewFormats === undefined
      ? []
      : [...desc.viewFormats],
  }))
}

/** `GPUTextureViewDescriptor`; `{}` is a view of all of the texture. */
export function textureViewDescriptor(desc: GPUTextureViewDescriptor | undefined): string | undefined {
  if (!desc)
    return undefined
  return JSON.stringify(defined({
    label: label(desc),
    format: desc.format,
    dimension: desc.dimension,
    aspect: desc.aspect,
    baseMipLevel: desc.baseMipLevel,
    mipLevelCount: desc.mipLevelCount,
    baseArrayLayer: desc.baseArrayLayer,
    arrayLayerCount: desc.arrayLayerCount,
  }))
}

/** `GPUSamplerDescriptor`: the descriptor's own fields, whatever else the object carries. */
export function samplerDescriptor(desc: GPUSamplerDescriptor | undefined): string {
  const d = (desc ?? {}) as GPUSamplerDescriptor
  return JSON.stringify(defined({
    label: label(d),
    addressModeU: d.addressModeU,
    addressModeV: d.addressModeV,
    addressModeW: d.addressModeW,
    magFilter: d.magFilter,
    minFilter: d.minFilter,
    mipmapFilter: d.mipmapFilter,
    lodMinClamp: d.lodMinClamp,
    lodMaxClamp: d.lodMaxClamp,
    compare: d.compare,
    maxAnisotropy: d.maxAnisotropy,
  }))
}

/** `GPUBindGroupLayoutDescriptor`. */
export function bindGroupLayoutDescriptor(desc: GPUBindGroupLayoutDescriptor): string {
  return JSON.stringify(defined({
    label: label(desc),
    entries: desc.entries.map(entry => defined({
      binding: entry.binding,
      visibility: entry.visibility,
      buffer: entry.buffer === undefined
        ? undefined
        : defined({
            type: entry.buffer.type ?? 'uniform',
            hasDynamicOffset: entry.buffer.hasDynamicOffset ?? false,
            minBindingSize: entry.buffer.minBindingSize,
          }),
      sampler: entry.sampler === undefined
        ? undefined
        : { type: entry.sampler.type },
      texture: entry.texture === undefined
        ? undefined
        : defined({
            sampleType: entry.texture.sampleType ?? 'float',
            viewDimension: entry.texture.viewDimension ?? '2d',
            multisampled: entry.texture.multisampled ?? false,
          }),
      storageTexture: entry.storageTexture === undefined
        ? undefined
        : defined({
            access: entry.storageTexture.access ?? 'write-only',
            format: entry.storageTexture.format,
            viewDimension: entry.storageTexture.viewDimension ?? '2d',
          }),
    })),
  }))
}

/** `GPUPipelineLayoutDescriptor`: the layouts by id, `null` for an empty slot. */
export function pipelineLayoutDescriptor(desc: GPUPipelineLayoutDescriptor): string {
  return JSON.stringify(defined({
    label: label(desc),
    bindGroupLayouts: desc.bindGroupLayouts.map(layout => layout === null
      ? null
      : idOf(layout, 'createPipelineLayout.bindGroupLayouts')),
  }))
}

/** `GPUBindGroupDescriptor`: each resource by id. */
export function bindGroupDescriptor(desc: GPUBindGroupDescriptor): string {
  return JSON.stringify(defined({
    label: label(desc),
    layout: idOf(desc.layout, 'createBindGroup.layout'),
    entries: desc.entries.map(entry => ({
      binding: entry.binding,
      resource: bindingResource(entry.resource),
    })),
  }))
}

/** A `GPUBindingResource`: `{ buffer, offset, size }`, a sampler or a texture view. */
function bindingResource(resource: GPUBindingResource): Record<string, unknown> {
  if ('buffer' in resource) {
    return {
      buffer: idOf(resource.buffer, 'a bind group entry\'s buffer'),
      offset: resource.offset ?? 0,
      size: resource.size ?? null,
    }
  }
  const id = idOf(resource, 'a bind group entry\'s resource')
  return isSampler(resource)
    ? { sampler: id }
    : { textureView: id }
}

/** Whether `resource` is a `GPUSampler` (it is the only resource without a kind of its own to tell it by). */
function isSampler(resource: object): boolean {
  return (resource as Record<symbol, unknown>)[KIND] === 'sampler'
}

/** A `GPUProgrammableStage`: the module by id. */
function stage(theStage: GPUProgrammableStage, what: string): Record<string, unknown> {
  return defined({
    module: idOf(theStage.module, `${what}.module`),
    entryPoint: theStage.entryPoint,
    constants: theStage.constants === undefined
      ? undefined
      : { ...theStage.constants },
  })
}

function stencilFace(face: GPUStencilFaceState | undefined): Record<string, unknown> | undefined {
  if (face === undefined)
    return undefined
  return defined({
    compare: face.compare,
    failOp: face.failOp,
    depthFailOp: face.depthFailOp,
    passOp: face.passOp,
  })
}

function blendComponent(component: GPUBlendComponent): Record<string, unknown> {
  return defined({ srcFactor: component.srcFactor ?? 'one', dstFactor: component.dstFactor ?? 'zero', operation: component.operation ?? 'add' })
}

/** A pipeline's `layout`: `"auto"`, a pipeline layout or `{ pipelineLayoutId }` (a descriptor in its place is refused: it would have to be made first). */
export function pipelineLayout(layout: GPUPipelineLayout | GPUPipelineLayoutDescriptor | 'auto' | undefined): 'auto' | { pipelineLayoutId: number } {
  if (layout === undefined || layout === 'auto')
    return 'auto'
  return {
    pipelineLayoutId: idOf(layout as object, 'pipeline.layout (a layout of device.createPipelineLayout, or "auto")'),
  }
}

/** `GPURenderPipelineDescriptor`. */
export function renderPipelineDescriptor(desc: GPURenderPipelineDescriptor): string {
  return JSON.stringify(defined({
    label: label(desc),
    layout: pipelineLayout(desc.layout),
    vertex: {
      ...stage(desc.vertex, 'vertex'),
      buffers: desc.vertex.buffers === undefined
        ? []
        : desc.vertex.buffers.map(buffer => buffer === null
            ? null
            : defined({
                arrayStride: buffer.arrayStride,
                stepMode: buffer.stepMode ?? 'vertex',
                attributes: buffer.attributes.map(attribute => ({ format: attribute.format, offset: attribute.offset, shaderLocation: attribute.shaderLocation })),
              })),
    },
    primitive: desc.primitive === undefined
      ? undefined
      : defined({
          topology: desc.primitive.topology ?? 'triangle-list',
          stripIndexFormat: desc.primitive.stripIndexFormat,
          frontFace: desc.primitive.frontFace ?? 'ccw',
          cullMode: desc.primitive.cullMode ?? 'none',
          unclippedDepth: desc.primitive.unclippedDepth ?? false,
        }),
    depthStencil: desc.depthStencil === undefined
      ? undefined
      : defined({
          format: desc.depthStencil.format,
          depthWriteEnabled: desc.depthStencil.depthWriteEnabled,
          depthCompare: desc.depthStencil.depthCompare,
          stencilFront: stencilFace(desc.depthStencil.stencilFront),
          stencilBack: stencilFace(desc.depthStencil.stencilBack),
          stencilReadMask: desc.depthStencil.stencilReadMask ?? 0xFFFF_FFFF,
          stencilWriteMask: desc.depthStencil.stencilWriteMask ?? 0xFFFF_FFFF,
          depthBias: desc.depthStencil.depthBias ?? 0,
          depthBiasSlopeScale: desc.depthStencil.depthBiasSlopeScale ?? 0,
          depthBiasClamp: desc.depthStencil.depthBiasClamp ?? 0,
        }),
    multisample: {
      count: desc.multisample?.count ?? 1,
      mask: desc.multisample?.mask ?? 0xFFFF_FFFF,
      alphaToCoverageEnabled: desc.multisample?.alphaToCoverageEnabled ?? false,
    },
    fragment: desc.fragment === undefined
      ? undefined
      : {
          ...stage(desc.fragment, 'fragment'),
          targets: desc.fragment.targets.map(target => target === null
            ? null
            : defined({
                format: target.format,
                blend: target.blend === undefined
                  ? undefined
                  : {
                      color: blendComponent(target.blend.color),
                      alpha: blendComponent(target.blend.alpha),
                    },
                writeMask: target.writeMask ?? 0xF,
              })),
        },
  }))
}

/** `GPUComputePipelineDescriptor`. */
export function computePipelineDescriptor(desc: GPUComputePipelineDescriptor): string {
  return JSON.stringify(defined({
    label: label(desc),
    layout: pipelineLayout(desc.layout),
    compute: stage(desc.compute, 'compute'),
  }))
}

/** `GPURenderBundleEncoderDescriptor`. */
export function renderBundleEncoderDescriptor(desc: GPURenderBundleEncoderDescriptor): string {
  return JSON.stringify(defined({
    label: label(desc),
    colorFormats: desc.colorFormats.map(format => format ?? null),
    depthStencilFormat: desc.depthStencilFormat,
    sampleCount: desc.sampleCount ?? 1,
    depthReadOnly: desc.depthReadOnly ?? false,
    stencilReadOnly: desc.stencilReadOnly ?? false,
  }))
}

/** `GPUImageCopyTexture`: the texture by id. */
export function imageCopyTexture(copy: GPUImageCopyTexture, what: string): Record<string, unknown> {
  return defined({
    texture: idOf(copy.texture, `${what}.texture`),
    mipLevel: copy.mipLevel ?? 0,
    origin: copy.origin === undefined
      ? undefined
      : origin(copy.origin),
    aspect: copy.aspect,
  })
}

/** `GPUImageCopyBuffer`: the buffer by id, and the data's layout. */
export function imageCopyBuffer(copy: GPUImageCopyBuffer, what: string): Record<string, unknown> {
  return {
    buffer: idOf(copy.buffer, `${what}.buffer`),
    ...dataLayout(copy),
  }
}

/** `GPUImageDataLayout`. */
export function dataLayout(layout: GPUImageDataLayout): Record<string, unknown> {
  return defined({ offset: layout.offset ?? 0, bytesPerRow: layout.bytesPerRow, rowsPerImage: layout.rowsPerImage })
}

/** The options of `copyExternalImageToTexture`, the deprecated ones of its destination included. */
export function bitmapCopyOptions(source: GPUCopyExternalImageSourceInfo, destination: GPUImageCopyTextureTagged, copySize: GPUExtent3D | undefined): string {
  const premultipliedAlpha = source.premultipliedAlpha ?? destination.premultipliedAlpha ?? false
  return JSON.stringify(defined({
    srcOrigin: origin(source.origin),
    copySize: copySize === undefined
      ? undefined
      : extent(copySize),
    flipY: source.flipY ?? false,
    premultipliedAlpha,
  }))
}
