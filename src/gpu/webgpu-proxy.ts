// The WebGPU proxy: a `GPUDevice` for `pixi.js` whose every call lands on the
// host's device (`HostGpuDevice`, the Rust bridge `WgpuDevice`). Each
// resource PixiJS makes is made on the host and named by the id it gives
// back; each descriptor crosses as the JSON `serialize.ts` writes; each
// command batch as a JSON array of ops recorded by the encoders below and
// encoded by the host on `finish()`.
//
// What a browser's device does that the host cannot, the proxy says so by
// throwing (a validation error, as a browser's would report) rather than
// doing something else: reading a buffer back (`mapAsync`), a null bind
// group, a viewport with other depth bounds. What it adds is the canvas:
// `GPUCanvasContext.getCurrentTexture()` acquires the surface's back buffer
// and the next `queue.submit` whose commands drew into it presents it.
//
// The object classes are named `Gpu…` here and implement the global WebGPU
// interfaces of `webgpu.d.ts` (`GPUBuffer`, ...), which is how a browser's
// look to `pixi.js`.

/// <reference path="./webgpu.d.ts" />
import type { HostGpuDevice as AnyHostDevice, HostGpuBackend, HostGpuDevice } from './backend'
import type { FinalizationRegistryFactory, ReclaimKindId } from './finalizer'
import { BUFFER_USAGE_MASK, TEXTURE_USAGE_MASK } from './constants'
import { RECLAIM_FLUSH_THRESHOLD, ReclaimKind, ResourceReclaimer } from './finalizer'
import * as json from './serialize'

const ID = json.ID
const KIND = json.KIND

/** An error a browser's WebGPU reports: a validation one for a refused call, `unsupported` for what the host cannot do. */
export class GpuError extends Error {
  override name = 'GPUValidationError'
  constructor(message: string, readonly kind: 'validation' | 'internal' | 'unsupported' = 'validation') {
    super(message)
    if (kind === 'internal')
      this.name = 'GPUInternalError'
    else if (kind === 'unsupported')
      this.name = 'GPUUnsupportedError'
  }
}

class GpuOutOfMemoryError extends Error {
  override name = 'GPUOutOfMemoryError'
}

/** Calls `call`, reporting what the host refused as a `GpuError` with its message. */
function onHost<T>(call: () => T): T {
  try {
    return call()
  }
  catch (error) {
    if (error instanceof GpuError)
      throw error
    throw new GpuError(error instanceof Error
      ? error.message
      : String(error))
  }
}

/** Gives `resource` its id and kind, as the serializers read them. */
function identified<T extends object>(resource: T, id: number, kind: string): T {
  Object.defineProperty(resource, ID, { value: id, enumerable: false })
  Object.defineProperty(resource, KIND, { value: kind, enumerable: false })
  return resource
}

function wholeNumber(value: number, what: string, min = 0): number {
  if (!Number.isInteger(value) || value < min) {
    throw new GpuError(`${what}: expected a whole number of at least ${min}, got ${value}`)
  }
  return value
}

// --- Buffers -------------------------------------------------------------------------------------

/** Bytes of `length`, a multiple of 4: the bridge writes multiples of 4 only, and a browser accepts any size. */
function roundUp4(length: number): number {
  return (length + 3) & ~3
}

/** `source`'s first `length` bytes, on to a multiple of 4 with zeros (the same view when they already are one). */
function padded(source: Uint8Array, length: number): Uint8Array {
  const bytes = source.subarray(0, length)
  if (bytes.byteLength === roundUp4(length))
    return bytes
  const out = new Uint8Array(roundUp4(length))
  out.set(bytes)
  return out
}

/**
 * A buffer of the device: `size` bytes as asked (any size, as a browser
 * takes; the host's is rounded up to 4). Created mapped when
 * `mappedAtCreation`: the mapped range is JS's own `ArrayBuffer` of `size`
 * bytes, which `unmap()` writes to the host.
 */
export class GpuBuffer implements globalThis.GPUBuffer {
  label: string | null
  readonly size: number
  readonly usage: number
  mapState: GPUBufferMapState
  private mapped: ArrayBuffer | undefined
  private readonly ranges = new Map<number, ArrayBuffer>()
  private destroyed = false

  constructor(id: number, private readonly host: () => AnyHostDevice, desc: GPUBufferDescriptor) {
    identified(this, id, 'buffer')
    this.label = desc.label ?? null
    this.size = wholeNumber(desc.size, 'GPUBufferDescriptor.size', 1)
    this.usage = desc.usage & BUFFER_USAGE_MASK
    this.mapped = desc.mappedAtCreation
      ? new ArrayBuffer(this.size)
      : undefined
    this.mapState = desc.mappedAtCreation ? 'mapped' : 'unmapped'
  }

  mapAsync(): Promise<undefined> {
    return Promise.reject(new GpuError('GPUBuffer.mapAsync: the nsh-gpu bridge writes buffers, it does not read them back', 'unsupported'))
  }

  getMappedRange(offset = 0, size?: number): ArrayBuffer {
    const mapped = this.mapped
    if (mapped === undefined) {
      throw new GpuError('GPUBuffer.getMappedRange: the buffer is not mapped')
    }
    wholeNumber(offset, 'getMappedRange.offset')
    if (offset % 8 !== 0) {
      throw new GpuError(`getMappedRange.offset: ${offset} is not a multiple of 8`)
    }
    const length = size ?? this.size - offset
    if (size !== undefined && (wholeNumber(size, 'getMappedRange.size') % 4 !== 0 || offset + size > this.size)) {
      throw new GpuError(`getMappedRange: the range ${offset}..${offset + size} is not within the ${this.size} bytes of the buffer, or its size is not a multiple of 4`)
    }
    if (offset === 0 && length === this.size)
      return mapped
    // A range of its own: a copy, written back when the buffer is unmapped.
    const range = mapped.slice(offset, offset + length)
    this.ranges.set(offset, range)
    return range
  }

  unmap(): void {
    this.live('unmap')
    if (this.mapped === undefined || this.mapState !== 'mapped') {
      throw new GpuError('GPUBuffer.unmap: the buffer is not mapped')
    }
    for (const [offset, range] of this.ranges) {
      new Uint8Array(this.mapped, offset, range.byteLength).set(new Uint8Array(range))
    }
    this.ranges.clear()
    const data = this.mapped
    this.mapped = undefined
    this.mapState = 'unmapped'
    onHost(() => this.host().writeBuffer(json.idOf(this, 'buffer'), 0, padded(new Uint8Array(data), this.size)))
  }

  destroy(): void {
    if (this.destroyed)
      return
    this.destroyed = true
    this.mapped = undefined
    this.mapState = 'unmapped'
    onHost(() => this.host().destroyBuffer(json.idOf(this, 'buffer')))
  }

  private live(what: string): void {
    if (this.destroyed)
      throw new GpuError(`GPUBuffer.${what}: the buffer is destroyed`)
  }
}

// --- Textures --------------------------------------------------------------------------------------

/** A texture of the device: its size and format are the descriptor's (or, for the canvas, the surface's). */
export class GpuTexture implements globalThis.GPUTexture {
  label: string | null
  readonly width: number
  readonly height: number
  readonly depthOrArrayLayers: number
  readonly mipLevelCount: number
  readonly sampleCount: number
  readonly dimension: GPUTextureDimension
  readonly format: GPUTextureFormat
  readonly usage: number
  private destroyed = false

  constructor(
    id: number,
    private readonly device: GpuDevice,
    desc: {
      width: number
      height: number
      depthOrArrayLayers?: number
      mipLevelCount?: number
      sampleCount?: number
      dimension?: GPUTextureDimension
      format: GPUTextureFormat
      usage: number
      label?: string | null
    },
    /** The surface's back buffer: destroyed only in forgetting it (the surface keeps its buffers). */
    readonly isSurface = false,
  ) {
    identified(this, id, 'texture')
    this.label = desc.label ?? null
    this.width = desc.width
    this.height = desc.height
    this.depthOrArrayLayers = desc.depthOrArrayLayers ?? 1
    this.mipLevelCount = desc.mipLevelCount ?? 1
    this.sampleCount = desc.sampleCount ?? 1
    this.dimension = desc.dimension ?? '2d'
    this.format = desc.format
    this.usage = desc.usage
  }

  createView(descriptor?: GPUTextureViewDescriptor): GPUTextureView {
    if (this.destroyed) {
      throw new GpuError('GPUTexture.createView: the texture is destroyed')
    }
    const textureId = json.idOf(this, 'texture')
    const id = onHost(() => this.device.host.createTextureView(textureId, json.textureViewDescriptor(descriptor)))
    const view = new GpuTextureView(id, this, descriptor)
    if (this.isSurface)
      this.device.noteSurfaceView(id, textureId)
    else
      this.device.trackResource(view, ReclaimKind.TextureView, id)
    return view
  }

  destroy(): void {
    if (this.destroyed)
      return
    this.destroyed = true
    const id = json.idOf(this, 'texture')
    if (this.isSurface)
      this.device.surfaceTextureDestroyed(id)
    onHost(() => this.device.host.destroyTexture(id))
  }
}

/** A view of a texture. */
export class GpuTextureView implements globalThis.GPUTextureView {
  label: string | null
  constructor(id: number, readonly texture: GpuTexture, descriptor?: GPUTextureViewDescriptor) {
    identified(this, id, 'texture-view')
    this.label = descriptor?.label ?? null
  }
}

// --- The small resources -------------------------------------------------------------------------------

/** A sampler. */
export class GpuSampler implements globalThis.GPUSampler {
  label: string | null
  private destroyed = false
  constructor(id: number, private readonly device: GpuDevice, label?: string | null) {
    identified(this, id, 'sampler')
    this.label = label ?? null
    this.device.trackResource(this, ReclaimKind.Sampler, id)
  }

  destroy(): void {
    if (this.destroyed)
      return
    this.destroyed = true
    this.device.untrackResource(this)
    onHost(() => this.device.host.destroySampler(json.idOf(this, 'sampler')))
  }
}

/** A shader module of WGSL. */
export class GpuShaderModule implements globalThis.GPUShaderModule {
  label: string | null
  private destroyed = false
  constructor(id: number, private readonly device: GpuDevice, label?: string | null) {
    identified(this, id, 'shader-module')
    this.label = label ?? null
    this.device.trackResource(this, ReclaimKind.ShaderModule, id)
  }

  destroy(): void {
    if (this.destroyed)
      return
    this.destroyed = true
    this.device.untrackResource(this)
    onHost(() => this.device.host.destroyShaderModule(json.idOf(this, 'shader-module')))
  }
}

/** A bind group layout. */
export class GpuBindGroupLayout implements globalThis.GPUBindGroupLayout {
  label: string | null
  private destroyed = false
  constructor(id: number, private readonly device: GpuDevice, label?: string | null) {
    identified(this, id, 'bind-group-layout')
    this.label = label ?? null
    this.device.trackResource(this, ReclaimKind.BindGroupLayout, id)
  }

  destroy(): void {
    if (this.destroyed)
      return
    this.destroyed = true
    this.device.untrackResource(this)
    onHost(() => this.device.host.destroyBindGroupLayout(json.idOf(this, 'bind-group-layout')))
  }
}

/** A pipeline layout. */
export class GpuPipelineLayout implements globalThis.GPUPipelineLayout {
  label: string | null
  private destroyed = false
  constructor(id: number, private readonly device: GpuDevice, label?: string | null) {
    identified(this, id, 'pipeline-layout')
    this.label = label ?? null
    this.device.trackResource(this, ReclaimKind.PipelineLayout, id)
  }

  destroy(): void {
    if (this.destroyed)
      return
    this.destroyed = true
    this.device.untrackResource(this)
    onHost(() => this.device.host.destroyPipelineLayout(json.idOf(this, 'pipeline-layout')))
  }
}

/** A bind group. */
export class GpuBindGroup implements globalThis.GPUBindGroup {
  label: string | null
  private destroyed = false
  constructor(id: number, private readonly device: GpuDevice, label?: string | null) {
    identified(this, id, 'bind-group')
    this.label = label ?? null
    this.device.trackResource(this, ReclaimKind.BindGroup, id)
  }

  destroy(): void {
    if (this.destroyed)
      return
    this.destroyed = true
    this.device.untrackResource(this)
    onHost(() => this.device.host.destroyBindGroup(json.idOf(this, 'bind-group')))
  }
}

/** A render pipeline. */
export class GpuRenderPipeline implements globalThis.GPURenderPipeline {
  label: string | null
  private destroyed = false
  constructor(readonly id: number, private readonly device: GpuDevice, label?: string | null) {
    identified(this, id, 'render-pipeline')
    this.label = label ?? null
    this.device.trackResource(this, ReclaimKind.RenderPipeline, id)
  }

  getBindGroupLayout(index: number): GPUBindGroupLayout {
    wholeNumber(index, 'getBindGroupLayout.index')
    const id = onHost(() => this.device.host.renderPipelineGetBindGroupLayout(this.id, index))
    return new GpuBindGroupLayout(id, this.device, `pipeline ${this.id} bind group layout ${index}`)
  }

  destroy(): void {
    if (this.destroyed)
      return
    this.destroyed = true
    this.device.untrackResource(this)
    onHost(() => this.device.host.destroyRenderPipeline(this.id))
  }
}

/** A compute pipeline. */
export class GpuComputePipeline implements globalThis.GPUComputePipeline {
  label: string | null
  private destroyed = false
  constructor(readonly id: number, private readonly device: GpuDevice, label?: string | null) {
    identified(this, id, 'compute-pipeline')
    this.label = label ?? null
    this.device.trackResource(this, ReclaimKind.ComputePipeline, id)
  }

  getBindGroupLayout(index: number): GPUBindGroupLayout {
    wholeNumber(index, 'getBindGroupLayout.index')
    const id = onHost(() => this.device.host.computePipelineGetBindGroupLayout(this.id, index))
    return new GpuBindGroupLayout(id, this.device, `pipeline ${this.id} bind group layout ${index}`)
  }

  destroy(): void {
    if (this.destroyed)
      return
    this.destroyed = true
    this.device.untrackResource(this)
    onHost(() => this.device.host.destroyComputePipeline(this.id))
  }
}

/** A render bundle: recorded passes, replayable with `executeBundles`. */
export class GpuRenderBundle implements globalThis.GPURenderBundle {
  label: string | null
  private destroyed = false
  constructor(readonly id: number, private readonly device: GpuDevice, label?: string | null) {
    identified(this, id, 'render-bundle')
    this.label = label ?? null
    this.device.trackResource(this, ReclaimKind.RenderBundle, id)
  }

  destroy(): void {
    if (this.destroyed)
      return
    this.destroyed = true
    this.device.untrackResource(this)
    onHost(() => this.device.host.destroyRenderBundle(this.id))
  }
}

/** A command buffer, to submit once. */
export class GpuCommandBuffer implements globalThis.GPUCommandBuffer {
  label: string | null
  submitted = false
  constructor(
    readonly id: number,
    readonly touchesSurface: boolean,
    label?: string | null,
    /** Set when the surface resized mid-frame before `getCurrentTexture()`, so encoding & presenting are skipped. */
    readonly skippedOnResize = false,
  ) {
    identified(this, id, 'command-buffer')
    this.label = label ?? null
  }
}

// --- Pass recording --------------------------------------------------------------------------------------

/** The pass commands a render pass and a render bundle encoder both record, as ops of the bridge. */
abstract class PassRecorder {
  /** The pass ops so far, as the bridge reads them. */
  readonly ops: Record<string, unknown>[] = []
  protected ended = false

  protected abstract live(what: string): void

  setPipeline(pipeline: GPURenderPipeline): void {
    this.live('setPipeline')
    this.ops.push({
      op: 'setPipeline',
      pipeline: json.idOf(pipeline, 'setPipeline.pipeline'),
    })
  }

  setBindGroup(index: number, bindGroup: GPUBindGroup | null, dynamicOffsets?: Iterable<number>): void {
    this.live('setBindGroup')
    wholeNumber(index, 'setBindGroup.index')
    if (bindGroup === null) {
      throw new GpuError('setBindGroup(null): the bridge cannot unbind a group; bind another', 'unsupported')
    }
    this.ops.push({
      op: 'setBindGroup',
      index,
      bindGroup: json.idOf(bindGroup, 'setBindGroup.bindGroup'),
      dynamicOffsets: dynamicOffsets === undefined
        ? []
        : [...dynamicOffsets].map(offset => wholeNumber(offset, 'setBindGroup.dynamicOffsets')),
    })
  }

  setVertexBuffer(slot: number, buffer: GPUBuffer | null, offset = 0, size?: number): void {
    this.live('setVertexBuffer')
    wholeNumber(slot, 'setVertexBuffer.slot')
    if (buffer === null) {
      throw new GpuError('setVertexBuffer(slot, null): the bridge cannot unbind a vertex buffer', 'unsupported')
    }
    this.ops.push({
      op: 'setVertexBuffer',
      slot,
      buffer: json.idOf(buffer, 'setVertexBuffer.buffer'),
      offset: wholeNumber(offset, 'setVertexBuffer.offset'),
      size: size === undefined
        ? null
        : wholeNumber(size, 'setVertexBuffer.size'),
    })
  }

  setIndexBuffer(buffer: GPUBuffer, indexFormat: GPUIndexFormat, offset = 0, size?: number): void {
    this.live('setIndexBuffer')
    if (indexFormat !== 'uint16' && indexFormat !== 'uint32') {
      throw new GpuError(`setIndexBuffer: the index format is "uint16" or "uint32", not ${indexFormat}`)
    }
    this.ops.push({
      op: 'setIndexBuffer',
      buffer: json.idOf(buffer, 'setIndexBuffer.buffer'),
      format: indexFormat,
      offset: wholeNumber(offset, 'setIndexBuffer.offset'),
      size: size === undefined
        ? null
        : wholeNumber(size, 'setIndexBuffer.size'),
    })
  }

  draw(vertexCount: number, instanceCount = 1, firstVertex = 0, firstInstance = 0): void {
    this.live('draw')
    this.ops.push({
      op: 'draw',
      vertexCount: wholeNumber(vertexCount, 'draw.vertexCount'),
      instanceCount: wholeNumber(instanceCount, 'draw.instanceCount'),
      firstVertex: wholeNumber(firstVertex, 'draw.firstVertex'),
      firstInstance: wholeNumber(firstInstance, 'draw.firstInstance'),
    })
  }

  drawIndexed(indexCount: number, instanceCount = 1, firstIndex = 0, baseVertex = 0, firstInstance = 0): void {
    this.live('drawIndexed')
    this.ops.push({
      op: 'drawIndexed',
      indexCount: wholeNumber(indexCount, 'drawIndexed.indexCount'),
      instanceCount: wholeNumber(instanceCount, 'drawIndexed.instanceCount'),
      firstIndex: wholeNumber(firstIndex, 'drawIndexed.firstIndex'),
      baseVertex: wholeNumber(baseVertex, 'drawIndexed.baseVertex'),
      firstInstance: wholeNumber(firstInstance, 'drawIndexed.firstInstance'),
    })
  }

  drawIndirect(indirectBuffer: GPUBuffer, indirectOffset = 0): void {
    this.live('drawIndirect')
    this.ops.push({
      op: 'drawIndirect',
      indirectBuffer: json.idOf(indirectBuffer, 'drawIndirect.indirectBuffer'),
      indirectOffset: wholeNumber(indirectOffset, 'drawIndirect.indirectOffset'),
    })
  }

  drawIndexedIndirect(indirectBuffer: GPUBuffer, indirectOffset = 0): void {
    this.live('drawIndexedIndirect')
    this.ops.push({
      op: 'drawIndexedIndirect',
      indirectBuffer: json.idOf(indirectBuffer, 'drawIndexedIndirect.indirectBuffer'),
      indirectOffset: wholeNumber(indirectOffset, 'drawIndexedIndirect.indirectOffset'),
    })
  }

  insertDebugMarker(): void {}
  pushDebugGroup(): void {}
  popDebugGroup(): void {}
}

/** A render pass: recorded into the command encoder's ops, in place. */
export class GpuRenderPassEncoder extends PassRecorder implements globalThis.GPURenderPassEncoder {
  label: string | null
  constructor(
    label: string | null | undefined,
    private readonly close: () => void,
  ) {
    super()
    this.label = label ?? null
  }

  protected override live(what: string): void {
    if (this.ended)
      throw new GpuError(`GPURenderPassEncoder.${what}: the pass is ended`)
  }

  setViewport(x: number, y: number, width: number, height: number, minDepth = 0, maxDepth = 1): void {
    this.live('setViewport')
    if (minDepth !== 0 || maxDepth !== 1) {
      throw new GpuError(`setViewport: depth bounds other than 0..1 are not supported (got ${minDepth}..${maxDepth})`, 'unsupported')
    }
    this.ops.push({
      op: 'setViewport',
      x,
      y,
      width,
      height,
    })
  }

  setScissorRect(x: number, y: number, width: number, height: number): void {
    this.live('setScissorRect')
    this.ops.push({
      op: 'setScissorRect',
      x: wholeNumber(x, 'setScissorRect.x'),
      y: wholeNumber(y, 'setScissorRect.y'),
      width: wholeNumber(width, 'setScissorRect.width'),
      height: wholeNumber(height, 'setScissorRect.height'),
    })
  }

  setStencilReference(reference: number): void {
    this.live('setStencilReference')
    this.ops.push({
      op: 'setStencilReference',
      reference: wholeNumber(reference, 'setStencilReference.reference'),
    })
  }

  setBlendConstant(color: GPUColor): void {
    this.live('setBlendConstant')
    this.ops.push({
      op: 'setBlendConstant',
      color: json.color(color),
    })
  }

  executeBundles(bundles: Iterable<GPURenderBundle>): void {
    this.live('executeBundles')
    this.ops.push({
      op: 'executeBundles',
      bundles: [...bundles].map(bundle => json.idOf(bundle, 'executeBundles.bundles')),
    })
  }

  end(): void {
    this.live('end')
    this.ended = true
    this.close()
  }
}

/** A compute pass. */
export class GpuComputePassEncoder implements globalThis.GPUComputePassEncoder {
  label: string | null
  readonly ops: Record<string, unknown>[] = []
  private ended = false

  constructor(label: string | null | undefined, private readonly close: () => void) {
    this.label = label ?? null
  }

  private live(what: string): void {
    if (this.ended)
      throw new GpuError(`GPUComputePassEncoder.${what}: the pass is ended`)
  }

  setPipeline(pipeline: GPUComputePipeline): void {
    this.live('setPipeline')
    this.ops.push({
      op: 'setPipeline',
      pipeline: json.idOf(pipeline, 'setPipeline.pipeline'),
    })
  }

  setBindGroup(index: number, bindGroup: GPUBindGroup | null, dynamicOffsets?: Iterable<number>): void {
    this.live('setBindGroup')
    wholeNumber(index, 'setBindGroup.index')
    if (bindGroup === null) {
      throw new GpuError('setBindGroup(null): the bridge cannot unbind a group; bind another', 'unsupported')
    }
    this.ops.push({
      op: 'setBindGroup',
      index,
      bindGroup: json.idOf(bindGroup, 'setBindGroup.bindGroup'),
      dynamicOffsets: dynamicOffsets === undefined
        ? []
        : [...dynamicOffsets],
    })
  }

  dispatchWorkgroups(x: number, y = 1, z = 1): void {
    this.live('dispatchWorkgroups')
    this.ops.push({
      op: 'dispatchWorkgroups',
      x: wholeNumber(x, 'dispatchWorkgroups.x'),
      y: wholeNumber(y, 'dispatchWorkgroups.y'),
      z: wholeNumber(z, 'dispatchWorkgroups.z'),
    })
  }

  dispatchWorkgroupsIndirect(indirectBuffer: GPUBuffer, indirectOffset = 0): void {
    this.live('dispatchWorkgroupsIndirect')
    this.ops.push({
      op: 'dispatchWorkgroupsIndirect',
      indirectBuffer: json.idOf(indirectBuffer, 'dispatchWorkgroupsIndirect.indirectBuffer'),
      indirectOffset: wholeNumber(indirectOffset, 'dispatchWorkgroupsIndirect.indirectOffset'),
    })
  }

  insertDebugMarker(): void {}
  pushDebugGroup(): void {}
  popDebugGroup(): void {}

  end(): void {
    this.live('end')
    this.ended = true
    this.close()
  }
}

/** A render bundle encoder: the pass commands of a render pass, without the pass state, finished into a bundle. */
export class GpuRenderBundleEncoder extends PassRecorder implements globalThis.GPURenderBundleEncoder {
  label: string | null
  private finished = false

  constructor(
    private readonly device: GpuDevice,
    private readonly descriptor: GPURenderBundleEncoderDescriptor,
  ) {
    super()
    this.label = descriptor.label ?? null
  }

  protected override live(what: string): void {
    if (this.finished)
      throw new GpuError(`GPURenderBundleEncoder.${what}: the bundle is finished`)
  }

  finish(descriptor?: GPURenderBundleDescriptor): GPURenderBundle {
    this.live('finish')
    this.finished = true
    const id = onHost(() => this.device.host.finishRenderBundle(
      json.renderBundleEncoderDescriptor(this.descriptor),
      JSON.stringify(this.ops),
    ))
    return new GpuRenderBundle(id, this.device, descriptor?.label ?? this.label)
  }
}

/** A command encoder: its passes and copies as ops, encoded by the host on `finish()`. */
export class GpuCommandEncoder implements globalThis.GPUCommandEncoder {
  label: string | null
  private readonly ops: Record<string, unknown>[] = []
  private openPass: { end: () => void } | undefined
  private finished = false
  /** Whether a copy of the encoder wrote into the surface's back buffer. */
  private copiedIntoSurface = false

  constructor(
    label: string | null | undefined,
    private readonly device: GpuDevice,
  ) {
    this.label = label ?? null
  }

  beginRenderPass(descriptor: GPURenderPassDescriptor): GPURenderPassEncoder {
    this.ready('beginRenderPass')
    const pass: Record<string, unknown> = {
      op: 'beginRenderPass',
      label: typeof descriptor.label === 'string'
        ? descriptor.label
        : undefined,
      colorAttachments: descriptor.colorAttachments.map((attachment, index) => {
        if (attachment === null || attachment === undefined)
          return null
        return {
          viewId: json.idOf(attachment.view, `colorAttachments[${index}].view`),
          resolveTargetId: attachment.resolveTarget === undefined
            ? null
            : json.idOf(attachment.resolveTarget, `colorAttachments[${index}].resolveTarget`),
          loadOp: attachment.loadOp,
          storeOp: attachment.storeOp,
          depthSlice: attachment.depthSlice,
          clearValue: attachment.clearValue === undefined
            ? undefined
            : json.color(attachment.clearValue),
        }
      }),
      depthStencilAttachment: descriptor.depthStencilAttachment === undefined
        ? undefined
        : {
            viewId: json.idOf(descriptor.depthStencilAttachment.view, 'depthStencilAttachment.view'),
            depthLoadOp: descriptor.depthStencilAttachment.depthLoadOp,
            depthStoreOp: descriptor.depthStencilAttachment.depthStoreOp,
            depthClearValue: descriptor.depthStencilAttachment.depthClearValue ?? 1,
            depthReadOnly: descriptor.depthStencilAttachment.depthReadOnly ?? false,
            stencilLoadOp: descriptor.depthStencilAttachment.stencilLoadOp,
            stencilStoreOp: descriptor.depthStencilAttachment.stencilStoreOp,
            stencilClearValue: descriptor.depthStencilAttachment.stencilClearValue ?? 0,
            stencilReadOnly: descriptor.depthStencilAttachment.stencilReadOnly ?? false,
          },
      ops: [],
    }
    const encoder = new GpuRenderPassEncoder(descriptor.label, () => {
      this.openPass = undefined
    })
    pass.ops = encoder.ops
    this.ops.push(pass)
    this.openPass = encoder
    return encoder
  }

  beginComputePass(descriptor?: GPUComputePassDescriptor): GPUComputePassEncoder {
    this.ready('beginComputePass')
    const pass: Record<string, unknown> = {
      op: 'beginComputePass',
      label: typeof descriptor?.label === 'string'
        ? descriptor.label
        : undefined,
      ops: [],
    }
    const encoder = new GpuComputePassEncoder(descriptor?.label, () => {
      this.openPass = undefined
    })
    pass.ops = encoder.ops
    this.ops.push(pass)
    this.openPass = encoder
    return encoder
  }

  copyBufferToBuffer(source: GPUBuffer, sourceOffset: number, destination: GPUBuffer, destinationOffset: number, size: number): void {
    this.ready('copyBufferToBuffer')
    this.ops.push({
      op: 'copyBufferToBuffer',
      source: json.idOf(source, 'copyBufferToBuffer.source'),
      destination: json.idOf(destination, 'copyBufferToBuffer.destination'),
      size: wholeNumber(size, 'copyBufferToBuffer.size', 1),
      sourceOffset: wholeNumber(sourceOffset, 'copyBufferToBuffer.sourceOffset'),
      destinationOffset: wholeNumber(destinationOffset, 'copyBufferToBuffer.destinationOffset'),
    })
  }

  copyBufferToTexture(source: GPUImageCopyBuffer, destination: GPUImageCopyTexture, copySize: GPUExtent3D): void {
    this.ready('copyBufferToTexture')
    this.ops.push({
      op: 'copyBufferToTexture',
      source: json.imageCopyBuffer(source, 'copyBufferToTexture.source'),
      destination: this.copiedTexture(destination, 'copyBufferToTexture.destination', true),
      copySize: json.extent(copySize),
    })
  }

  copyTextureToBuffer(source: GPUImageCopyTexture, destination: GPUImageCopyBuffer, copySize: GPUExtent3D): void {
    this.ready('copyTextureToBuffer')
    this.ops.push({
      op: 'copyTextureToBuffer',
      source: this.copiedTexture(source, 'copyTextureToBuffer.source'),
      destination: json.imageCopyBuffer(destination, 'copyTextureToBuffer.destination'),
      copySize: json.extent(copySize),
    })
  }

  copyTextureToTexture(source: GPUImageCopyTexture, destination: GPUImageCopyTexture, copySize: GPUExtent3D): void {
    this.ready('copyTextureToTexture')
    this.ops.push({
      op: 'copyTextureToTexture',
      source: this.copiedTexture(source, 'copyTextureToTexture.source'),
      destination: this.copiedTexture(destination, 'copyTextureToTexture.destination', true),
      copySize: json.extent(copySize),
    })
  }

  finish(descriptor?: GPUCommandBufferDescriptor): GPUCommandBuffer {
    if (this.finished)
      throw new GpuError('GPUCommandEncoder.finish: the encoder is finished')
    if (this.openPass !== undefined) {
      throw new GpuError('GPUCommandEncoder.finish: a pass of the encoder is not ended')
    }
    this.finished = true
    const touchesSurface = this.copiedIntoSurface || this.device.touchesSurface(this.ops)
    if (touchesSurface && this.device.hasSurfaceSizeMismatch()) {
      // The surface resized mid-frame between renderer.resize() and
      // getCurrentTexture(): skip encoding this mismatched pass into wgpu so
      // no MSAA/resolveTarget validation error fires and the retained frame
      // stays shown until PixiView retries at the new size.
      return new GpuCommandBuffer(0, true, descriptor?.label ?? this.label, true)
    }
    const id = onHost(() => this.device.host.finishCommandEncoder(JSON.stringify(this.ops)))
    return new GpuCommandBuffer(id, touchesSurface, descriptor?.label ?? this.label)
  }

  insertDebugMarker(): void {}
  pushDebugGroup(): void {}
  popDebugGroup(): void {}

  private ready(what: string): void {
    if (this.finished)
      throw new GpuError(`GPUCommandEncoder.${what}: the encoder is finished`)
    if (this.openPass !== undefined) {
      throw new GpuError(`GPUCommandEncoder.${what}: a pass of the encoder is open; end it first`)
    }
  }

  /** A copy of a texture as the bridge reads it; a copy into the surface's back buffer is a frame to present. */
  private copiedTexture(copy: GPUImageCopyTexture, what: string, destination = false): Record<string, unknown> {
    if (destination && this.device.isSurfaceTexture(copy.texture))
      this.copiedIntoSurface = true
    return json.imageCopyTexture(copy, what)
  }
}

// --- The queue ----------------------------------------------------------------------------------------

/** The device's queue: writes to buffers and textures, image copies, and the submits. */
export class GpuQueue implements globalThis.GPUQueue {
  label: string | null = null

  constructor(readonly device: GpuDevice, private readonly backend: HostGpuBackend) {}

  /**
   * Submits command buffers in order. The one whose commands drew into the
   * surface's back buffer (or copied into it), if the canvas acquired one
   * since the last present, presents it: a frame of `pixi.js` ends with its
   * `queue.submit`, and an upload or a mipmap pass submitted in the middle
   * of one does not show the half-drawn frame before it.
   */
  submit(commandBuffers: Iterable<GPUCommandBuffer>): void {
    const ids: number[] = []
    let present = false
    let skippedSurface = false
    for (const buffer of commandBuffers) {
      const id = json.idOf(buffer, 'queue.submit.commandBuffers')
      if (!(buffer instanceof GpuCommandBuffer)) {
        throw new GpuError(`queue.submit: not a command buffer of this device (id ${id})`)
      }
      if (buffer.submitted) {
        throw new GpuError(`queue.submit: command buffer ${id} was submitted already`)
      }
      buffer.submitted = true
      if (buffer.skippedOnResize) {
        skippedSurface = true
        continue
      }
      ids.push(id)
      present ||= buffer.touchesSurface
    }
    const shouldPresent = present && !skippedSurface && this.device.takeSurfaceDirty()
    if (ids.length > 0)
      onHost(() => this.device.host.submit(ids, shouldPresent))
    if (skippedSurface) {
      this.device.takeSurfaceDirty()
      this.device.presented()
    }
    else if (shouldPresent) {
      if (ids.length === 0) {
        if (!onHost(() => this.backend.present(this.device.host))) {
          throw new GpuError('queue.submit: nothing to present: the canvas acquired no texture')
        }
      }
      this.device.presented()
    }
    this.device.flushReclaimedResources()
  }

  /**
   * Writes `data` into `buffer` at `bufferOffset` bytes, as WebGPU's
   * `writeBuffer`: `dataOffset` and `size` count bytes for an `ArrayBuffer`
   * or a `DataView`, and elements for a typed array (`dataOffset` from the
   * typed array's own start, its `byteOffset` respected).
   *
   * A size that is not a multiple of 4 is padded with zeros to the next
   * one, as far as the buffer has room (a browser drops the write;
   * `pixi.js` rounds its own sizes up and depends on the room).
   */
  writeBuffer(buffer: GPUBuffer, bufferOffset: number, data: GPUAllowSharedBufferSource, dataOffset = 0, size?: number): void {
    wholeNumber(bufferOffset, 'writeBuffer.bufferOffset')
    if (bufferOffset % 4 !== 0) {
      throw new GpuError(`writeBuffer.bufferOffset: ${bufferOffset} is not a multiple of 4`)
    }
    const bytes = dataBytes(data, dataOffset, size, 'writeBuffer')
    onHost(() => this.device.host.writeBuffer(json.idOf(buffer, 'writeBuffer.buffer'), bufferOffset, bytes))
  }

  /** Writes `data` into a texture as WebGPU's `writeTexture`, its layout relative to the data's start. */
  writeTexture(destination: GPUImageCopyTexture, data: GPUAllowSharedBufferSource, dataLayout: GPUImageDataLayout, size: GPUExtent3D): void {
    const offset = wholeNumber(dataLayout.offset ?? 0, 'writeTexture.dataLayout.offset')
    const whole = viewOf(data, 'writeTexture')
    if (offset > whole.byteLength) {
      throw new GpuError(`writeTexture: the layout's offset ${offset} is past the ${whole.byteLength} bytes of the data`)
    }
    onHost(() => this.device.host.writeTexture(
      JSON.stringify(json.imageCopyTexture(destination, 'writeTexture.destination')),
      offset === 0
        ? whole
        : whole.subarray(offset),
      JSON.stringify({
        ...json.dataLayout(dataLayout),
        offset: 0,
      }),
      JSON.stringify(json.extent(size)),
    ))
  }

  /**
   * Copies an image into a texture as WebGPU's `copyExternalImageToTexture`:
   * a canvas of the device's (`imageOf`'s sibling `canvasOf` knows it: what
   * `pixi.js` drew its text into, whose pixels the host reads itself), else
   * an `ImageBitmap` (decoded in Rust) or an `ImageData`; flipped and
   * premultiplied as asked (`pixi.js` passes `premultipliedAlpha` on the
   * destination, as the older spec had it). The copy is read when called:
   * the canvas may be cleared right after, as `pixi.js`'s pool does.
   */
  copyExternalImageToTexture(source: GPUCopyExternalImageSourceInfo, destination: GPUImageCopyTextureTagged, copySize: GPUExtent3D): void {
    // An image or a canvas is copied with aspect "all", which the bridge assumes; it is left out of what it reads.
    const { texture, mipLevel, origin } = destination
    const destJson = JSON.stringify(json.imageCopyTexture({ texture, mipLevel, origin }, 'copyExternalImageToTexture.destination'))
    const optionsJson = json.bitmapCopyOptions(source, destination, copySize)
    const canvas = this.device.canvasOf(source.source)
    if (canvas !== undefined) {
      onHost(() => this.device.host.copyCanvas2dToTexture(
        canvas as Parameters<HostGpuDevice['copyCanvas2dToTexture']>[0],
        destJson,
        optionsJson,
      ))
      return
    }
    const bitmap = this.device.imageOf(source.source) as Parameters<HostGpuDevice['copyImageBitmapToTexture']>[0]
    onHost(() => this.device.host.copyImageBitmapToTexture(bitmap, destJson, optionsJson))
  }
}

/** The bytes of `data` from its start: a view of it, whatever it is. */
function viewOf(data: GPUAllowSharedBufferSource, what: string): Uint8Array {
  if (data instanceof ArrayBuffer)
    return new Uint8Array(data)
  if (ArrayBuffer.isView(data))
    return new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
  throw new GpuError(`${what}: the data is an ArrayBuffer or a view of one, not ${typeof data}`)
}

/**
 * The bytes `writeBuffer` writes: `data` from `dataOffset` for `size` (bytes
 * for an `ArrayBuffer` or a `DataView`, elements for a typed array, from
 * the typed array's own start; the rest of the data when `size` is left
 * out), and on to a multiple of 4 bytes with zeros where the data ends
 * first. A browser refuses a size that is not a multiple of 4 and drops the
 * write; `pixi.js` rounds its sizes up past the end of an odd-sized index
 * buffer and depends on the room, so the proxy pads instead.
 */
function dataBytes(data: GPUAllowSharedBufferSource, dataOffset: number, size: number | undefined, what: string): Uint8Array {
  wholeNumber(dataOffset, `${what}.dataOffset`)
  if (data instanceof ArrayBuffer || data instanceof DataView) {
    const bytes = viewOf(data, what)
    const available = bytes.byteLength - dataOffset
    const length = wholeNumber(size ?? available, `${what}.size`)
    if (available < 0)
      throw new GpuError(`${what}.dataOffset: ${dataOffset} is past the ${bytes.byteLength} bytes of the data`)
    return aligned(bytes.subarray(dataOffset), length)
  }
  if (ArrayBuffer.isView(data)) {
    const elements = data as Uint8Array
    const elementSize = elements.BYTES_PER_ELEMENT
    const available = elements.length - dataOffset
    const length = wholeNumber(size ?? available, `${what}.size`)
    if (available < 0)
      throw new GpuError(`${what}.dataOffset: ${dataOffset} is past the ${elements.length} elements of the data`)
    return aligned(new Uint8Array(elements.buffer, elements.byteOffset + dataOffset * elementSize, Math.min(length, available) * elementSize), length * elementSize)
  }
  throw new GpuError(`${what}: the data is an ArrayBuffer or a view of one, not ${typeof data}`)
}

/** `bytes`, which hold the first `length` of what is written, to `length` bytes and on to a multiple of 4. */
function aligned(bytes: Uint8Array, length: number): Uint8Array {
  if (length === bytes.byteLength && length % 4 === 0)
    return bytes
  return padded(bytes, length)
}

// --- The canvas ------------------------------------------------------------------------------------------

/** The WebGPU context of a canvas: its texture is the surface's back buffer. */
export class GpuCanvasContext implements globalThis.GPUCanvasContext {
  private configuration: GPUCanvasConfiguration | undefined
  private texture: GpuTexture | undefined
  /** An unbound canvas's own texture: sized and formatted by `configure`, not the surface's swapchain. */
  private canvasTexture: GpuTexture | undefined
  private canvasTextureKey = ''
  private deviceRef: GpuDevice
  private hostRef: () => AnyHostDevice

  constructor(
    readonly canvas: HTMLCanvasElement | OffscreenCanvas,
    device: GpuDevice,
    host: () => AnyHostDevice,
    /** Called when `configure` moves the context to another device (an unbound canvas's own lazy device is let go). */
    private readonly onRebind?: () => void,
    /** Whether the canvas draws into the device's surface back buffer; a canvas made without one keeps its own texture. */
    private readonly surfaceBacked = true,
  ) {
    this.deviceRef = device
    this.hostRef = host
  }

  /** The device the context is configured with (its own until `configure` says otherwise). */
  get device(): GpuDevice {
    return this.deviceRef
  }

  configure(configuration: GPUCanvasConfiguration): void {
    const device = configuration.device as GpuDevice
    if (!(device instanceof GpuDevice))
      throw new GpuError('GPUCanvasContext.configure: the device is not one of this backend')
    if (device !== this.deviceRef && device.isDestroyed)
      throw new GpuError('GPUCanvasContext.configure: the device is destroyed')
    // A configured canvas starts a new frame/format: its old off-screen texture
    // is let go while the device/bridge it was made on is still alive.
    this.canvasTexture?.destroy()
    this.canvasTexture = undefined
    this.canvasTextureKey = ''
    if (device !== this.deviceRef) {
      // As in a browser, a canvas may be configured with any device of the
      // adapter from now on; its textures come from that device's surface.
      this.deviceRef.detachContext(this)
      device.attachContext(this)
      this.deviceRef = device
      this.hostRef = () => device.host
      this.onRebind?.()
    }
    this.configuration = configuration
    this.texture = undefined
  }

  unconfigure(): void {
    this.configuration = undefined
    this.texture = undefined
    this.canvasTexture?.destroy()
    this.canvasTexture = undefined
    this.canvasTextureKey = ''
  }

  /**
   * The back buffer of the surface: the same `GPUTexture` until it is
   * presented (a browser's is the same until its frame is), then the next
   * call gives the other buffer. Throws until the view reported its size, or
   * once the view's device is another than this context's.
   */
  getCurrentTexture(): GPUTexture {
    if (this.configuration === undefined) {
      throw new GpuError('GPUCanvasContext.getCurrentTexture: the context is not configured')
    }
    if (!this.surfaceBacked)
      return this.offscreenTexture()
    if (this.texture !== undefined)
      return this.texture
    const acquired = JSON.parse(onHost(() => this.hostRef().acquireSurfaceTexture())) as { textureId: number, width: number, height: number, format: GPUTextureFormat }
    const canvas = this.canvas as { width?: number, height?: number }
    const expectedWidth = Number(canvas.width)
    const expectedHeight = Number(canvas.height)
    const sizeMismatch = expectedWidth > 0
      && expectedHeight > 0
      && (acquired.width !== expectedWidth || acquired.height !== expectedHeight)
    const texture = new GpuTexture(acquired.textureId, this.deviceRef, {
      width: acquired.width,
      height: acquired.height,
      format: acquired.format,
      usage: 0x1F,
      label: 'nsh-pixijs surface',
    }, true)
    this.deviceRef.surfaceAcquired(acquired.textureId, acquired.width, acquired.height, acquired.format, sizeMismatch)
    this.texture = texture
    return texture
  }

  /** The persistent texture of a canvas that is not backed by the device's surface. */
  private offscreenTexture(): GpuTexture {
    const configuration = this.configuration!
    const canvas = this.canvas as { width?: number, height?: number }
    const width = Math.max(1, Math.floor(Number(canvas.width) || 0))
    const height = Math.max(1, Math.floor(Number(canvas.height) || 0))
    const format = configuration.format ?? 'bgra8unorm'
    const usage = configuration.usage ?? 0x10
    const key = `${width}x${height}:${format}:${usage}`
    if (this.canvasTexture === undefined || this.canvasTextureKey !== key) {
      this.canvasTexture?.destroy()
      const texture = this.deviceRef.createTexture({
        label: 'nsh-pixijs canvas',
        size: { width, height, depthOrArrayLayers: 1 },
        format,
        usage,
      }) as GpuTexture
      this.canvasTexture = texture
      this.canvasTextureKey = key
      return texture
    }
    return this.canvasTexture
  }

  /**
   * The pixels the canvas last drew, as straight RGBA rows from the top (or
   * premultiplied with `unpremultiply` false): what reading a WebGPU-backed
   * canvas draws (`drawImage`, `toDataURL`) and `extract` copies into a 2D canvas.
   */
  readbackPixels(unpremultiply = true): { data: Uint8Array, width: number, height: number } {
    const host = this.hostRef() as AnyHostDevice & {
      readbackRgba?: (unpremultiply?: boolean) => Uint8Array
      readonly presentedWidth?: number
      readonly presentedHeight?: number
    }
    if (!this.surfaceBacked) {
      if (this.configuration === undefined)
        throw new GpuError('GPUCanvasContext: the canvas is not configured')
      const texture = this.canvasTexture ?? this.getCurrentTexture() as GpuTexture
      if (typeof host.readbackTextureRgba !== 'function')
        throw new GpuError('GPUCanvasContext: this device cannot read a texture back')
      const data = onHost(() => host.readbackTextureRgba!(json.idOf(texture, 'texture'), unpremultiply))
      return { data, width: texture.width, height: texture.height }
    }
    if (typeof host.readbackRgba !== 'function')
      throw new GpuError('GPUCanvasContext: this device cannot read a canvas back')
    return {
      data: onHost(() => host.readbackRgba!(unpremultiply)),
      width: host.presentedWidth ?? 0,
      height: host.presentedHeight ?? 0,
    }
  }

  /** After a present: the next texture is the buffer just drawn into, which is the one shown now. */
  presented(): void {
    this.texture = undefined
  }
}

// --- The device ------------------------------------------------------------------------------------------

/** The scopes pushed and not popped, the innermost last, with the filter each captures. */
interface Scope { filter: GPUErrorFilter }

/**
 * The WebGPU device of a surface: a `GPUDevice` over `HostGpuDevice`. Make
 * one per `PixiView` (per surface) with `createWebGPUDevice`; the canvas
 * context of its view (`GpuCanvasContext`) acquires the surface's back
 * buffer through it.
 */
export class GpuDevice implements globalThis.GPUDevice {
  label: string | null
  readonly host: HostGpuDevice
  readonly features: ReadonlySet<GPUFeatureName>
  readonly limits: Readonly<GPUSupportedLimits>
  readonly queue: GpuQueue
  readonly lost: Promise<GPUDeviceLostInfo>
  private lose: (info: GPUDeviceLostInfo) => void = () => {}
  private readonly scopes: Scope[] = []
  private destroyed = false
  private readonly contexts = new Set<GpuCanvasContext>()
  // The surface: its back buffers as last acquired (two alternating ids for
  // the current target), the views made from each, and whether it is
  // acquired and not presented.
  private surfaceTexture: number | undefined
  private surfaceTarget: { width: number, height: number, format: GPUTextureFormat } | undefined
  private readonly surfaceTextures: number[] = []
  private readonly surfaceViews = new Map<number, Set<number>>()
  private readonly surfaceViewIds = new Set<number>()
  private surfaceDirty = false
  private surfaceSizeMismatch = false
  private readonly reclaimer: ResourceReclaimer

  constructor(
    host: HostGpuDevice,
    private readonly backend: HostGpuBackend,
    /** The host's image of `source`, for `copyExternalImageToTexture`. */
    readonly imageOf: (source: GPUCopyExternalImageSource) => unknown,
    /** The host's canvas 2D of `source`, when it is one (`undefined`: it is an image); asked first. */
    readonly canvasOf: (source: GPUCopyExternalImageSource) => unknown = notACanvas,
    /** Whether destroying this device disposes the shared host; a second `requestDevice()` proxy leaves it for the first. */
    private readonly ownsHost = true,
    /** Makes the device's finalization registry; injected by tests, `null` for a runtime without one. */
    registryFactory?: FinalizationRegistryFactory | null,
  ) {
    this.host = host
    this.reclaimer = new ResourceReclaimer(registryFactory)
    this.label = `nsh-pixijs surface ${host.surfaceId}`
    this.features = new Set<GPUFeatureName>(JSON.parse(host.featuresJson()))
    this.limits = JSON.parse(host.limitsJson())
    this.queue = new GpuQueue(this, backend)
    this.lost = new Promise((resolve) => {
      this.lose = resolve
    })
  }

  /** Whether the surface still has the device this was made for (`WgpuDevice.isCurrent`). */
  get isCurrent(): boolean {
    return this.host.isCurrent
  }

  /** Whether `destroy()` was called: every call but `destroy()` then throws. */
  get isDestroyed(): boolean {
    return this.destroyed
  }

  destroy(): void {
    if (this.destroyed)
      return
    this.destroyed = true
    // The host drops all its resource tables with the device: queued
    // reclaims are no longer the device's to dispatch.
    this.reclaimer.close()
    this.lose({ reason: 'destroyed', message: 'nsh-pixijs: the device was destroyed' })
    if (this.ownsHost)
      onHost(() => this.host.dispose())
  }

  /**
   * Schedules `resource` to be reclaimed from the host when garbage
   * collected, flushing the pending queue eagerly once it grows large.
   */
  trackResource(resource: object, kind: ReclaimKindId, id: number): void {
    this.reclaimer.register(resource, kind, id)
    if (this.reclaimer.pending >= RECLAIM_FLUSH_THRESHOLD)
      this.flushReclaimedResources()
  }

  /** Cancels a resource's scheduled reclamation after its explicit `.destroy()`. */
  untrackResource(resource: object): void {
    this.reclaimer.unregister(resource)
  }

  /**
   * Dispatches host resources whose wrappers were garbage collected without
   * an explicit `.destroy()` to the host; called at frame boundaries
   * (`GpuQueue.submit`) so no FFI runs inside a GC callback. Drops the queue
   * when the device is destroyed or its host superseded.
   */
  flushReclaimedResources(): void {
    if (this.reclaimer.pending === 0)
      return
    this.reclaimer.flush(this.destroyed || !this.isCurrent
      ? undefined
      : this.host)
  }

  pushErrorScope(filter: GPUErrorFilter): void {
    this.live('pushErrorScope')
    if (filter !== 'validation' && filter !== 'out-of-memory' && filter !== 'internal') {
      throw new GpuError(`pushErrorScope: the filter is "validation", "out-of-memory" or "internal", not ${filter}`)
    }
    this.scopes.push({ filter })
    onHost(() => this.host.pushErrorScope(filter))
  }

  async popErrorScope(): Promise<GPUError | null> {
    this.live('popErrorScope')
    const scope = this.scopes.pop()
    if (scope === undefined) {
      throw new GpuError('popErrorScope: no error scope is pushed')
    }
    const message = onHost(() => this.host.popErrorScope())
    if (message === null)
      return null
    if (scope.filter === 'out-of-memory')
      return new GpuOutOfMemoryError(message)
    if (scope.filter === 'internal')
      return new GpuError(message, 'internal')
    return new GpuError(message)
  }

  createBuffer(descriptor: GPUBufferDescriptor): GPUBuffer {
    this.live('createBuffer')
    const size = wholeNumber(descriptor.size, 'GPUBufferDescriptor.size', 1)
    const usage = wholeNumber(descriptor.usage, 'GPUBufferDescriptor.usage') & BUFFER_USAGE_MASK
    if (usage === 0) {
      throw new GpuError('createBuffer: the usage names no WebGPU flag')
    }
    // The host's buffer is rounded up to 4 bytes: the bridge writes multiples of 4, and `unmap()` pads the last word.
    const id = onHost(() => this.host.createBuffer(roundUp4(size), usage, descriptor.mappedAtCreation ?? false, typeof descriptor.label === 'string'
      ? descriptor.label
      : null))
    return new GpuBuffer(id, () => this.host, { ...descriptor, size })
  }

  createTexture(descriptor: GPUTextureDescriptor): GPUTexture {
    this.live('createTexture')
    if ((descriptor.usage & TEXTURE_USAGE_MASK) === 0) {
      throw new GpuError(`createTexture: the usage ${descriptor.usage} names no WebGPU flag`)
    }
    const size = json.extent(descriptor.size)
    const id = onHost(() => this.host.createTexture(json.textureDescriptor(descriptor)))
    return new GpuTexture(id, this, {
      width: size.width as number,
      height: (size.height as number | undefined) ?? 1,
      depthOrArrayLayers: (size.depthOrArrayLayers as number | undefined) ?? 1,
      mipLevelCount: descriptor.mipLevelCount,
      sampleCount: descriptor.sampleCount,
      dimension: descriptor.dimension,
      format: descriptor.format,
      usage: descriptor.usage,
      label: descriptor.label,
    })
  }

  createSampler(descriptor?: GPUSamplerDescriptor): GPUSampler {
    this.live('createSampler')
    const id = onHost(() => this.host.createSampler(json.samplerDescriptor(descriptor)))
    return new GpuSampler(id, this, descriptor?.label)
  }

  createShaderModule(descriptor: GPUShaderModuleDescriptor): GPUShaderModule {
    this.live('createShaderModule')
    if (typeof descriptor.code !== 'string') {
      throw new GpuError('createShaderModule: the code is WGSL text')
    }
    const id = onHost(() => this.host.createShaderModule(descriptor.code, typeof descriptor.label === 'string'
      ? descriptor.label
      : null))
    return new GpuShaderModule(id, this, descriptor.label)
  }

  createBindGroupLayout(descriptor: GPUBindGroupLayoutDescriptor): GPUBindGroupLayout {
    this.live('createBindGroupLayout')
    const id = onHost(() => this.host.createBindGroupLayout(json.bindGroupLayoutDescriptor(descriptor)))
    return new GpuBindGroupLayout(id, this, descriptor.label)
  }

  createPipelineLayout(descriptor: GPUPipelineLayoutDescriptor): GPUPipelineLayout {
    this.live('createPipelineLayout')
    const id = onHost(() => this.host.createPipelineLayout(json.pipelineLayoutDescriptor(descriptor)))
    return new GpuPipelineLayout(id, this, descriptor.label)
  }

  createBindGroup(descriptor: GPUBindGroupDescriptor): GPUBindGroup {
    this.live('createBindGroup')
    const id = onHost(() => this.host.createBindGroup(json.bindGroupDescriptor(descriptor)))
    return new GpuBindGroup(id, this, descriptor.label)
  }

  createRenderPipeline(descriptor: GPURenderPipelineDescriptor): GPURenderPipeline {
    this.live('createRenderPipeline')
    const id = onHost(() => this.host.createRenderPipeline(json.renderPipelineDescriptor(descriptor)))
    return new GpuRenderPipeline(id, this, descriptor.label)
  }

  createComputePipeline(descriptor: GPUComputePipelineDescriptor): GPUComputePipeline {
    this.live('createComputePipeline')
    const id = onHost(() => this.host.createComputePipeline(json.computePipelineDescriptor(descriptor)))
    return new GpuComputePipeline(id, this, descriptor.label)
  }

  createRenderBundleEncoder(descriptor: GPURenderBundleEncoderDescriptor): GPURenderBundleEncoder {
    this.live('createRenderBundleEncoder')
    return new GpuRenderBundleEncoder(this, descriptor)
  }

  createCommandEncoder(descriptor?: GPUCommandEncoderDescriptor): GPUCommandEncoder {
    this.live('createCommandEncoder')
    return new GpuCommandEncoder(descriptor?.label, this)
  }

  /** A canvas context on this device, for `canvas`; `onRebind` hears a `configure` that moves it to another device. `surfaceBacked` false gives an off-screen canvas its own texture. */
  canvasContext(canvas: HTMLCanvasElement | OffscreenCanvas, onRebind?: () => void, surfaceBacked = true): GpuCanvasContext {
    const context = new GpuCanvasContext(canvas, this, () => this.host, onRebind, surfaceBacked)
    this.contexts.add(context)
    return context
  }

  /** Registers a context configured with this device (a context rebinding from another device). */
  attachContext(context: GpuCanvasContext): void {
    this.contexts.add(context)
  }

  /** Unregisters a context configured away from this device. */
  detachContext(context: GpuCanvasContext): void {
    this.contexts.delete(context)
  }

  private live(what: string): void {
    if (this.destroyed)
      throw new GpuError(`GPUDevice.${what}: the device is destroyed`)
  }

  // --- The surface ------------------------------------------------------------------------------

  /** The canvas acquired back buffer `textureId` (`width` × `height`, `format`): the one to present with the next frame drawn into it. */
  surfaceAcquired(textureId: number, width: number, height: number, format: GPUTextureFormat, sizeMismatch = false): void {
    const targetChanged = this.surfaceTarget === undefined
      || this.surfaceTarget.width !== width
      || this.surfaceTarget.height !== height
      || this.surfaceTarget.format !== format
    if (targetChanged) {
      this.retireAllSurfaceViews()
      this.surfaceTextures.length = 0
      this.surfaceTextures.push(textureId)
      this.surfaceTarget = { width, height, format }
    }
    else if (!this.surfaceTextures.includes(textureId)) {
      if (this.surfaceTextures.length >= 2)
        this.retireSurfaceViews(this.surfaceTextures.shift()!)
      this.surfaceTextures.push(textureId)
    }
    // PixiJS creates a fresh view of the current back buffer every frame:
    // retire any views left over from a previous acquisition of this buffer.
    this.retireSurfaceViews(textureId)
    this.surfaceTexture = textureId
    this.surfaceDirty = true
    this.surfaceSizeMismatch = sizeMismatch
  }

  /** A surface texture was destroyed: forget its views and active buffer slot. */
  surfaceTextureDestroyed(textureId: number): void {
    this.retireSurfaceViews(textureId)
    const index = this.surfaceTextures.indexOf(textureId)
    if (index !== -1)
      this.surfaceTextures.splice(index, 1)
    if (this.surfaceTexture === textureId)
      this.surfaceTexture = undefined
  }

  /** Destroys every tracked view of `textureId` and forgets them. */
  private retireSurfaceViews(textureId: number): void {
    const views = this.surfaceViews.get(textureId)
    if (views === undefined)
      return
    this.surfaceViews.delete(textureId)
    for (const viewId of views) {
      this.surfaceViewIds.delete(viewId)
      onHost(() => this.host.destroyTextureView(viewId))
    }
  }

  /** Destroys every tracked surface view (a resize to another target). */
  private retireAllSurfaceViews(): void {
    for (const textureId of [
      ...this.surfaceViews.keys(),
    ])
      this.retireSurfaceViews(textureId)
  }

  /** Whether the surface back buffer acquired for the current frame disagreed with the canvas's pixel dimensions. */
  hasSurfaceSizeMismatch(): boolean {
    return this.surfaceSizeMismatch
  }

  /** Consumes any mid-frame surface size mismatch and resets the acquired frame state so the caller can re-sync and retry. */
  takeSurfaceSizeMismatch(): boolean {
    const mismatched = this.surfaceSizeMismatch
    this.surfaceSizeMismatch = false
    if (mismatched) {
      this.surfaceDirty = false
      this.presented()
    }
    return mismatched
  }

  /** A view of the surface's back buffer, which a pass may draw into. */
  noteSurfaceView(viewId: number, textureId: number): void {
    let views = this.surfaceViews.get(textureId)
    if (views === undefined) {
      views = new Set()
      this.surfaceViews.set(textureId, views)
    }
    views.add(viewId)
    this.surfaceViewIds.add(viewId)
  }

  isSurfaceTexture(texture: GPUTexture): boolean {
    return json.idOf(texture, 'texture') === this.surfaceTexture
  }

  /** Whether the canvas was acquired since the last present, and that it was not, from now. */
  takeSurfaceDirty(): boolean {
    const dirty = this.surfaceDirty
    this.surfaceDirty = false
    return dirty
  }

  /** The frame is shown: every canvas context gives the other buffer next. */
  presented(): void {
    if (this.surfaceTexture !== undefined)
      this.retireSurfaceViews(this.surfaceTexture)
    for (const context of this.contexts)
      context.presented()
  }

  /** Whether the ops drew into the surface's back buffer or copied into it: a frame to present. */
  touchesSurface(ops: Record<string, unknown>[]): boolean {
    return ops.some((op) => {
      switch (op.op) {
        case 'beginRenderPass': {
          const attachments = op.colorAttachments as ({ viewId: number, resolveTargetId: number | null } | null)[] | undefined
          return attachments?.some(attachment => attachment !== null && (this.surfaceViewIds.has(attachment.viewId) || (attachment.resolveTargetId !== null && this.surfaceViewIds.has(attachment.resolveTargetId)))) ?? false
        }
        default:
          return false
      }
    })
  }
}

// --- The adapter and the entry point -------------------------------------------------------------------------

/** The adapter the device came from: the device's own limits and features, as WebGPU reports them. */
export class GpuAdapter implements globalThis.GPUAdapter {
  label: string | null = null
  readonly info: GPUAdapterInfo = {
    vendor: '',
    architecture: '',
    device: '',
    description: 'NSH GPU view device',
  }

  constructor(
    readonly device: GpuDevice,
    /** Makes another device proxy sharing the same host: a browser's `requestDevice` makes a device of its own. */
    private readonly spawn: () => GpuDevice = () => device,
  ) {}

  get features(): ReadonlySet<GPUFeatureName> {
    return this.device.features
  }

  get limits(): Readonly<GPUSupportedLimits> {
    return this.device.limits
  }

  /**
   * A device over the same host, unless the primary one is destroyed: a
   * destroyed device is not handed out again, or a renderer restoring a lost
   * one (`pixi.js` asks the adapter for a new device on `lost`) would ask
   * again, for as long as it runs. Each device proxy has its own `destroy()`,
   * so destroying a second renderer does not destroy the first renderer's.
   */
  async requestDevice(): Promise<GPUDevice> {
    if (this.device.isDestroyed)
      throw new GpuError('GPUAdapter.requestDevice: the device of this adapter is destroyed')
    return this.spawn()
  }
}

/** `navigator.gpu` over one device: `requestAdapter` finds it, `getPreferredCanvasFormat` is the surface's. */
export class Gpu implements globalThis.GPU {
  label: string | null = null

  constructor(readonly adapter: GpuAdapter) {}

  async requestAdapter(): Promise<GPUAdapter | null> {
    return this.adapter
  }

  getPreferredCanvasFormat(): GPUTextureFormat {
    return (this.adapter.device.host.preferredFormat() || 'bgra8unorm') as GPUTextureFormat
  }
}

/** A device over the host's, with its adapter and its `navigator.gpu`. */
export interface WebGPUDevice {
  readonly device: GpuDevice
  readonly adapter: GpuAdapter
  readonly gpu: Gpu
}

/**
 * The WebGPU device of `host`: the `GPUDevice` `pixi.js` is given (its
 * `options.gpu`, or `navigator.gpu`), its adapter, and the `GPU` to answer
 * `navigator.gpu` while it initializes. `imageOf` is how an image source
 * becomes the host's decoded image, `canvasOf` how a canvas source (one the
 * host has a canvas 2D for) becomes it; a source that is neither is an image
 * to `imageOf`.
 */
export function createWebGPUDevice(host: HostGpuDevice, backend: HostGpuBackend, imageOf: (source: GPUCopyExternalImageSource) => any = unsupportedImage, canvasOf?: (source: GPUCopyExternalImageSource) => unknown, registryFactory?: FinalizationRegistryFactory | null): WebGPUDevice {
  const device = new GpuDevice(host, backend, imageOf, canvasOf, true, registryFactory)
  // Each `requestDevice()` has its own lifecycle, as a browser's does, over
  // the one host: destroying a second renderer's device keeps the first's.
  const adapter = new GpuAdapter(device, () => new GpuDevice(host, backend, imageOf, canvasOf, false, registryFactory))
  return {
    device,
    adapter,
    gpu: new Gpu(adapter),
  }
}

function unsupportedImage(source: GPUCopyExternalImageSource): never {
  throw new GpuError(`copyExternalImageToTexture: no image decoder for this device (${typeof source})`, 'unsupported')
}

/** No canvas 2D behind a source: every source is an image. */
function notACanvas(): undefined {
  return undefined
}
