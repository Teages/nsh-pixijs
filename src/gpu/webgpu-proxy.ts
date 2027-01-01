// The WebGPU proxy: a `GPUDevice` for `pixi.js` whose every call lands on the
// host's device (`HostGpuDevice`, the Rust bridge `WgpuDevice`). Each
// resource PixiJS makes is made on the host and named by the id it gives
// back; each descriptor crosses as the JSON `serialize.ts` writes; each
// command batch as the compact binary command stream of `command-stream.ts`
// (or the legacy JSON array of ops on hosts without the binary finish
// methods), decoded by the host on `finish()`.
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
import {
  ASPECT_ALL,
  ASPECT_DEPTH_ONLY,
  ASPECT_STENCIL_ONLY,
  BEGIN_COMPUTE_PASS,
  BEGIN_RENDER_PASS,
  BinaryCommandWriter,
  COPY_BUFFER_TO_BUFFER,
  COPY_BUFFER_TO_TEXTURE,
  COPY_TEXTURE_TO_BUFFER,
  COPY_TEXTURE_TO_TEXTURE,
  DISPATCH_WORKGROUPS,
  DISPATCH_WORKGROUPS_INDIRECT,
  DRAW,
  DRAW_INDEXED,
  DRAW_INDEXED_INDIRECT,
  DRAW_INDIRECT,
  END_PASS,
  EXECUTE_BUNDLES,
  LOAD_CLEAR,
  LOAD_DISCARD,
  LOAD_LOAD,
  LOAD_MISSING,
  SET_BIND_GROUP,
  SET_BLEND_CONSTANT,
  SET_COMPUTE_BIND_GROUP,
  SET_COMPUTE_PIPELINE,
  SET_INDEX_BUFFER,
  SET_PIPELINE,
  SET_SCISSOR_RECT,
  SET_STENCIL_REFERENCE,
  SET_VERTEX_BUFFER,
  SET_VIEWPORT,
  STORE_DISCARD,
  STORE_MISSING,
  STORE_STORE,
} from './command-stream'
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

/** A whole number that fits the wire format's `u32`. */
function u32Value(value: number, what: string): number {
  const number = wholeNumber(value, what)
  if (number > 0xFFFF_FFFF)
    throw new GpuError(`${what}: expected a 32-bit whole number, got ${number}`)
  return number
}

/** A signed whole number that fits the wire format's `i32`. */
function i32Value(value: number, what: string): number {
  if (!Number.isInteger(value) || value < -0x8000_0000 || value > 0x7FFF_FFFF)
    throw new GpuError(`${what}: expected a signed 32-bit whole number, got ${value}`)
  return value
}

function writeColor(writer: BinaryCommandWriter, value: GPUColor): void {
  if (typeof value === 'object' && value !== null && Symbol.iterator in value) {
    const iterator = (value as Iterable<number>)[Symbol.iterator]()
    const r = iterator.next()
    const g = iterator.next()
    const b = iterator.next()
    const a = iterator.next()
    writer.f64(Number(r.value)).f64(Number(g.value)).f64(Number(b.value)).f64(a.done
      ? 1
      : Number(a.value))
    return
  }
  const { r, g, b, a = 1 } = value as { r: number, g: number, b: number, a?: number }
  writer.f64(r).f64(g).f64(b).f64(a)
}

/** Writes a `GPUExtent3D` as its three normalized dimensions (`width × height × depthOrArrayLayers`). */
function writeExtent(writer: BinaryCommandWriter, size: GPUExtent3D): void {
  let width: number
  let height = 1
  let depth = 1
  if (typeof size === 'number') {
    width = size
  }
  else if (typeof size === 'object' && size !== null && Symbol.iterator in size) {
    const iterator = (size as Iterable<number>)[Symbol.iterator]()
    const w = iterator.next()
    const h = iterator.next()
    const d = iterator.next()
    width = w.value
    if (!h.done)
      height = h.value
    if (!d.done)
      depth = d.value
    if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height))
      throw new TypeError(`an extent is one to three whole numbers, not [${width}, ${height}, ${depth}]`)
  }
  else {
    const extent = size as { width: number, height?: number, depthOrArrayLayers?: number }
    width = extent.width
    height = extent.height ?? 1
    depth = extent.depthOrArrayLayers ?? 1
    if (!Number.isInteger(width) || width <= 0)
      throw new TypeError(`an extent's width is a whole number above zero, not ${String(width)}`)
  }
  writer.u32(u32Value(width, 'copySize.width')).u32(u32Value(height, 'copySize.height')).u32(u32Value(depth, 'copySize.depthOrArrayLayers'))
}

/** Writes a `GPUOrigin3D` as three `u32`s (omitted components are 0). */
function writeOrigin(writer: BinaryCommandWriter, at: GPUOrigin3D | undefined): void {
  let x = 0
  let y = 0
  let z = 0
  if (at !== undefined) {
    if (typeof at === 'object' && at !== null && Symbol.iterator in at) {
      const iterator = (at as Iterable<number>)[Symbol.iterator]()
      const vx = iterator.next()
      const vy = iterator.next()
      const vz = iterator.next()
      if (!vx.done)
        x = vx.value
      if (!vy.done)
        y = vy.value
      if (!vz.done)
        z = vz.value
    }
    else {
      const origin = at as { x?: number, y?: number, z?: number }
      x = origin.x ?? 0
      y = origin.y ?? 0
      z = origin.z ?? 0
    }
  }
  writer.u32(u32Value(x, 'origin.x')).u32(u32Value(y, 'origin.y')).u32(u32Value(z, 'origin.z'))
}

function writeOptionalU32(writer: BinaryCommandWriter, value: number | null | undefined, what: string): void {
  if (value === undefined || value === null) {
    writer.u8(0)
    return
  }
  writer.u8(1).u32(u32Value(value, what))
}

function aspectCode(aspect: GPUImageCopyTexture['aspect'] | null | undefined, what: string): number {
  if (aspect === undefined || aspect === null || aspect === 'all')
    return ASPECT_ALL
  if (aspect === 'stencil-only')
    return ASPECT_STENCIL_ONLY
  if (aspect === 'depth-only')
    return ASPECT_DEPTH_ONLY
  throw new GpuError(`${what}: unknown texture aspect \`${String(aspect)}\``)
}

function binaryLoadOp(value: GPULoadOp | null | undefined, what: string): number {
  if (value === undefined || value === null)
    return LOAD_MISSING
  if (value === 'clear')
    return LOAD_CLEAR
  if (value === 'load')
    return LOAD_LOAD
  if (value === 'discard')
    return LOAD_DISCARD
  throw new GpuError(`${what}: unknown load op \`${String(value)}\``)
}

function binaryStoreOp(value: GPUStoreOp | null | undefined, what: string): number {
  if (value === undefined || value === null)
    return STORE_MISSING
  if (value === 'store')
    return STORE_STORE
  if (value === 'discard')
    return STORE_DISCARD
  throw new GpuError(`${what}: unknown store op \`${String(value)}\``)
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
  /** The legacy JSON pass ops (only kept when the host has no binary finish method). */
  readonly ops?: Record<string, unknown>[]
  /** The pooled binary stream writer; undefined on the legacy JSON path. */
  protected readonly writer: BinaryCommandWriter | undefined
  protected ended = false

  protected constructor(writer?: BinaryCommandWriter) {
    this.writer = writer
    if (writer === undefined)
      this.ops = []
  }

  protected abstract live(what: string): void

  setPipeline(pipeline: GPURenderPipeline): void {
    this.live('setPipeline')
    const id = json.idOf(pipeline, 'setPipeline.pipeline')
    if (this.writer !== undefined) {
      this.writer.u8(SET_PIPELINE).u32(id)
      return
    }
    this.ops!.push({
      op: 'setPipeline',
      pipeline: id,
    })
  }

  setBindGroup(index: number, bindGroup: GPUBindGroup | null, dynamicOffsets?: Iterable<number>): void {
    this.live('setBindGroup')
    wholeNumber(index, 'setBindGroup.index')
    if (bindGroup === null) {
      throw new GpuError('setBindGroup(null): the bridge cannot unbind a group; bind another', 'unsupported')
    }
    const id = json.idOf(bindGroup, 'setBindGroup.bindGroup')
    if (this.writer !== undefined) {
      this.writeBindGroup(index, id, dynamicOffsets)
      return
    }
    this.ops!.push({
      op: 'setBindGroup',
      index,
      bindGroup: id,
      dynamicOffsets: dynamicOffsets === undefined
        ? []
        : [...dynamicOffsets].map(offset => wholeNumber(offset, 'setBindGroup.dynamicOffsets')),
    })
  }

  protected writeBindGroup(index: number, bindGroup: number, dynamicOffsets?: Iterable<number>): void {
    const writer = this.writer!
    const start = writer.size
    try {
      writer.u8(SET_BIND_GROUP).u32(index).u32(bindGroup)
      const countAt = writer.reserveU16()
      let count = 0
      if (dynamicOffsets !== undefined) {
        for (const offset of dynamicOffsets) {
          if (count === 0xFFFF)
            throw new GpuError('setBindGroup: too many dynamic offsets')
          writer.u32(u32Value(offset, 'setBindGroup.dynamicOffsets'))
          count += 1
        }
      }
      writer.patchU16(countAt, count)
    }
    catch (error) {
      writer.truncate(start)
      throw error
    }
  }

  setVertexBuffer(slot: number, buffer: GPUBuffer | null, offset = 0, size?: number): void {
    this.live('setVertexBuffer')
    wholeNumber(slot, 'setVertexBuffer.slot')
    if (buffer === null) {
      throw new GpuError('setVertexBuffer(slot, null): the bridge cannot unbind a vertex buffer', 'unsupported')
    }
    const id = json.idOf(buffer, 'setVertexBuffer.buffer')
    const offsetValue = wholeNumber(offset, 'setVertexBuffer.offset')
    const sizeValue = size === undefined
      ? undefined
      : wholeNumber(size, 'setVertexBuffer.size')
    if (this.writer !== undefined) {
      this.writer.u8(SET_VERTEX_BUFFER).u32(slot).u32(id).f64(offsetValue)
      if (sizeValue === undefined)
        this.writer.u8(0)
      else
        this.writer.u8(1).f64(sizeValue)
      return
    }
    this.ops!.push({
      op: 'setVertexBuffer',
      slot,
      buffer: id,
      offset: offsetValue,
      size: sizeValue ?? null,
    })
  }

  setIndexBuffer(buffer: GPUBuffer, indexFormat: GPUIndexFormat, offset = 0, size?: number): void {
    this.live('setIndexBuffer')
    if (indexFormat !== 'uint16' && indexFormat !== 'uint32') {
      throw new GpuError(`setIndexBuffer: the index format is "uint16" or "uint32", not ${indexFormat}`)
    }
    const id = json.idOf(buffer, 'setIndexBuffer.buffer')
    const offsetValue = wholeNumber(offset, 'setIndexBuffer.offset')
    const sizeValue = size === undefined
      ? undefined
      : wholeNumber(size, 'setIndexBuffer.size')
    if (this.writer !== undefined) {
      const formatByte = indexFormat === 'uint16'
        ? 0
        : 1
      this.writer.u8(SET_INDEX_BUFFER).u32(id).u8(formatByte).f64(offsetValue)
      if (sizeValue === undefined)
        this.writer.u8(0)
      else
        this.writer.u8(1).f64(sizeValue)
      return
    }
    this.ops!.push({
      op: 'setIndexBuffer',
      buffer: id,
      format: indexFormat,
      offset: offsetValue,
      size: sizeValue ?? null,
    })
  }

  draw(vertexCount: number, instanceCount = 1, firstVertex = 0, firstInstance = 0): void {
    this.live('draw')
    const vertexCountValue = wholeNumber(vertexCount, 'draw.vertexCount')
    const instanceCountValue = wholeNumber(instanceCount, 'draw.instanceCount')
    const firstVertexValue = wholeNumber(firstVertex, 'draw.firstVertex')
    const firstInstanceValue = wholeNumber(firstInstance, 'draw.firstInstance')
    if (this.writer !== undefined) {
      this.writer.u8(DRAW).u32(vertexCountValue).u32(instanceCountValue).u32(firstVertexValue).u32(firstInstanceValue)
      return
    }
    this.ops!.push({
      op: 'draw',
      vertexCount: vertexCountValue,
      instanceCount: instanceCountValue,
      firstVertex: firstVertexValue,
      firstInstance: firstInstanceValue,
    })
  }

  drawIndexed(indexCount: number, instanceCount = 1, firstIndex = 0, baseVertex = 0, firstInstance = 0): void {
    this.live('drawIndexed')
    const indexCountValue = wholeNumber(indexCount, 'drawIndexed.indexCount')
    const instanceCountValue = wholeNumber(instanceCount, 'drawIndexed.instanceCount')
    const firstIndexValue = wholeNumber(firstIndex, 'drawIndexed.firstIndex')
    const baseVertexValue = i32Value(baseVertex, 'drawIndexed.baseVertex')
    const firstInstanceValue = wholeNumber(firstInstance, 'drawIndexed.firstInstance')
    if (this.writer !== undefined) {
      this.writer.u8(DRAW_INDEXED).u32(indexCountValue).u32(instanceCountValue).u32(firstIndexValue).i32(baseVertexValue).u32(firstInstanceValue)
      return
    }
    this.ops!.push({
      op: 'drawIndexed',
      indexCount: indexCountValue,
      instanceCount: instanceCountValue,
      firstIndex: firstIndexValue,
      baseVertex: baseVertexValue,
      firstInstance: firstInstanceValue,
    })
  }

  drawIndirect(indirectBuffer: GPUBuffer, indirectOffset = 0): void {
    this.live('drawIndirect')
    const id = json.idOf(indirectBuffer, 'drawIndirect.indirectBuffer')
    const offset = wholeNumber(indirectOffset, 'drawIndirect.indirectOffset')
    if (this.writer !== undefined) {
      this.writer.u8(DRAW_INDIRECT).u32(id).f64(offset)
      return
    }
    this.ops!.push({
      op: 'drawIndirect',
      indirectBuffer: id,
      indirectOffset: offset,
    })
  }

  drawIndexedIndirect(indirectBuffer: GPUBuffer, indirectOffset = 0): void {
    this.live('drawIndexedIndirect')
    const id = json.idOf(indirectBuffer, 'drawIndexedIndirect.indirectBuffer')
    const offset = wholeNumber(indirectOffset, 'drawIndexedIndirect.indirectOffset')
    if (this.writer !== undefined) {
      this.writer.u8(DRAW_INDEXED_INDIRECT).u32(id).f64(offset)
      return
    }
    this.ops!.push({
      op: 'drawIndexedIndirect',
      indirectBuffer: id,
      indirectOffset: offset,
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
    writer?: BinaryCommandWriter,
  ) {
    super(writer)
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
    if (this.writer !== undefined) {
      this.writer.u8(SET_VIEWPORT).f32(x).f32(y).f32(width).f32(height).f32(minDepth).f32(maxDepth)
      return
    }
    this.ops!.push({
      op: 'setViewport',
      x,
      y,
      width,
      height,
    })
  }

  setScissorRect(x: number, y: number, width: number, height: number): void {
    this.live('setScissorRect')
    const xValue = wholeNumber(x, 'setScissorRect.x')
    const yValue = wholeNumber(y, 'setScissorRect.y')
    const widthValue = wholeNumber(width, 'setScissorRect.width')
    const heightValue = wholeNumber(height, 'setScissorRect.height')
    if (this.writer !== undefined) {
      this.writer.u8(SET_SCISSOR_RECT).u32(xValue).u32(yValue).u32(widthValue).u32(heightValue)
      return
    }
    this.ops!.push({
      op: 'setScissorRect',
      x: xValue,
      y: yValue,
      width: widthValue,
      height: heightValue,
    })
  }

  setStencilReference(reference: number): void {
    this.live('setStencilReference')
    const referenceValue = wholeNumber(reference, 'setStencilReference.reference')
    if (this.writer !== undefined) {
      this.writer.u8(SET_STENCIL_REFERENCE).u32(referenceValue)
      return
    }
    this.ops!.push({
      op: 'setStencilReference',
      reference: referenceValue,
    })
  }

  setBlendConstant(color: GPUColor): void {
    this.live('setBlendConstant')
    if (this.writer !== undefined) {
      this.writer.u8(SET_BLEND_CONSTANT)
      writeColor(this.writer, color)
      return
    }
    this.ops!.push({
      op: 'setBlendConstant',
      color: json.color(color),
    })
  }

  executeBundles(bundles: Iterable<GPURenderBundle>): void {
    this.live('executeBundles')
    if (this.writer !== undefined) {
      const writer = this.writer
      const start = writer.size
      try {
        writer.u8(EXECUTE_BUNDLES)
        const countAt = writer.reserveU32()
        let count = 0
        for (const bundle of bundles) {
          writer.u32(json.idOf(bundle, 'executeBundles.bundles'))
          count += 1
        }
        writer.patchU32(countAt, count)
      }
      catch (error) {
        writer.truncate(start)
        throw error
      }
      return
    }
    this.ops!.push({
      op: 'executeBundles',
      bundles: [...bundles].map(bundle => json.idOf(bundle, 'executeBundles.bundles')),
    })
  }

  end(): void {
    this.live('end')
    this.ended = true
    this.writer?.u8(END_PASS)
    this.close()
  }
}

/** A compute pass. */
export class GpuComputePassEncoder implements globalThis.GPUComputePassEncoder {
  label: string | null
  /** The legacy JSON pass ops (only kept when the host has no binary finish method). */
  readonly ops?: Record<string, unknown>[]
  private readonly writer: BinaryCommandWriter | undefined
  private ended = false

  constructor(label: string | null | undefined, private readonly close: () => void, writer?: BinaryCommandWriter) {
    this.label = label ?? null
    this.writer = writer
    if (writer === undefined)
      this.ops = []
  }

  private live(what: string): void {
    if (this.ended)
      throw new GpuError(`GPUComputePassEncoder.${what}: the pass is ended`)
  }

  setPipeline(pipeline: GPUComputePipeline): void {
    this.live('setPipeline')
    const id = json.idOf(pipeline, 'setPipeline.pipeline')
    if (this.writer !== undefined) {
      this.writer.u8(SET_COMPUTE_PIPELINE).u32(id)
      return
    }
    this.ops!.push({
      op: 'setPipeline',
      pipeline: id,
    })
  }

  setBindGroup(index: number, bindGroup: GPUBindGroup | null, dynamicOffsets?: Iterable<number>): void {
    this.live('setBindGroup')
    wholeNumber(index, 'setBindGroup.index')
    if (bindGroup === null) {
      throw new GpuError('setBindGroup(null): the bridge cannot unbind a group; bind another', 'unsupported')
    }
    const id = json.idOf(bindGroup, 'setBindGroup.bindGroup')
    if (this.writer !== undefined) {
      const writer = this.writer
      const start = writer.size
      try {
        writer.u8(SET_COMPUTE_BIND_GROUP).u32(index).u32(id)
        const countAt = writer.reserveU16()
        let count = 0
        if (dynamicOffsets !== undefined) {
          for (const offset of dynamicOffsets) {
            if (count === 0xFFFF)
              throw new GpuError('setBindGroup: too many dynamic offsets')
            writer.u32(u32Value(offset, 'setBindGroup.dynamicOffsets'))
            count += 1
          }
        }
        writer.patchU16(countAt, count)
      }
      catch (error) {
        writer.truncate(start)
        throw error
      }
      return
    }
    this.ops!.push({
      op: 'setBindGroup',
      index,
      bindGroup: id,
      dynamicOffsets: dynamicOffsets === undefined
        ? []
        : [...dynamicOffsets],
    })
  }

  dispatchWorkgroups(x: number, y = 1, z = 1): void {
    this.live('dispatchWorkgroups')
    const xValue = wholeNumber(x, 'dispatchWorkgroups.x')
    const yValue = wholeNumber(y, 'dispatchWorkgroups.y')
    const zValue = wholeNumber(z, 'dispatchWorkgroups.z')
    if (this.writer !== undefined) {
      this.writer.u8(DISPATCH_WORKGROUPS).u32(xValue).u32(yValue).u32(zValue)
      return
    }
    this.ops!.push({
      op: 'dispatchWorkgroups',
      x: xValue,
      y: yValue,
      z: zValue,
    })
  }

  dispatchWorkgroupsIndirect(indirectBuffer: GPUBuffer, indirectOffset = 0): void {
    this.live('dispatchWorkgroupsIndirect')
    const id = json.idOf(indirectBuffer, 'dispatchWorkgroupsIndirect.indirectBuffer')
    const offset = wholeNumber(indirectOffset, 'dispatchWorkgroupsIndirect.indirectOffset')
    if (this.writer !== undefined) {
      this.writer.u8(DISPATCH_WORKGROUPS_INDIRECT).u32(id).f64(offset)
      return
    }
    this.ops!.push({
      op: 'dispatchWorkgroupsIndirect',
      indirectBuffer: id,
      indirectOffset: offset,
    })
  }

  insertDebugMarker(): void {}
  pushDebugGroup(): void {}
  popDebugGroup(): void {}

  end(): void {
    this.live('end')
    this.ended = true
    this.writer?.u8(END_PASS)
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
    super(typeof device.host.finishRenderBundleBinary === 'function'
      ? device.acquireCommandWriter()
      : undefined)
    this.label = descriptor.label ?? null
  }

  protected override live(what: string): void {
    if (this.finished)
      throw new GpuError(`GPURenderBundleEncoder.${what}: the bundle is finished`)
  }

  finish(descriptor?: GPURenderBundleDescriptor): GPURenderBundle {
    this.live('finish')
    this.finished = true
    const descJson = json.renderBundleEncoderDescriptor(this.descriptor)
    const label = descriptor?.label ?? this.label
    if (this.writer !== undefined) {
      const writer = this.writer
      try {
        writer.u8(END_PASS)
        const id = onHost(() => this.device.host.finishRenderBundleBinary!(descJson, writer.bytes()))
        return new GpuRenderBundle(id, this.device, label)
      }
      finally {
        this.device.releaseCommandWriter(writer)
      }
    }
    const id = onHost(() => this.device.host.finishRenderBundle(descJson, JSON.stringify(this.ops)))
    return new GpuRenderBundle(id, this.device, label)
  }
}

/** A command encoder: its passes and copies as a binary stream (or legacy JSON ops), encoded by the host on `finish()`. */
export class GpuCommandEncoder implements globalThis.GPUCommandEncoder {
  label: string | null
  /** The legacy JSON ops (only kept when the host has no binary finish method). */
  private readonly ops?: Record<string, unknown>[]
  private readonly writer: BinaryCommandWriter | undefined
  private openPass: { end: () => void } | undefined
  private finished = false
  /** Whether a copy of the encoder wrote into the surface's back buffer. */
  private copiedIntoSurface = false
  /** Whether a render pass of the encoder drew into a surface view. */
  private touchesSurfaceFromPasses = false

  constructor(
    label: string | null | undefined,
    private readonly device: GpuDevice,
  ) {
    this.label = label ?? null
    this.writer = typeof device.host.finishCommandEncoderBinary === 'function'
      ? device.acquireCommandWriter()
      : undefined
    if (this.writer === undefined)
      this.ops = []
  }

  beginRenderPass(descriptor: GPURenderPassDescriptor): GPURenderPassEncoder {
    this.ready('beginRenderPass')
    if (this.writer !== undefined) {
      const writer = this.writer
      const start = writer.size
      let touches = false
      try {
        writer.u8(BEGIN_RENDER_PASS)
        const depth = descriptor.depthStencilAttachment
        const depthFlag = depth === undefined
          ? 0
          : 1
        writer.u8(depthFlag)
        const attachments = descriptor.colorAttachments
        if (attachments.length > 0xFF)
          throw new GpuError('beginRenderPass: at most 255 color attachments')
        writer.u8(attachments.length)
        for (let index = 0; index < attachments.length; index += 1) {
          const attachment = attachments[index]
          if (attachment === null || attachment === undefined) {
            writer.u8(0)
            continue
          }
          writer.u8(1)
          const viewId = json.idOf(attachment.view, `colorAttachments[${index}].view`)
          const resolveId = attachment.resolveTarget === undefined
            ? 0
            : json.idOf(attachment.resolveTarget, `colorAttachments[${index}].resolveTarget`)
          writer.u32(viewId).u32(resolveId)
          if (this.device.isSurfaceView(viewId) || (resolveId !== 0 && this.device.isSurfaceView(resolveId)))
            touches = true
          if (attachment.depthSlice === undefined) {
            writer.u8(0)
          }
          else {
            writer.u8(1).u32(u32Value(attachment.depthSlice, `colorAttachments[${index}].depthSlice`))
          }
          const load = binaryLoadOp(attachment.loadOp, `color attachment ${index}`)
          const store = binaryStoreOp(attachment.storeOp, `color attachment ${index}`)
          writer.u8(load).u8(store)
          if (load === LOAD_CLEAR || load === LOAD_DISCARD) {
            if (attachment.clearValue === undefined)
              writer.f64(0).f64(0).f64(0).f64(0)
            else
              writeColor(writer, attachment.clearValue)
          }
        }
        if (depth !== undefined) {
          writer.u32(json.idOf(depth.view, 'depthStencilAttachment.view'))
          const depthLoad = binaryLoadOp(depth.depthLoadOp, 'depth-stencil attachment')
          const depthStore = binaryStoreOp(depth.depthStoreOp, 'depth-stencil attachment')
          const stencilLoad = binaryLoadOp(depth.stencilLoadOp, 'depth-stencil attachment')
          const stencilStore = binaryStoreOp(depth.stencilStoreOp, 'depth-stencil attachment')
          let flags = 0
          let flags2 = 0
          if (depthLoad !== LOAD_MISSING)
            flags |= 1
          if (depthLoad === LOAD_LOAD)
            flags |= 2
          if (depthStore !== STORE_MISSING)
            flags |= 4
          if (depthStore === STORE_DISCARD)
            flags |= 8
          if (depth.depthReadOnly ?? false)
            flags |= 16
          if (stencilLoad !== LOAD_MISSING)
            flags |= 32
          if (stencilLoad === LOAD_LOAD)
            flags |= 64
          if (stencilStore !== STORE_MISSING)
            flags |= 128
          if (stencilStore === STORE_DISCARD)
            flags2 |= 1
          if (depth.stencilReadOnly ?? false)
            flags2 |= 2
          writer.u8(flags).u8(flags2)
          if ((flags & 1) !== 0 && (flags & 2) === 0)
            writer.f32(depth.depthClearValue ?? 1)
          if ((flags & 32) !== 0 && (flags & 64) === 0)
            writer.u32(u32Value(depth.stencilClearValue ?? 0, 'depthStencilAttachment.stencilClearValue'))
        }
        const encoder = new GpuRenderPassEncoder(descriptor.label, () => {
          this.openPass = undefined
        }, writer)
        if (touches)
          this.touchesSurfaceFromPasses = true
        this.openPass = encoder
        return encoder
      }
      catch (error) {
        writer.truncate(start)
        throw error
      }
    }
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
    pass.ops = encoder.ops!
    this.ops!.push(pass)
    this.openPass = encoder
    return encoder
  }

  beginComputePass(descriptor?: GPUComputePassDescriptor): GPUComputePassEncoder {
    this.ready('beginComputePass')
    if (this.writer !== undefined) {
      const writer = this.writer
      writer.u8(BEGIN_COMPUTE_PASS)
      const encoder = new GpuComputePassEncoder(descriptor?.label, () => {
        this.openPass = undefined
      }, writer)
      this.openPass = encoder
      return encoder
    }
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
    pass.ops = encoder.ops!
    this.ops!.push(pass)
    this.openPass = encoder
    return encoder
  }

  copyBufferToBuffer(source: GPUBuffer, sourceOffset: number, destination: GPUBuffer, destinationOffset: number, size: number): void {
    this.ready('copyBufferToBuffer')
    if (this.writer !== undefined) {
      const writer = this.writer
      const start = writer.size
      try {
        const sourceId = json.idOf(source, 'copyBufferToBuffer.source')
        const destinationId = json.idOf(destination, 'copyBufferToBuffer.destination')
        const sizeValue = wholeNumber(size, 'copyBufferToBuffer.size', 1)
        const sourceOffsetValue = wholeNumber(sourceOffset, 'copyBufferToBuffer.sourceOffset')
        const destinationOffsetValue = wholeNumber(destinationOffset, 'copyBufferToBuffer.destinationOffset')
        writer.u8(COPY_BUFFER_TO_BUFFER).u32(sourceId).f64(sourceOffsetValue).u32(destinationId).f64(destinationOffsetValue).f64(sizeValue)
      }
      catch (error) {
        writer.truncate(start)
        throw error
      }
      return
    }
    this.ops!.push({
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
    if (this.writer !== undefined) {
      const writer = this.writer
      const start = writer.size
      try {
        writer.u8(COPY_BUFFER_TO_TEXTURE)
        this.writeCopyBuffer(source, 'copyBufferToTexture.source')
        if (this.device.isSurfaceTexture(destination.texture))
          this.copiedIntoSurface = true
        this.writeCopyTexture(destination, 'copyBufferToTexture.destination')
        writeExtent(writer, copySize)
      }
      catch (error) {
        writer.truncate(start)
        throw error
      }
      return
    }
    this.ops!.push({
      op: 'copyBufferToTexture',
      source: json.imageCopyBuffer(source, 'copyBufferToTexture.source'),
      destination: this.copiedTexture(destination, 'copyBufferToTexture.destination', true),
      copySize: json.extent(copySize),
    })
  }

  copyTextureToBuffer(source: GPUImageCopyTexture, destination: GPUImageCopyBuffer, copySize: GPUExtent3D): void {
    this.ready('copyTextureToBuffer')
    if (this.writer !== undefined) {
      const writer = this.writer
      const start = writer.size
      try {
        writer.u8(COPY_TEXTURE_TO_BUFFER)
        this.writeCopyTexture(source, 'copyTextureToBuffer.source')
        this.writeCopyBuffer(destination, 'copyTextureToBuffer.destination')
        writeExtent(writer, copySize)
      }
      catch (error) {
        writer.truncate(start)
        throw error
      }
      return
    }
    this.ops!.push({
      op: 'copyTextureToBuffer',
      source: this.copiedTexture(source, 'copyTextureToBuffer.source'),
      destination: json.imageCopyBuffer(destination, 'copyTextureToBuffer.destination'),
      copySize: json.extent(copySize),
    })
  }

  copyTextureToTexture(source: GPUImageCopyTexture, destination: GPUImageCopyTexture, copySize: GPUExtent3D): void {
    this.ready('copyTextureToTexture')
    if (this.writer !== undefined) {
      const writer = this.writer
      const start = writer.size
      try {
        writer.u8(COPY_TEXTURE_TO_TEXTURE)
        this.writeCopyTexture(source, 'copyTextureToTexture.source')
        if (this.device.isSurfaceTexture(destination.texture))
          this.copiedIntoSurface = true
        this.writeCopyTexture(destination, 'copyTextureToTexture.destination')
        writeExtent(writer, copySize)
      }
      catch (error) {
        writer.truncate(start)
        throw error
      }
      return
    }
    this.ops!.push({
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
    const label = descriptor?.label ?? this.label
    if (this.writer !== undefined) {
      const writer = this.writer
      const touchesSurface = this.copiedIntoSurface || this.touchesSurfaceFromPasses
      try {
        if (touchesSurface && this.device.hasSurfaceSizeMismatch()) {
          // The surface resized mid-frame between renderer.resize() and
          // getCurrentTexture(): skip encoding this mismatched pass into wgpu so
          // no MSAA/resolveTarget validation error fires and the retained frame
          // stays shown until PixiView retries at the new size.
          return new GpuCommandBuffer(0, true, label, true)
        }
        const id = onHost(() => this.device.host.finishCommandEncoderBinary!(writer.bytes()))
        return new GpuCommandBuffer(id, touchesSurface, label)
      }
      finally {
        this.device.releaseCommandWriter(writer)
      }
    }
    const touchesSurface = this.copiedIntoSurface || this.device.touchesSurface(this.ops!)
    if (touchesSurface && this.device.hasSurfaceSizeMismatch()) {
      // The surface resized mid-frame between renderer.resize() and
      // getCurrentTexture(): skip encoding this mismatched pass into wgpu so
      // no MSAA/resolveTarget validation error fires and the retained frame
      // stays shown until PixiView retries at the new size.
      return new GpuCommandBuffer(0, true, label, true)
    }
    const id = onHost(() => this.device.host.finishCommandEncoder(JSON.stringify(this.ops)))
    return new GpuCommandBuffer(id, touchesSurface, label)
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

  private writeCopyBuffer(copy: GPUImageCopyBuffer, what: string): void {
    const writer = this.writer!
    writer.u32(json.idOf(copy.buffer, `${what}.buffer`))
    writer.f64(wholeNumber(copy.offset ?? 0, `${what}.offset`))
    writeOptionalU32(writer, copy.bytesPerRow, `${what}.bytesPerRow`)
    writeOptionalU32(writer, copy.rowsPerImage, `${what}.rowsPerImage`)
  }

  private writeCopyTexture(copy: GPUImageCopyTexture, what: string): void {
    const writer = this.writer!
    writer.u32(json.idOf(copy.texture, `${what}.texture`))
    writer.u32(wholeNumber(copy.mipLevel ?? 0, `${what}.mipLevel`))
    writeOrigin(writer, copy.origin)
    writer.u8(aspectCode(copy.aspect, what))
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
  /** Free-list of pooled binary command writers (at most two kept after finish). */
  private readonly commandWriters: BinaryCommandWriter[] = []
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

  /** A reset binary command writer from the device's pool (or a new 4 KiB one). */
  acquireCommandWriter(): BinaryCommandWriter {
    const writer = this.commandWriters.pop()
    if (writer !== undefined) {
      writer.reset()
      return writer
    }
    return new BinaryCommandWriter()
  }

  /** Returns a writer to the device's pool (keeping at most two) after the synchronous host call. */
  releaseCommandWriter(writer: BinaryCommandWriter): void {
    if (this.commandWriters.length >= 2)
      return
    writer.reset()
    this.commandWriters.push(writer)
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

  /** Whether `viewId` is a tracked view of the surface's back buffer. */
  isSurfaceView(viewId: number): boolean {
    return this.surfaceViewIds.has(viewId)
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
