import type { HostGpuBackend, HostGpuDevice } from '../src/gpu/backend'
import type { FinalizationRegistryFactory, FinalizedResource } from '../src/gpu/finalizer'
import { expect, test } from 'nsh/test'
import { BinaryCommandWriter } from '../src/gpu/command-stream'
import { GPUBufferUsage, GPUColorWrite, GPUShaderStage, GPUTextureUsage } from '../src/gpu/constants'
import { RECLAIM_FLUSH_THRESHOLD, ReclaimKind } from '../src/gpu/finalizer'
import { createWebGPUDevice } from '../src/gpu/webgpu-proxy'

interface WriteRecord {
  bufferId: number
  offset: number
  data: number[]
}

interface AcquiredSurface {
  textureId: number
  width: number
  height: number
  format: GPUTextureFormat
}

function setup(registryFactory?: FinalizationRegistryFactory | null, binary = false) {
  let nextId = 1
  const id = () => nextId++

  const state = {
    writes: [] as WriteRecord[],
    bufferCreates: [] as { id: number, size: number, usage: number, mappedAtCreation: boolean, label: string | null | undefined }[],
    destroyedBuffers: [] as number[],
    textureDescs: [] as { id: number, descriptor: unknown }[],
    textureViewCreates: [] as { id: number, textureId: number, descriptorJson: string | undefined }[],
    destroyedTextures: [] as number[],
    destroyedTextureViews: [] as number[],
    destroyedSamplers: [] as number[],
    destroyedShaderModules: [] as number[],
    destroyedBindGroupLayouts: [] as number[],
    destroyedPipelineLayouts: [] as number[],
    destroyedBindGroups: [] as number[],
    destroyedRenderPipelines: [] as number[],
    destroyedComputePipelines: [] as number[],
    destroyedRenderBundles: [] as number[],
    samplerDescs: [] as { id: number, descriptor: unknown }[],
    shaderModules: [] as { id: number, code: string, label: string | null | undefined }[],
    bindGroupLayoutDescs: [] as { id: number, descriptor: unknown }[],
    pipelineLayoutDescs: [] as { id: number, descriptor: unknown }[],
    bindGroupDescs: [] as { id: number, descriptor: unknown }[],
    renderPipelineDescs: [] as { id: number, descriptor: unknown }[],
    computePipelineIds: [] as number[],
    renderBundleIds: [] as number[],
    finishBundleCalls: [] as { descriptor: unknown, ops: unknown }[],
    bundleBinaryCalls: [] as { descJson: string, descriptor: unknown, bytes: Uint8Array }[],
    encoderCalls: [] as unknown[],
    encoderBinaryCalls: [] as Uint8Array[],
    commandBufferIds: [] as number[],
    submits: [] as { ids: number[], presentAfter: boolean }[],
    errorScopesPushed: [] as string[],
    nextError: null as string | null,
    submitPresentError: null as string | null,
    acquired: {
      textureId: 100,
      width: 64,
      height: 64,
      format: 'bgra8unorm',
    } as AcquiredSurface,
  }

  const host: HostGpuDevice = {
    surfaceId: 1,
    deviceGeneration: 1,
    isCurrent: true,
    limitsJson: () => '{}',
    featuresJson: () => '[]',
    preferredFormat: () => 'bgra8unorm',
    acquireSurfaceTexture: () => JSON.stringify(state.acquired),
    present: () => true,
    createBuffer: (size, usage, mappedAtCreation, label) => {
      const bufferId = id()
      state.bufferCreates.push({
        id: bufferId,
        size,
        usage,
        mappedAtCreation,
        label,
      })
      return bufferId
    },
    writeBuffer: (bufferId, offset, data) => {
      state.writes.push({
        bufferId,
        offset,
        data: [...data],
      })
    },
    destroyBuffer: (bufferId) => {
      state.destroyedBuffers.push(bufferId)
    },
    createTexture: (descJson) => {
      const textureId = id()
      state.textureDescs.push({
        id: textureId,
        descriptor: JSON.parse(descJson),
      })
      return textureId
    },
    createTextureView: (textureId, descJson) => {
      const viewId = id()
      state.textureViewCreates.push({ id: viewId, textureId, descriptorJson: descJson ?? undefined })
      return viewId
    },
    destroyTexture: (textureId) => {
      state.destroyedTextures.push(textureId)
    },
    destroyTextureView: (viewId) => {
      state.destroyedTextureViews.push(viewId)
    },
    writeTexture: (..._args: Parameters<HostGpuDevice['writeTexture']>) => {},
    copyImageBitmapToTexture: (..._args: Parameters<HostGpuDevice['copyImageBitmapToTexture']>) => {},
    copyCanvas2dToTexture: (..._args: Parameters<HostGpuDevice['copyCanvas2dToTexture']>) => {},
    createSampler: (descJson) => {
      const samplerId = id()
      state.samplerDescs.push({
        id: samplerId,
        descriptor: JSON.parse(descJson),
      })
      return samplerId
    },
    destroySampler: (samplerId) => {
      state.destroyedSamplers.push(samplerId)
    },
    createShaderModule: (code, label) => {
      const moduleId = id()
      state.shaderModules.push({ id: moduleId, code, label })
      return moduleId
    },
    destroyShaderModule: (moduleId) => {
      state.destroyedShaderModules.push(moduleId)
    },
    createBindGroupLayout: (descJson) => {
      const layoutId = id()
      state.bindGroupLayoutDescs.push({
        id: layoutId,
        descriptor: JSON.parse(descJson),
      })
      return layoutId
    },
    createPipelineLayout: (descJson) => {
      const layoutId = id()
      state.pipelineLayoutDescs.push({
        id: layoutId,
        descriptor: JSON.parse(descJson),
      })
      return layoutId
    },
    createBindGroup: (descJson) => {
      const groupId = id()
      state.bindGroupDescs.push({
        id: groupId,
        descriptor: JSON.parse(descJson),
      })
      return groupId
    },
    destroyBindGroup: (groupId) => {
      state.destroyedBindGroups.push(groupId)
    },
    destroyBindGroupLayout: (layoutId) => {
      state.destroyedBindGroupLayouts.push(layoutId)
    },
    destroyPipelineLayout: (layoutId) => {
      state.destroyedPipelineLayouts.push(layoutId)
    },
    createRenderPipeline: (descJson) => {
      const pipelineId = id()
      state.renderPipelineDescs.push({
        id: pipelineId,
        descriptor: JSON.parse(descJson),
      })
      return pipelineId
    },
    renderPipelineGetBindGroupLayout: (_pipelineId, _index) => id(),
    createComputePipeline: (_descJson) => {
      const pipelineId = id()
      state.computePipelineIds.push(pipelineId)
      return pipelineId
    },
    computePipelineGetBindGroupLayout: (_pipelineId, _index) => id(),
    destroyRenderPipeline: (pipelineId) => {
      state.destroyedRenderPipelines.push(pipelineId)
    },
    destroyComputePipeline: (pipelineId) => {
      state.destroyedComputePipelines.push(pipelineId)
    },
    finishRenderBundle: (descJson, opsJson) => {
      state.finishBundleCalls.push({
        descriptor: JSON.parse(descJson),
        ops: JSON.parse(opsJson),
      })
      const bundleId = id()
      state.renderBundleIds.push(bundleId)
      return bundleId
    },
    destroyRenderBundle: (bundleId) => {
      state.destroyedRenderBundles.push(bundleId)
    },
    finishCommandEncoder: (opsJson) => {
      state.encoderCalls.push(JSON.parse(opsJson))
      const commandId = id()
      state.commandBufferIds.push(commandId)
      return commandId
    },
    ...(binary
      ? {
          finishRenderBundleBinary: (descJson: string, ops: Uint8Array) => {
            state.bundleBinaryCalls.push({
              descJson,
              descriptor: JSON.parse(descJson),
              bytes: new Uint8Array(ops),
            })
            const bundleId = id()
            state.renderBundleIds.push(bundleId)
            return bundleId
          },
          finishCommandEncoderBinary: (ops: Uint8Array) => {
            state.encoderBinaryCalls.push(new Uint8Array(ops))
            const commandId = id()
            state.commandBufferIds.push(commandId)
            return commandId
          },
        }
      : {}),
    submit: (commandIds, presentAfter) => {
      state.submits.push({
        ids: [...commandIds],
        presentAfter,
      })
      if (presentAfter && state.submitPresentError !== null)
        throw new Error(state.submitPresentError)
    },
    pushErrorScope: (filter) => {
      state.errorScopesPushed.push(filter)
    },
    popErrorScope: () => {
      const error = state.nextError
      state.nextError = null
      return error
    },
    dispose: () => {},
  }

  const backendState = {
    presentCalls: [] as HostGpuDevice[],
    presentResult: true,
  }
  const backend: HostGpuBackend = {
    createDevice: () => {
      throw new Error('createDevice is not used by the proxy tests')
    },
    decodeImage: () => {
      throw new Error('decodeImage is not used by the proxy tests')
    },
    createImage: () => {
      throw new Error('createImage is not used by the proxy tests')
    },
    present: (target) => {
      backendState.presentCalls.push(target)
      return backendState.presentResult
    },
  }

  const { device } = createWebGPUDevice(host, backend, undefined, undefined, registryFactory)
  return { device, host, state, backendState }
}

function setupBinary(registryFactory?: FinalizationRegistryFactory | null) {
  return setup(registryFactory, true)
}

class BinaryReader {
  private readonly view: DataView
  private at = 0

  constructor(readonly bytes: Uint8Array) {
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  }

  get done(): boolean {
    return this.at === this.bytes.byteLength
  }

  private need(size: number): void {
    if (this.at + size > this.bytes.byteLength)
      throw new Error(`binary command stream truncated at byte ${this.at}: need ${size}`)
  }

  u8(): number {
    this.need(1)
    const value = this.view.getUint8(this.at)
    this.at += 1
    return value
  }

  u16(): number {
    this.need(2)
    const value = this.view.getUint16(this.at, true)
    this.at += 2
    return value
  }

  u32(): number {
    this.need(4)
    const value = this.view.getUint32(this.at, true)
    this.at += 4
    return value
  }

  i32(): number {
    this.need(4)
    const value = this.view.getInt32(this.at, true)
    this.at += 4
    return value
  }

  f32(): number {
    this.need(4)
    const value = this.view.getFloat32(this.at, true)
    this.at += 4
    return value
  }

  f64(): number {
    this.need(8)
    const value = this.view.getFloat64(this.at, true)
    this.at += 8
    return value
  }

  optionalU32(): number | null {
    const present = this.u8()
    if (present === 0)
      return null
    if (present !== 1)
      throw new Error(`invalid presence byte ${present} at byte ${this.at - 1}`)
    return this.u32()
  }

  expectU8(expected: number): void {
    const actual = this.u8()
    if (actual !== expected)
      throw new Error(`expected byte 0x${expected.toString(16)}, got 0x${actual.toString(16)} at byte ${this.at - 1}`)
  }
}

function readCopyTexture(r: BinaryReader) {
  const texture = r.u32()
  const mipLevel = r.u32()
  const origin: [number, number, number] = [
    r.u32(),
    r.u32(),
    r.u32(),
  ]
  const aspect = r.u8()
  return { texture, mipLevel, origin, aspect }
}

function readCopyBuffer(r: BinaryReader) {
  const buffer = r.u32()
  const offset = r.f64()
  const bytesPerRow = r.optionalU32()
  const rowsPerImage = r.optionalU32()
  return {
    buffer,
    offset,
    bytesPerRow,
    rowsPerImage,
  }
}

function readExtent(r: BinaryReader): [number, number, number] {
  return [
    r.u32(),
    r.u32(),
    r.u32(),
  ]
}

function expectCleanJson(descriptor: unknown): void {
  const json = JSON.stringify(descriptor)
  expect(json).not.toContain('[object')
  expect(json).not.toContain('undefined')
}

interface FakeFinalizationRegistry {
  registrations: Map<object, { held: FinalizedResource, token: object }>
  factory: FinalizationRegistryFactory
  collect: (target: object) => void
}

/** A `FinalizationRegistry` the tests drive by hand: `collect` fires the callback for a wrapper. */
function fakeFinalizationRegistry(): FakeFinalizationRegistry {
  const registrations = new Map<object, { held: FinalizedResource, token: object }>()
  let callback: ((held: FinalizedResource) => void) | undefined
  const factory: FinalizationRegistryFactory = (notify) => {
    callback = notify
    return {
      register: (target, held, token) => {
        registrations.set(target, { held, token })
      },
      unregister: (token) => {
        for (const [target, registration] of registrations) {
          if (registration.token === token) {
            registrations.delete(target)
            return
          }
        }
      },
    }
  }
  return {
    registrations,
    factory,
    collect: (target) => {
      const registration = registrations.get(target)
      if (registration === undefined)
        throw new Error('collect: the target is not registered')
      registrations.delete(target)
      callback!(registration.held)
    },
  }
}

/** One of each resource reclaimed through the finalizer, plus the ordinary texture they came from. */
function createReclaimables(device: ReturnType<typeof setup>['device']) {
  const texture = device.createTexture({
    size: { width: 4, height: 4 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
  })
  const view = texture.createView()
  const sampler = device.createSampler()
  const shader = device.createShaderModule({ code: '@compute @workgroup_size(1) fn cs() {}' })
  const bindGroupLayout = device.createBindGroupLayout({ entries: [] })
  const pipelineLayout = device.createPipelineLayout({
    bindGroupLayouts: [bindGroupLayout],
  })
  const bindGroup = device.createBindGroup({ layout: bindGroupLayout, entries: [] })
  const renderPipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: shader, entryPoint: 'vs' },
  })
  const computePipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module: shader, entryPoint: 'cs' },
  })
  const renderBundle = device.createRenderBundleEncoder({
    colorFormats: ['rgba8unorm'],
  }).finish()
  return {
    texture,
    view,
    sampler,
    shader,
    bindGroupLayout,
    pipelineLayout,
    bindGroup,
    renderPipeline,
    computePipeline,
    renderBundle,
  }
}

function destroyable(wrapper: object): { destroy: () => void } {
  return wrapper as { destroy: () => void }
}

test('queue.writeBuffer counts elements for typed arrays and bytes for ArrayBuffer/DataView, respecting view byteOffset', () => {
  const { device, state } = setup()
  const buffer = device.createBuffer({ size: 128, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.VERTEX })
  const bufferId = state.bufferCreates[0]!.id

  // Uint8Array: dataOffset/size are elements; subarray byteOffset is respected.
  device.queue.writeBuffer(buffer, 0, new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]), 2, 4)
  const bytesBase = new Uint8Array([10, 11, 12, 13, 14, 15, 16, 17])
  const bytesSub = bytesBase.subarray(2, 8)
  device.queue.writeBuffer(buffer, 4, bytesSub, 2, 4)

  // Uint16Array: two Uint16 elements, not two bytes.
  const u16 = new Uint16Array([0x1122, 0x3344, 0x5566, 0x7788]).subarray(1)
  device.queue.writeBuffer(buffer, 8, u16, 1, 2)
  const u16Expected = [
    ...new Uint8Array(new Uint16Array([0x5566, 0x7788]).buffer),
  ]

  // Float32Array: two Float32 elements from a subarray with a non-zero byteOffset.
  const f32 = new Float32Array([1.5, 2.5, 3.5, 4.5, 5.5]).subarray(1)
  device.queue.writeBuffer(buffer, 16, f32, 1, 2)
  const f32Expected = [
    ...new Uint8Array(new Float32Array([3.5, 4.5]).buffer),
  ]

  // ArrayBuffer: dataOffset/size are bytes.
  const arrayBuffer = new Uint8Array([9, 8, 7, 6, 5, 4]).buffer
  device.queue.writeBuffer(buffer, 24, arrayBuffer, 2, 4)

  // DataView: dataOffset/size are bytes and relative to the view's byteOffset.
  const dataView = new DataView(new Uint8Array([20, 21, 22, 23, 24, 25, 26, 27]).buffer, 2, 5)
  device.queue.writeBuffer(buffer, 28, dataView, 1, 4)

  // An odd-sized tail is zero-padded to the bridge's 4-byte alignment.
  device.queue.writeBuffer(buffer, 36, new Uint8Array([0xAA, 0xBB, 0xCC]))

  expect(state.writes).toEqual([
    {
      bufferId,
      offset: 0,
      data: [3, 4, 5, 6],
    },
    {
      bufferId,
      offset: 4,
      data: [14, 15, 16, 17],
    },
    { bufferId, offset: 8, data: u16Expected },
    { bufferId, offset: 16, data: f32Expected },
    {
      bufferId,
      offset: 24,
      data: [7, 6, 5, 4],
    },
    {
      bufferId,
      offset: 28,
      data: [23, 24, 25, 26],
    },
    {
      bufferId,
      offset: 36,
      data: [0xAA, 0xBB, 0xCC, 0],
    },
  ])
})

test('mappedAtCreation buffers write mapped ranges back on unmap and refuse further ranges', () => {
  const { device, state } = setup()
  const buffer = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_WRITE,
    mappedAtCreation: true,
  })
  const bufferId = state.bufferCreates[0]!.id
  expect(state.bufferCreates[0]).toMatchObject({
    id: bufferId,
    size: 16,
    mappedAtCreation: true,
  })
  expect(buffer.mapState).toBe('mapped')

  const mapped = buffer.getMappedRange()
  expect(mapped.byteLength).toBe(16)
  const full = new Uint8Array(mapped)
  for (let i = 0; i < full.length; i++)
    full[i] = i

  const subrange = buffer.getMappedRange(8, 4)
  expect(subrange.byteLength).toBe(4)
  new Uint8Array(subrange).set([0xDE, 0xAD, 0xBE, 0xEF])

  buffer.unmap()
  expect(buffer.mapState).toBe('unmapped')
  expect(state.writes).toEqual([
    {
      bufferId,
      offset: 0,
      data: [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        0xDE,
        0xAD,
        0xBE,
        0xEF,
        12,
        13,
        14,
        15,
      ],
    },
  ])
  expect(() => buffer.getMappedRange()).toThrow(/not mapped/)
  expect(() => buffer.unmap()).toThrow(/not mapped/)

  // A size that is not a multiple of 4 is padded with zeros for the host.
  const odd = device.createBuffer({
    size: 6,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_WRITE,
    mappedAtCreation: true,
  })
  const oddId = state.bufferCreates[1]!.id
  expect(state.bufferCreates[1]!.size).toBe(8)
  new Uint8Array(odd.getMappedRange()).set([1, 2, 3, 4, 5, 6])
  odd.unmap()
  expect(state.writes[1]).toEqual({
    bufferId: oddId,
    offset: 0,
    data: [1, 2, 3, 4, 5, 6, 0, 0],
  })
})

test('serialize.ts writes render bundle encoder descriptors and default read-only flags', () => {
  const { device, state } = setup()

  const explicit = device.createRenderBundleEncoder({
    label: 'scene bundle',
    colorFormats: ['bgra8unorm', null],
    depthStencilFormat: 'depth24plus-stencil8',
    sampleCount: 4,
    depthReadOnly: true,
    stencilReadOnly: true,
  })
  explicit.draw(3)
  const bundle = explicit.finish({ label: 'bundle label' })
  expect(bundle.label).toBe('bundle label')
  expect(state.finishBundleCalls).toHaveLength(1)
  expect(state.finishBundleCalls[0]!.descriptor).toEqual({
    label: 'scene bundle',
    colorFormats: ['bgra8unorm', null],
    depthStencilFormat: 'depth24plus-stencil8',
    sampleCount: 4,
    depthReadOnly: true,
    stencilReadOnly: true,
  })
  expect(state.finishBundleCalls[0]!.ops).toEqual([
    {
      op: 'draw',
      vertexCount: 3,
      instanceCount: 1,
      firstVertex: 0,
      firstInstance: 0,
    },
  ])
  expectCleanJson(state.finishBundleCalls[0]!.descriptor)

  const defaults = device.createRenderBundleEncoder({
    colorFormats: ['rgba8unorm'],
  })
  defaults.finish()
  expect(state.finishBundleCalls[1]!.descriptor).toEqual({
    colorFormats: ['rgba8unorm'],
    sampleCount: 1,
    depthReadOnly: false,
    stencilReadOnly: false,
  })
})

test('serialize.ts writes render pipeline descriptors with ids for resources, layouts, blend and depth state', () => {
  const { device, state } = setup()
  const vertexModule = device.createShaderModule({ code: '@vertex fn vs() -> @builtin(position) vec4f { return vec4f(0); }', label: 'vs' })
  const fragmentModule = device.createShaderModule({ code: '@fragment fn fs() -> @location(0) vec4f { return vec4f(1); }', label: 'fs' })
  const vertexModuleId = state.shaderModules[0]!.id
  const fragmentModuleId = state.shaderModules[1]!.id

  device.createRenderPipeline({
    label: 'auto pipeline',
    layout: 'auto',
    vertex: {
      module: vertexModule,
      entryPoint: 'vs',
      constants: { scale: 2 },
      buffers: [
        {
          arrayStride: 24,
          attributes: [
            { format: 'float32x3', offset: 0, shaderLocation: 0 },
            { format: 'float32x2', offset: 12, shaderLocation: 1 },
          ],
        },
        {
          arrayStride: 16,
          stepMode: 'instance',
          attributes: [
            { format: 'float32x4', offset: 0, shaderLocation: 2 },
          ],
        },
        null,
      ],
    },
    primitive: {
      topology: 'triangle-strip',
      stripIndexFormat: 'uint32',
      frontFace: 'cw',
      cullMode: 'back',
      unclippedDepth: true,
    },
    depthStencil: {
      format: 'depth24plus-stencil8',
      depthWriteEnabled: true,
      depthCompare: 'less-equal',
      stencilFront: {
        compare: 'always',
        failOp: 'keep',
        depthFailOp: 'keep',
        passOp: 'replace',
      },
      stencilBack: {
        compare: 'never',
        failOp: 'zero',
        depthFailOp: 'zero',
        passOp: 'invert',
      },
      stencilReadMask: 0xFF,
      stencilWriteMask: 0x0F,
      depthBias: 2,
      depthBiasSlopeScale: 1.5,
      depthBiasClamp: 0.25,
    },
    multisample: {
      count: 4,
      mask: 0xF,
      alphaToCoverageEnabled: true,
    },
    fragment: {
      module: fragmentModule,
      entryPoint: 'fs',
      targets: [
        {
          format: 'bgra8unorm',
          blend: {
            color: {
              srcFactor: 'src-alpha',
              dstFactor: 'one-minus-src-alpha',
              operation: 'add',
            },
            alpha: {
              srcFactor: 'one',
              dstFactor: 'zero',
              operation: 'add',
            },
          },
          writeMask: GPUColorWrite.ALL,
        },
        {
          format: 'rgba8unorm',
        },
        null,
      ],
    },
  })

  const descriptor = state.renderPipelineDescs[0]!.descriptor
  expect(descriptor).toEqual({
    label: 'auto pipeline',
    layout: 'auto',
    vertex: {
      module: vertexModuleId,
      entryPoint: 'vs',
      constants: { scale: 2 },
      buffers: [
        {
          arrayStride: 24,
          stepMode: 'vertex',
          attributes: [
            { format: 'float32x3', offset: 0, shaderLocation: 0 },
            { format: 'float32x2', offset: 12, shaderLocation: 1 },
          ],
        },
        {
          arrayStride: 16,
          stepMode: 'instance',
          attributes: [
            { format: 'float32x4', offset: 0, shaderLocation: 2 },
          ],
        },
        null,
      ],
    },
    primitive: {
      topology: 'triangle-strip',
      stripIndexFormat: 'uint32',
      frontFace: 'cw',
      cullMode: 'back',
      unclippedDepth: true,
    },
    depthStencil: {
      format: 'depth24plus-stencil8',
      depthWriteEnabled: true,
      depthCompare: 'less-equal',
      stencilFront: {
        compare: 'always',
        failOp: 'keep',
        depthFailOp: 'keep',
        passOp: 'replace',
      },
      stencilBack: {
        compare: 'never',
        failOp: 'zero',
        depthFailOp: 'zero',
        passOp: 'invert',
      },
      stencilReadMask: 0xFF,
      stencilWriteMask: 0x0F,
      depthBias: 2,
      depthBiasSlopeScale: 1.5,
      depthBiasClamp: 0.25,
    },
    multisample: {
      count: 4,
      mask: 0xF,
      alphaToCoverageEnabled: true,
    },
    fragment: {
      module: fragmentModuleId,
      entryPoint: 'fs',
      targets: [
        {
          format: 'bgra8unorm',
          blend: {
            color: {
              srcFactor: 'src-alpha',
              dstFactor: 'one-minus-src-alpha',
              operation: 'add',
            },
            alpha: {
              srcFactor: 'one',
              dstFactor: 'zero',
              operation: 'add',
            },
          },
          writeMask: GPUColorWrite.ALL,
        },
        {
          format: 'rgba8unorm',
          writeMask: 0xF,
        },
        null,
      ],
    },
  })
  expectCleanJson(descriptor)

  const bindGroupLayout = device.createBindGroupLayout({
    label: 'frame layout',
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.VERTEX,
        buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 64 },
      },
    ],
  })
  const pipelineLayout = device.createPipelineLayout({
    label: 'frame pipeline layout',
    bindGroupLayouts: [bindGroupLayout],
  })
  const bindGroupLayoutId = state.bindGroupLayoutDescs[0]!.id
  const pipelineLayoutId = state.pipelineLayoutDescs[0]!.id
  expect(state.pipelineLayoutDescs[0]!.descriptor).toEqual({
    label: 'frame pipeline layout',
    bindGroupLayouts: [bindGroupLayoutId],
  })

  device.createRenderPipeline({
    label: 'explicit layout pipeline',
    layout: pipelineLayout,
    vertex: { module: vertexModule },
  })
  const explicit = state.renderPipelineDescs[1]!.descriptor
  expect(explicit).toEqual({
    label: 'explicit layout pipeline',
    layout: { pipelineLayoutId },
    vertex: {
      module: vertexModuleId,
      buffers: [],
    },
    multisample: {
      count: 1,
      mask: 0xFFFF_FFFF,
      alphaToCoverageEnabled: false,
    },
  })
  expectCleanJson(explicit)
})

test('serialize.ts writes bind group, texture and sampler descriptors as plain JSON with resource ids', () => {
  const { device, state } = setup()
  const buffer = device.createBuffer({ size: 512, usage: GPUBufferUsage.UNIFORM })
  const bufferId = state.bufferCreates[0]!.id
  const sampler = device.createSampler({
    label: 'nearest',
    addressModeU: 'repeat',
    addressModeV: 'mirror-repeat',
    addressModeW: 'clamp-to-edge',
    magFilter: 'nearest',
    minFilter: 'linear',
    mipmapFilter: 'nearest',
    lodMinClamp: 0,
    lodMaxClamp: 16,
    compare: 'less-equal',
    maxAnisotropy: 8,
    extraUnrelatedField: 'must not reach the host',
  } as GPUSamplerDescriptor & { extraUnrelatedField: string })
  const samplerId = state.samplerDescs[0]!.id
  expect(state.samplerDescs[0]!.descriptor).toEqual({
    label: 'nearest',
    addressModeU: 'repeat',
    addressModeV: 'mirror-repeat',
    addressModeW: 'clamp-to-edge',
    magFilter: 'nearest',
    minFilter: 'linear',
    mipmapFilter: 'nearest',
    lodMinClamp: 0,
    lodMaxClamp: 16,
    compare: 'less-equal',
    maxAnisotropy: 8,
  })
  expectCleanJson(state.samplerDescs[0]!.descriptor)
  expect(sampler.label).toBe('nearest')

  device.createSampler()
  expect(state.samplerDescs[1]!.descriptor).toEqual({})

  const texture = device.createTexture({
    label: 'target',
    size: { width: 64, height: 32, depthOrArrayLayers: 2 },
    mipLevelCount: 4,
    sampleCount: 1,
    dimension: '2d',
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    viewFormats: ['rgba8unorm-srgb'],
  })
  expect(texture.width).toBe(64)
  expect(texture.height).toBe(32)
  expect(texture.depthOrArrayLayers).toBe(2)
  expect(texture.mipLevelCount).toBe(4)
  expect(texture.format).toBe('rgba8unorm')
  expect(state.textureDescs[0]!.descriptor).toEqual({
    label: 'target',
    size: { width: 64, height: 32, depthOrArrayLayers: 2 },
    mipLevelCount: 4,
    sampleCount: 1,
    dimension: '2d',
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    viewFormats: ['rgba8unorm-srgb'],
  })
  expectCleanJson(state.textureDescs[0]!.descriptor)

  device.createTexture({
    size: [16, 8],
    format: 'bgra8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING,
  })
  expect(state.textureDescs[1]!.descriptor).toEqual({
    size: { width: 16, height: 8 },
    mipLevelCount: 1,
    sampleCount: 1,
    dimension: '2d',
    format: 'bgra8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING,
    viewFormats: [],
  })

  const view = texture.createView({ label: 'view', dimension: '2d', aspect: 'all' })
  expect(view.label).toBe('view')
  expect(state.textureViewCreates[0]!.textureId).toBe(state.textureDescs[0]!.id)
  expect(state.textureViewCreates[0]!.descriptorJson).toBe(JSON.stringify({
    label: 'view',
    dimension: '2d',
    aspect: 'all',
  }))

  const bindGroupLayout = device.createBindGroupLayout({
    label: 'bind group layout',
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.VERTEX,
        buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 64 },
      },
      {
        binding: 1,
        visibility: GPUShaderStage.FRAGMENT,
        sampler: { type: 'filtering' },
      },
      {
        binding: 2,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'float', viewDimension: '2d' },
      },
      {
        binding: 3,
        visibility: GPUShaderStage.COMPUTE,
        storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' },
      },
    ],
  })
  const bindGroupLayoutId = state.bindGroupLayoutDescs[0]!.id
  expect(state.bindGroupLayoutDescs[0]!.descriptor).toEqual({
    label: 'bind group layout',
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.VERTEX,
        buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 64 },
      },
      {
        binding: 1,
        visibility: GPUShaderStage.FRAGMENT,
        sampler: { type: 'filtering' },
      },
      {
        binding: 2,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'float', viewDimension: '2d', multisampled: false },
      },
      {
        binding: 3,
        visibility: GPUShaderStage.COMPUTE,
        storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' },
      },
    ],
  })
  expectCleanJson(state.bindGroupLayoutDescs[0]!.descriptor)

  const bindGroup = device.createBindGroup({
    label: 'frame bind group',
    layout: bindGroupLayout,
    entries: [
      {
        binding: 0,
        resource: { buffer, offset: 256, size: 128 },
      },
      { binding: 1, resource: sampler },
      { binding: 2, resource: view },
      {
        binding: 3,
        resource: { buffer },
      },
    ],
  })
  expect(bindGroup.label).toBe('frame bind group')
  const bindGroupDescriptor = state.bindGroupDescs[0]!.descriptor
  expect(bindGroupDescriptor).toEqual({
    label: 'frame bind group',
    layout: bindGroupLayoutId,
    entries: [
      {
        binding: 0,
        resource: { buffer: bufferId, offset: 256, size: 128 },
      },
      {
        binding: 1,
        resource: { sampler: samplerId },
      },
      {
        binding: 2,
        resource: { textureView: state.textureViewCreates[0]!.id },
      },
      {
        binding: 3,
        resource: { buffer: bufferId, offset: 0, size: null },
      },
    ],
  })
  expectCleanJson(bindGroupDescriptor)
})

test('a command encoder batches every recorded pass op into one finishCommandEncoder call and submits once', () => {
  const { device, state, backendState } = setup()
  const colorTexture = device.createTexture({
    size: { width: 640, height: 480 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  })
  const resolveTexture = device.createTexture({
    size: { width: 640, height: 480 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  })
  const depthTexture = device.createTexture({
    size: { width: 640, height: 480 },
    format: 'depth24plus-stencil8',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  })
  const colorView = colorTexture.createView()
  const resolveView = resolveTexture.createView()
  const depthView = depthTexture.createView()
  const [colorViewId, resolveViewId, depthViewId] = state.textureViewCreates.map(view => view.id)

  const vertexBuffer = device.createBuffer({ size: 256, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.INDEX })
  const indexBuffer = device.createBuffer({ size: 128, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.INDEX })
  const vertexBufferId = state.bufferCreates[0]!.id
  const indexBufferId = state.bufferCreates[1]!.id

  const shader = device.createShaderModule({ code: '@vertex fn vs() -> @builtin(position) vec4f { return vec4f(0); }' })
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: shader, entryPoint: 'vs' },
  })
  const pipelineId = state.renderPipelineDescs[0]!.id
  const bindGroupLayout = device.createBindGroupLayout({ entries: [] })
  const bindGroup = device.createBindGroup({ layout: bindGroupLayout, entries: [] })
  const bindGroupId = state.bindGroupDescs[0]!.id

  const encoder = device.createCommandEncoder({ label: 'frame encoder' })
  expect(state.encoderCalls).toHaveLength(0)
  const pass = encoder.beginRenderPass({
    label: 'main pass',
    colorAttachments: [
      {
        view: colorView,
        resolveTarget: resolveView,
        clearValue: [0.1, 0.2, 0.3, 1],
        loadOp: 'clear',
        storeOp: 'store',
      },
      null,
    ],
    depthStencilAttachment: {
      view: depthView,
      depthLoadOp: 'clear',
      depthStoreOp: 'store',
      depthClearValue: 0.75,
      depthReadOnly: false,
      stencilLoadOp: 'clear',
      stencilStoreOp: 'store',
      stencilClearValue: 3,
      stencilReadOnly: true,
    },
  })
  pass.setPipeline(pipeline)
  pass.setBindGroup(0, bindGroup, [16, 32])
  pass.setBindGroup(1, bindGroup)
  pass.setVertexBuffer(0, vertexBuffer, 8, 64)
  pass.setVertexBuffer(1, vertexBuffer)
  pass.setIndexBuffer(indexBuffer, 'uint16', 4, 12)
  pass.setViewport(0, 0, 640, 480, 0, 1)
  pass.setScissorRect(4, 5, 100, 200)
  pass.setStencilReference(7)
  pass.drawIndexed(6, 2, 1, 3, 4)
  pass.draw(3)
  pass.setBlendConstant([0.5, 0.25, 0.125])
  pass.insertDebugMarker('ignored by the bridge')
  expect(state.encoderCalls).toHaveLength(0)
  pass.end()
  expect(() => pass.draw(1)).toThrow(/pass is ended/)

  const command = encoder.finish({ label: 'frame command' })
  expect(command.label).toBe('frame command')
  expect(state.encoderCalls).toHaveLength(1)
  expect(state.encoderCalls[0]).toEqual([
    {
      op: 'beginRenderPass',
      label: 'main pass',
      colorAttachments: [
        {
          viewId: colorViewId,
          resolveTargetId: resolveViewId,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.1, g: 0.2, b: 0.3, a: 1 },
        },
        null,
      ],
      depthStencilAttachment: {
        viewId: depthViewId,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
        depthClearValue: 0.75,
        depthReadOnly: false,
        stencilLoadOp: 'clear',
        stencilStoreOp: 'store',
        stencilClearValue: 3,
        stencilReadOnly: true,
      },
      ops: [
        { op: 'setPipeline', pipeline: pipelineId },
        {
          op: 'setBindGroup',
          index: 0,
          bindGroup: bindGroupId,
          dynamicOffsets: [16, 32],
        },
        {
          op: 'setBindGroup',
          index: 1,
          bindGroup: bindGroupId,
          dynamicOffsets: [],
        },
        {
          op: 'setVertexBuffer',
          slot: 0,
          buffer: vertexBufferId,
          offset: 8,
          size: 64,
        },
        {
          op: 'setVertexBuffer',
          slot: 1,
          buffer: vertexBufferId,
          offset: 0,
          size: null,
        },
        {
          op: 'setIndexBuffer',
          buffer: indexBufferId,
          format: 'uint16',
          offset: 4,
          size: 12,
        },
        {
          op: 'setViewport',
          x: 0,
          y: 0,
          width: 640,
          height: 480,
        },
        {
          op: 'setScissorRect',
          x: 4,
          y: 5,
          width: 100,
          height: 200,
        },
        { op: 'setStencilReference', reference: 7 },
        {
          op: 'drawIndexed',
          indexCount: 6,
          instanceCount: 2,
          firstIndex: 1,
          baseVertex: 3,
          firstInstance: 4,
        },
        {
          op: 'draw',
          vertexCount: 3,
          instanceCount: 1,
          firstVertex: 0,
          firstInstance: 0,
        },
        {
          op: 'setBlendConstant',
          color: { r: 0.5, g: 0.25, b: 0.125, a: 1 },
        },
      ],
    },
  ])
  expectCleanJson(state.encoderCalls[0])

  device.queue.submit([command])
  expect(state.submits).toEqual([
    {
      ids: [state.commandBufferIds[0]!],
      presentAfter: false,
    },
  ])
  expect(backendState.presentCalls).toHaveLength(0)
  expect(() => device.queue.submit([command])).toThrow(/submitted already/)
})

test('submit fuses presentation into host submit and retires each frame\'s surface views', () => {
  const { device, state, backendState } = setup()
  const canvas = {} as HTMLCanvasElement
  const context = device.canvasContext(canvas)
  context.configure({ device, format: 'bgra8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT })

  state.acquired = {
    textureId: 100,
    width: 64,
    height: 64,
    format: 'bgra8unorm',
  }
  const texture1 = context.getCurrentTexture()
  const view1 = texture1.createView()
  const view1Id = state.textureViewCreates[0]!.id

  // An upload command with no surface attachment does not present, and leaves
  // the acquired surface dirty for the real frame command.
  const uploadEncoder = device.createCommandEncoder()
  const upload = uploadEncoder.finish()
  device.queue.submit([upload])
  expect(state.submits[0]).toEqual({
    ids: [state.commandBufferIds[0]!],
    presentAfter: false,
  })
  expect(backendState.presentCalls).toHaveLength(0)

  // Drawing into the acquired back buffer presents in the same host submit
  // call, and retires the frame's surface view once presented.
  const frame1Encoder = device.createCommandEncoder()
  const frame1Pass = frame1Encoder.beginRenderPass({
    colorAttachments: [
      { view: view1, loadOp: 'clear', storeOp: 'store' },
    ],
  })
  frame1Pass.end()
  const frame1 = frame1Encoder.finish()
  device.queue.submit([frame1])
  expect(state.submits[1]).toEqual({
    ids: [state.commandBufferIds[1]!],
    presentAfter: true,
  })
  expect(backendState.presentCalls).toHaveLength(0)
  expect(state.destroyedTextureViews).toEqual([view1Id])

  // The next frame acquires the other back buffer; its view is retired when
  // that frame presents.
  state.acquired = {
    textureId: 101,
    width: 64,
    height: 64,
    format: 'bgra8unorm',
  }
  const texture2 = context.getCurrentTexture()
  expect(state.destroyedTextureViews).toEqual([view1Id])
  const view2 = texture2.createView()
  const view2Id = state.textureViewCreates[1]!.id
  const frame2Encoder = device.createCommandEncoder()
  const frame2Pass = frame2Encoder.beginRenderPass({
    colorAttachments: [
      { view: view2, loadOp: 'clear', storeOp: 'store' },
    ],
  })
  frame2Pass.end()
  const frame2 = frame2Encoder.finish()
  device.queue.submit([frame2])
  expect(state.submits[2]).toEqual({
    ids: [state.commandBufferIds[2]!],
    presentAfter: true,
  })
  expect(state.destroyedTextureViews).toEqual([view1Id, view2Id])
  expect(backendState.presentCalls).toHaveLength(0)

  // Without another getCurrentTexture() since the last present, drawing into the
  // old surface view does not present again.
  const frame3Encoder = device.createCommandEncoder()
  const frame3Pass = frame3Encoder.beginRenderPass({
    colorAttachments: [
      { view: view2, loadOp: 'clear', storeOp: 'store' },
    ],
  })
  frame3Pass.end()
  const frame3 = frame3Encoder.finish()
  device.queue.submit([frame3])
  expect(backendState.presentCalls).toHaveLength(0)
  expect(state.submits.map(call => call.presentAfter)).toEqual([false, true, true, false])

  // A host that cannot present surfaces as a validation error from the fused
  // submit call.
  state.acquired = {
    textureId: 102,
    width: 64,
    height: 64,
    format: 'bgra8unorm',
  }
  const view3 = context.getCurrentTexture().createView()
  const frame4Encoder = device.createCommandEncoder()
  const frame4Pass = frame4Encoder.beginRenderPass({
    colorAttachments: [
      { view: view3, loadOp: 'clear', storeOp: 'store' },
    ],
  })
  frame4Pass.end()
  const frame4 = frame4Encoder.finish()
  state.submitPresentError = 'nothing to present: acquire a surface texture first'
  expect(() => device.queue.submit([frame4])).toThrow(/nothing to present/)
})

test('pushErrorScope/popErrorScope map host errors to WebGPU error types', async () => {
  const { device, state } = setup()

  device.pushErrorScope('validation')
  expect(state.errorScopesPushed).toEqual(['validation'])
  const none = await device.popErrorScope()
  expect(none).toBeNull()

  const cases: [GPUErrorFilter, string, string][] = [
    ['validation', 'the descriptor is invalid', 'GPUValidationError'],
    ['out-of-memory', 'the allocation failed', 'GPUOutOfMemoryError'],
    ['internal', 'the device was lost', 'GPUInternalError'],
  ]
  for (const [filter, message, name] of cases) {
    state.nextError = message
    device.pushErrorScope(filter)
    const error = await device.popErrorScope()
    expect(error).not.toBeNull()
    expect(error!.name).toBe(name)
    expect(error!.message).toBe(message)
  }

  expect(() => device.pushErrorScope('bogus' as GPUErrorFilter)).toThrow(/filter/)
  await expect(device.popErrorScope()).rejects.toThrow(/no error scope/)
})

test('mid-frame surface resize mismatch skips encoding and presenting until retried at the new size', () => {
  const { device, state, backendState } = setup()
  const canvas = { width: 64, height: 64 } as HTMLCanvasElement
  const context = device.canvasContext(canvas)
  context.configure({ device, format: 'bgra8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT })

  // Surface resized to 80×64 mid-frame while the renderer's canvas/MSAA is still 64×64.
  state.acquired = {
    textureId: 200,
    width: 80,
    height: 64,
    format: 'bgra8unorm',
  }
  const texture = context.getCurrentTexture()
  const view = texture.createView()

  // A non-surface upload command still encodes and submits normally.
  const uploadEncoder = device.createCommandEncoder()
  const upload = uploadEncoder.finish()

  // The surface-touching render pass is skipped instead of reaching wgpu or presenting blank.
  const frameEncoder = device.createCommandEncoder()
  const pass = frameEncoder.beginRenderPass({
    colorAttachments: [
      { view, loadOp: 'clear', storeOp: 'store' },
    ],
  })
  pass.end()
  const frame = frameEncoder.finish()
  expect(state.commandBufferIds).toHaveLength(1)

  device.queue.submit([upload, frame])
  expect(state.submits).toEqual([
    {
      ids: [state.commandBufferIds[0]!],
      presentAfter: false,
    },
  ])
  expect(backendState.presentCalls).toHaveLength(0)
  const viewId = state.textureViewCreates[0]!.id
  expect(device.takeSurfaceSizeMismatch()).toBe(true)
  expect(device.takeSurfaceSizeMismatch()).toBe(false)
  expect(state.destroyedTextureViews).toEqual([viewId])

  // After PixiView resizes the canvas to 80×64, the retry acquires, encodes, submits and presents.
  canvas.width = 80
  canvas.height = 64
  const retryView = context.getCurrentTexture().createView()
  const retryViewId = state.textureViewCreates[1]!.id
  const retryEncoder = device.createCommandEncoder()
  const retryPass = retryEncoder.beginRenderPass({
    colorAttachments: [
      { view: retryView, loadOp: 'clear', storeOp: 'store' },
    ],
  })
  retryPass.end()
  const retryFrame = retryEncoder.finish()
  expect(state.commandBufferIds).toHaveLength(2)

  device.queue.submit([retryFrame])
  expect(state.submits).toEqual([
    {
      ids: [state.commandBufferIds[0]!],
      presentAfter: false,
    },
    {
      ids: [state.commandBufferIds[1]!],
      presentAfter: true,
    },
  ])
  expect(backendState.presentCalls).toHaveLength(0)
  expect(state.destroyedTextureViews).toEqual([viewId, retryViewId])
  expect(device.takeSurfaceSizeMismatch()).toBe(false)
})

test('alternating surface buffers keep their texture ids and retire views per texture on resize', () => {
  const { device, state } = setup()
  const canvas = { width: 64, height: 64 } as HTMLCanvasElement
  const context = device.canvasContext(canvas)
  context.configure({ device, format: 'bgra8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT })

  const drawFrame = (view: GPUTextureView) => {
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        { view, loadOp: 'clear', storeOp: 'store' },
      ],
    })
    pass.end()
    device.queue.submit([
      encoder.finish(),
    ])
  }

  // Frame 1 acquires buffer 100 and presents it; its view is retired on present.
  state.acquired = {
    textureId: 100,
    width: 64,
    height: 64,
    format: 'bgra8unorm',
  }
  const texture1 = context.getCurrentTexture()
  drawFrame(texture1.createView())
  expect(state.submits.map(call => call.presentAfter)).toEqual([true])
  expect(state.textureViewCreates.map(create => create.textureId)).toEqual([100])
  expect(state.destroyedTextureViews).toEqual([state.textureViewCreates[0]!.id])

  // Frame 2 acquires the other buffer 101; its view is retired when frame 2 presents.
  state.acquired = {
    textureId: 101,
    width: 64,
    height: 64,
    format: 'bgra8unorm',
  }
  const texture2 = context.getCurrentTexture()
  drawFrame(texture2.createView())
  expect(state.textureViewCreates.map(create => create.textureId)).toEqual([100, 101])
  expect(state.destroyedTextureViews).toEqual(state.textureViewCreates.map(create => create.id))

  // Frame 3 returns to buffer 100: the host reuses the id and the proxy creates
  // a fresh view for it, retiring that view when the frame presents.
  state.acquired = {
    textureId: 100,
    width: 64,
    height: 64,
    format: 'bgra8unorm',
  }
  const texture3 = context.getCurrentTexture()
  drawFrame(texture3.createView())
  expect(state.textureViewCreates.map(create => create.textureId)).toEqual([100, 101, 100])
  expect(state.destroyedTextureViews).toEqual(state.textureViewCreates.map(create => create.id))

  // An outstanding view of an old-target surface texture is retired when the
  // target resizes, before the new target's view is created.
  texture1.createView()
  const staleViewId = state.textureViewCreates[3]!.id
  state.acquired = {
    textureId: 200,
    width: 128,
    height: 96,
    format: 'bgra8unorm',
  }
  const texture4 = context.getCurrentTexture()
  expect(state.destroyedTextureViews).toEqual([
    state.textureViewCreates[0]!.id,
    state.textureViewCreates[1]!.id,
    state.textureViewCreates[2]!.id,
    staleViewId,
  ])
  drawFrame(texture4.createView())
  expect(state.textureViewCreates[4]!.textureId).toBe(200)
  expect(state.destroyedTextureViews).toEqual(state.textureViewCreates.map(create => create.id))
})

test('destroying a surface texture retires its tracked views', () => {
  const { device, state } = setup()
  const context = device.canvasContext({ width: 64, height: 64 } as HTMLCanvasElement)
  context.configure({ device, format: 'bgra8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT })
  state.acquired = {
    textureId: 100,
    width: 64,
    height: 64,
    format: 'bgra8unorm',
  }
  const texture = context.getCurrentTexture()
  texture.createView()
  const viewId = state.textureViewCreates[0]!.id
  texture.destroy()
  expect(state.destroyedTextureViews).toEqual([viewId])
  expect(state.destroyedTextures).toEqual([100])
  // A second destroy is a no-op.
  texture.destroy()
  expect(state.destroyedTextureViews).toEqual([viewId])
  expect(state.destroyedTextures).toEqual([100])
})

test('garbage-collected non-destroyable resources flush to their host destroy calls on queue.submit', () => {
  const registry = fakeFinalizationRegistry()
  const { device, state } = setup(registry.factory)
  const resources = createReclaimables(device)
  const wrappers = [
    resources.view,
    resources.sampler,
    resources.shader,
    resources.bindGroupLayout,
    resources.pipelineLayout,
    resources.bindGroup,
    resources.renderPipeline,
    resources.computePipeline,
    resources.renderBundle,
  ]
  const expectedIds = [
    state.textureViewCreates[0]!.id,
    state.samplerDescs[0]!.id,
    state.shaderModules[0]!.id,
    state.bindGroupLayoutDescs[0]!.id,
    state.pipelineLayoutDescs[0]!.id,
    state.bindGroupDescs[0]!.id,
    state.renderPipelineDescs[0]!.id,
    state.computePipelineIds[0]!,
    state.renderBundleIds[0]!,
  ]
  const expectedKinds = [
    ReclaimKind.TextureView,
    ReclaimKind.Sampler,
    ReclaimKind.ShaderModule,
    ReclaimKind.BindGroupLayout,
    ReclaimKind.PipelineLayout,
    ReclaimKind.BindGroup,
    ReclaimKind.RenderPipeline,
    ReclaimKind.ComputePipeline,
    ReclaimKind.RenderBundle,
  ]
  expect(registry.registrations.size).toBe(wrappers.length)
  expect(registry.registrations.has(resources.texture)).toBe(false)
  wrappers.forEach((wrapper, index) => {
    expect(registry.registrations.get(wrapper)?.held).toEqual({
      kind: expectedKinds[index]!,
      id: expectedIds[index]!,
    })
  })

  for (const wrapper of wrappers)
    registry.collect(wrapper)
  // GC callbacks only queue: nothing reaches the host until a frame boundary.
  expect(state.destroyedTextureViews).toEqual([])
  expect(state.destroyedSamplers).toEqual([])
  expect(state.destroyedShaderModules).toEqual([])
  expect(state.destroyedBindGroupLayouts).toEqual([])
  expect(state.destroyedPipelineLayouts).toEqual([])
  expect(state.destroyedBindGroups).toEqual([])
  expect(state.destroyedRenderPipelines).toEqual([])
  expect(state.destroyedComputePipelines).toEqual([])
  expect(state.destroyedRenderBundles).toEqual([])

  device.queue.submit([])

  expect(state.destroyedTextureViews).toEqual([expectedIds[0]!])
  expect(state.destroyedSamplers).toEqual([expectedIds[1]!])
  expect(state.destroyedShaderModules).toEqual([expectedIds[2]!])
  expect(state.destroyedBindGroupLayouts).toEqual([expectedIds[3]!])
  expect(state.destroyedPipelineLayouts).toEqual([expectedIds[4]!])
  expect(state.destroyedBindGroups).toEqual([expectedIds[5]!])
  expect(state.destroyedRenderPipelines).toEqual([expectedIds[6]!])
  expect(state.destroyedComputePipelines).toEqual([expectedIds[7]!])
  expect(state.destroyedRenderBundles).toEqual([expectedIds[8]!])
})

test('explicit destroy unregisters reclaimable resources and is idempotent', () => {
  const registry = fakeFinalizationRegistry()
  const { device, state } = setup(registry.factory)
  const resources = createReclaimables(device)
  const cases = [
    { wrapper: resources.sampler, destroyed: state.destroyedSamplers },
    { wrapper: resources.shader, destroyed: state.destroyedShaderModules },
    { wrapper: resources.bindGroupLayout, destroyed: state.destroyedBindGroupLayouts },
    { wrapper: resources.pipelineLayout, destroyed: state.destroyedPipelineLayouts },
    { wrapper: resources.bindGroup, destroyed: state.destroyedBindGroups },
    { wrapper: resources.renderPipeline, destroyed: state.destroyedRenderPipelines },
    { wrapper: resources.computePipeline, destroyed: state.destroyedComputePipelines },
    { wrapper: resources.renderBundle, destroyed: state.destroyedRenderBundles },
  ]
  for (const { wrapper, destroyed } of cases) {
    const registration = registry.registrations.get(wrapper)
    expect(registration).toBeDefined()
    const id = registration!.held.id
    const handle = destroyable(wrapper)
    handle.destroy()
    expect(destroyed).toEqual([id])
    expect(registry.registrations.has(wrapper)).toBe(false)
    // A second destroy is a no-op: the host is not told twice.
    handle.destroy()
    expect(destroyed).toEqual([id])
  }
  // The view has no explicit destroy and stays registered for the finalizer.
  expect(registry.registrations.has(resources.view)).toBe(true)
  device.queue.submit([])
  for (const { destroyed } of cases)
    expect(destroyed).toHaveLength(1)
})

test('surface texture views are retired per frame and never registered in the finalizer', () => {
  const registry = fakeFinalizationRegistry()
  const { device, state } = setup(registry.factory)
  const context = device.canvasContext({ width: 64, height: 64 } as HTMLCanvasElement)
  context.configure({ device, format: 'bgra8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT })
  state.acquired = {
    textureId: 100,
    width: 64,
    height: 64,
    format: 'bgra8unorm',
  }
  const surfaceTexture = context.getCurrentTexture()
  const surfaceView = surfaceTexture.createView()
  expect(registry.registrations.size).toBe(0)
  expect(registry.registrations.has(surfaceView)).toBe(false)

  const encoder = device.createCommandEncoder()
  const pass = encoder.beginRenderPass({
    colorAttachments: [
      { view: surfaceView, loadOp: 'clear', storeOp: 'store' },
    ],
  })
  pass.end()
  device.queue.submit([
    encoder.finish(),
  ])
  const surfaceViewId = state.textureViewCreates[0]!.id
  expect(state.destroyedTextureViews).toEqual([surfaceViewId])

  // A view of an ordinary texture is reclaimed through the finalizer.
  const texture = device.createTexture({
    size: { width: 4, height: 4 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING,
  })
  const view = texture.createView()
  const viewId = state.textureViewCreates[1]!.id
  expect(registry.registrations.size).toBe(1)
  expect(registry.registrations.get(view)?.held).toEqual({ kind: ReclaimKind.TextureView, id: viewId })
  registry.collect(view)
  expect(state.destroyedTextureViews).toEqual([surfaceViewId])
  device.queue.submit([])
  expect(state.destroyedTextureViews).toEqual([surfaceViewId, viewId])
})

test('device.destroy clears pending reclaims without calling host destroy methods', () => {
  const registry = fakeFinalizationRegistry()
  const { device, state } = setup(registry.factory)
  const sampler = device.createSampler()
  const shader = device.createShaderModule({ code: '' })
  const texture = device.createTexture({
    size: { width: 4, height: 4 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING,
  })
  const view = texture.createView()
  const bindGroupLayout = device.createBindGroupLayout({ entries: [] })
  registry.collect(sampler)
  registry.collect(shader)
  registry.collect(view)

  device.destroy()
  // The device is destroyed before the next submit: the queue is dropped, not dispatched.
  expect(state.destroyedSamplers).toEqual([])
  expect(state.destroyedShaderModules).toEqual([])
  expect(state.destroyedTextureViews).toEqual([])
  // A finalization callback that fires after destroy is ignored and does not throw.
  registry.collect(bindGroupLayout)
  device.queue.submit([])
  expect(state.destroyedBindGroupLayouts).toEqual([])
})

test('flushing drops pending reclaims without calling the host when it is not current', () => {
  const registry = fakeFinalizationRegistry()
  const { device, host, state } = setup(registry.factory)
  const sampler = device.createSampler()
  registry.collect(sampler)
  ;(host as { isCurrent: boolean }).isCurrent = false
  device.queue.submit([])
  expect(state.destroyedSamplers).toEqual([])
})

test('resource creation flushes the reclaim queue once it reaches the threshold', () => {
  const registry = fakeFinalizationRegistry()
  const { device, state } = setup(registry.factory)
  const samplers = Array.from({ length: RECLAIM_FLUSH_THRESHOLD }, () => device.createSampler())
  const queuedIds = state.samplerDescs.map(desc => desc.id)
  for (const sampler of samplers)
    registry.collect(sampler)
  expect(state.destroyedSamplers).toEqual([])

  device.createSampler()
  expect(state.destroyedSamplers).toEqual(queuedIds)
  expect(state.destroyedSamplers).not.toContain(state.samplerDescs[RECLAIM_FLUSH_THRESHOLD]!.id)
})

test('reclamation degrades to a no-op without FinalizationRegistry', () => {
  const { device, state } = setup(null)
  const resources = createReclaimables(device)
  const samplerId = state.samplerDescs[0]!.id
  const sampler = destroyable(resources.sampler)
  sampler.destroy()
  sampler.destroy()
  expect(state.destroyedSamplers).toEqual([samplerId])
  device.queue.submit([])
  expect(state.destroyedTextureViews).toEqual([])
  expect(state.destroyedBindGroups).toEqual([])
})

test('binary command encoder writes render, compute and copy ops to the version 1 wire stream', () => {
  const { device, state } = setupBinary()
  const colorTexture = device.createTexture({
    size: { width: 640, height: 480 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  })
  const resolveTexture = device.createTexture({
    size: { width: 640, height: 480 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  })
  const depthTexture = device.createTexture({
    size: { width: 640, height: 480 },
    format: 'depth24plus-stencil8',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  })
  const sourceTexture = device.createTexture({
    size: { width: 16, height: 16 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
  })
  const destinationTexture = device.createTexture({
    size: { width: 16, height: 16 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
  })
  const colorView = colorTexture.createView()
  const resolveView = resolveTexture.createView()
  const depthView = depthTexture.createView()
  const [colorViewId, resolveViewId, depthViewId] = state.textureViewCreates.map(view => view.id) as [number, number, number]
  const sourceTextureId = state.textureDescs[3]!.id
  const destinationTextureId = state.textureDescs[4]!.id

  const vertexBuffer = device.createBuffer({ size: 256, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.INDEX })
  const indexBuffer = device.createBuffer({ size: 128, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.INDEX })
  const indirectBuffer = device.createBuffer({ size: 64, usage: GPUBufferUsage.INDIRECT })
  const [vertexBufferId, indexBufferId, indirectBufferId] = state.bufferCreates.map(buffer => buffer.id) as [number, number, number]

  const shader = device.createShaderModule({ code: '@vertex fn vs() -> @builtin(position) vec4f { return vec4f(0); }' })
  const renderPipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: shader, entryPoint: 'vs' },
  })
  const computePipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module: shader, entryPoint: 'cs' },
  })
  const renderPipelineId = state.renderPipelineDescs[0]!.id
  const computePipelineId = state.computePipelineIds[0]!
  const bindGroupLayout = device.createBindGroupLayout({ entries: [] })
  const renderBindGroup = device.createBindGroup({ layout: bindGroupLayout, entries: [] })
  const computeBindGroup = device.createBindGroup({ layout: bindGroupLayout, entries: [] })
  const renderBindGroupId = state.bindGroupDescs[0]!.id
  const computeBindGroupId = state.bindGroupDescs[1]!.id

  const bundleOne = device.createRenderBundleEncoder({
    colorFormats: ['rgba8unorm'],
  })
  bundleOne.draw(3)
  const bundle1 = bundleOne.finish()
  const bundleTwo = device.createRenderBundleEncoder({
    colorFormats: ['rgba8unorm'],
  })
  bundleTwo.draw(6)
  const bundle2 = bundleTwo.finish()
  const [bundle1Id, bundle2Id] = state.renderBundleIds as [number, number]

  const encoder = device.createCommandEncoder({ label: 'binary frame' })
  const pass = encoder.beginRenderPass({
    label: 'main pass',
    colorAttachments: [
      {
        view: colorView,
        resolveTarget: resolveView,
        depthSlice: 1,
        clearValue: [0.25, 0.5, 0.75],
        loadOp: 'clear',
        storeOp: 'store',
      },
      {
        view: colorView,
        loadOp: 'load',
        storeOp: 'discard',
      },
      null,
    ],
    depthStencilAttachment: {
      view: depthView,
      depthLoadOp: 'clear',
      depthStoreOp: 'store',
      depthClearValue: 0.75,
      depthReadOnly: true,
      stencilLoadOp: 'clear',
      stencilStoreOp: 'discard',
      stencilClearValue: 3,
      stencilReadOnly: false,
    },
  })
  pass.setPipeline(renderPipeline)
  pass.setBindGroup(0, renderBindGroup, [16, 32])
  pass.setBindGroup(1, renderBindGroup, new Uint32Array([8]))
  pass.setBindGroup(2, renderBindGroup, new Set([4]))
  pass.setBindGroup(3, renderBindGroup)
  pass.setVertexBuffer(0, vertexBuffer, 8, 64)
  pass.setVertexBuffer(1, vertexBuffer)
  pass.setIndexBuffer(indexBuffer, 'uint16', 4, 12)
  pass.setIndexBuffer(indexBuffer, 'uint32', 8)
  pass.setViewport(1.5, 2.5, 640, 480, 0, 1)
  pass.setScissorRect(4, 5, 100, 200)
  pass.setStencilReference(7)
  pass.setBlendConstant([0.5, 0.25, 0.125])
  pass.setBlendConstant({ r: 0.1, g: 0.2, b: 0.3, a: 0.4 })
  pass.draw(3, 2, 1, 4)
  pass.drawIndexed(6, 2, 1, -3, 4)
  pass.drawIndirect(indirectBuffer, 16)
  pass.drawIndexedIndirect(indirectBuffer, 32)
  pass.executeBundles([bundle1, bundle2])
  pass.end()

  const secondPass = encoder.beginRenderPass({
    colorAttachments: [
      { view: colorView, loadOp: 'clear', storeOp: 'store' },
    ],
    depthStencilAttachment: {
      view: depthView,
      depthLoadOp: 'load',
      depthStoreOp: 'discard',
      depthReadOnly: false,
      stencilLoadOp: 'load',
      stencilStoreOp: 'store',
      stencilReadOnly: true,
    },
  })
  secondPass.end()

  const computePass = encoder.beginComputePass({ label: 'compute' })
  computePass.setPipeline(computePipeline)
  computePass.setBindGroup(0, computeBindGroup, [4, 8])
  computePass.setBindGroup(1, computeBindGroup)
  computePass.dispatchWorkgroups(4, 2)
  computePass.dispatchWorkgroups(2, 3, 5)
  computePass.dispatchWorkgroupsIndirect(indirectBuffer, 8)
  computePass.end()

  encoder.copyBufferToBuffer(vertexBuffer, 16, indexBuffer, 32, 64)
  encoder.copyBufferToTexture(
    {
      buffer: vertexBuffer,
      offset: 12,
      bytesPerRow: 256,
      rowsPerImage: 2,
    },
    {
      texture: destinationTexture,
      mipLevel: 1,
      origin: { x: 1, y: 2, z: 3 },
      aspect: 'all',
    },
    { width: 16, height: 8, depthOrArrayLayers: 2 },
  )
  encoder.copyTextureToBuffer(
    {
      texture: sourceTexture,
      mipLevel: 2,
      origin: [4, 5],
      aspect: 'depth-only',
    },
    {
      buffer: indexBuffer,
      offset: 64,
      bytesPerRow: 128,
      rowsPerImage: 4,
    },
    [8, 4],
  )
  encoder.copyTextureToTexture(
    {
      texture: sourceTexture,
      mipLevel: 0,
      origin: [1, 2, 3],
      aspect: 'stencil-only',
    },
    {
      texture: destinationTexture,
      mipLevel: 3,
      origin: [4, 5, 6],
      aspect: 'all',
    },
    16 as unknown as GPUExtent3D,
  )
  const command = encoder.finish({ label: 'binary command' })
  expect(command.label).toBe('binary command')
  expect(state.encoderCalls).toHaveLength(0)
  expect(state.encoderBinaryCalls).toHaveLength(1)
  expect(state.finishBundleCalls).toHaveLength(0)
  expect(state.bundleBinaryCalls).toHaveLength(2)
  const bytes = state.encoderBinaryCalls[0]!
  expect(bytes instanceof Uint8Array).toBe(true)
  expect(bytes[0]).toBe(1)

  const r = new BinaryReader(bytes)
  expect(r.u8()).toBe(1)

  // First render pass: depth-stencil + clear/load/discard color variants.
  r.expectU8(0x01)
  expect(r.u8()).toBe(1) // depth-stencil attachment present
  expect(r.u8()).toBe(3) // color attachment count
  // Attachment 0: clear/store, resolve target, depthSlice, RGBA clear value (alpha defaulted).
  expect(r.u8()).toBe(1)
  expect(r.u32()).toBe(colorViewId)
  expect(r.u32()).toBe(resolveViewId)
  expect(r.u8()).toBe(1)
  expect(r.u32()).toBe(1)
  expect(r.u8()).toBe(0) // loadOp clear
  expect(r.u8()).toBe(0) // storeOp store
  expect([
    r.f64(),
    r.f64(),
    r.f64(),
    r.f64(),
  ]).toEqual([0.25, 0.5, 0.75, 1])
  // Attachment 1: load/discard without resolve, depthSlice or clear value bytes.
  expect(r.u8()).toBe(1)
  expect(r.u32()).toBe(colorViewId)
  expect(r.u32()).toBe(0)
  expect(r.u8()).toBe(0)
  expect(r.u8()).toBe(1) // loadOp load
  expect(r.u8()).toBe(1) // storeOp discard
  // Attachment 2: null.
  expect(r.u8()).toBe(0)
  // Depth-stencil: view, flags (clear/store/readOnly + stencil clear/discard), clear values.
  expect(r.u32()).toBe(depthViewId)
  expect(r.u8()).toBe(0xB5)
  expect(r.u8()).toBe(0x01)
  expect(r.f32()).toBe(0.75)
  expect(r.u32()).toBe(3)
  r.expectU8(0x10)
  expect(r.u32()).toBe(renderPipelineId)
  r.expectU8(0x11)
  expect(r.u32()).toBe(0)
  expect(r.u32()).toBe(renderBindGroupId)
  expect(r.u16()).toBe(2)
  expect([
    r.u32(),
    r.u32(),
  ]).toEqual([16, 32])
  r.expectU8(0x11)
  expect(r.u32()).toBe(1)
  expect(r.u32()).toBe(renderBindGroupId)
  expect(r.u16()).toBe(1)
  expect(r.u32()).toBe(8)
  r.expectU8(0x11)
  expect(r.u32()).toBe(2)
  expect(r.u32()).toBe(renderBindGroupId)
  expect(r.u16()).toBe(1)
  expect(r.u32()).toBe(4)
  r.expectU8(0x11)
  expect(r.u32()).toBe(3)
  expect(r.u32()).toBe(renderBindGroupId)
  expect(r.u16()).toBe(0)
  r.expectU8(0x12)
  expect(r.u32()).toBe(0)
  expect(r.u32()).toBe(vertexBufferId)
  expect(r.f64()).toBe(8)
  expect(r.u8()).toBe(1)
  expect(r.f64()).toBe(64)
  r.expectU8(0x12)
  expect(r.u32()).toBe(1)
  expect(r.u32()).toBe(vertexBufferId)
  expect(r.f64()).toBe(0)
  expect(r.u8()).toBe(0)
  r.expectU8(0x13)
  expect(r.u32()).toBe(indexBufferId)
  expect(r.u8()).toBe(0) // uint16
  expect(r.f64()).toBe(4)
  expect(r.u8()).toBe(1)
  expect(r.f64()).toBe(12)
  r.expectU8(0x13)
  expect(r.u32()).toBe(indexBufferId)
  expect(r.u8()).toBe(1) // uint32
  expect(r.f64()).toBe(8)
  expect(r.u8()).toBe(0)
  r.expectU8(0x18)
  expect([
    r.f32(),
    r.f32(),
    r.f32(),
    r.f32(),
    r.f32(),
    r.f32(),
  ]).toEqual([1.5, 2.5, 640, 480, 0, 1])
  r.expectU8(0x19)
  expect([
    r.u32(),
    r.u32(),
    r.u32(),
    r.u32(),
  ]).toEqual([4, 5, 100, 200])
  r.expectU8(0x1B)
  expect(r.u32()).toBe(7)
  r.expectU8(0x1A)
  expect([
    r.f64(),
    r.f64(),
    r.f64(),
    r.f64(),
  ]).toEqual([0.5, 0.25, 0.125, 1])
  r.expectU8(0x1A)
  expect([
    r.f64(),
    r.f64(),
    r.f64(),
    r.f64(),
  ]).toEqual([0.1, 0.2, 0.3, 0.4])
  r.expectU8(0x14)
  expect([
    r.u32(),
    r.u32(),
    r.u32(),
    r.u32(),
  ]).toEqual([3, 2, 1, 4])
  r.expectU8(0x15)
  expect([
    r.u32(),
    r.u32(),
    r.u32(),
  ]).toEqual([6, 2, 1])
  expect(r.i32()).toBe(-3)
  expect(r.u32()).toBe(4)
  r.expectU8(0x16)
  expect(r.u32()).toBe(indirectBufferId)
  expect(r.f64()).toBe(16)
  r.expectU8(0x17)
  expect(r.u32()).toBe(indirectBufferId)
  expect(r.f64()).toBe(32)
  r.expectU8(0x1C)
  expect(r.u32()).toBe(2)
  expect([
    r.u32(),
    r.u32(),
  ]).toEqual([bundle1Id, bundle2Id])
  r.expectU8(0xFF)

  // Second render pass: default clear value (zeros), depth load/discard, stencil load/store, stencilReadOnly.
  r.expectU8(0x01)
  expect(r.u8()).toBe(1)
  expect(r.u8()).toBe(1)
  expect(r.u8()).toBe(1)
  expect(r.u32()).toBe(colorViewId)
  expect(r.u32()).toBe(0)
  expect(r.u8()).toBe(0)
  expect(r.u8()).toBe(0)
  expect(r.u8()).toBe(0)
  expect([
    r.f64(),
    r.f64(),
    r.f64(),
    r.f64(),
  ]).toEqual([0, 0, 0, 0])
  expect(r.u32()).toBe(depthViewId)
  expect(r.u8()).toBe(0xEF)
  expect(r.u8()).toBe(0x02)
  r.expectU8(0xFF)

  // Compute pass.
  r.expectU8(0x02)
  r.expectU8(0x20)
  expect(r.u32()).toBe(computePipelineId)
  r.expectU8(0x21)
  expect(r.u32()).toBe(0)
  expect(r.u32()).toBe(computeBindGroupId)
  expect(r.u16()).toBe(2)
  expect([
    r.u32(),
    r.u32(),
  ]).toEqual([4, 8])
  r.expectU8(0x21)
  expect(r.u32()).toBe(1)
  expect(r.u32()).toBe(computeBindGroupId)
  expect(r.u16()).toBe(0)
  r.expectU8(0x22)
  expect([
    r.u32(),
    r.u32(),
    r.u32(),
  ]).toEqual([4, 2, 1])
  r.expectU8(0x22)
  expect([
    r.u32(),
    r.u32(),
    r.u32(),
  ]).toEqual([2, 3, 5])
  r.expectU8(0x23)
  expect(r.u32()).toBe(indirectBufferId)
  expect(r.f64()).toBe(8)
  r.expectU8(0xFF)

  // Copy ops.
  r.expectU8(0x03)
  expect(r.u32()).toBe(vertexBufferId)
  expect(r.f64()).toBe(16)
  expect(r.u32()).toBe(indexBufferId)
  expect(r.f64()).toBe(32)
  expect(r.f64()).toBe(64)

  r.expectU8(0x04)
  expect(r.u32()).toBe(vertexBufferId)
  expect(r.f64()).toBe(12)
  expect(r.optionalU32()).toBe(256)
  expect(r.optionalU32()).toBe(2)
  expect(readCopyTexture(r)).toEqual({
    texture: destinationTextureId,
    mipLevel: 1,
    origin: [1, 2, 3],
    aspect: 0,
  })
  expect(readExtent(r)).toEqual([16, 8, 2])

  r.expectU8(0x05)
  expect(readCopyTexture(r)).toEqual({
    texture: sourceTextureId,
    mipLevel: 2,
    origin: [4, 5, 0],
    aspect: 2,
  })
  expect(readCopyBuffer(r)).toEqual({
    buffer: indexBufferId,
    offset: 64,
    bytesPerRow: 128,
    rowsPerImage: 4,
  })
  expect(readExtent(r)).toEqual([8, 4, 1])

  r.expectU8(0x06)
  expect(readCopyTexture(r)).toEqual({
    texture: sourceTextureId,
    mipLevel: 0,
    origin: [1, 2, 3],
    aspect: 1,
  })
  expect(readCopyTexture(r)).toEqual({
    texture: destinationTextureId,
    mipLevel: 3,
    origin: [4, 5, 6],
    aspect: 0,
  })
  expect(readExtent(r)).toEqual([16, 1, 1])
  expect(r.done).toBe(true)
})

test('binary path detects surface render pass views and surface copy destinations for presentation', () => {
  const { device, state, backendState } = setupBinary()
  const canvas = { width: 64, height: 64 } as HTMLCanvasElement
  const context = device.canvasContext(canvas)
  context.configure({ device, format: 'bgra8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT })
  const buffer = device.createBuffer({ size: 64 * 64 * 4, usage: GPUBufferUsage.COPY_SRC })
  const texture = device.createTexture({
    size: { width: 64, height: 64 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
  })

  // A render pass into a surface view presents without scanning legacy JSON ops.
  state.acquired = {
    textureId: 300,
    width: 64,
    height: 64,
    format: 'bgra8unorm',
  }
  const view = context.getCurrentTexture().createView()
  const viewId = state.textureViewCreates[0]!.id
  const encoder1 = device.createCommandEncoder()
  const pass = encoder1.beginRenderPass({
    colorAttachments: [
      { view, loadOp: 'clear', storeOp: 'store' },
    ],
  })
  pass.end()
  const frame1 = encoder1.finish()
  device.queue.submit([frame1])
  expect(state.encoderCalls).toHaveLength(0)
  expect(state.encoderBinaryCalls).toHaveLength(1)
  expect(state.submits[0]).toEqual({
    ids: [state.commandBufferIds[0]!],
    presentAfter: true,
  })
  expect(state.destroyedTextureViews).toEqual([viewId])
  expect(backendState.presentCalls).toHaveLength(0)

  // copyBufferToTexture into the acquired surface texture presents.
  state.acquired = {
    textureId: 301,
    width: 64,
    height: 64,
    format: 'bgra8unorm',
  }
  const surface2 = context.getCurrentTexture()
  const encoder2 = device.createCommandEncoder()
  encoder2.copyBufferToTexture(
    { buffer, bytesPerRow: 256, rowsPerImage: 64 },
    { texture: surface2 },
    { width: 64, height: 64 },
  )
  const frame2 = encoder2.finish()
  device.queue.submit([frame2])
  expect(state.submits[1]).toEqual({
    ids: [state.commandBufferIds[1]!],
    presentAfter: true,
  })

  // copyTextureToTexture into the acquired surface texture presents.
  state.acquired = {
    textureId: 302,
    width: 64,
    height: 64,
    format: 'bgra8unorm',
  }
  const surface3 = context.getCurrentTexture()
  const encoder3 = device.createCommandEncoder()
  encoder3.copyTextureToTexture(
    { texture },
    { texture: surface3 },
    { width: 64, height: 64 },
  )
  const frame3 = encoder3.finish()
  device.queue.submit([frame3])
  expect(state.submits[2]).toEqual({
    ids: [state.commandBufferIds[2]!],
    presentAfter: true,
  })

  // A copy into an ordinary texture does not present even with an acquired surface.
  state.acquired = {
    textureId: 303,
    width: 64,
    height: 64,
    format: 'bgra8unorm',
  }
  context.getCurrentTexture()
  const encoder4 = device.createCommandEncoder()
  encoder4.copyTextureToTexture({ texture }, { texture }, { width: 4, height: 4 })
  const frame4 = encoder4.finish()
  device.queue.submit([frame4])
  expect(state.submits[3]).toEqual({
    ids: [state.commandBufferIds[3]!],
    presentAfter: false,
  })

  expect(state.encoderBinaryCalls).toHaveLength(4)
  expect(state.encoderCalls).toHaveLength(0)
  expect(backendState.presentCalls).toHaveLength(0)
})

test('binary render bundle encoder ships descriptor JSON plus versioned pass stream', () => {
  const { device, state } = setupBinary()
  const layout = device.createBindGroupLayout({ entries: [] })
  const bindGroup = device.createBindGroup({ layout, entries: [] })
  const bindGroupId = state.bindGroupDescs[0]!.id
  const shader = device.createShaderModule({ code: '' })
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: shader },
  })
  const pipelineId = state.renderPipelineDescs[0]!.id

  const encoder = device.createRenderBundleEncoder({
    label: 'scene bundle',
    colorFormats: ['bgra8unorm', null],
    depthStencilFormat: 'depth24plus-stencil8',
    sampleCount: 4,
    depthReadOnly: true,
    stencilReadOnly: true,
  })
  encoder.setPipeline(pipeline)
  encoder.setBindGroup(0, bindGroup, [16])
  encoder.draw(6, 2, 3, 4)
  const bundle = encoder.finish({ label: 'bundle label' })
  expect(bundle.label).toBe('bundle label')
  expect(state.finishBundleCalls).toHaveLength(0)
  expect(state.bundleBinaryCalls).toHaveLength(1)
  const call = state.bundleBinaryCalls[0]!
  const expectedDescriptor = {
    label: 'scene bundle',
    colorFormats: ['bgra8unorm', null],
    depthStencilFormat: 'depth24plus-stencil8',
    sampleCount: 4,
    depthReadOnly: true,
    stencilReadOnly: true,
  }
  expect(call.descriptor).toEqual(expectedDescriptor)
  expect(call.descJson).toBe(JSON.stringify(expectedDescriptor))
  expect(call.bytes instanceof Uint8Array).toBe(true)
  const r = new BinaryReader(call.bytes)
  expect(r.u8()).toBe(1)
  r.expectU8(0x10)
  expect(r.u32()).toBe(pipelineId)
  r.expectU8(0x11)
  expect(r.u32()).toBe(0)
  expect(r.u32()).toBe(bindGroupId)
  expect(r.u16()).toBe(1)
  expect(r.u32()).toBe(16)
  r.expectU8(0x14)
  expect([
    r.u32(),
    r.u32(),
    r.u32(),
    r.u32(),
  ]).toEqual([6, 2, 3, 4])
  r.expectU8(0xFF)
  expect(r.done).toBe(true)
})

test('BinaryCommandWriter grows beyond 4096 bytes preserving little-endian data and resets to the version byte', () => {
  const writer = new BinaryCommandWriter()
  expect(writer.size).toBe(1)
  expect([
    ...writer.bytes(),
  ]).toEqual([1])
  writer.u32(0x1122_3344)
  for (let i = 0; i < 1100; i++)
    writer.u32(0xA000_0000 + i)
  expect(writer.size).toBe(1 + 4 + 1100 * 4)
  expect(writer.size > 4096).toBe(true)
  const bytes = writer.bytes()
  expect(bytes.length).toBe(writer.size)
  expect([
    ...bytes.subarray(0, 5),
  ]).toEqual([1, 0x44, 0x33, 0x22, 0x11])
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  expect(view.getUint32(5, true)).toBe(0xA000_0000)
  expect(view.getUint32(5 + 1099 * 4, true)).toBe(0xA000_0000 + 1099)
  expect(view.getUint32(5 + 1099 * 4, false)).not.toBe(0xA000_0000 + 1099)
  writer.reset()
  expect(writer.size).toBe(1)
  expect([
    ...writer.bytes(),
  ]).toEqual([1])
  writer.u16(0xBEEF).u8(0x7F)
  expect(writer.size).toBe(4)
  expect([
    ...writer.bytes(),
  ]).toEqual([1, 0xEF, 0xBE, 0x7F])
})

test('binary encoder sends streams larger than 4096 bytes after writer growth', () => {
  const { device, state } = setupBinary()
  const texture = device.createTexture({
    size: { width: 16, height: 16 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  })
  const view = texture.createView()
  const viewId = state.textureViewCreates[0]!.id
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginRenderPass({
    colorAttachments: [
      { view, loadOp: 'clear', storeOp: 'store' },
    ],
  })
  for (let i = 0; i < 400; i++)
    pass.draw(i + 1, 2, 3, 4)
  pass.end()
  encoder.finish()
  expect(state.encoderBinaryCalls).toHaveLength(1)
  const bytes = state.encoderBinaryCalls[0]!
  expect(bytes.length > 4096).toBe(true)
  const r = new BinaryReader(bytes)
  expect(r.u8()).toBe(1)
  r.expectU8(0x01)
  expect(r.u8()).toBe(0)
  expect(r.u8()).toBe(1)
  expect(r.u8()).toBe(1)
  expect(r.u32()).toBe(viewId)
  expect(r.u32()).toBe(0)
  expect(r.u8()).toBe(0)
  expect(r.u8()).toBe(0)
  expect(r.u8()).toBe(0)
  expect([
    r.f64(),
    r.f64(),
    r.f64(),
    r.f64(),
  ]).toEqual([0, 0, 0, 0])
  for (let i = 0; i < 400; i++) {
    r.expectU8(0x14)
    expect([
      r.u32(),
      r.u32(),
      r.u32(),
      r.u32(),
    ]).toEqual([i + 1, 2, 3, 4])
  }
  r.expectU8(0xFF)
  expect(r.done).toBe(true)
})

test('command encoders reuse the device writer pool and return writers on resize skips', () => {
  const { device, state } = setupBinary()
  const seeded = device.acquireCommandWriter()
  device.releaseCommandWriter(seeded)

  const encoder1 = device.createCommandEncoder()
  const pass1 = encoder1.beginRenderPass({ colorAttachments: [] })
  pass1.end()
  encoder1.finish()
  const reused1 = device.acquireCommandWriter()
  expect(reused1).toBe(seeded)
  expect(reused1.size).toBe(1)
  device.releaseCommandWriter(reused1)

  const encoder2 = device.createCommandEncoder()
  encoder2.finish()
  const reused2 = device.acquireCommandWriter()
  expect(reused2).toBe(seeded)
  device.releaseCommandWriter(reused2)

  const canvas = { width: 64, height: 64 } as HTMLCanvasElement
  const context = device.canvasContext(canvas)
  context.configure({ device, format: 'bgra8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT })
  state.acquired = {
    textureId: 200,
    width: 80,
    height: 64,
    format: 'bgra8unorm',
  }
  const view = context.getCurrentTexture().createView()
  const binaryCallsBeforeSkip = state.encoderBinaryCalls.length
  const skippedEncoder = device.createCommandEncoder()
  const pass2 = skippedEncoder.beginRenderPass({
    colorAttachments: [
      { view, loadOp: 'clear', storeOp: 'store' },
    ],
  })
  pass2.end()
  const skipped = skippedEncoder.finish() as unknown as { id: number, skippedOnResize: boolean }
  expect(skipped.id).toBe(0)
  expect(skipped.skippedOnResize).toBe(true)
  expect(state.encoderBinaryCalls.length).toBe(binaryCallsBeforeSkip)
  const reusedAfterSkip = device.acquireCommandWriter()
  expect(reusedAfterSkip).toBe(seeded)
  expect(reusedAfterSkip.size).toBe(1)
  device.releaseCommandWriter(reusedAfterSkip)

  device.takeSurfaceSizeMismatch()
  canvas.width = 80
  canvas.height = 64
  const retryView = context.getCurrentTexture().createView()
  const retryEncoder = device.createCommandEncoder()
  const retryPass = retryEncoder.beginRenderPass({
    colorAttachments: [
      { view: retryView, loadOp: 'clear', storeOp: 'store' },
    ],
  })
  retryPass.end()
  retryEncoder.finish()
  expect(state.encoderBinaryCalls.length).toBe(binaryCallsBeforeSkip + 1)
  const reusedAfterRetry = device.acquireCommandWriter()
  expect(reusedAfterRetry).toBe(seeded)
  device.releaseCommandWriter(reusedAfterRetry)
})

test('binary path skips surface-touching frame on resize mismatch, then encodes after retry at new size', () => {
  const { device, state, backendState } = setupBinary()
  const canvas = { width: 64, height: 64 } as HTMLCanvasElement
  const context = device.canvasContext(canvas)
  context.configure({ device, format: 'bgra8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT })

  state.acquired = {
    textureId: 200,
    width: 80,
    height: 64,
    format: 'bgra8unorm',
  }
  const view = context.getCurrentTexture().createView()

  const uploadEncoder = device.createCommandEncoder()
  const upload = uploadEncoder.finish()
  expect(state.encoderBinaryCalls).toHaveLength(1)

  const frameEncoder = device.createCommandEncoder()
  const pass = frameEncoder.beginRenderPass({
    colorAttachments: [
      { view, loadOp: 'clear', storeOp: 'store' },
    ],
  })
  pass.end()
  const frame = frameEncoder.finish() as unknown as { id: number, skippedOnResize: boolean }
  expect(frame.id).toBe(0)
  expect(frame.skippedOnResize).toBe(true)
  expect(state.encoderBinaryCalls).toHaveLength(1)
  expect(state.commandBufferIds).toHaveLength(1)

  device.queue.submit([upload, frame as unknown as GPUCommandBuffer])
  expect(state.submits).toEqual([
    {
      ids: [state.commandBufferIds[0]!],
      presentAfter: false,
    },
  ])
  expect(backendState.presentCalls).toHaveLength(0)
  const viewId = state.textureViewCreates[0]!.id
  expect(device.takeSurfaceSizeMismatch()).toBe(true)
  expect(device.takeSurfaceSizeMismatch()).toBe(false)
  expect(state.destroyedTextureViews).toEqual([viewId])

  canvas.width = 80
  canvas.height = 64
  const retryView = context.getCurrentTexture().createView()
  const retryViewId = state.textureViewCreates[1]!.id
  const retryEncoder = device.createCommandEncoder()
  const retryPass = retryEncoder.beginRenderPass({
    colorAttachments: [
      { view: retryView, loadOp: 'clear', storeOp: 'store' },
    ],
  })
  retryPass.end()
  const retryFrame = retryEncoder.finish()
  expect(state.encoderBinaryCalls).toHaveLength(2)
  expect(state.commandBufferIds).toHaveLength(2)
  expect(state.encoderCalls).toHaveLength(0)

  device.queue.submit([retryFrame])
  expect(state.submits).toEqual([
    {
      ids: [state.commandBufferIds[0]!],
      presentAfter: false,
    },
    {
      ids: [state.commandBufferIds[1]!],
      presentAfter: true,
    },
  ])
  expect(backendState.presentCalls).toHaveLength(0)
  expect(state.destroyedTextureViews).toEqual([viewId, retryViewId])
  expect(device.takeSurfaceSizeMismatch()).toBe(false)
})

test('binary copy ops encode optional layout fields, offsets, origins and normalized extents', () => {
  const { device, state } = setupBinary()
  const buffer = device.createBuffer({
    size: 1024,
    usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  })
  const bufferId = state.bufferCreates[0]!.id
  const textureA = device.createTexture({
    size: { width: 16, height: 16 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
  })
  const textureB = device.createTexture({
    size: { width: 16, height: 16 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
  })
  const [textureAId, textureBId] = state.textureDescs.map(entry => entry.id) as [number, number]

  const encoder = device.createCommandEncoder()
  encoder.copyBufferToTexture(
    {
      buffer,
      offset: 12,
      bytesPerRow: 0,
      rowsPerImage: 0,
    },
    {
      texture: textureA,
      mipLevel: 2,
      origin: [1, 2, 3],
      aspect: 'stencil-only',
    },
    { width: 4, height: 3 },
  )
  encoder.copyBufferToTexture(
    {
      buffer,
      offset: 0,
      bytesPerRow: null,
      rowsPerImage: null,
    } as unknown as GPUImageCopyBuffer,
    {
      texture: textureA,
      origin: { x: 5 },
      aspect: 'depth-only',
    },
    8 as unknown as GPUExtent3D,
  )
  encoder.copyTextureToBuffer(
    {
      texture: textureB,
      mipLevel: 1,
      origin: { x: 2, y: 3, z: 4 },
    },
    {
      buffer,
      offset: 64,
      bytesPerRow: 256,
      rowsPerImage: undefined,
    },
    { width: 16, height: 8, depthOrArrayLayers: 2 },
  )
  encoder.copyTextureToTexture(
    {
      texture: textureA,
      origin: [0, 1],
      aspect: 'all',
    },
    {
      texture: textureB,
      mipLevel: 4,
      origin: { y: 7 },
    },
    [4, 4],
  )
  encoder.copyBufferToBuffer(buffer, 4, buffer, 128, 256)
  encoder.finish()
  expect(state.encoderBinaryCalls).toHaveLength(1)
  expect(state.encoderCalls).toHaveLength(0)

  const r = new BinaryReader(state.encoderBinaryCalls[0]!)
  expect(r.u8()).toBe(1)

  r.expectU8(0x04)
  expect(r.u32()).toBe(bufferId)
  expect(r.f64()).toBe(12)
  expect(r.u8()).toBe(1)
  expect(r.u32()).toBe(0)
  expect(r.u8()).toBe(1)
  expect(r.u32()).toBe(0)
  expect(readCopyTexture(r)).toEqual({
    texture: textureAId,
    mipLevel: 2,
    origin: [1, 2, 3],
    aspect: 1,
  })
  expect(readExtent(r)).toEqual([4, 3, 1])

  r.expectU8(0x04)
  expect(r.u32()).toBe(bufferId)
  expect(r.f64()).toBe(0)
  expect(r.u8()).toBe(0)
  expect(r.u8()).toBe(0)
  expect(readCopyTexture(r)).toEqual({
    texture: textureAId,
    mipLevel: 0,
    origin: [5, 0, 0],
    aspect: 2,
  })
  expect(readExtent(r)).toEqual([8, 1, 1])

  r.expectU8(0x05)
  expect(readCopyTexture(r)).toEqual({
    texture: textureBId,
    mipLevel: 1,
    origin: [2, 3, 4],
    aspect: 0,
  })
  expect(readCopyBuffer(r)).toEqual({
    buffer: bufferId,
    offset: 64,
    bytesPerRow: 256,
    rowsPerImage: null,
  })
  expect(readExtent(r)).toEqual([16, 8, 2])

  r.expectU8(0x06)
  expect(readCopyTexture(r)).toEqual({
    texture: textureAId,
    mipLevel: 0,
    origin: [0, 1, 0],
    aspect: 0,
  })
  expect(readCopyTexture(r)).toEqual({
    texture: textureBId,
    mipLevel: 4,
    origin: [0, 7, 0],
    aspect: 0,
  })
  expect(readExtent(r)).toEqual([4, 4, 1])

  r.expectU8(0x03)
  expect(r.u32()).toBe(bufferId)
  expect(r.f64()).toBe(4)
  expect(r.u32()).toBe(bufferId)
  expect(r.f64()).toBe(128)
  expect(r.f64()).toBe(256)
  expect(r.done).toBe(true)
})

test('host without binary finish methods keeps the legacy JSON command path', () => {
  const { device, host, state } = setup()
  expect(typeof host.finishCommandEncoderBinary).toBe('undefined')
  expect(typeof host.finishRenderBundleBinary).toBe('undefined')
  const texture = device.createTexture({
    size: { width: 4, height: 4 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  })
  const view = texture.createView()
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginRenderPass({
    colorAttachments: [
      {
        view,
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: [1, 0, 0, 1],
      },
    ],
  })
  pass.draw(3)
  pass.end()
  encoder.finish()
  const bundleEncoder = device.createRenderBundleEncoder({
    colorFormats: ['rgba8unorm'],
  })
  bundleEncoder.draw(3)
  bundleEncoder.finish()

  expect(state.encoderCalls).toHaveLength(1)
  const ops = state.encoderCalls[0] as { op: string, ops: { op: string }[] }[]
  expect(ops[0]!.op).toBe('beginRenderPass')
  expect(ops[0]!.ops.map(op => op.op)).toEqual(['draw'])
  expect(state.finishBundleCalls).toHaveLength(1)
  expect(state.finishBundleCalls[0]!.ops).toEqual([
    {
      op: 'draw',
      vertexCount: 3,
      instanceCount: 1,
      firstVertex: 0,
      firstInstance: 0,
    },
  ])
  expect(state.encoderBinaryCalls).toHaveLength(0)
  expect(state.bundleBinaryCalls).toHaveLength(0)
})
