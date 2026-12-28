// The WebGPU types the proxy of `./webgpu-proxy.ts` stands in for, as global
// declarations: NSH's TypeScript has no `lib.dom` (its `lib` is ECMAScript
// alone), so `GPUDevice`, `GPUBuffer` and the rest are names without types
// there, and `pixi.js`'s own declarations (`WebGPUOptions.gpu: GPU`, whose
// `device: GPUDevice`) resolve to these. They follow `@webgpu/types`' shape
// for what the proxy implements; a member it leaves out is a member PixiJS
// v8 does not call.
//
/* eslint-disable ts/method-signature-style -- the WebGPU interfaces are written as the spec writes them, as methods */

declare global {
  // --- Scalars ---------------------------------------------------------------------------------

  type GPUSize64 = number
  type GPUSize32 = number
  type GPUIndex32 = number
  type GPUSampleMask = number
  type GPUFlagsConstant = number

  type GPUBufferUsageFlags = number
  type GPUTextureUsageFlags = number
  type GPUShaderStageFlags = number
  type GPUColorWriteFlags = number

  // --- Enums -----------------------------------------------------------------------------------

  type GPUErrorFilter = 'validation' | 'out-of-memory' | 'internal'
  type GPUDeviceLostReason = 'destroyed' | 'unknown'
  type GPUBufferMapState = 'unmapped' | 'pending' | 'mapped'
  type GPUTextureDimension = '1d' | '2d' | '3d'
  type GPUTextureViewDimension = '1d' | '2d' | '2d-array' | 'cube' | 'cube-array' | '3d'
  type GPUTextureAspect = 'all' | 'stencil-only' | 'depth-only'
  type GPUTextureFormat
    = | 'r8unorm' | 'r8snorm' | 'r8uint' | 'r8sint' | 'r16uint' | 'r16sint' | 'r16float'
      | 'rg8unorm' | 'rg8snorm' | 'rg8uint' | 'rg8sint' | 'r32uint' | 'r32sint' | 'r32float'
      | 'rg16uint' | 'rg16sint' | 'rg16float' | 'rgba8unorm' | 'rgba8unorm-srgb' | 'rgba8snorm'
      | 'rgba8uint' | 'rgba8sint' | 'bgra8unorm' | 'bgra8unorm-srgb' | 'rgb9e5ufloat'
      | 'rgb10a2uint' | 'rgb10a2unorm' | 'rg11b10ufloat' | 'rg32uint' | 'rg32sint' | 'rg32float'
      | 'rgba16uint' | 'rgba16sint' | 'rgba16float' | 'rgba32uint' | 'rgba32sint' | 'rgba32float'
      | 'stencil8' | 'depth16unorm' | 'depth24plus' | 'depth24plus-stencil8' | 'depth32float'
      | 'depth32float-stencil8'
      | 'bc1-rgba-unorm' | 'bc1-rgba-unorm-srgb' | 'bc2-rgba-unorm' | 'bc2-rgba-unorm-srgb'
      | 'bc3-rgba-unorm' | 'bc3-rgba-unorm-srgb' | 'bc4-r-unorm' | 'bc4-r-snorm' | 'bc5-rg-unorm'
      | 'bc5-rg-snorm' | 'bc6h-rgb-ufloat' | 'bc6h-rgb-float' | 'bc7-rgba-unorm' | 'bc7-rgba-unorm-srgb'
      | 'etc2-rgb8unorm' | 'etc2-rgb8unorm-srgb' | 'etc2-rgb8a1unorm' | 'etc2-rgb8a1unorm-srgb'
      | 'etc2-rgba8unorm' | 'etc2-rgba8unorm-srgb' | 'eac-r11unorm' | 'eac-r11snorm' | 'eac-rg11unorm'
      | 'eac-rg11snorm' | 'astc-4x4-unorm' | 'astc-4x4-unorm-srgb' | 'astc-5x4-unorm' | 'astc-5x4-unorm-srgb'
      | 'astc-6x5-unorm' | 'astc-6x5-unorm-srgb' | 'astc-8x5-unorm' | 'astc-8x5-unorm-srgb'
      | 'astc-8x6-unorm' | 'astc-8x6-unorm-srgb' | 'astc-10x5-unorm' | 'astc-10x5-unorm-srgb'
      | 'astc-10x6-unorm' | 'astc-10x6-unorm-srgb' | 'astc-12x10-unorm' | 'astc-12x10-unorm-srgb'
  type GPUAddressMode = 'clamp-to-edge' | 'repeat' | 'mirror-repeat'
  type GPUFilterMode = 'nearest' | 'linear'
  type GPUMipmapFilterMode = 'nearest' | 'linear'
  type GPUCompareFunction = 'never' | 'always' | 'less' | 'less-equal' | 'greater' | 'greater-equal' | 'equal' | 'not-equal'
  type GPUStencilOperation = 'keep' | 'zero' | 'replace' | 'invert' | 'increment-clamp' | 'decrement-clamp' | 'increment-wrap' | 'decrement-wrap'
  type GPUBlendFactor
    = | 'zero' | 'one' | 'src' | 'one-minus-src' | 'src-alpha' | 'one-minus-src-alpha' | 'dst' | 'one-minus-dst'
      | 'dst-alpha' | 'one-minus-dst-alpha' | 'src-alpha-saturated' | 'constant' | 'one-minus-constant' | 'src1'
      | 'one-minus-src1' | 'src1-alpha' | 'one-minus-src1-alpha'
  type GPUBlendOperation = 'add' | 'subtract' | 'reverse-subtract' | 'min' | 'max'
  type GPUIndexFormat = 'uint16' | 'uint32'
  type GPUVertexFormat
    = | 'uint8x2' | 'uint8x4' | 'sint8x2' | 'sint8x4' | 'unorm8x2' | 'unorm8x4' | 'snorm8x2' | 'snorm8x4'
      | 'uint16x2' | 'uint16x4' | 'sint16x2' | 'sint16x4' | 'unorm16x2' | 'unorm16x4' | 'snorm16x2' | 'snorm16x4'
      | 'float16x2' | 'float16x4' | 'float32' | 'float32x2' | 'float32x3' | 'float32x4' | 'uint32' | 'uint32x2'
      | 'uint32x3' | 'uint32x4' | 'sint32' | 'sint32x2' | 'sint32x3' | 'sint32x4' | 'unorm10-10-10-2' | 'unorm8x4-bgra'
  type GPUVertexStepMode = 'vertex' | 'instance'
  type GPUPrimitiveTopology = 'point-list' | 'line-list' | 'line-strip' | 'triangle-list' | 'triangle-strip'
  type GPUFrontFace = 'ccw' | 'cw'
  type GPUCullMode = 'none' | 'front' | 'back'
  type GPULoadOp = 'load' | 'clear' | 'discard'
  type GPUStoreOp = 'store' | 'discard'
  type GPUBufferBindingType = 'uniform' | 'storage' | 'read-only-storage'
  type GPUSamplerBindingType = 'filtering' | 'non-filtering' | 'comparison'
  type GPUTextureSampleType = 'float' | 'unfilterable-float' | 'depth' | 'sint' | 'uint'
  type GPUStorageTextureAccess = 'write-only' | 'read-only' | 'read-write'
  type GPUCanvasAlphaMode = 'opaque' | 'premultiplied'

  // --- Small values ------------------------------------------------------------------------------

  interface GPUOrigin3DDict { x?: GPUSize64, y?: GPUSize64, z?: GPUSize64 }
  type GPUOrigin3D = GPUOrigin3DDict | Iterable<GPUSize64>
  interface GPUExtent3DDict { width: GPUSize32, height?: GPUSize32, depthOrArrayLayers?: GPUSize32 }
  type GPUExtent3D = GPUExtent3DDict | Iterable<GPUSize32>
  interface GPUColorDict { r: number, g: number, b: number, a: number }
  type GPUColor = GPUColorDict | Iterable<number>

  // --- Errors ------------------------------------------------------------------------------------

  interface GPUError extends Error { readonly message: string }
  interface GPUOutOfMemoryError extends GPUError {}
  interface GPUValidationError extends GPUError {}
  interface GPUInternalError extends GPUError {}
  interface GPUUncapturedErrorEvent extends Event { readonly error: GPUError }
  interface GPUDeviceLostInfo { readonly reason: GPUDeviceLostReason, readonly message: string }

  // --- Device info --------------------------------------------------------------------------------

  interface GPUSupportedLimits {
    readonly maxTextureDimension1D: number
    readonly maxTextureDimension2D: number
    readonly maxTextureDimension3D: number
    readonly maxTextureArrayLayers: number
    readonly maxBindGroups: number
    readonly maxBindingsPerBindGroup: number
    readonly maxBufferSize: GPUSize64
    readonly maxDynamicUniformBuffersPerPipelineLayout: number
    readonly maxDynamicStorageBuffersPerPipelineLayout: number
    readonly maxSampledTexturesPerShaderStage: number
    readonly maxSamplersPerShaderStage: number
    readonly maxStorageBuffersPerShaderStage: number
    readonly maxStorageTexturesPerShaderStage: number
    readonly maxUniformBuffersPerShaderStage: number
    readonly maxUniformBufferBindingSize: GPUSize64
    readonly maxStorageBufferBindingSize: GPUSize64
    readonly minUniformBufferOffsetAlignment: GPUSize32
    readonly minStorageBufferOffsetAlignment: GPUSize32
    readonly maxVertexBuffers: number
    readonly maxVertexAttributes: number
    readonly maxVertexBufferArrayStride: GPUSize64
    readonly maxInterStageShaderVariables: number
    readonly maxColorAttachments: number
    readonly maxColorAttachmentBytesPerSample: number
    readonly maxComputeWorkgroupStorageSize: GPUSize32
    readonly maxComputeInvocationsPerWorkgroup: number
    readonly maxComputeWorkgroupSizeX: number
    readonly maxComputeWorkgroupSizeY: number
    readonly maxComputeWorkgroupSizeZ: number
    readonly maxComputeWorkgroupsPerDimension: number
  }

  interface GPUAdapterInfo {
    readonly vendor: string
    readonly architecture: string
    readonly device: string
    readonly description: string
  }

  interface GPURequestAdapterOptions { powerPreference?: GPUPowerPreference, forceFallbackAdapter?: boolean, featureLevel?: 'core' | 'compatibility' }
  interface GPUDeviceDescriptor {
    label?: string
    requiredFeatures?: readonly GPUFeatureName[]
    requiredLimits?: Record<string, number | undefined>
  }
  type GPUPowerPreference = 'low-power' | 'high-performance'
  type GPUFeatureName
    = | 'depth-clip-control' | 'depth32float-stencil8' | 'texture-compression-bc' | 'texture-compression-etc2'
      | 'texture-compression-astc' | 'timestamp-query' | 'indirect-first-instance' | 'shader-f16'
      | 'rg11b10ufloat-renderable' | 'bgra8unorm-storage' | 'float32-filterable' | 'float32-blendable'
      | 'dual-source-blending' | 'clip-distances'

  // --- Objects -----------------------------------------------------------------------------------

  interface GPUObjectBase { label: string | null }
  /** The `label` every descriptor has (`GPUObjectDescriptorBase`). */
  interface GPUObjectDescriptorBase { label?: string }
  interface GPUAdapter extends GPUObjectBase {
    readonly features: ReadonlySet<GPUFeatureName>
    readonly limits: Readonly<GPUSupportedLimits>
    readonly info: GPUAdapterInfo
    requestDevice(descriptor?: GPUDeviceDescriptor): Promise<GPUDevice>
  }
  interface GPU extends GPUObjectBase {
    requestAdapter(options?: GPURequestAdapterOptions): Promise<GPUAdapter | null>
    getPreferredCanvasFormat(): GPUTextureFormat
  }
  interface GPUDevice extends GPUObjectBase {
    readonly features: ReadonlySet<GPUFeatureName>
    readonly limits: Readonly<GPUSupportedLimits>
    readonly queue: GPUQueue
    readonly lost: Promise<GPUDeviceLostInfo>
    destroy(): void
    pushErrorScope(filter: GPUErrorFilter): void
    popErrorScope(): Promise<GPUError | null>
    createBuffer(descriptor: GPUBufferDescriptor): GPUBuffer
    createTexture(descriptor: GPUTextureDescriptor): GPUTexture
    createSampler(descriptor?: GPUSamplerDescriptor): GPUSampler
    createShaderModule(descriptor: GPUShaderModuleDescriptor): GPUShaderModule
    createBindGroupLayout(descriptor: GPUBindGroupLayoutDescriptor): GPUBindGroupLayout
    createPipelineLayout(descriptor: GPUPipelineLayoutDescriptor): GPUPipelineLayout
    createBindGroup(descriptor: GPUBindGroupDescriptor): GPUBindGroup
    createRenderPipeline(descriptor: GPURenderPipelineDescriptor): GPURenderPipeline
    createComputePipeline(descriptor: GPUComputePipelineDescriptor): GPUComputePipeline
    createRenderBundleEncoder(descriptor: GPURenderBundleEncoderDescriptor): GPURenderBundleEncoder
    createCommandEncoder(descriptor?: GPUCommandEncoderDescriptor): GPUCommandEncoder
  }

  interface GPUBufferDescriptor extends GPUObjectDescriptorBase {
    size: GPUSize64
    usage: GPUBufferUsageFlags
    mappedAtCreation?: boolean
  }
  interface GPUBuffer extends GPUObjectBase {
    readonly size: GPUSize64
    readonly usage: GPUBufferUsageFlags
    readonly mapState: GPUBufferMapState
    mapAsync(mode: GPUMapModeFlags, offset?: GPUSize64, size?: GPUSize64): Promise<undefined>
    getMappedRange(offset?: GPUSize64, size?: GPUSize64): ArrayBuffer
    unmap(): void
    destroy(): void
  }

  interface GPUQueue extends GPUObjectBase {
    submit(commandBuffers: Iterable<GPUCommandBuffer>): void
    writeBuffer(buffer: GPUBuffer, bufferOffset: GPUSize64, data: GPUAllowSharedBufferSource, dataOffset?: GPUSize64, size?: GPUSize64): void
    writeTexture(destination: GPUImageCopyTexture, data: GPUAllowSharedBufferSource, dataLayout: GPUImageDataLayout, size: GPUExtent3D): void
    copyExternalImageToTexture(source: GPUCopyExternalImageSourceInfo, destination: GPUImageCopyTextureTagged, copySize: GPUExtent3D): void
  }
  type GPUAllowSharedBufferSource = ArrayBuffer | ArrayBufferView

  interface GPUTextureDescriptor extends GPUObjectDescriptorBase {
    size: GPUExtent3D
    mipLevelCount?: GPUSize32
    sampleCount?: GPUSize32
    dimension?: GPUTextureDimension
    format: GPUTextureFormat
    usage: GPUTextureUsageFlags
    viewFormats?: readonly GPUTextureFormat[]
  }
  interface GPUTexture extends GPUObjectBase {
    readonly width: GPUSize32
    readonly height: GPUSize32
    readonly depthOrArrayLayers: GPUSize32
    readonly mipLevelCount: GPUSize32
    readonly sampleCount: GPUSize32
    readonly dimension: GPUTextureDimension
    readonly format: GPUTextureFormat
    readonly usage: GPUTextureUsageFlags
    createView(descriptor?: GPUTextureViewDescriptor): GPUTextureView
    destroy(): void
  }
  interface GPUTextureViewDescriptor extends GPUObjectDescriptorBase {
    format?: GPUTextureFormat
    dimension?: GPUTextureViewDimension
    aspect?: GPUTextureAspect
    baseMipLevel?: GPUSize32
    mipLevelCount?: GPUSize32
    baseArrayLayer?: GPUSize32
    arrayLayerCount?: GPUSize32
  }
  interface GPUTextureView extends GPUObjectBase {}

  interface GPUSamplerDescriptor extends GPUObjectDescriptorBase {
    addressModeU?: GPUAddressMode
    addressModeV?: GPUAddressMode
    addressModeW?: GPUAddressMode
    magFilter?: GPUFilterMode
    minFilter?: GPUFilterMode
    mipmapFilter?: GPUMipmapFilterMode
    lodMinClamp?: number
    lodMaxClamp?: number
    compare?: GPUCompareFunction
    maxAnisotropy?: number
  }
  interface GPUSampler extends GPUObjectBase {}

  interface GPUShaderModuleDescriptor extends GPUObjectDescriptorBase { code: string }
  interface GPUShaderModule extends GPUObjectBase {}

  interface GPUBindGroupLayoutDescriptor extends GPUObjectDescriptorBase { entries: readonly GPUBindGroupLayoutEntry[] }
  interface GPUBindGroupLayoutEntry {
    binding: GPUIndex32
    visibility: GPUShaderStageFlags
    buffer?: GPUBufferBindingLayout
    sampler?: GPUSamplerBindingLayout
    texture?: GPUTextureBindingLayout
    storageTexture?: GPUStorageTextureBindingLayout
  }
  interface GPUBufferBindingLayout { type?: GPUBufferBindingType, hasDynamicOffset?: boolean, minBindingSize?: GPUSize64 }
  interface GPUSamplerBindingLayout { type: GPUSamplerBindingType }
  interface GPUTextureBindingLayout { sampleType?: GPUTextureSampleType, viewDimension?: GPUTextureViewDimension, multisampled?: boolean }
  interface GPUStorageTextureBindingLayout { access: GPUStorageTextureAccess, format: GPUTextureFormat, viewDimension?: GPUTextureViewDimension }
  interface GPUBindGroupLayout extends GPUObjectBase {}

  interface GPUPipelineLayoutDescriptor extends GPUObjectDescriptorBase { bindGroupLayouts: readonly (GPUBindGroupLayout | null)[] }
  interface GPUPipelineLayout extends GPUObjectBase {}

  interface GPUBindGroupDescriptor extends GPUObjectDescriptorBase { layout: GPUBindGroupLayout, entries: readonly GPUBindGroupEntry[] }
  interface GPUBindGroupEntry { binding: GPUIndex32, resource: GPUBindingResource }
  type GPUBindingResource = GPUSampler | GPUTextureView | GPUBufferBinding
  interface GPUBufferBinding { buffer: GPUBuffer, offset?: GPUSize64, size?: GPUSize64 }
  interface GPUBindGroup extends GPUObjectBase {}

  interface GPUProgrammableStage {
    module: GPUShaderModule
    entryPoint?: string
    constants?: Record<string, number>
  }
  interface GPUVertexState extends GPUProgrammableStage { buffers?: readonly (GPUVertexBufferLayout | null)[] }
  interface GPUVertexBufferLayout {
    arrayStride: GPUSize64
    stepMode?: GPUVertexStepMode
    attributes: readonly GPUVertexAttribute[]
  }
  interface GPUVertexAttribute { format: GPUVertexFormat, offset: GPUSize64, shaderLocation: GPUIndex32 }
  interface GPUPrimitiveState {
    topology?: GPUPrimitiveTopology
    stripIndexFormat?: GPUIndexFormat
    frontFace?: GPUFrontFace
    cullMode?: GPUCullMode
    unclippedDepth?: boolean
  }
  interface GPUStencilFaceState {
    compare?: GPUCompareFunction
    failOp?: GPUStencilOperation
    depthFailOp?: GPUStencilOperation
    passOp?: GPUStencilOperation
  }
  interface GPUDepthStencilState {
    format: GPUTextureFormat
    depthWriteEnabled: boolean
    depthCompare: GPUCompareFunction
    stencilFront?: GPUStencilFaceState
    stencilBack?: GPUStencilFaceState
    stencilReadMask?: GPUStencilValue
    stencilWriteMask?: GPUStencilValue
    depthBias?: GPUDepthBias
    depthBiasSlopeScale?: number
    depthBiasClamp?: number
  }
  type GPUStencilValue = number
  type GPUDepthBias = number
  interface GPUMultisampleState { count?: GPUSize32, mask?: GPUSampleMask, alphaToCoverageEnabled?: boolean }
  interface GPUFragmentState extends GPUProgrammableStage { targets: readonly (GPUColorTargetState | null)[] }
  interface GPUColorTargetState { format: GPUTextureFormat, blend?: GPUBlendState, writeMask?: GPUColorWriteFlags }
  interface GPUBlendState { color: GPUBlendComponent, alpha: GPUBlendComponent }
  interface GPUBlendComponent { srcFactor?: GPUBlendFactor, dstFactor?: GPUBlendFactor, operation?: GPUBlendOperation }
  interface GPURenderPipelineDescriptor extends GPUObjectDescriptorBase {
    layout?: GPUPipelineLayout | GPUPipelineLayoutDescriptor | 'auto'
    vertex: GPUVertexState
    primitive?: GPUPrimitiveState
    depthStencil?: GPUDepthStencilState
    multisample?: GPUMultisampleState
    fragment?: GPUFragmentState
  }
  interface GPURenderPipeline extends GPUObjectBase { getBindGroupLayout(index: number): GPUBindGroupLayout }
  interface GPUComputePipelineDescriptor extends GPUObjectDescriptorBase { layout?: GPUPipelineLayout | 'auto', compute: GPUProgrammableStage }
  interface GPUComputePipeline extends GPUObjectBase { getBindGroupLayout(index: number): GPUBindGroupLayout }

  interface GPURenderBundleEncoderDescriptor extends GPUObjectDescriptorBase {
    colorFormats: readonly (GPUTextureFormat | null)[]
    depthStencilFormat?: GPUTextureFormat
    sampleCount?: GPUSize32
    depthReadOnly?: boolean
    stencilReadOnly?: boolean
  }
  interface GPURenderBundleDescriptor extends GPUObjectDescriptorBase {}
  interface GPURenderBundle extends GPUObjectBase {}

  // --- Commands ------------------------------------------------------------------------------------

  interface GPUCommandBufferDescriptor extends GPUObjectDescriptorBase {}
  interface GPUCommandBuffer extends GPUObjectBase {}
  interface GPUCommandEncoderDescriptor extends GPUObjectDescriptorBase {}
  interface GPUCommandsMixin {
    insertDebugMarker(markerLabel: string): void
    pushDebugGroup(groupLabel: string): void
    popDebugGroup(): void
  }
  interface GPUDebugCommandMixin extends GPUCommandsMixin {}
  interface GPUCommandEncoder extends GPUObjectBase, GPUDebugCommandMixin {
    beginRenderPass(descriptor: GPURenderPassDescriptor): GPURenderPassEncoder
    beginComputePass(descriptor?: GPUComputePassDescriptor): GPUComputePassEncoder
    copyBufferToBuffer(source: GPUBuffer, sourceOffset: GPUSize64, destination: GPUBuffer, destinationOffset: GPUSize64, size: GPUSize64): void
    copyBufferToTexture(source: GPUImageCopyBuffer, destination: GPUImageCopyTexture, copySize: GPUExtent3D): void
    copyTextureToBuffer(source: GPUImageCopyTexture, destination: GPUImageCopyBuffer, copySize: GPUExtent3D): void
    copyTextureToTexture(source: GPUImageCopyTexture, destination: GPUImageCopyTexture, copySize: GPUExtent3D): void
    finish(descriptor?: GPUCommandBufferDescriptor): GPUCommandBuffer
  }

  interface GPURenderPassDescriptor extends GPUObjectDescriptorBase {
    colorAttachments: readonly (GPURenderPassColorAttachment | null)[]
    depthStencilAttachment?: GPURenderPassDepthStencilAttachment
  }
  interface GPURenderPassColorAttachment {
    view: GPUTextureView
    depthSlice?: GPUSize32
    resolveTarget?: GPUTextureView
    clearValue?: GPUColor
    loadOp: GPULoadOp
    storeOp: GPUStoreOp
  }
  interface GPURenderPassDepthStencilAttachment {
    view: GPUTextureView
    depthClearValue?: number
    depthLoadOp?: GPULoadOp
    depthStoreOp?: GPUStoreOp
    depthReadOnly?: boolean
    stencilClearValue?: GPUStencilValue
    stencilLoadOp?: GPULoadOp
    stencilStoreOp?: GPUStoreOp
    stencilReadOnly?: boolean
  }
  interface GPUComputePassDescriptor extends GPUObjectDescriptorBase {}
  interface GPUComputePassEncoder extends GPUObjectBase, GPUCommandsMixin {
    setPipeline(pipeline: GPUComputePipeline): void
    setBindGroup(index: GPUIndex32, bindGroup: GPUBindGroup | null, dynamicOffsets?: Iterable<GPUBufferDynamicOffset>): void
    dispatchWorkgroups(x: GPUSize32, y?: GPUSize32, z?: GPUSize32): void
    dispatchWorkgroupsIndirect(indirectBuffer: GPUBuffer, indirectOffset: GPUSize64): void
    end(): void
  }
  type GPUBufferDynamicOffset = number
  interface GPURenderPassEncoder extends GPUObjectBase, GPUCommandsMixin {
    setViewport(x: number, y: number, width: number, height: number, minDepth: number, maxDepth: number): void
    setScissorRect(x: GPUIntegerCoordinate, y: GPUIntegerCoordinate, width: GPUIntegerCoordinate, height: GPUIntegerCoordinate): void
    setPipeline(pipeline: GPURenderPipeline): void
    setBindGroup(index: GPUIndex32, bindGroup: GPUBindGroup | null, dynamicOffsets?: Iterable<GPUBufferDynamicOffset>): void
    setVertexBuffer(slot: GPUSize32, buffer: GPUBuffer | null, offset?: GPUSize64, size?: GPUSize64): void
    setIndexBuffer(buffer: GPUBuffer, indexFormat: GPUIndexFormat, offset?: GPUSize64, size?: GPUSize64): void
    draw(vertexCount: GPUSize32, instanceCount?: GPUSize32, firstVertex?: GPUSize32, firstInstance?: GPUSize32): void
    drawIndexed(indexCount: GPUSize32, instanceCount?: GPUSize32, firstIndex?: GPUIndex32, baseVertex?: GPUSignedOffset32, firstInstance?: GPUSize32): void
    drawIndirect(indirectBuffer: GPUBuffer, indirectOffset: GPUSize64): void
    drawIndexedIndirect(indirectBuffer: GPUBuffer, indirectOffset: GPUSize64): void
    executeBundles(bundles: Iterable<GPURenderBundle>): void
    setStencilReference(reference: GPUStencilValue): void
    setBlendConstant(color: GPUColor): void
    end(): void
  }
  interface GPURenderBundleEncoder extends GPUObjectBase, GPUCommandsMixin {
    setPipeline(pipeline: GPURenderPipeline): void
    setBindGroup(index: GPUIndex32, bindGroup: GPUBindGroup | null, dynamicOffsets?: Iterable<GPUBufferDynamicOffset>): void
    setVertexBuffer(slot: GPUSize32, buffer: GPUBuffer | null, offset?: GPUSize64, size?: GPUSize64): void
    setIndexBuffer(buffer: GPUBuffer, indexFormat: GPUIndexFormat, offset?: GPUSize64, size?: GPUSize64): void
    draw(vertexCount: GPUSize32, instanceCount?: GPUSize32, firstVertex?: GPUSize32, firstInstance?: GPUSize32): void
    drawIndexed(indexCount: GPUSize32, instanceCount?: GPUSize32, firstIndex?: GPUIndex32, baseVertex?: GPUSignedOffset32, firstInstance?: GPUSize32): void
    drawIndirect(indirectBuffer: GPUBuffer, indirectOffset: GPUSize64): void
    drawIndexedIndirect(indirectBuffer: GPUBuffer, indirectOffset: GPUSize64): void
    finish(descriptor?: GPURenderBundleDescriptor): GPURenderBundle
  }
  type GPUSignedOffset32 = number
  type GPUIntegerCoordinate = number

  // --- Copies --------------------------------------------------------------------------------------

  interface GPUImageCopyBuffer extends GPUImageDataLayout { buffer: GPUBuffer }
  interface GPUImageCopyTexture {
    texture: GPUTexture
    mipLevel?: GPUSize32
    origin?: GPUOrigin3D
    aspect?: GPUTextureAspect
  }
  interface GPUImageCopyTextureTagged extends GPUImageCopyTexture {
    colorSpace?: PredefinedColorSpace
    premultipliedAlpha?: boolean
  }
  interface GPUImageDataLayout { offset?: GPUSize64, bytesPerRow?: GPUSize32, rowsPerImage?: GPUSize32 }
  type GPUCopyExternalImageSource = ImageBitmap | HTMLVideoElement | HTMLCanvasElement | OffscreenCanvas | VideoFrame
  interface GPUCopyExternalImageSourceInfo {
    source: GPUCopyExternalImageSource
    flipY?: boolean
    origin?: GPUOrigin2D
    premultipliedAlpha?: boolean
  }
  type GPUOrigin2D = Iterable<GPUIntegerCoordinate>

  // --- Canvas --------------------------------------------------------------------------------------

  type PredefinedColorSpace = 'srgb' | 'display-p3'
  interface GPUCanvasConfiguration {
    device: GPUDevice
    format: GPUTextureFormat
    usage?: GPUTextureUsageFlags
    viewFormats?: readonly GPUTextureFormat[]
    colorSpace?: PredefinedColorSpace
    alphaMode?: GPUCanvasAlphaMode
    toneMapping?: GPUCanvasToneMapping
  }
  interface GPUCanvasToneMapping { mode: GPUCanvasToneMappingMode }
  type GPUCanvasToneMappingMode = 'standard' | 'extended'
  interface GPUCanvasContext {
    readonly canvas: HTMLCanvasElement | OffscreenCanvas
    configure(configuration: GPUCanvasConfiguration): void
    unconfigure(): void
    getCurrentTexture(): GPUTexture
  }
}

export {}
