// Reclamation of the WebGPU resources that have no `.destroy()` in the spec:
// only `GPUBuffer` and `GPUTexture` have one, so PixiJS lets views, bind
// groups, samplers, shader modules, layouts, pipelines and bundles be garbage
// collected without telling the host. A `FinalizationRegistry` notices when
// such a wrapper is collected, queues the host id, and the device dispatches
// the queue at a frame boundary (`queue.submit`, or when it grows large)
// where calling into the host is safe.
//
// The GC callback itself only appends to two parallel arrays: it must stay
// tiny, allocate nothing per item, and never call into FFI (which could
// re-enter the host or run while it is busy).

/** The resource kinds reclaimed when their wrapper is collected. */
export const ReclaimKind = {
  TextureView: 0,
  Sampler: 1,
  ShaderModule: 2,
  BindGroupLayout: 3,
  PipelineLayout: 4,
  BindGroup: 5,
  RenderPipeline: 6,
  ComputePipeline: 7,
  RenderBundle: 8,
} as const

export type ReclaimKindId = (typeof ReclaimKind)[keyof typeof ReclaimKind]

/** The host destroy calls a flush dispatches to. */
export interface ReclaimHost {
  destroyTextureView: (id: number) => void
  destroySampler: (id: number) => void
  destroyShaderModule: (id: number) => void
  destroyBindGroupLayout: (id: number) => void
  destroyPipelineLayout: (id: number) => void
  destroyBindGroup: (id: number) => void
  destroyRenderPipeline: (id: number) => void
  destroyComputePipeline: (id: number) => void
  destroyRenderBundle: (id: number) => void
}

/** What the registry hands its callback: a resource kind and its host id. */
export interface FinalizedResource {
  kind: ReclaimKindId
  id: number
}

/** The part of `FinalizationRegistry` the reclaimer uses. */
export interface FinalizationRegistryLike {
  register: (target: object, held: FinalizedResource, token: object) => void
  unregister: (token: object) => void
}

/** Makes a finalization registry for a device; `undefined` when the runtime has none. */
export type FinalizationRegistryFactory = (callback: (held: FinalizedResource) => void) => FinalizationRegistryLike

/** Queue length at which creating a resource flushes the pending reclaims. */
export const RECLAIM_FLUSH_THRESHOLD = 64

function destroyResource(host: ReclaimHost, kind: number, id: number): void {
  try {
    switch (kind) {
      case ReclaimKind.TextureView:
        host.destroyTextureView(id)
        break
      case ReclaimKind.Sampler:
        host.destroySampler(id)
        break
      case ReclaimKind.ShaderModule:
        host.destroyShaderModule(id)
        break
      case ReclaimKind.BindGroupLayout:
        host.destroyBindGroupLayout(id)
        break
      case ReclaimKind.PipelineLayout:
        host.destroyPipelineLayout(id)
        break
      case ReclaimKind.BindGroup:
        host.destroyBindGroup(id)
        break
      case ReclaimKind.RenderPipeline:
        host.destroyRenderPipeline(id)
        break
      case ReclaimKind.ComputePipeline:
        host.destroyComputePipeline(id)
        break
      case ReclaimKind.RenderBundle:
        host.destroyRenderBundle(id)
        break
    }
  }
  catch {
    // A stale id or a host already disposed must not break the frame the
    // flush runs at the end of.
  }
}

function platformRegistry(callback: (held: FinalizedResource) => void): FinalizationRegistryLike {
  const registry = new FinalizationRegistry<FinalizedResource>(callback)
  return {
    register: (target, held, token) => registry.register(target, held, token),
    unregister: token => registry.unregister(token),
  }
}

/**
 * One device's queue of host resources whose wrappers were garbage
 * collected. The registry callback only queues; `flush` dispatches at a safe
 * point, or drops the queue when the host must not be called.
 */
export class ResourceReclaimer {
  private readonly registry: FinalizationRegistryLike | undefined
  private readonly pendingKinds: number[] = []
  private readonly pendingIds: number[] = []
  private closed = false

  constructor(factory?: FinalizationRegistryFactory | null) {
    // `null` disables reclamation explicitly; `undefined` uses the runtime's
    // `FinalizationRegistry` when it has one.
    let make: FinalizationRegistryFactory | undefined
    if (factory === null)
      make = undefined
    else if (factory !== undefined)
      make = factory
    else if (typeof FinalizationRegistry === 'function')
      make = platformRegistry
    this.registry = make === undefined
      ? undefined
      : make(({ kind, id }) => {
          if (this.closed)
            return
          this.pendingKinds.push(kind)
          this.pendingIds.push(id)
        })
  }

  /** Reclaims queued but not yet flushed. */
  get pending(): number {
    return this.pendingIds.length
  }

  /** Whether a finalization registry is active (the runtime may have none). */
  get enabled(): boolean {
    return this.registry !== undefined && !this.closed
  }

  /** Schedules `target`'s host resource `id` to be reclaimed when `target` is collected. */
  register(target: object, kind: ReclaimKindId, id: number): void {
    if (this.closed)
      return
    this.registry?.register(target, { kind, id }, target)
  }

  /** Forgets `target`'s registration after an explicit destroy. */
  unregister(target: object): void {
    this.registry?.unregister(target)
  }

  /**
   * Dispatches the queued reclaims to `host`, or drops them when `host` is
   * `undefined` (a destroyed device, or one whose host was superseded). Each
   * host call is guarded so a stale resource cannot throw out of a frame.
   * Returns the number of queued reclaims processed.
   */
  flush(host: ReclaimHost | undefined): number {
    const count = this.pendingIds.length
    if (count === 0)
      return 0
    // Swap the arrays out first: a callback that fires during dispatch
    // appends to the fresh queue instead of being duplicated or lost.
    const kinds = this.pendingKinds.splice(0, count)
    const ids = this.pendingIds.splice(0, count)
    if (host !== undefined) {
      for (let i = 0; i < count; i++)
        destroyResource(host, kinds[i]!, ids[i]!)
    }
    return count
  }

  /** Drops queued reclaims and ignores later finalizations (the device was destroyed). */
  close(): void {
    this.closed = true
    this.pendingKinds.length = 0
    this.pendingIds.length = 0
  }
}
