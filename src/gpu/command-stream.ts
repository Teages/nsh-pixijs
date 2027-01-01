// A compact little-endian binary wire format for command encoder and render
// bundle ops (`ext/nsh-pixijs/src/gpu/commands_binary.rs` reads it). It
// replaces our per-frame JS op objects + JSON.stringify and Rust's serde_json
// AST parse on the WebGPU command encoding hot path.
//
// A stream starts with the version byte (`1`), followed by encoder ops or
// (for a render bundle) pass ops terminated by `END_PASS`.
//
// `BinaryCommandWriter` wraps a growable `ArrayBuffer`; `GpuDevice` pools a
// small free list of writers so steady-state frames allocate nothing after
// warm-up.

export const COMMAND_STREAM_VERSION = 1

export const END_PASS = 0xFF

// Encoder ops.
export const BEGIN_RENDER_PASS = 0x01
export const BEGIN_COMPUTE_PASS = 0x02
export const COPY_BUFFER_TO_BUFFER = 0x03
export const COPY_BUFFER_TO_TEXTURE = 0x04
export const COPY_TEXTURE_TO_BUFFER = 0x05
export const COPY_TEXTURE_TO_TEXTURE = 0x06
export const CLEAR_BUFFER = 0x07

// Render pass / render bundle ops.
export const SET_PIPELINE = 0x10
export const SET_BIND_GROUP = 0x11
export const SET_VERTEX_BUFFER = 0x12
export const SET_INDEX_BUFFER = 0x13
export const DRAW = 0x14
export const DRAW_INDEXED = 0x15
export const DRAW_INDIRECT = 0x16
export const DRAW_INDEXED_INDIRECT = 0x17
export const SET_VIEWPORT = 0x18
export const SET_SCISSOR_RECT = 0x19
export const SET_BLEND_CONSTANT = 0x1A
export const SET_STENCIL_REFERENCE = 0x1B
export const EXECUTE_BUNDLES = 0x1C

// Compute pass ops.
export const SET_COMPUTE_PIPELINE = 0x20
export const SET_COMPUTE_BIND_GROUP = 0x21
export const DISPATCH_WORKGROUPS = 0x22
export const DISPATCH_WORKGROUPS_INDIRECT = 0x23

// Presence/enum encodings for attachment state.
export const LOAD_CLEAR = 0
export const LOAD_LOAD = 1
export const LOAD_DISCARD = 2
export const LOAD_MISSING = 3

export const STORE_STORE = 0
export const STORE_DISCARD = 1
export const STORE_MISSING = 2

export const ASPECT_ALL = 0
export const ASPECT_STENCIL_ONLY = 1
export const ASPECT_DEPTH_ONLY = 2

/** Initial writer capacity in bytes (4 KiB: one typical frame's commands fits). */
export const INITIAL_CAPACITY = 4096

/**
 * A growable little-endian binary writer. All writes are bounds-checked and
 * the backing buffer doubles on demand, so once warm the same `ArrayBuffer`
 * is rewritten every frame with no further allocation.
 */
export class BinaryCommandWriter {
  private buffer: ArrayBuffer
  private view: DataView
  private bytesView: Uint8Array
  private length = 0

  constructor(initialCapacity = INITIAL_CAPACITY) {
    this.buffer = new ArrayBuffer(initialCapacity)
    this.view = new DataView(this.buffer)
    this.bytesView = new Uint8Array(this.buffer)
    this.reset()
  }

  /** The number of bytes written so far (including the version byte). */
  get size(): number {
    return this.length
  }

  /** Rewinds and writes the stream version byte. */
  reset(): this {
    this.length = 0
    return this.u8(COMMAND_STREAM_VERSION)
  }

  /** A view of the bytes written so far (no copy; valid until the next write/grow). */
  bytes(): Uint8Array {
    return this.bytesView.subarray(0, this.length)
  }

  /** Rewinds to `length` bytes (rollback after a rejected op). */
  truncate(length: number): void {
    this.length = length
  }

  private ensure(extra: number): void {
    const needed = this.length + extra
    if (needed <= this.buffer.byteLength)
      return
    let capacity = this.buffer.byteLength
    while (capacity < needed)
      capacity *= 2
    const next = new ArrayBuffer(capacity)
    new Uint8Array(next).set(this.bytesView)
    this.buffer = next
    this.view = new DataView(next)
    this.bytesView = new Uint8Array(next)
  }

  u8(value: number): this {
    if (!Number.isInteger(value) || value < 0 || value > 0xFF)
      throw new RangeError(`BinaryCommandWriter.u8: ${value} is not an unsigned byte`)
    this.ensure(1)
    this.view.setUint8(this.length, value)
    this.length += 1
    return this
  }

  u16(value: number): this {
    if (!Number.isInteger(value) || value < 0 || value > 0xFFFF)
      throw new RangeError(`BinaryCommandWriter.u16: ${value} is not an unsigned 16-bit whole number`)
    this.ensure(2)
    this.view.setUint16(this.length, value, true)
    this.length += 2
    return this
  }

  u32(value: number): this {
    if (!Number.isInteger(value) || value < 0 || value > 0xFFFF_FFFF)
      throw new RangeError(`BinaryCommandWriter.u32: ${value} is not an unsigned 32-bit whole number`)
    this.ensure(4)
    this.view.setUint32(this.length, value, true)
    this.length += 4
    return this
  }

  i32(value: number): this {
    if (!Number.isInteger(value) || value < -0x8000_0000 || value > 0x7FFF_FFFF)
      throw new RangeError(`BinaryCommandWriter.i32: ${value} is not a signed 32-bit whole number`)
    this.ensure(4)
    this.view.setInt32(this.length, value, true)
    this.length += 4
    return this
  }

  u64(value: number): this {
    if (!Number.isInteger(value) || value < 0 || value > Number.MAX_SAFE_INTEGER)
      throw new RangeError(`BinaryCommandWriter.u64: ${value} is not a non-negative safe whole number`)
    this.ensure(8)
    this.view.setFloat64(this.length, value, true)
    this.length += 8
    return this
  }

  f32(value: number): this {
    this.ensure(4)
    this.view.setFloat32(this.length, value, true)
    this.length += 4
    return this
  }

  f64(value: number): this {
    this.ensure(8)
    this.view.setFloat64(this.length, value, true)
    this.length += 8
    return this
  }

  /** Reserves a `u16` field and returns its offset, for `patchU16` once known. */
  reserveU16(): number {
    this.ensure(2)
    const at = this.length
    this.length += 2
    return at
  }

  /** Reserves a `u32` field and returns its offset, for `patchU32` once known. */
  reserveU32(): number {
    this.ensure(4)
    const at = this.length
    this.length += 4
    return at
  }

  patchU16(at: number, value: number): void {
    if (!Number.isInteger(value) || value < 0 || value > 0xFFFF)
      throw new RangeError(`BinaryCommandWriter.patchU16: ${value} is not an unsigned 16-bit whole number`)
    this.view.setUint16(at, value, true)
  }

  patchU32(at: number, value: number): void {
    if (!Number.isInteger(value) || value < 0 || value > 0xFFFF_FFFF)
      throw new RangeError(`BinaryCommandWriter.patchU32: ${value} is not an unsigned 32-bit whole number`)
    this.view.setUint32(at, value, true)
  }
}
