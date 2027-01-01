//! The binary command stream of `src/gpu/command-stream.ts`: a compact
//! little-endian wire format (version byte `1`) decoded directly into
//! `wgpu::CommandEncoder` / `RenderPass` / `ComputePass` /
//! `RenderBundleEncoder`, with no `serde_json` parse and no intermediate
//! `Vec<EncoderOp>` / `Vec<PassOp>` AST.
//!
//! Every read is bounds-checked against the stream (truncated, unknown
//! opcodes, invalid enum bytes or bad flags return `Err(...)`, never panic).
//! Validation and recording of each op reuse the helpers in
//! [`super::commands`] so the JSON and binary paths cannot diverge.

use nsh_gpu::wgpu;

use super::{WgpuDevice, commands, convert};

const VERSION: u8 = 1;
const END_PASS: u8 = 0xFF;

const BEGIN_RENDER_PASS: u8 = 0x01;
const BEGIN_COMPUTE_PASS: u8 = 0x02;
const COPY_BUFFER_TO_BUFFER: u8 = 0x03;
const COPY_BUFFER_TO_TEXTURE: u8 = 0x04;
const COPY_TEXTURE_TO_BUFFER: u8 = 0x05;
const COPY_TEXTURE_TO_TEXTURE: u8 = 0x06;
const CLEAR_BUFFER: u8 = 0x07;

const SET_PIPELINE: u8 = 0x10;
const SET_BIND_GROUP: u8 = 0x11;
const SET_VERTEX_BUFFER: u8 = 0x12;
const SET_INDEX_BUFFER: u8 = 0x13;
const DRAW: u8 = 0x14;
const DRAW_INDEXED: u8 = 0x15;
const DRAW_INDIRECT: u8 = 0x16;
const DRAW_INDEXED_INDIRECT: u8 = 0x17;
const SET_VIEWPORT: u8 = 0x18;
const SET_SCISSOR_RECT: u8 = 0x19;
const SET_BLEND_CONSTANT: u8 = 0x1A;
const SET_STENCIL_REFERENCE: u8 = 0x1B;
const EXECUTE_BUNDLES: u8 = 0x1C;

const SET_COMPUTE_PIPELINE: u8 = 0x20;
const SET_COMPUTE_BIND_GROUP: u8 = 0x21;
const DISPATCH_WORKGROUPS: u8 = 0x22;
const DISPATCH_WORKGROUPS_INDIRECT: u8 = 0x23;

const LOAD_CLEAR: u8 = 0;
const LOAD_LOAD: u8 = 1;
const LOAD_DISCARD: u8 = 2;
const LOAD_MISSING: u8 = 3;

const STORE_STORE: u8 = 0;
const STORE_DISCARD: u8 = 1;
const STORE_MISSING: u8 = 2;

/// A bounds-checked little-endian reader over a command stream.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], what: &str) -> Result<Self, String> {
        match bytes.first() {
            None => Err(format!("{what}: empty binary command stream")),
            Some(&VERSION) => Ok(Self { bytes, at: 1 }),
            Some(&version) => Err(format!(
                "{what}: unsupported binary command stream version {version}"
            )),
        }
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.at
    }

    fn is_empty(&self) -> bool {
        self.at == self.bytes.len()
    }

    fn read_u8(&mut self, what: &str) -> Result<u8, String> {
        let byte = *self
            .bytes
            .get(self.at)
            .ok_or_else(|| format!("{what}: truncated binary stream"))?;
        self.at += 1;
        Ok(byte)
    }

    fn read_exact<const N: usize>(&mut self, what: &str) -> Result<[u8; N], String> {
        let end = self
            .at
            .checked_add(N)
            .ok_or_else(|| format!("{what}: truncated binary stream"))?;
        let bytes = self
            .bytes
            .get(self.at..end)
            .ok_or_else(|| format!("{what}: truncated binary stream: expected {N} bytes"))?;
        let mut out = [0u8; N];
        out.copy_from_slice(bytes);
        self.at = end;
        Ok(out)
    }

    fn read_u16(&mut self, what: &str) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_exact(what)?))
    }

    fn read_u32(&mut self, what: &str) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_exact(what)?))
    }

    fn read_i32(&mut self, what: &str) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.read_exact(what)?))
    }

    fn read_f32(&mut self, what: &str) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.read_exact(what)?))
    }

    fn read_f64(&mut self, what: &str) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.read_exact(what)?))
    }

    fn read_u64_f64(&mut self, what: &str) -> Result<u64, String> {
        f64_to_u64(self.read_f64(what)?, what)
    }

    fn read_optional_u64(&mut self, what: &str) -> Result<Option<u64>, String> {
        match self.read_u8(what)? {
            0 => Ok(None),
            1 => Ok(Some(self.read_u64_f64(what)?)),
            other => Err(format!("{what}: invalid presence byte {other}")),
        }
    }

    fn read_optional_u32(&mut self, what: &str) -> Result<Option<u32>, String> {
        match self.read_u8(what)? {
            0 => Ok(None),
            1 => Ok(Some(self.read_u32(what)?)),
            other => Err(format!("{what}: invalid presence byte {other}")),
        }
    }

    fn read_aspect(&mut self, what: &str) -> Result<Option<&'static str>, String> {
        Ok(Some(match self.read_u8(what)? {
            0 => "all",
            1 => "stencil-only",
            2 => "depth-only",
            other => return Err(format!("{what}: invalid texture aspect byte {other}")),
        }))
    }
}

fn f64_to_u64(value: f64, what: &str) -> Result<u64, String> {
    if !value.is_finite()
        || value < 0.0
        || value.fract() != 0.0
        || value >= 18_446_744_073_709_551_616.0
    {
        return Err(format!(
            "{what}: expected a non-negative whole number, got {value}"
        ));
    }
    Ok(value as u64)
}

fn load_op_name(byte: u8, what: &str) -> Result<Option<&'static str>, String> {
    Ok(match byte {
        LOAD_CLEAR => Some("clear"),
        LOAD_LOAD => Some("load"),
        LOAD_DISCARD => Some("discard"),
        LOAD_MISSING => None,
        other => return Err(format!("{what}: invalid load op byte {other}")),
    })
}

fn store_op_name(byte: u8, what: &str) -> Result<Option<&'static str>, String> {
    Ok(match byte {
        STORE_STORE => Some("store"),
        STORE_DISCARD => Some("discard"),
        STORE_MISSING => None,
        other => return Err(format!("{what}: invalid store op byte {other}")),
    })
}

fn read_copy_texture(
    reader: &mut Reader<'_>,
    what: &str,
) -> Result<commands::CopyTextureRef<'static>, String> {
    let texture = reader.read_u32(what)?;
    let mip_level = reader.read_u32(what)?;
    let x = reader.read_u32(what)?;
    let y = reader.read_u32(what)?;
    let z = reader.read_u32(what)?;
    let aspect = reader.read_aspect(what)?;
    Ok(commands::CopyTextureRef {
        texture,
        mip_level,
        origin: convert::Origin::Fields { x, y, z },
        aspect,
    })
}

fn read_copy_extent(reader: &mut Reader<'_>, what: &str) -> Result<convert::Extent, String> {
    Ok(convert::Extent::Fields {
        width: reader.read_u32(what)?,
        height: reader.read_u32(what)?,
        depth_or_array_layers: reader.read_u32(what)?,
    })
}

fn read_u32_list(
    reader: &mut Reader<'_>,
    count: u32,
    out: &mut Vec<u32>,
    what: &str,
) -> Result<(), String> {
    let count =
        usize::try_from(count).map_err(|_| format!("{what}: count {count} is too large"))?;
    let needed = count
        .checked_mul(4)
        .ok_or_else(|| format!("{what}: count {count} overflows"))?;
    if reader.remaining() < needed {
        return Err(format!(
            "{what}: truncated binary stream: expected {needed} bytes for {count} entries"
        ));
    }
    out.clear();
    if out.capacity() < count {
        out.reserve(count);
    }
    for _ in 0..count {
        out.push(reader.read_u32(what)?);
    }
    Ok(())
}

fn read_dynamic_offsets(
    reader: &mut Reader<'_>,
    count: u16,
    out: &mut Vec<u32>,
) -> Result<(), String> {
    read_u32_list(reader, u32::from(count), out, "setBindGroup.dynamicOffsets")
}

/// Records `ops` on a new command encoder of `device`'s device, and
/// finishes it.
pub(crate) fn encode(device: &WgpuDevice, bytes: &[u8]) -> Result<wgpu::CommandBuffer, String> {
    let mut reader = Reader::new(bytes, "finishCommandEncoderBinary")?;
    let mut encoder = device
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nsh-pixijs commands"),
        });
    let mut dynamic_offsets = Vec::new();
    let mut bundle_ids = Vec::new();
    while !reader.is_empty() {
        let op = reader.read_u8("command encoder op")?;
        match op {
            BEGIN_RENDER_PASS => begin_render_pass(
                device,
                &mut encoder,
                &mut reader,
                &mut dynamic_offsets,
                &mut bundle_ids,
            )?,
            BEGIN_COMPUTE_PASS => {
                commands::record_compute_pass_with(&mut encoder, None, |pass| {
                    record_compute_ops(device, pass, &mut reader, &mut dynamic_offsets)
                })?;
            }
            COPY_BUFFER_TO_BUFFER => {
                let source = reader.read_u32("copyBufferToBuffer.source")?;
                let source_offset = reader.read_u64_f64("copyBufferToBuffer.sourceOffset")?;
                let destination = reader.read_u32("copyBufferToBuffer.destination")?;
                let destination_offset =
                    reader.read_u64_f64("copyBufferToBuffer.destinationOffset")?;
                let size = reader.read_u64_f64("copyBufferToBuffer.size")?;
                commands::record_copy_buffer_to_buffer(
                    device,
                    &mut encoder,
                    source,
                    destination,
                    size,
                    source_offset,
                    destination_offset,
                )?;
            }
            COPY_BUFFER_TO_TEXTURE => {
                let source_buffer = reader.read_u32("copyBufferToTexture.source.buffer")?;
                let offset = reader.read_u64_f64("copyBufferToTexture.source.offset")?;
                let bytes_per_row =
                    reader.read_optional_u32("copyBufferToTexture.source.bytesPerRow")?;
                let rows_per_image =
                    reader.read_optional_u32("copyBufferToTexture.source.rowsPerImage")?;
                let destination =
                    read_copy_texture(&mut reader, "copyBufferToTexture.destination")?;
                let copy_size = read_copy_extent(&mut reader, "copyBufferToTexture.copySize")?;
                let source = convert::ImageCopyBuffer {
                    buffer: source_buffer,
                    offset,
                    bytes_per_row,
                    rows_per_image,
                };
                commands::record_copy_buffer_to_texture(
                    device,
                    &mut encoder,
                    &source,
                    &destination,
                    copy_size,
                )?;
            }
            COPY_TEXTURE_TO_BUFFER => {
                let source = read_copy_texture(&mut reader, "copyTextureToBuffer.source")?;
                let buffer = reader.read_u32("copyTextureToBuffer.destination.buffer")?;
                let offset = reader.read_u64_f64("copyTextureToBuffer.destination.offset")?;
                let bytes_per_row =
                    reader.read_optional_u32("copyTextureToBuffer.destination.bytesPerRow")?;
                let rows_per_image =
                    reader.read_optional_u32("copyTextureToBuffer.destination.rowsPerImage")?;
                let copy_size = read_copy_extent(&mut reader, "copyTextureToBuffer.copySize")?;
                let destination = convert::ImageCopyBuffer {
                    buffer,
                    offset,
                    bytes_per_row,
                    rows_per_image,
                };
                commands::record_copy_texture_to_buffer(
                    device,
                    &mut encoder,
                    &source,
                    &destination,
                    copy_size,
                )?;
            }
            COPY_TEXTURE_TO_TEXTURE => {
                let source = read_copy_texture(&mut reader, "copyTextureToTexture.source")?;
                let destination =
                    read_copy_texture(&mut reader, "copyTextureToTexture.destination")?;
                let copy_size = read_copy_extent(&mut reader, "copyTextureToTexture.copySize")?;
                commands::record_copy_texture_to_texture(
                    device,
                    &mut encoder,
                    &source,
                    &destination,
                    copy_size,
                )?;
            }
            CLEAR_BUFFER => {
                let buffer = reader.read_u32("clearBuffer.buffer")?;
                let offset = reader.read_u64_f64("clearBuffer.offset")?;
                let size = reader.read_f64("clearBuffer.size")?;
                let handle = device.buffer(buffer)?;
                let size = if size < 0.0 {
                    None
                } else {
                    Some(f64_to_u64(size, "clearBuffer.size")?)
                };
                encoder.clear_buffer(handle.as_ref(), offset, size);
            }
            other => return Err(format!("unknown command encoder opcode 0x{other:02x}")),
        }
    }
    Ok(encoder.finish())
}

/// Records the pass ops of `bytes` on a render bundle encoder made from
/// `desc`, and finishes it.
pub(crate) fn bundle(
    device: &WgpuDevice,
    desc: &convert::RenderBundleEncoderDesc,
    bytes: &[u8],
) -> Result<wgpu::RenderBundle, String> {
    let mut reader = Reader::new(bytes, "finishRenderBundleBinary")?;
    let mut dynamic_offsets = Vec::new();
    let mut bundle_ids = Vec::new();
    commands::bundle_with(device, desc, |device, encoder| {
        record_pass_ops(
            device,
            encoder,
            &mut reader,
            true,
            &mut dynamic_offsets,
            &mut bundle_ids,
        )?;
        if !reader.is_empty() {
            return Err("finishRenderBundleBinary: trailing bytes after END_PASS".to_owned());
        }
        Ok(())
    })
}

fn begin_render_pass(
    device: &WgpuDevice,
    encoder: &mut wgpu::CommandEncoder,
    reader: &mut Reader<'_>,
    dynamic_offsets: &mut Vec<u32>,
    bundle_ids: &mut Vec<u32>,
) -> Result<(), String> {
    let flags = reader.read_u8("beginRenderPass.flags")?;
    if flags & !0b1 != 0 {
        return Err(format!("beginRenderPass: invalid flags 0x{flags:02x}"));
    }
    let color_count = usize::from(reader.read_u8("beginRenderPass.colorCount")?);
    let mut color_attachments = Vec::with_capacity(color_count);
    for index in 0..color_count {
        let present = reader.read_u8("beginRenderPass.colorAttachment.present")?;
        match present {
            0 => color_attachments.push(None),
            1 => {
                let view_id = reader.read_u32("beginRenderPass.colorAttachment.viewId")?;
                let resolve_target_id =
                    reader.read_u32("beginRenderPass.colorAttachment.resolveTargetId")?;
                let resolve_target_id = if resolve_target_id == 0 {
                    None
                } else {
                    Some(resolve_target_id)
                };
                let depth_slice = match reader
                    .read_u8("beginRenderPass.colorAttachment.hasDepthSlice")?
                {
                    0 => None,
                    1 => Some(reader.read_u32("beginRenderPass.colorAttachment.depthSlice")?),
                    other => {
                        return Err(format!(
                            "beginRenderPass: color attachment {index}: invalid depthSlice presence byte {other}"
                        ));
                    }
                };
                let load_byte = reader.read_u8("beginRenderPass.colorAttachment.loadOp")?;
                let load_op = load_op_name(load_byte, "beginRenderPass.colorAttachment.loadOp")?;
                let store_byte = reader.read_u8("beginRenderPass.colorAttachment.storeOp")?;
                let store_op =
                    store_op_name(store_byte, "beginRenderPass.colorAttachment.storeOp")?;
                let clear_value = if load_byte == LOAD_CLEAR || load_byte == LOAD_DISCARD {
                    convert::Color::Fields {
                        r: reader.read_f64("beginRenderPass.colorAttachment.clearValue")?,
                        g: reader.read_f64("beginRenderPass.colorAttachment.clearValue")?,
                        b: reader.read_f64("beginRenderPass.colorAttachment.clearValue")?,
                        a: reader.read_f64("beginRenderPass.colorAttachment.clearValue")?,
                    }
                } else {
                    convert::Color::Fields {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 0.0,
                    }
                };
                let resolved = commands::resolve_color_attachment(
                    device,
                    index,
                    view_id,
                    resolve_target_id,
                    load_op,
                    store_op,
                    depth_slice,
                    clear_value,
                )?;
                color_attachments.push(Some(resolved));
            }
            other => {
                return Err(format!(
                    "beginRenderPass: color attachment {index}: invalid present byte {other}"
                ));
            }
        }
    }
    let depth_stencil = if flags & 0b1 != 0 {
        let view_id = reader.read_u32("beginRenderPass.depthStencilAttachment.viewId")?;
        let ds_flags = reader.read_u8("beginRenderPass.depthStencilAttachment.flags")?;
        let ds_flags2 = reader.read_u8("beginRenderPass.depthStencilAttachment.flags2")?;
        if ds_flags2 & !0b11 != 0 {
            return Err(format!(
                "beginRenderPass: depth-stencil attachment: invalid flags2 0x{ds_flags2:02x}"
            ));
        }
        let has_depth_load = ds_flags & 0b0000_0001 != 0;
        let depth_load_is_load = ds_flags & 0b0000_0010 != 0;
        let has_depth_store = ds_flags & 0b0000_0100 != 0;
        let depth_store_is_discard = ds_flags & 0b0000_1000 != 0;
        let depth_read_only = ds_flags & 0b0001_0000 != 0;
        let has_stencil_load = ds_flags & 0b0010_0000 != 0;
        let stencil_load_is_load = ds_flags & 0b0100_0000 != 0;
        let has_stencil_store = ds_flags & 0b1000_0000 != 0;
        let stencil_store_is_discard = ds_flags2 & 0b0000_0001 != 0;
        let stencil_read_only = ds_flags2 & 0b0000_0010 != 0;
        if !has_depth_load && depth_load_is_load {
            return Err(
                "beginRenderPass: depth-stencil attachment: inconsistent depth load flags"
                    .to_owned(),
            );
        }
        if !has_depth_store && depth_store_is_discard {
            return Err(
                "beginRenderPass: depth-stencil attachment: inconsistent depth store flags"
                    .to_owned(),
            );
        }
        if !has_stencil_load && stencil_load_is_load {
            return Err(
                "beginRenderPass: depth-stencil attachment: inconsistent stencil load flags"
                    .to_owned(),
            );
        }
        if !has_stencil_store && stencil_store_is_discard {
            return Err(
                "beginRenderPass: depth-stencil attachment: inconsistent stencil store flags"
                    .to_owned(),
            );
        }
        let depth_load_op = if has_depth_load {
            Some(if depth_load_is_load { "load" } else { "clear" })
        } else {
            None
        };
        let depth_store_op = if has_depth_store {
            Some(if depth_store_is_discard {
                "discard"
            } else {
                "store"
            })
        } else {
            None
        };
        let stencil_load_op = if has_stencil_load {
            Some(if stencil_load_is_load {
                "load"
            } else {
                "clear"
            })
        } else {
            None
        };
        let stencil_store_op = if has_stencil_store {
            Some(if stencil_store_is_discard {
                "discard"
            } else {
                "store"
            })
        } else {
            None
        };
        let depth_clear_value = if has_depth_load && !depth_load_is_load {
            reader.read_f32("beginRenderPass.depthStencilAttachment.depthClearValue")?
        } else {
            1.0
        };
        let stencil_clear_value = if has_stencil_load && !stencil_load_is_load {
            reader.read_u32("beginRenderPass.depthStencilAttachment.stencilClearValue")?
        } else {
            0
        };
        Some(commands::resolve_depth_attachment(
            device,
            view_id,
            depth_load_op,
            depth_store_op,
            depth_clear_value,
            depth_read_only,
            stencil_load_op,
            stencil_store_op,
            stencil_clear_value,
            stencil_read_only,
        )?)
    } else {
        None
    };
    commands::record_render_pass_with(encoder, None, color_attachments, depth_stencil, |pass| {
        record_pass_ops(device, pass, reader, false, dynamic_offsets, bundle_ids)
    })
}

fn record_pass_ops<'a, 'r, P: commands::PassCommands<'a>>(
    device: &'a WgpuDevice,
    pass: &mut P,
    reader: &mut Reader<'r>,
    in_bundle: bool,
    dynamic_offsets: &mut Vec<u32>,
    bundle_ids: &mut Vec<u32>,
) -> Result<(), String> {
    loop {
        let op = reader.read_u8("render pass op")?;
        match op {
            END_PASS => return Ok(()),
            SET_PIPELINE => {
                let pipeline = reader.read_u32("setPipeline.pipeline")?;
                commands::record_pass_set_pipeline(device, pass, pipeline)?;
            }
            SET_BIND_GROUP => {
                let index = reader.read_u32("setBindGroup.index")?;
                let bind_group = reader.read_u32("setBindGroup.bindGroup")?;
                let count = reader.read_u16("setBindGroup.dynamicOffsetCount")?;
                read_dynamic_offsets(reader, count, dynamic_offsets)?;
                commands::record_pass_set_bind_group(
                    device,
                    pass,
                    index,
                    bind_group,
                    dynamic_offsets,
                )?;
            }
            SET_VERTEX_BUFFER => {
                let slot = reader.read_u32("setVertexBuffer.slot")?;
                let buffer = reader.read_u32("setVertexBuffer.buffer")?;
                let offset = reader.read_u64_f64("setVertexBuffer.offset")?;
                let size = reader.read_optional_u64("setVertexBuffer.size")?;
                commands::record_pass_set_vertex_buffer(device, pass, slot, buffer, offset, size)?;
            }
            SET_INDEX_BUFFER => {
                let buffer = reader.read_u32("setIndexBuffer.buffer")?;
                let format = match reader.read_u8("setIndexBuffer.format")? {
                    0 => wgpu::IndexFormat::Uint16,
                    1 => wgpu::IndexFormat::Uint32,
                    other => {
                        return Err(format!("setIndexBuffer: invalid index format byte {other}"));
                    }
                };
                let offset = reader.read_u64_f64("setIndexBuffer.offset")?;
                let size = reader.read_optional_u64("setIndexBuffer.size")?;
                commands::record_pass_set_index_buffer(device, pass, buffer, format, offset, size)?;
            }
            DRAW => {
                let vertex_count = reader.read_u32("draw.vertexCount")?;
                let instance_count = reader.read_u32("draw.instanceCount")?;
                let first_vertex = reader.read_u32("draw.firstVertex")?;
                let first_instance = reader.read_u32("draw.firstInstance")?;
                commands::record_pass_draw(
                    pass,
                    vertex_count,
                    instance_count,
                    first_vertex,
                    first_instance,
                )?;
            }
            DRAW_INDEXED => {
                let index_count = reader.read_u32("drawIndexed.indexCount")?;
                let instance_count = reader.read_u32("drawIndexed.instanceCount")?;
                let first_index = reader.read_u32("drawIndexed.firstIndex")?;
                let base_vertex = reader.read_i32("drawIndexed.baseVertex")?;
                let first_instance = reader.read_u32("drawIndexed.firstInstance")?;
                commands::record_pass_draw_indexed(
                    pass,
                    index_count,
                    instance_count,
                    first_index,
                    base_vertex,
                    first_instance,
                )?;
            }
            DRAW_INDIRECT => {
                let buffer = reader.read_u32("drawIndirect.indirectBuffer")?;
                let offset = reader.read_u64_f64("drawIndirect.indirectOffset")?;
                commands::record_pass_draw_indirect(device, pass, buffer, offset)?;
            }
            DRAW_INDEXED_INDIRECT => {
                let buffer = reader.read_u32("drawIndexedIndirect.indirectBuffer")?;
                let offset = reader.read_u64_f64("drawIndexedIndirect.indirectOffset")?;
                commands::record_pass_draw_indexed_indirect(device, pass, buffer, offset)?;
            }
            SET_VIEWPORT => {
                let x = reader.read_f32("setViewport.x")?;
                let y = reader.read_f32("setViewport.y")?;
                let width = reader.read_f32("setViewport.width")?;
                let height = reader.read_f32("setViewport.height")?;
                let min_depth = reader.read_f32("setViewport.minDepth")?;
                let max_depth = reader.read_f32("setViewport.maxDepth")?;
                commands::record_pass_set_viewport(
                    pass, x, y, width, height, min_depth, max_depth,
                )?;
            }
            SET_SCISSOR_RECT => {
                let x = reader.read_u32("setScissorRect.x")?;
                let y = reader.read_u32("setScissorRect.y")?;
                let width = reader.read_u32("setScissorRect.width")?;
                let height = reader.read_u32("setScissorRect.height")?;
                commands::record_pass_set_scissor_rect(pass, x, y, width, height)?;
            }
            SET_BLEND_CONSTANT => {
                let r = reader.read_f64("setBlendConstant.color.r")?;
                let g = reader.read_f64("setBlendConstant.color.g")?;
                let b = reader.read_f64("setBlendConstant.color.b")?;
                let a = reader.read_f64("setBlendConstant.color.a")?;
                commands::record_pass_set_blend_constant(
                    pass,
                    convert::Color::Fields { r, g, b, a },
                )?;
            }
            SET_STENCIL_REFERENCE => {
                let reference = reader.read_u32("setStencilReference.reference")?;
                commands::record_pass_set_stencil_reference(pass, reference)?;
            }
            EXECUTE_BUNDLES => {
                let count = reader.read_u32("executeBundles.count")?;
                read_u32_list(reader, count, bundle_ids, "executeBundles.bundles")?;
                commands::record_pass_execute_bundles(device, pass, bundle_ids, in_bundle)?;
            }
            other => return Err(format!("unknown render pass opcode 0x{other:02x}")),
        }
    }
}

fn record_compute_ops(
    device: &WgpuDevice,
    pass: &mut wgpu::ComputePass<'_>,
    reader: &mut Reader<'_>,
    dynamic_offsets: &mut Vec<u32>,
) -> Result<(), String> {
    loop {
        let op = reader.read_u8("compute pass op")?;
        match op {
            END_PASS => return Ok(()),
            SET_COMPUTE_PIPELINE => {
                let pipeline = reader.read_u32("setPipeline.pipeline")?;
                commands::record_compute_set_pipeline(device, pass, pipeline)?;
            }
            SET_COMPUTE_BIND_GROUP => {
                let index = reader.read_u32("setBindGroup.index")?;
                let bind_group = reader.read_u32("setBindGroup.bindGroup")?;
                let count = reader.read_u16("setBindGroup.dynamicOffsetCount")?;
                read_dynamic_offsets(reader, count, dynamic_offsets)?;
                commands::record_compute_set_bind_group(
                    device,
                    pass,
                    index,
                    bind_group,
                    dynamic_offsets,
                )?;
            }
            DISPATCH_WORKGROUPS => {
                let x = reader.read_u32("dispatchWorkgroups.x")?;
                let y = reader.read_u32("dispatchWorkgroups.y")?;
                let z = reader.read_u32("dispatchWorkgroups.z")?;
                commands::record_compute_dispatch_workgroups(pass, x, y, z);
            }
            DISPATCH_WORKGROUPS_INDIRECT => {
                let buffer = reader.read_u32("dispatchWorkgroupsIndirect.indirectBuffer")?;
                let offset = reader.read_u64_f64("dispatchWorkgroupsIndirect.indirectOffset")?;
                commands::record_compute_dispatch_workgroups_indirect(
                    device, pass, buffer, offset,
                )?;
            }
            other => return Err(format!("unknown compute pass opcode 0x{other:02x}")),
        }
    }
}
