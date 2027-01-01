//! The command batches a PixiJS renderer records: a JSON array of encoder
//! ops, each tagged `"op": "camelName"` with WebGPU's own field names and
//! defaults, recorded on a `wgpu` command encoder ([`encode`]) or a render
//! bundle encoder ([`bundle`]). A render pass carries its own ops (the pass
//! commands WebGPU records) and a compute pass its own; the rest are the
//! buffer and texture copies.
//!
//! Nothing here panics on what TS passes: every id, range and extent is
//! checked before `wgpu` sees it, and the same pass ops record into a
//! render bundle.

use std::{ops::Range, sync::Arc};

use nsh_gpu::wgpu;
use serde::Deserialize;

use super::{WgpuDevice, convert};

/// Records `ops_json` on a new command encoder of `device`'s device, and
/// finishes it.
pub(crate) fn encode(device: &WgpuDevice, ops_json: &str) -> Result<wgpu::CommandBuffer, String> {
    let ops: Vec<EncoderOp> = convert::parse("finishCommandEncoder", ops_json)?;
    let mut encoder = device
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nsh-pixijs commands"),
        });
    for op in ops {
        match op {
            EncoderOp::BeginRenderPass {
                label,
                color_attachments,
                depth_stencil_attachment,
                ops,
            } => record_render_pass(
                device,
                &mut encoder,
                label.as_deref(),
                &color_attachments,
                depth_stencil_attachment.as_ref(),
                &ops,
            )?,
            EncoderOp::BeginComputePass { label, ops } => {
                record_compute_pass(device, &mut encoder, label.as_deref(), &ops)?;
            }
            EncoderOp::CopyBufferToBuffer {
                source,
                destination,
                size,
                source_offset,
                destination_offset,
            } => {
                record_copy_buffer_to_buffer(
                    device,
                    &mut encoder,
                    source,
                    destination,
                    size,
                    source_offset,
                    destination_offset,
                )?;
            }
            EncoderOp::CopyBufferToTexture {
                source,
                destination,
                copy_size,
            } => {
                let destination = CopyTextureRef::from_convert(&destination);
                record_copy_buffer_to_texture(
                    device,
                    &mut encoder,
                    &source,
                    &destination,
                    copy_size,
                )?;
            }
            EncoderOp::CopyTextureToBuffer {
                source,
                destination,
                copy_size,
            } => {
                let source = CopyTextureRef::from_convert(&source);
                record_copy_texture_to_buffer(
                    device,
                    &mut encoder,
                    &source,
                    &destination,
                    copy_size,
                )?;
            }
            EncoderOp::CopyTextureToTexture {
                source,
                destination,
                copy_size,
            } => {
                let source = CopyTextureRef::from_convert(&source);
                let destination = CopyTextureRef::from_convert(&destination);
                record_copy_texture_to_texture(
                    device,
                    &mut encoder,
                    &source,
                    &destination,
                    copy_size,
                )?;
            }
        }
    }
    Ok(encoder.finish())
}

/// Records the pass ops of `ops_json` on a render bundle encoder made from
/// `desc`, and finishes it.
pub(crate) fn bundle(
    device: &WgpuDevice,
    desc: &convert::RenderBundleEncoderDesc,
    ops_json: &str,
) -> Result<wgpu::RenderBundle, String> {
    let ops: Vec<PassOp> = convert::parse("finishRenderBundle", ops_json)?;
    bundle_with(device, desc, |device, encoder| {
        record_pass_ops(device, encoder, &ops, true)
    })
}

/// Makes a render bundle encoder from `desc`, records ops with `record_ops`,
/// and finishes it.
pub(super) fn bundle_with<'a>(
    device: &'a WgpuDevice,
    desc: &convert::RenderBundleEncoderDesc,
    record_ops: impl FnOnce(&'a WgpuDevice, &mut wgpu::RenderBundleEncoder<'a>) -> Result<(), String>,
) -> Result<wgpu::RenderBundle, String> {
    let color_formats = desc
        .color_formats
        .iter()
        .map(|name| name.as_deref().map(convert::texture_format).transpose())
        .collect::<Result<Vec<_>, String>>()?;
    let depth_stencil = desc
        .depth_stencil_format
        .as_deref()
        .map(|name| -> Result<wgpu::RenderBundleDepthStencil, String> {
            Ok(wgpu::RenderBundleDepthStencil {
                format: convert::texture_format(name)?,
                depth_read_only: desc.depth_read_only,
                stencil_read_only: desc.stencil_read_only,
            })
        })
        .transpose()?;
    let mut encoder =
        device
            .device()
            .create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                label: desc.label.as_deref(),
                color_formats: &color_formats,
                depth_stencil,
                sample_count: desc.sample_count,
                multiview: None,
            });
    record_ops(device, &mut encoder)?;
    Ok(encoder.finish(&wgpu::RenderBundleDescriptor {
        label: desc.label.as_deref(),
    }))
}

/// A texture copy destination/source as the shared copy helpers read it.
pub(super) struct CopyTextureRef<'a> {
    pub(super) texture: u32,
    pub(super) mip_level: u32,
    pub(super) origin: convert::Origin,
    pub(super) aspect: Option<&'a str>,
}

impl<'a> CopyTextureRef<'a> {
    fn from_convert(copy: &'a convert::ImageCopyTexture) -> Self {
        Self {
            texture: copy.texture,
            mip_level: copy.mip_level,
            origin: copy.origin.clone(),
            aspect: copy.aspect.as_deref(),
        }
    }
}

/// Records `copyBufferToBuffer`, shared by the JSON and binary encoders.
pub(super) fn record_copy_buffer_to_buffer(
    device: &WgpuDevice,
    encoder: &mut wgpu::CommandEncoder,
    source: u32,
    destination: u32,
    size: u64,
    source_offset: u64,
    destination_offset: u64,
) -> Result<(), String> {
    let source_buffer = device.buffer(source)?;
    let destination_buffer = device.buffer(destination)?;
    if size == 0 {
        return Err("copyBufferToBuffer: size is at least 1 byte".to_owned());
    }
    if !size.is_multiple_of(4) {
        return Err(format!(
            "copyBufferToBuffer: size {size} is not a multiple of 4 bytes"
        ));
    }
    if !source_offset.is_multiple_of(4) {
        return Err(format!(
            "copyBufferToBuffer: sourceOffset {source_offset} is not a multiple of 4 bytes"
        ));
    }
    if !destination_offset.is_multiple_of(4) {
        return Err(format!(
            "copyBufferToBuffer: destinationOffset {destination_offset} is not a multiple of 4 bytes"
        ));
    }
    let source_end = source_offset.checked_add(size).ok_or_else(|| {
        format!("copyBufferToBuffer: sourceOffset {source_offset} plus size {size} overflows")
    })?;
    if source_end > source_buffer.size() {
        return Err(format!(
            "copyBufferToBuffer: sourceOffset {source_offset} plus size {size} runs past the end of buffer {source} ({} bytes)",
            source_buffer.size()
        ));
    }
    let destination_end = destination_offset.checked_add(size).ok_or_else(|| {
        format!(
            "copyBufferToBuffer: destinationOffset {destination_offset} plus size {size} overflows"
        )
    })?;
    if destination_end > destination_buffer.size() {
        return Err(format!(
            "copyBufferToBuffer: destinationOffset {destination_offset} plus size {size} runs past the end of buffer {destination} ({} bytes)",
            destination_buffer.size()
        ));
    }
    encoder.copy_buffer_to_buffer(
        source_buffer.as_ref(),
        source_offset,
        destination_buffer.as_ref(),
        destination_offset,
        size,
    );
    Ok(())
}

/// Records `copyBufferToTexture`, shared by the JSON and binary encoders.
pub(super) fn record_copy_buffer_to_texture(
    device: &WgpuDevice,
    encoder: &mut wgpu::CommandEncoder,
    source: &convert::ImageCopyBuffer,
    destination: &CopyTextureRef<'_>,
    copy_size: convert::Extent,
) -> Result<(), String> {
    let size = copy_extent("copyBufferToTexture", copy_size)?;
    let source_buffer = device.buffer(source.buffer)?;
    let destination_info =
        copy_texture_info(device, destination, size, "copyBufferToTexture destination")?;
    encoder.copy_buffer_to_texture(
        wgpu::TexelCopyBufferInfo {
            buffer: source_buffer.as_ref(),
            layout: source.layout(),
        },
        destination_info,
        size,
    );
    Ok(())
}

/// Records `copyTextureToBuffer`, shared by the JSON and binary encoders.
pub(super) fn record_copy_texture_to_buffer(
    device: &WgpuDevice,
    encoder: &mut wgpu::CommandEncoder,
    source: &CopyTextureRef<'_>,
    destination: &convert::ImageCopyBuffer,
    copy_size: convert::Extent,
) -> Result<(), String> {
    let size = copy_extent("copyTextureToBuffer", copy_size)?;
    let source_info = copy_texture_info(device, source, size, "copyTextureToBuffer source")?;
    let destination_buffer = device.buffer(destination.buffer)?;
    encoder.copy_texture_to_buffer(
        source_info,
        wgpu::TexelCopyBufferInfo {
            buffer: destination_buffer.as_ref(),
            layout: destination.layout(),
        },
        size,
    );
    Ok(())
}

/// Records `copyTextureToTexture`, shared by the JSON and binary encoders.
pub(super) fn record_copy_texture_to_texture(
    device: &WgpuDevice,
    encoder: &mut wgpu::CommandEncoder,
    source: &CopyTextureRef<'_>,
    destination: &CopyTextureRef<'_>,
    copy_size: convert::Extent,
) -> Result<(), String> {
    let size = copy_extent("copyTextureToTexture", copy_size)?;
    let source_info = copy_texture_info(device, source, size, "copyTextureToTexture source")?;
    let destination_info = copy_texture_info(
        device,
        destination,
        size,
        "copyTextureToTexture destination",
    )?;
    encoder.copy_texture_to_texture(source_info, destination_info, size);
    Ok(())
}

// --- The JSON shapes -------------------------------------------------------------------------

/// A color attachment of a render pass, every field as WebGPU names it.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ColorAttachment {
    view_id: u32,
    resolve_target_id: Option<u32>,
    load_op: Option<String>,
    store_op: Option<String>,
    /// Which depth slice of a 3D view the pass renders into (`None`: a 1D/2D view).
    depth_slice: Option<u32>,
    #[serde(default = "transparent_black")]
    clear_value: convert::Color,
}

/// The clear value WebGPU leaves out: transparent black.
fn transparent_black() -> convert::Color {
    convert::Color::Fields {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    }
}

/// The depth-stencil attachment of a render pass.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DepthAttachment {
    view_id: u32,
    depth_load_op: Option<String>,
    depth_store_op: Option<String>,
    #[serde(default = "one_f32")]
    depth_clear_value: f32,
    #[serde(default)]
    depth_read_only: bool,
    stencil_load_op: Option<String>,
    stencil_store_op: Option<String>,
    #[serde(default)]
    stencil_clear_value: u32,
    #[serde(default)]
    stencil_read_only: bool,
}

fn one_f32() -> f32 {
    1.0
}

fn one_u32() -> u32 {
    1
}

/// An op of a render pass.
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "camelCase")]
enum PassOp {
    #[serde(rename_all = "camelCase")]
    SetViewport {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
    },
    #[serde(rename_all = "camelCase")]
    SetScissorRect {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    #[serde(rename_all = "camelCase")]
    SetStencilReference { reference: u32 },
    #[serde(rename_all = "camelCase")]
    SetBlendConstant { color: convert::Color },
    #[serde(rename_all = "camelCase")]
    SetPipeline { pipeline: u32 },
    #[serde(rename_all = "camelCase")]
    SetVertexBuffer {
        slot: u32,
        buffer: u32,
        #[serde(default)]
        offset: u64,
        size: Option<u64>,
    },
    #[serde(rename_all = "camelCase")]
    SetIndexBuffer {
        buffer: u32,
        format: String,
        #[serde(default)]
        offset: u64,
        size: Option<u64>,
    },
    #[serde(rename_all = "camelCase")]
    SetBindGroup {
        index: u32,
        bind_group: u32,
        #[serde(default)]
        dynamic_offsets: Vec<u32>,
    },
    #[serde(rename_all = "camelCase")]
    Draw {
        vertex_count: u32,
        #[serde(default = "one_u32")]
        instance_count: u32,
        #[serde(default)]
        first_vertex: u32,
        #[serde(default)]
        first_instance: u32,
    },
    #[serde(rename_all = "camelCase")]
    DrawIndexed {
        index_count: u32,
        #[serde(default = "one_u32")]
        instance_count: u32,
        #[serde(default)]
        first_index: u32,
        #[serde(default)]
        base_vertex: i32,
        #[serde(default)]
        first_instance: u32,
    },
    #[serde(rename_all = "camelCase")]
    DrawIndirect {
        indirect_buffer: u32,
        #[serde(default)]
        indirect_offset: u64,
    },
    #[serde(rename_all = "camelCase")]
    DrawIndexedIndirect {
        indirect_buffer: u32,
        #[serde(default)]
        indirect_offset: u64,
    },
    #[serde(rename_all = "camelCase")]
    ExecuteBundles { bundles: Vec<u32> },
}

/// An op of a compute pass.
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "camelCase")]
enum ComputeOp {
    #[serde(rename_all = "camelCase")]
    SetPipeline { pipeline: u32 },
    #[serde(rename_all = "camelCase")]
    SetBindGroup {
        index: u32,
        bind_group: u32,
        #[serde(default)]
        dynamic_offsets: Vec<u32>,
    },
    #[serde(rename_all = "camelCase")]
    DispatchWorkgroups {
        x: u32,
        #[serde(default = "one_u32")]
        y: u32,
        #[serde(default = "one_u32")]
        z: u32,
    },
    #[serde(rename_all = "camelCase")]
    DispatchWorkgroupsIndirect {
        indirect_buffer: u32,
        #[serde(default)]
        indirect_offset: u64,
    },
}

/// An op of a command encoder.
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "camelCase")]
enum EncoderOp {
    #[serde(rename = "beginRenderPass", rename_all = "camelCase")]
    BeginRenderPass {
        label: Option<String>,
        color_attachments: Vec<Option<ColorAttachment>>,
        depth_stencil_attachment: Option<DepthAttachment>,
        ops: Vec<PassOp>,
    },
    #[serde(rename = "beginComputePass", rename_all = "camelCase")]
    BeginComputePass {
        label: Option<String>,
        ops: Vec<ComputeOp>,
    },
    #[serde(rename = "copyBufferToBuffer", rename_all = "camelCase")]
    CopyBufferToBuffer {
        source: u32,
        destination: u32,
        size: u64,
        #[serde(default)]
        source_offset: u64,
        #[serde(default)]
        destination_offset: u64,
    },
    #[serde(rename = "copyBufferToTexture", rename_all = "camelCase")]
    CopyBufferToTexture {
        source: convert::ImageCopyBuffer,
        destination: convert::ImageCopyTexture,
        copy_size: convert::Extent,
    },
    #[serde(rename = "copyTextureToBuffer", rename_all = "camelCase")]
    CopyTextureToBuffer {
        source: convert::ImageCopyTexture,
        destination: convert::ImageCopyBuffer,
        copy_size: convert::Extent,
    },
    #[serde(rename = "copyTextureToTexture", rename_all = "camelCase")]
    CopyTextureToTexture {
        source: convert::ImageCopyTexture,
        destination: convert::ImageCopyTexture,
        copy_size: convert::Extent,
    },
}

// --- Recording --------------------------------------------------------------------------------

/// The pass commands both a render pass and a render bundle encoder record.
pub(super) trait PassCommands<'a> {
    fn set_pipeline(&mut self, pipeline: &'a wgpu::RenderPipeline);
    fn set_bind_group(&mut self, index: u32, bind_group: &wgpu::BindGroup, offsets: &[u32]);
    fn set_vertex_buffer(&mut self, slot: u32, buffer: &'a wgpu::Buffer, range: Range<u64>);
    fn set_index_buffer(
        &mut self,
        buffer: &'a wgpu::Buffer,
        range: Range<u64>,
        format: wgpu::IndexFormat,
    );
    fn set_viewport(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    ) -> Result<(), String>;
    fn set_scissor_rect(&mut self, x: u32, y: u32, width: u32, height: u32) -> Result<(), String>;
    fn set_stencil_reference(&mut self, reference: u32) -> Result<(), String>;
    fn set_blend_constant(&mut self, color: wgpu::Color) -> Result<(), String>;
    fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>);
    fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>);
    fn draw_indirect(&mut self, buffer: &'a wgpu::Buffer, offset: u64);
    fn draw_indexed_indirect(&mut self, buffer: &'a wgpu::Buffer, offset: u64);
    fn execute_bundles(&mut self, bundles: &[&wgpu::RenderBundle]) -> Result<(), String>;
}

impl<'a> PassCommands<'a> for wgpu::RenderPass<'_> {
    fn set_pipeline(&mut self, pipeline: &'a wgpu::RenderPipeline) {
        self.set_pipeline(pipeline);
    }

    fn set_bind_group(&mut self, index: u32, bind_group: &wgpu::BindGroup, offsets: &[u32]) {
        self.set_bind_group(index, bind_group, offsets);
    }

    fn set_vertex_buffer(&mut self, slot: u32, buffer: &'a wgpu::Buffer, range: Range<u64>) {
        self.set_vertex_buffer(slot, buffer.slice(range));
    }

    fn set_index_buffer(
        &mut self,
        buffer: &'a wgpu::Buffer,
        range: Range<u64>,
        format: wgpu::IndexFormat,
    ) {
        self.set_index_buffer(buffer.slice(range), format);
    }

    fn set_viewport(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    ) -> Result<(), String> {
        if min_depth != 0.0 || max_depth != 1.0 {
            return Err(format!(
                "setViewport: depth bounds other than 0..1 are not supported (got {min_depth}..{max_depth})"
            ));
        }
        self.set_viewport(x, y, width, height, min_depth, max_depth);
        Ok(())
    }

    fn set_scissor_rect(&mut self, x: u32, y: u32, width: u32, height: u32) -> Result<(), String> {
        self.set_scissor_rect(x, y, width, height);
        Ok(())
    }

    fn set_stencil_reference(&mut self, reference: u32) -> Result<(), String> {
        self.set_stencil_reference(reference);
        Ok(())
    }

    fn set_blend_constant(&mut self, color: wgpu::Color) -> Result<(), String> {
        self.set_blend_constant(color);
        Ok(())
    }

    fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.draw(vertices, instances);
    }

    fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        self.draw_indexed(indices, base_vertex, instances);
    }

    fn draw_indirect(&mut self, buffer: &'a wgpu::Buffer, offset: u64) {
        self.draw_indirect(buffer, offset);
    }

    fn draw_indexed_indirect(&mut self, buffer: &'a wgpu::Buffer, offset: u64) {
        self.draw_indexed_indirect(buffer, offset);
    }

    fn execute_bundles(&mut self, bundles: &[&wgpu::RenderBundle]) -> Result<(), String> {
        self.execute_bundles(bundles.iter().copied());
        Ok(())
    }
}

impl<'a> PassCommands<'a> for wgpu::RenderBundleEncoder<'a> {
    fn set_pipeline(&mut self, pipeline: &'a wgpu::RenderPipeline) {
        self.set_pipeline(pipeline);
    }

    fn set_bind_group(&mut self, index: u32, bind_group: &wgpu::BindGroup, offsets: &[u32]) {
        self.set_bind_group(index, bind_group, offsets);
    }

    fn set_vertex_buffer(&mut self, slot: u32, buffer: &'a wgpu::Buffer, range: Range<u64>) {
        let slice: wgpu::BufferSlice<'a> = buffer.slice(range);
        self.set_vertex_buffer(slot, slice);
    }

    fn set_index_buffer(
        &mut self,
        buffer: &'a wgpu::Buffer,
        range: Range<u64>,
        format: wgpu::IndexFormat,
    ) {
        let slice: wgpu::BufferSlice<'a> = buffer.slice(range);
        self.set_index_buffer(slice, format);
    }

    fn set_viewport(
        &mut self,
        _x: f32,
        _y: f32,
        _width: f32,
        _height: f32,
        _min_depth: f32,
        _max_depth: f32,
    ) -> Result<(), String> {
        Err("setViewport is not recorded into a render bundle: wgpu has no set_viewport on its render bundle encoder".to_owned())
    }

    fn set_scissor_rect(
        &mut self,
        _x: u32,
        _y: u32,
        _width: u32,
        _height: u32,
    ) -> Result<(), String> {
        Err("setScissorRect is not recorded into a render bundle: wgpu has no set_scissor_rect on its render bundle encoder".to_owned())
    }

    fn set_stencil_reference(&mut self, _reference: u32) -> Result<(), String> {
        Err("setStencilReference is not recorded into a render bundle: wgpu has no set_stencil_reference on its render bundle encoder".to_owned())
    }

    fn set_blend_constant(&mut self, _color: wgpu::Color) -> Result<(), String> {
        Err("setBlendConstant is not recorded into a render bundle: wgpu has no set_blend_constant on its render bundle encoder".to_owned())
    }

    fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.draw(vertices, instances);
    }

    fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        self.draw_indexed(indices, base_vertex, instances);
    }

    fn draw_indirect(&mut self, buffer: &'a wgpu::Buffer, offset: u64) {
        self.draw_indirect(buffer, offset);
    }

    fn draw_indexed_indirect(&mut self, buffer: &'a wgpu::Buffer, offset: u64) {
        self.draw_indexed_indirect(buffer, offset);
    }

    fn execute_bundles(&mut self, _bundles: &[&wgpu::RenderBundle]) -> Result<(), String> {
        Err("executeBundles is not recorded into a render bundle".to_owned())
    }
}

/// A color attachment resolved to `wgpu`'s views and operations.
pub(super) struct ResolvedColorAttachment {
    view: Arc<wgpu::TextureView>,
    resolve_target: Option<Arc<wgpu::TextureView>>,
    depth_slice: Option<u32>,
    ops: wgpu::Operations<wgpu::Color>,
}

/// A depth-stencil attachment resolved to `wgpu`'s view and operations.
pub(super) struct ResolvedDepthAttachment {
    view: Arc<wgpu::TextureView>,
    depth_ops: Option<wgpu::Operations<f32>>,
    stencil_ops: Option<wgpu::Operations<u32>>,
}

/// Checks a vertex or index buffer slice and turns it into a range.
fn buffer_range(
    what: &str,
    id: u32,
    buffer: &wgpu::Buffer,
    offset: u64,
    size: Option<u64>,
) -> Result<Range<u64>, String> {
    let total = buffer.size();
    if offset > total {
        return Err(format!(
            "{what}: offset {offset} runs past the end of buffer {id} ({total} bytes)"
        ));
    }
    let end = match size {
        Some(0) => {
            return Err(format!("{what}: the slice of buffer {id} has size 0"));
        }
        Some(size) => {
            let end = offset
                .checked_add(size)
                .ok_or_else(|| format!("{what}: offset {offset} plus size {size} overflows"))?;
            if end > total {
                return Err(format!(
                    "{what}: the slice {offset}..{end} runs past the end of buffer {id} ({total} bytes)"
                ));
            }
            end
        }
        None => {
            if offset == total {
                return Err(format!("{what}: the slice of buffer {id} is empty"));
            }
            total
        }
    };
    Ok(offset..end)
}

/// Resolves a color attachment, shared by the JSON and binary encoders.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_color_attachment(
    device: &WgpuDevice,
    index: usize,
    view_id: u32,
    resolve_target_id: Option<u32>,
    load_op: Option<&str>,
    store_op: Option<&str>,
    depth_slice: Option<u32>,
    clear_value: convert::Color,
) -> Result<ResolvedColorAttachment, String> {
    let view = Arc::clone(&device.view(view_id)?.raw);
    let resolve_target = resolve_target_id
        .map(|id| device.view(id).map(|view| Arc::clone(&view.raw)))
        .transpose()?;
    let load = load_op.ok_or_else(|| format!("color attachment {index}: loadOp is required"))?;
    let store = store_op.ok_or_else(|| format!("color attachment {index}: storeOp is required"))?;
    let load = convert::load_op(load).map_err(|e| format!("color attachment {index}: {e}"))?;
    let store = convert::store_op(store).map_err(|e| format!("color attachment {index}: {e}"))?;
    let clear = clear_value
        .to_wgpu()
        .map_err(|e| format!("color attachment {index}: {e}"))?;
    Ok(ResolvedColorAttachment {
        view,
        resolve_target,
        depth_slice,
        ops: wgpu::Operations {
            load: convert::load_op_wgpu(load, clear),
            store,
        },
    })
}

/// Resolves a depth-stencil attachment, shared by the JSON and binary encoders.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_depth_attachment(
    device: &WgpuDevice,
    view_id: u32,
    depth_load_op: Option<&str>,
    depth_store_op: Option<&str>,
    depth_clear_value: f32,
    depth_read_only: bool,
    stencil_load_op: Option<&str>,
    stencil_store_op: Option<&str>,
    stencil_clear_value: u32,
    stencil_read_only: bool,
) -> Result<ResolvedDepthAttachment, String> {
    let view_res = device.view(view_id)?;
    let format = view_res.format;
    let view = Arc::clone(&view_res.raw);
    // wgpu spells a read-only attachment as `None` operations (the
    // channel is sampled in the pass, never written).
    let depth_ops = if !format.has_depth_aspect() || depth_read_only {
        None
    } else {
        let load = depth_load_op.ok_or("depth-stencil attachment: depthLoadOp is required")?;
        let store = depth_store_op.ok_or("depth-stencil attachment: depthStoreOp is required")?;
        Some(wgpu::Operations {
            load: convert::load_op_wgpu(convert::load_op(load)?, depth_clear_value),
            store: convert::store_op(store)?,
        })
    };
    let stencil_ops = if !format.has_stencil_aspect() || stencil_read_only {
        None
    } else {
        let load = stencil_load_op.ok_or("depth-stencil attachment: stencilLoadOp is required")?;
        let store =
            stencil_store_op.ok_or("depth-stencil attachment: stencilStoreOp is required")?;
        Some(wgpu::Operations {
            load: convert::load_op_wgpu(convert::load_op(load)?, stencil_clear_value),
            store: convert::store_op(store)?,
        })
    };
    Ok(ResolvedDepthAttachment {
        view,
        depth_ops,
        stencil_ops,
    })
}

pub(super) fn record_pass_set_viewport<'a>(
    pass: &mut impl PassCommands<'a>,
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    min_depth: f32,
    max_depth: f32,
) -> Result<(), String> {
    pass.set_viewport(x, y, width, height, min_depth, max_depth)
}

pub(super) fn record_pass_set_scissor_rect<'a>(
    pass: &mut impl PassCommands<'a>,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> Result<(), String> {
    pass.set_scissor_rect(x, y, width, height)
}

pub(super) fn record_pass_set_stencil_reference<'a>(
    pass: &mut impl PassCommands<'a>,
    reference: u32,
) -> Result<(), String> {
    pass.set_stencil_reference(reference)
}

pub(super) fn record_pass_set_blend_constant<'a>(
    pass: &mut impl PassCommands<'a>,
    color: convert::Color,
) -> Result<(), String> {
    pass.set_blend_constant(color.to_wgpu()?)?;
    Ok(())
}

pub(super) fn record_pass_set_pipeline<'a>(
    device: &'a WgpuDevice,
    pass: &mut impl PassCommands<'a>,
    pipeline: u32,
) -> Result<(), String> {
    let pipeline = device.render_pipeline(pipeline)?;
    pass.set_pipeline(pipeline.as_ref());
    Ok(())
}

pub(super) fn record_pass_set_vertex_buffer<'a>(
    device: &'a WgpuDevice,
    pass: &mut impl PassCommands<'a>,
    slot: u32,
    buffer: u32,
    offset: u64,
    size: Option<u64>,
) -> Result<(), String> {
    let handle = device.buffer(buffer)?;
    let range = buffer_range("setVertexBuffer", buffer, handle, offset, size)?;
    pass.set_vertex_buffer(slot, handle.as_ref(), range);
    Ok(())
}

pub(super) fn record_pass_set_index_buffer<'a>(
    device: &'a WgpuDevice,
    pass: &mut impl PassCommands<'a>,
    buffer: u32,
    format: wgpu::IndexFormat,
    offset: u64,
    size: Option<u64>,
) -> Result<(), String> {
    let handle = device.buffer(buffer)?;
    let range = buffer_range("setIndexBuffer", buffer, handle, offset, size)?;
    pass.set_index_buffer(handle.as_ref(), range, format);
    Ok(())
}

pub(super) fn record_pass_set_bind_group<'a>(
    device: &'a WgpuDevice,
    pass: &mut impl PassCommands<'a>,
    index: u32,
    bind_group: u32,
    dynamic_offsets: &[u32],
) -> Result<(), String> {
    let bind_group = device.bind_group(bind_group)?;
    pass.set_bind_group(index, bind_group.as_ref(), dynamic_offsets);
    Ok(())
}

pub(super) fn record_pass_draw<'a>(
    pass: &mut impl PassCommands<'a>,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
) -> Result<(), String> {
    let vertices_end = first_vertex.checked_add(vertex_count).ok_or_else(|| {
        format!("draw: firstVertex {first_vertex} plus vertexCount {vertex_count} overflows")
    })?;
    let instances_end = first_instance.checked_add(instance_count).ok_or_else(|| {
        format!(
            "draw: firstInstance {first_instance} plus instanceCount {instance_count} overflows"
        )
    })?;
    pass.draw(first_vertex..vertices_end, first_instance..instances_end);
    Ok(())
}

pub(super) fn record_pass_draw_indexed<'a>(
    pass: &mut impl PassCommands<'a>,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
) -> Result<(), String> {
    let indices_end = first_index.checked_add(index_count).ok_or_else(|| {
        format!("drawIndexed: firstIndex {first_index} plus indexCount {index_count} overflows")
    })?;
    let instances_end = first_instance.checked_add(instance_count).ok_or_else(|| {
        format!(
            "drawIndexed: firstInstance {first_instance} plus instanceCount {instance_count} overflows"
        )
    })?;
    pass.draw_indexed(
        first_index..indices_end,
        base_vertex,
        first_instance..instances_end,
    );
    Ok(())
}

pub(super) fn record_pass_draw_indirect<'a>(
    device: &'a WgpuDevice,
    pass: &mut impl PassCommands<'a>,
    indirect_buffer: u32,
    indirect_offset: u64,
) -> Result<(), String> {
    let buffer = device.buffer(indirect_buffer)?;
    pass.draw_indirect(buffer.as_ref(), indirect_offset);
    Ok(())
}

pub(super) fn record_pass_draw_indexed_indirect<'a>(
    device: &'a WgpuDevice,
    pass: &mut impl PassCommands<'a>,
    indirect_buffer: u32,
    indirect_offset: u64,
) -> Result<(), String> {
    let buffer = device.buffer(indirect_buffer)?;
    pass.draw_indexed_indirect(buffer.as_ref(), indirect_offset);
    Ok(())
}

pub(super) fn record_pass_execute_bundles<'a>(
    device: &'a WgpuDevice,
    pass: &mut impl PassCommands<'a>,
    bundles: &[u32],
    in_bundle: bool,
) -> Result<(), String> {
    if in_bundle {
        return Err("executeBundles is not recorded into a render bundle".to_owned());
    }
    let bundles = bundles
        .iter()
        .map(|id| device.bundle(*id).map(Arc::clone))
        .collect::<Result<Vec<_>, String>>()?;
    let refs = bundles.iter().map(Arc::as_ref).collect::<Vec<_>>();
    pass.execute_bundles(&refs)?;
    Ok(())
}

/// Records `ops` on a render pass or render bundle encoder.
fn record_pass_ops<'a>(
    device: &'a WgpuDevice,
    pass: &mut impl PassCommands<'a>,
    ops: &[PassOp],
    in_bundle: bool,
) -> Result<(), String> {
    for op in ops {
        match op {
            PassOp::SetViewport {
                x,
                y,
                width,
                height,
            } => record_pass_set_viewport(pass, *x, *y, *width, *height, 0.0, 1.0)?,
            PassOp::SetScissorRect {
                x,
                y,
                width,
                height,
            } => record_pass_set_scissor_rect(pass, *x, *y, *width, *height)?,
            PassOp::SetStencilReference { reference } => {
                record_pass_set_stencil_reference(pass, *reference)?;
            }
            PassOp::SetBlendConstant { color } => {
                record_pass_set_blend_constant(pass, color.clone())?;
            }
            PassOp::SetPipeline { pipeline } => {
                record_pass_set_pipeline(device, pass, *pipeline)?;
            }
            PassOp::SetVertexBuffer {
                slot,
                buffer,
                offset,
                size,
            } => {
                record_pass_set_vertex_buffer(device, pass, *slot, *buffer, *offset, *size)?;
            }
            PassOp::SetIndexBuffer {
                buffer,
                format,
                offset,
                size,
            } => {
                let format = convert::index_format(format)?;
                record_pass_set_index_buffer(device, pass, *buffer, format, *offset, *size)?;
            }
            PassOp::SetBindGroup {
                index,
                bind_group,
                dynamic_offsets,
            } => {
                record_pass_set_bind_group(device, pass, *index, *bind_group, dynamic_offsets)?;
            }
            PassOp::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                record_pass_draw(
                    pass,
                    *vertex_count,
                    *instance_count,
                    *first_vertex,
                    *first_instance,
                )?;
            }
            PassOp::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            } => {
                record_pass_draw_indexed(
                    pass,
                    *index_count,
                    *instance_count,
                    *first_index,
                    *base_vertex,
                    *first_instance,
                )?;
            }
            PassOp::DrawIndirect {
                indirect_buffer,
                indirect_offset,
            } => {
                record_pass_draw_indirect(device, pass, *indirect_buffer, *indirect_offset)?;
            }
            PassOp::DrawIndexedIndirect {
                indirect_buffer,
                indirect_offset,
            } => {
                record_pass_draw_indexed_indirect(
                    device,
                    pass,
                    *indirect_buffer,
                    *indirect_offset,
                )?;
            }
            PassOp::ExecuteBundles { bundles } => {
                record_pass_execute_bundles(device, pass, bundles, in_bundle)?;
            }
        }
    }
    Ok(())
}

/// Begins a render pass with already-resolved attachments and records ops
/// with `record_ops`.
pub(super) fn record_render_pass_with(
    encoder: &mut wgpu::CommandEncoder,
    label: Option<&str>,
    color_attachments: Vec<Option<ResolvedColorAttachment>>,
    depth_stencil: Option<ResolvedDepthAttachment>,
    record_ops: impl FnOnce(&mut wgpu::RenderPass<'_>) -> Result<(), String>,
) -> Result<(), String> {
    let color_refs = color_attachments
        .iter()
        .map(|attachment| {
            attachment
                .as_ref()
                .map(|attachment| wgpu::RenderPassColorAttachment {
                    view: attachment.view.as_ref(),
                    depth_slice: attachment.depth_slice,
                    resolve_target: attachment.resolve_target.as_ref().map(Arc::as_ref),
                    ops: attachment.ops,
                })
        })
        .collect::<Vec<_>>();
    let depth_ref =
        depth_stencil
            .as_ref()
            .map(|attachment| wgpu::RenderPassDepthStencilAttachment {
                view: attachment.view.as_ref(),
                depth_ops: attachment.depth_ops,
                stencil_ops: attachment.stencil_ops,
            });
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label,
        color_attachments: &color_refs,
        depth_stencil_attachment: depth_ref,
        ..Default::default()
    });
    record_ops(&mut pass)?;
    drop(pass);
    Ok(())
}

/// Records a render pass op on `encoder` (JSON path).
fn record_render_pass(
    device: &WgpuDevice,
    encoder: &mut wgpu::CommandEncoder,
    label: Option<&str>,
    attachments: &[Option<ColorAttachment>],
    depth: Option<&DepthAttachment>,
    ops: &[PassOp],
) -> Result<(), String> {
    let mut color_attachments = Vec::with_capacity(attachments.len());
    for (index, attachment) in attachments.iter().enumerate() {
        let Some(attachment) = attachment else {
            color_attachments.push(None);
            continue;
        };
        color_attachments.push(Some(resolve_color_attachment(
            device,
            index,
            attachment.view_id,
            attachment.resolve_target_id,
            attachment.load_op.as_deref(),
            attachment.store_op.as_deref(),
            attachment.depth_slice,
            attachment.clear_value.clone(),
        )?));
    }
    let depth_stencil = match depth {
        None => None,
        Some(attachment) => Some(resolve_depth_attachment(
            device,
            attachment.view_id,
            attachment.depth_load_op.as_deref(),
            attachment.depth_store_op.as_deref(),
            attachment.depth_clear_value,
            attachment.depth_read_only,
            attachment.stencil_load_op.as_deref(),
            attachment.stencil_store_op.as_deref(),
            attachment.stencil_clear_value,
            attachment.stencil_read_only,
        )?),
    };
    record_render_pass_with(encoder, label, color_attachments, depth_stencil, |pass| {
        record_pass_ops(device, pass, ops, false)
    })
}

pub(super) fn record_compute_set_pipeline(
    device: &WgpuDevice,
    pass: &mut wgpu::ComputePass<'_>,
    pipeline: u32,
) -> Result<(), String> {
    let pipeline = device.compute_pipeline(pipeline)?;
    pass.set_pipeline(pipeline.as_ref());
    Ok(())
}

pub(super) fn record_compute_set_bind_group(
    device: &WgpuDevice,
    pass: &mut wgpu::ComputePass<'_>,
    index: u32,
    bind_group: u32,
    dynamic_offsets: &[u32],
) -> Result<(), String> {
    let bind_group = device.bind_group(bind_group)?;
    pass.set_bind_group(index, bind_group.as_ref(), dynamic_offsets);
    Ok(())
}

pub(super) fn record_compute_dispatch_workgroups(
    pass: &mut wgpu::ComputePass<'_>,
    x: u32,
    y: u32,
    z: u32,
) {
    pass.dispatch_workgroups(x, y, z);
}

pub(super) fn record_compute_dispatch_workgroups_indirect(
    device: &WgpuDevice,
    pass: &mut wgpu::ComputePass<'_>,
    indirect_buffer: u32,
    indirect_offset: u64,
) -> Result<(), String> {
    let buffer = device.buffer(indirect_buffer)?;
    pass.dispatch_workgroups_indirect(buffer.as_ref(), indirect_offset);
    Ok(())
}

/// Begins a compute pass and records ops with `record_ops`.
pub(super) fn record_compute_pass_with(
    encoder: &mut wgpu::CommandEncoder,
    label: Option<&str>,
    record_ops: impl FnOnce(&mut wgpu::ComputePass<'_>) -> Result<(), String>,
) -> Result<(), String> {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label,
        ..Default::default()
    });
    record_ops(&mut pass)?;
    drop(pass);
    Ok(())
}

/// Records a compute pass op on `encoder` (JSON path).
fn record_compute_pass(
    device: &WgpuDevice,
    encoder: &mut wgpu::CommandEncoder,
    label: Option<&str>,
    ops: &[ComputeOp],
) -> Result<(), String> {
    record_compute_pass_with(encoder, label, |pass| {
        for op in ops {
            match op {
                ComputeOp::SetPipeline { pipeline } => {
                    record_compute_set_pipeline(device, pass, *pipeline)?;
                }
                ComputeOp::SetBindGroup {
                    index,
                    bind_group,
                    dynamic_offsets,
                } => {
                    record_compute_set_bind_group(
                        device,
                        pass,
                        *index,
                        *bind_group,
                        dynamic_offsets,
                    )?;
                }
                ComputeOp::DispatchWorkgroups { x, y, z } => {
                    record_compute_dispatch_workgroups(pass, *x, *y, *z);
                }
                ComputeOp::DispatchWorkgroupsIndirect {
                    indirect_buffer,
                    indirect_offset,
                } => {
                    record_compute_dispatch_workgroups_indirect(
                        device,
                        pass,
                        *indirect_buffer,
                        *indirect_offset,
                    )?;
                }
            }
        }
        Ok(())
    })
}

/// A copy extent, non-zero in every dimension.
fn copy_extent(what: &str, extent: convert::Extent) -> Result<wgpu::Extent3d, String> {
    let size = extent.to_wgpu().map_err(|e| format!("{what}: {e}"))?;
    if size.width == 0 || size.height == 0 || size.depth_or_array_layers == 0 {
        return Err(format!("{what}: copySize is at least 1 in every dimension"));
    }
    Ok(size)
}

/// The `TexelCopyTextureInfo` of `copy`, checked against the mip level it
/// names for a copy of `size`.
fn copy_texture_info<'a>(
    device: &'a WgpuDevice,
    copy: &CopyTextureRef<'_>,
    size: wgpu::Extent3d,
    what: &str,
) -> Result<wgpu::TexelCopyTextureInfo<'a>, String> {
    let texture = device.texture(copy.texture)?;
    if copy.mip_level >= texture.mip_level_count {
        return Err(format!(
            "{what}: texture {} has {} mip levels: none at mip level {}",
            copy.texture, texture.mip_level_count, copy.mip_level
        ));
    }
    let origin = copy
        .origin
        .clone()
        .to_wgpu()
        .map_err(|e| format!("{what}: {e}"))?;
    let mip = texture.mip_physical_size(copy.mip_level);
    let inside = origin
        .x
        .checked_add(size.width)
        .is_some_and(|end| end <= mip.width)
        && origin
            .y
            .checked_add(size.height)
            .is_some_and(|end| end <= mip.height)
        && origin
            .z
            .checked_add(size.depth_or_array_layers)
            .is_some_and(|end| end <= mip.depth_or_array_layers);
    if !inside {
        return Err(format!(
            "{what}: the copy of {size:?} from ({}, {}, {}) runs outside mip level {} of texture {} ({mip:?})",
            origin.x, origin.y, origin.z, copy.mip_level, copy.texture
        ));
    }
    let aspect = match copy.aspect {
        None => wgpu::TextureAspect::All,
        Some(name) => convert::aspect(name).map_err(|e| format!("{what}: {e}"))?,
    };
    Ok(wgpu::TexelCopyTextureInfo {
        texture: texture.raw.as_ref(),
        mip_level: copy.mip_level,
        origin,
        aspect,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_encoder_ops(json: &str) -> Vec<EncoderOp> {
        convert::parse("test", json).unwrap()
    }

    fn parse_pass_ops(json: &str) -> Vec<PassOp> {
        convert::parse("test", json).unwrap()
    }

    /// A render pass with color and depth attachments parses with WebGPU's
    /// defaults applied.
    #[test]
    fn render_pass_parses_with_defaults() {
        let json = r#"[
            {
                "op": "beginRenderPass",
                "label": "main",
                "colorAttachments": [
                    { "viewId": 1, "loadOp": "clear", "storeOp": "store" },
                    {
                        "viewId": 2,
                        "resolveTargetId": 3,
                        "loadOp": "load",
                        "storeOp": "discard",
                        "clearValue": { "r": 0.25, "g": 0.5, "b": 0.75, "a": 1.0 }
                    }
                ],
                "depthStencilAttachment": {
                    "viewId": 4,
                    "depthLoadOp": "clear",
                    "depthStoreOp": "store",
                    "depthReadOnly": true
                },
                "ops": []
            }
        ]"#;
        let mut ops = parse_encoder_ops(json);
        assert_eq!(ops.len(), 1);
        let EncoderOp::BeginRenderPass {
            label,
            color_attachments,
            depth_stencil_attachment,
            ops: pass_ops,
        } = ops.remove(0)
        else {
            panic!("expected beginRenderPass");
        };
        assert_eq!(label.as_deref(), Some("main"));
        assert_eq!(color_attachments.len(), 2);
        assert!(pass_ops.is_empty());
        let first = color_attachments[0].as_ref().unwrap();
        assert_eq!(first.view_id, 1);
        assert_eq!(first.resolve_target_id, None);
        assert_eq!(first.clear_value, transparent_black());
        assert_eq!(
            first.clear_value.clone().to_wgpu().unwrap(),
            wgpu::Color {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 0.0
            }
        );
        let second = color_attachments[1].as_ref().unwrap();
        assert_eq!(second.view_id, 2);
        assert_eq!(second.resolve_target_id, Some(3));
        assert_eq!(
            second.clear_value.clone().to_wgpu().unwrap(),
            wgpu::Color {
                r: 0.25,
                g: 0.5,
                b: 0.75,
                a: 1.0
            }
        );
        let depth = depth_stencil_attachment.as_ref().unwrap();
        assert_eq!(depth.view_id, 4);
        assert_eq!(depth.depth_load_op.as_deref(), Some("clear"));
        assert_eq!(depth.depth_store_op.as_deref(), Some("store"));
        assert_eq!(depth.depth_clear_value, 1.0);
        assert!(depth.depth_read_only);
        assert!(!depth.stencil_read_only);
        assert_eq!(depth.stencil_clear_value, 0);
    }

    /// Every pass op kind parses, with WebGPU's defaults for what is left
    /// out.
    #[test]
    fn pass_ops_parse_with_defaults() {
        let json = r#"[
            {"op":"setViewport","x":1.0,"y":2.0,"width":640.0,"height":480.0},
            {"op":"setScissorRect","x":1,"y":2,"width":3,"height":4},
            {"op":"setStencilReference","reference":7},
            {"op":"setBlendConstant","color":[0.1,0.2,0.3,0.4]},
            {"op":"setPipeline","pipeline":5},
            {"op":"setVertexBuffer","slot":0,"buffer":6},
            {"op":"setVertexBuffer","slot":1,"buffer":6,"offset":16,"size":32},
            {"op":"setIndexBuffer","buffer":7,"format":"uint16"},
            {"op":"setBindGroup","index":0,"bindGroup":8},
            {"op":"setBindGroup","index":1,"bindGroup":8,"dynamicOffsets":[256]},
            {"op":"draw","vertexCount":3},
            {"op":"draw","vertexCount":3,"instanceCount":2,"firstVertex":5,"firstInstance":1},
            {"op":"drawIndexed","indexCount":6},
            {"op":"drawIndirect","indirectBuffer":9},
            {"op":"drawIndexedIndirect","indirectBuffer":9,"indirectOffset":16},
            {"op":"executeBundles","bundles":[10,11]}
        ]"#;
        let ops = parse_pass_ops(json);
        assert_eq!(ops.len(), 16);
        match &ops[0] {
            PassOp::SetViewport {
                x,
                y,
                width,
                height,
            } => {
                assert_eq!((*x, *y, *width, *height), (1.0, 2.0, 640.0, 480.0));
            }
            _ => panic!("expected setViewport"),
        }
        match &ops[1] {
            PassOp::SetScissorRect {
                x,
                y,
                width,
                height,
            } => assert_eq!((*x, *y, *width, *height), (1, 2, 3, 4)),
            _ => panic!("expected setScissorRect"),
        }
        match &ops[2] {
            PassOp::SetStencilReference { reference } => assert_eq!(*reference, 7),
            _ => panic!("expected setStencilReference"),
        }
        match &ops[3] {
            PassOp::SetBlendConstant { color } => assert_eq!(
                color.clone().to_wgpu().unwrap(),
                wgpu::Color {
                    r: 0.1,
                    g: 0.2,
                    b: 0.3,
                    a: 0.4
                }
            ),
            _ => panic!("expected setBlendConstant"),
        }
        match &ops[4] {
            PassOp::SetPipeline { pipeline } => assert_eq!(*pipeline, 5),
            _ => panic!("expected setPipeline"),
        }
        match &ops[5] {
            PassOp::SetVertexBuffer {
                slot,
                buffer,
                offset,
                size,
            } => {
                assert_eq!((*slot, *buffer), (0, 6));
                assert_eq!(*offset, 0);
                assert_eq!(*size, None);
            }
            _ => panic!("expected setVertexBuffer"),
        }
        match &ops[6] {
            PassOp::SetVertexBuffer {
                slot, offset, size, ..
            } => {
                assert_eq!(*slot, 1);
                assert_eq!(*offset, 16);
                assert_eq!(*size, Some(32));
            }
            _ => panic!("expected setVertexBuffer"),
        }
        match &ops[7] {
            PassOp::SetIndexBuffer {
                buffer,
                format,
                offset,
                size,
            } => {
                assert_eq!(*buffer, 7);
                assert_eq!(format, "uint16");
                assert_eq!(*offset, 0);
                assert_eq!(*size, None);
            }
            _ => panic!("expected setIndexBuffer"),
        }
        match &ops[8] {
            PassOp::SetBindGroup {
                index,
                bind_group,
                dynamic_offsets,
            } => {
                assert_eq!((*index, *bind_group), (0, 8));
                assert!(dynamic_offsets.is_empty());
            }
            _ => panic!("expected setBindGroup"),
        }
        match &ops[9] {
            PassOp::SetBindGroup {
                index,
                dynamic_offsets,
                ..
            } => {
                assert_eq!(*index, 1);
                assert_eq!(dynamic_offsets, &vec![256]);
            }
            _ => panic!("expected setBindGroup"),
        }
        match &ops[10] {
            PassOp::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                assert_eq!(*vertex_count, 3);
                assert_eq!(*instance_count, 1);
                assert_eq!(*first_vertex, 0);
                assert_eq!(*first_instance, 0);
            }
            _ => panic!("expected draw"),
        }
        match &ops[11] {
            PassOp::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                assert_eq!(*vertex_count, 3);
                assert_eq!(*instance_count, 2);
                assert_eq!(*first_vertex, 5);
                assert_eq!(*first_instance, 1);
            }
            _ => panic!("expected draw"),
        }
        match &ops[12] {
            PassOp::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            } => {
                assert_eq!(*index_count, 6);
                assert_eq!(*instance_count, 1);
                assert_eq!(*first_index, 0);
                assert_eq!(*base_vertex, 0);
                assert_eq!(*first_instance, 0);
            }
            _ => panic!("expected drawIndexed"),
        }
        match &ops[13] {
            PassOp::DrawIndirect {
                indirect_buffer,
                indirect_offset,
            } => {
                assert_eq!(*indirect_buffer, 9);
                assert_eq!(*indirect_offset, 0);
            }
            _ => panic!("expected drawIndirect"),
        }
        match &ops[14] {
            PassOp::DrawIndexedIndirect {
                indirect_buffer,
                indirect_offset,
            } => {
                assert_eq!(*indirect_buffer, 9);
                assert_eq!(*indirect_offset, 16);
            }
            _ => panic!("expected drawIndexedIndirect"),
        }
        match &ops[15] {
            PassOp::ExecuteBundles { bundles } => assert_eq!(bundles, &vec![10, 11]),
            _ => panic!("expected executeBundles"),
        }
    }

    /// A compute pass parses its ops, with 1 for omitted `y` and `z`.
    #[test]
    fn compute_pass_parses_with_defaults() {
        let json = r#"[
            {
                "op": "beginComputePass",
                "label": "dispatch",
                "ops": [
                    {"op":"setPipeline","pipeline":1},
                    {"op":"setBindGroup","index":0,"bindGroup":2},
                    {"op":"dispatchWorkgroups","x":3},
                    {"op":"dispatchWorkgroups","x":1,"y":2,"z":4},
                    {"op":"dispatchWorkgroupsIndirect","indirectBuffer":5}
                ]
            }
        ]"#;
        let mut ops = parse_encoder_ops(json);
        let EncoderOp::BeginComputePass { label, ops } = ops.remove(0) else {
            panic!("expected beginComputePass");
        };
        assert_eq!(label.as_deref(), Some("dispatch"));
        assert_eq!(ops.len(), 5);
        match &ops[0] {
            ComputeOp::SetPipeline { pipeline } => assert_eq!(*pipeline, 1),
            _ => panic!("expected setPipeline"),
        }
        match &ops[1] {
            ComputeOp::SetBindGroup {
                index,
                bind_group,
                dynamic_offsets,
            } => {
                assert_eq!((*index, *bind_group), (0, 2));
                assert!(dynamic_offsets.is_empty());
            }
            _ => panic!("expected setBindGroup"),
        }
        match &ops[2] {
            ComputeOp::DispatchWorkgroups { x, y, z } => {
                assert_eq!((*x, *y, *z), (3, 1, 1));
            }
            _ => panic!("expected dispatchWorkgroups"),
        }
        match &ops[3] {
            ComputeOp::DispatchWorkgroups { x, y, z } => {
                assert_eq!((*x, *y, *z), (1, 2, 4));
            }
            _ => panic!("expected dispatchWorkgroups"),
        }
        match &ops[4] {
            ComputeOp::DispatchWorkgroupsIndirect {
                indirect_buffer,
                indirect_offset,
            } => {
                assert_eq!(*indirect_buffer, 5);
                assert_eq!(*indirect_offset, 0);
            }
            _ => panic!("expected dispatchWorkgroupsIndirect"),
        }
    }

    /// The four copy ops parse with `copySize` as a number, a list and an
    /// object.
    #[test]
    fn copy_ops_parse_extents() {
        let json = r#"[
            {"op":"copyBufferToBuffer","source":1,"destination":2,"size":64},
            {
                "op":"copyBufferToTexture",
                "source":{"buffer":3,"bytesPerRow":256},
                "destination":{"texture":4},
                "copySize":16
            },
            {
                "op":"copyTextureToBuffer",
                "source":{"texture":4},
                "destination":{"buffer":5,"bytesPerRow":256,"rowsPerImage":8},
                "copySize":[16,8]
            },
            {
                "op":"copyTextureToTexture",
                "source":{"texture":4},
                "destination":{"texture":6,"mipLevel":1,"origin":[1,2,0]},
                "copySize":{"width":4,"height":4,"depthOrArrayLayers":1}
            }
        ]"#;
        let ops = parse_encoder_ops(json);
        assert_eq!(ops.len(), 4);
        match &ops[0] {
            EncoderOp::CopyBufferToBuffer {
                source,
                destination,
                size,
                source_offset,
                destination_offset,
            } => {
                assert_eq!((*source, *destination, *size), (1, 2, 64));
                assert_eq!((*source_offset, *destination_offset), (0, 0));
            }
            _ => panic!("expected copyBufferToBuffer"),
        }
        match &ops[1] {
            EncoderOp::CopyBufferToTexture {
                source,
                destination,
                copy_size,
            } => {
                assert_eq!(source.buffer, 3);
                assert_eq!(source.offset, 0);
                assert_eq!(destination.texture, 4);
                assert_eq!(destination.mip_level, 0);
                assert_eq!(destination.aspect, None);
                assert_eq!(
                    copy_size.clone().to_wgpu().unwrap(),
                    wgpu::Extent3d {
                        width: 16,
                        height: 1,
                        depth_or_array_layers: 1
                    }
                );
            }
            _ => panic!("expected copyBufferToTexture"),
        }
        match &ops[2] {
            EncoderOp::CopyTextureToBuffer {
                source,
                destination,
                copy_size,
            } => {
                assert_eq!(source.texture, 4);
                assert_eq!(destination.buffer, 5);
                assert_eq!(destination.rows_per_image, Some(8));
                assert_eq!(
                    copy_size.clone().to_wgpu().unwrap(),
                    wgpu::Extent3d {
                        width: 16,
                        height: 8,
                        depth_or_array_layers: 1
                    }
                );
            }
            _ => panic!("expected copyTextureToBuffer"),
        }
        match &ops[3] {
            EncoderOp::CopyTextureToTexture {
                source,
                destination,
                copy_size,
            } => {
                assert_eq!(source.mip_level, 0);
                assert_eq!(
                    source.origin.clone().to_wgpu().unwrap(),
                    wgpu::Origin3d { x: 0, y: 0, z: 0 }
                );
                assert_eq!(destination.texture, 6);
                assert_eq!(destination.mip_level, 1);
                assert_eq!(
                    destination.origin.clone().to_wgpu().unwrap(),
                    wgpu::Origin3d { x: 1, y: 2, z: 0 }
                );
                assert_eq!(
                    copy_size.clone().to_wgpu().unwrap(),
                    wgpu::Extent3d {
                        width: 4,
                        height: 4,
                        depth_or_array_layers: 1
                    }
                );
            }
            _ => panic!("expected copyTextureToTexture"),
        }
    }

    /// Unknown ops and misspelled fields are refused, and an extent of four
    /// numbers fails when converted.
    #[test]
    fn rejects_bad_ops_fields_and_extents() {
        assert!(convert::parse::<Vec<EncoderOp>>("test", r#"[{"op":"drawTriangles"}]"#).is_err());
        assert!(
            convert::parse::<Vec<EncoderOp>>(
                "test",
                r#"[{"op":"beginRenderPass","colorAttachments":[],"ops":[{"op":"drawTriangles"}]}]"#
            )
            .is_err()
        );
        let misspelled = r#"[{
            "op": "beginRenderPass",
            "colorAttachments": [
                {"viewid": 1, "loadOp": "clear", "storeOp": "store"}
            ],
            "ops": []
        }]"#;
        let err = convert::parse::<Vec<EncoderOp>>("test", misspelled).unwrap_err();
        assert!(err.contains("viewid"), "unexpected error: {err}");
        let missing = parse_encoder_ops(
            r#"[{"op":"beginRenderPass","colorAttachments":[{"viewId":1}],"ops":[]}]"#,
        );
        match &missing[0] {
            EncoderOp::BeginRenderPass {
                color_attachments, ..
            } => {
                let attachment = color_attachments[0].as_ref().unwrap();
                assert_eq!(attachment.load_op, None);
                assert_eq!(attachment.store_op, None);
            }
            _ => panic!("expected beginRenderPass"),
        }
        let ops = parse_encoder_ops(
            r#"[{
                "op": "copyTextureToTexture",
                "source": {"texture": 1},
                "destination": {"texture": 2},
                "copySize": [1, 2, 3, 4]
            }]"#,
        );
        let EncoderOp::CopyTextureToTexture { copy_size, .. } = ops.into_iter().next().unwrap()
        else {
            panic!("expected copyTextureToTexture");
        };
        assert!(copy_size.to_wgpu().is_err());
    }
}
