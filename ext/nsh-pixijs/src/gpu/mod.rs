//! The `wgpu` bridge: a PixiJS renderer's `GPUDevice` on the device a
//! surface's view published, [`WgpuDevice`]. The TS layer built on top (the
//! adapter Batch 2 writes) hands PixiJS v8 a WebGPU-shaped `GPUDevice` whose
//! every call lands here: each resource PixiJS makes is made on the device
//! and named by an id, each descriptor crosses as the JSON of WebGPU's own
//! (camelCase, the spec's shape, the spec's defaults), and each command
//! batch as a JSON array of ops ([`commands`]). `GPUDevice.queue` is the
//! device's own queue, written to (`writeBuffer`, `writeTexture`) and
//! submitted to in order.
//!
//! The device is NSH's render thread's, shared: `WgpuDevice` lives on JS's
//! thread, and its calls are sync there, as a browser's would be on its own
//! main thread. The surface's back buffer is acquired through it
//! (`acquireSurfaceTexture`) and presented (`present`), which wakes the
//! view to blit it.
//!
//! Nothing here panics on what TS passes: every name and number is checked
//! before it reaches `wgpu` (which would report it to the log alone, through
//! the uncaptured-error handler NSH installed for a view's device and the
//! headless one installs for itself, both left alone here), and what `wgpu`
//! checks itself is captured by the error scopes TS pushes. One exception is made safe by hand: `getBindGroupLayout` of an
//! index a pipeline has no layout for, which `wgpu` panics on.

use std::{
    borrow::Cow,
    collections::HashMap,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::Arc,
};
#[cfg(not(target_arch = "wasm32"))]
use std::{sync::mpsc, time::Duration};

use nsh_core::prelude::*;
use nsh_gpu::wgpu;
use serde_json::json;
use wgpu::{
    AddressMode, BindingResource, BlendState, BufferBinding, BufferUsages, ColorTargetState,
    CommandBuffer, CompareFunction, Extent3d, FilterMode, FragmentState, MipmapFilterMode,
    MultisampleState, PipelineCompilationOptions, PolygonMode, PrimitiveState, RenderBundle,
    RenderPipeline, SamplerDescriptor, ShaderModule, ShaderModuleDescriptor, ShaderSource,
    StencilFaceState, StencilState, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect,
    TextureUsages, TextureViewDescriptor, TextureViewDimension, VertexState,
};
#[cfg(not(target_arch = "wasm32"))]
use wgpu::{MapMode, Origin3d, TexelCopyBufferInfo};

use crate::{
    canvas2d::NativeCanvas2D,
    image_decode::{self, NativeImageBitmap},
    surface::{Handle, PixiSurface, SURFACE_BUFFER_USAGES, SurfaceSlot},
};
use convert::{
    BindGroupDesc, BindGroupLayoutDesc, BitmapCopy, BlendComponent, ComputePipelineDesc,
    DataLayout, Extent, ImageCopyTexture, PipelineLayoutDesc, RenderPipelineDesc, SamplerDesc,
    TextureDesc, TextureViewDesc,
};

pub(crate) mod commands;
pub(crate) mod commands_binary;
pub(crate) mod convert;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

/// A PixiJS renderer's WebGPU `GPUDevice`: the device a [`PixiSurface`]'s
/// view published, with every resource made through it by an id.
///
/// Made for a surface once a GPU view of it is mounted (`surface.isReady`
/// is `true` after the view's first frame; the device is there before).
/// A `GPUAdapter`'s limits and features are the device's own
/// (`limitsJson`, `featuresJson`), and its preferred format the target's
/// (`preferredFormat`).
///
/// Open error scopes are popped when the object is dropped, in order.
#[class]
pub struct WgpuDevice {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    slot: Arc<SurfaceSlot>,
    generation: u32,
    buffers: Table<BufferRes>,
    textures: Table<TextureRes>,
    views: Table<ViewRes>,
    samplers: Table<Arc<wgpu::Sampler>>,
    shaders: Table<Arc<ShaderModule>>,
    layouts: Table<Arc<wgpu::BindGroupLayout>>,
    pipeline_layouts: Table<PipelineLayoutRes>,
    bind_groups: Table<Arc<wgpu::BindGroup>>,
    pipelines: Table<PipelineRes>,
    compute_pipelines: Table<PipelineRes>,
    bundles: Table<Arc<RenderBundle>>,
    commands: Table<CommandBuffer>,
    /// The surface's back buffers as last acquired: the ids their textures
    /// are known by, one per swapchain buffer (at most two), which
    /// `destroyTexture` only forgets (the surface keeps its buffers).
    surface_textures: Vec<u32>,
    /// The error scopes pushed and not popped, the innermost last.
    scopes: Vec<wgpu::ErrorScopeGuard>,
}

/// A buffer, and what a write to it is checked against.
struct BufferRes {
    raw: Arc<wgpu::Buffer>,
    size: u64,
    usage: BufferUsages,
}

/// A texture, and what its views and copies are checked against.
pub(crate) struct TextureRes {
    pub(crate) raw: Arc<wgpu::Texture>,
    pub(crate) format: wgpu::TextureFormat,
    pub(crate) dimension: wgpu::TextureDimension,
    pub(crate) size: Extent3d,
    pub(crate) mip_level_count: u32,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) sample_count: u32,
    pub(crate) usage: TextureUsages,
}

impl TextureRes {
    /// The size of its mip level `level`, in texels as the API reports it.
    pub(crate) fn mip_size(&self, level: u32) -> Extent3d {
        let shrink = |n: u32| std::cmp::max(1, n >> level);
        Extent3d {
            width: shrink(self.size.width),
            height: shrink(self.size.height),
            depth_or_array_layers: if self.dimension == wgpu::TextureDimension::D3 {
                shrink(self.size.depth_or_array_layers)
            } else {
                self.size.depth_or_array_layers
            },
        }
    }

    /// The physical size of its mip level `level`: compressed formats round
    /// each side up to whole blocks, and copies address whole blocks.
    pub(crate) fn mip_physical_size(&self, level: u32) -> Extent3d {
        let mip = self.mip_size(level);
        let (block_width, block_height) = self.format.block_dimensions();
        if block_width == 1 && block_height == 1 {
            return mip;
        }
        Extent3d {
            width: mip.width.div_ceil(block_width) * block_width,
            height: mip.height.div_ceil(block_height) * block_height,
            ..mip
        }
    }
}

/// A texture view, and the format it is in (what a pass checks of a
/// depth-stencil attachment).
pub(crate) struct ViewRes {
    pub(crate) raw: Arc<wgpu::TextureView>,
    pub(crate) texture_id: u32,
    pub(crate) format: wgpu::TextureFormat,
}

/// A pipeline layout, and how many bind group layouts it has (`wgpu` keeps
/// no count to ask for, and panics past the end of a pipeline's).
struct PipelineLayoutRes {
    raw: Arc<wgpu::PipelineLayout>,
    groups: usize,
}

/// A pipeline, and how many bind group layouts its layout has (`None`:
/// derived from the shader, `"auto"`).
struct PipelineRes {
    raw: Pipeline,
    layout_groups: Option<usize>,
}

enum Pipeline {
    Render(Arc<RenderPipeline>),
    Compute(Arc<wgpu::ComputePipeline>),
}

/// Bits of a resource id naming its slot in a [`Table`]; the rest hold the
/// slot's generation, so a destroyed id never names what reuses its slot.
const SLOT_BITS: u32 = 20;
const SLOT_MASK: u32 = (1 << SLOT_BITS) - 1;
const GENERATION_MAX: u32 = (1 << (32 - SLOT_BITS)) - 1;

/// One slot of a [`Table`]: its current generation and item (`None` when
/// free).
struct Slot<T> {
    generation: u32,
    item: Option<T>,
}

/// Handles of one kind of resource, by id, in O(1): ids pack a dense slot
/// index with the slot's generation.
struct Table<T> {
    kind: &'static str,
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
}

impl<T> Table<T> {
    fn new(kind: &'static str) -> Self {
        Self {
            kind,
            slots: Vec::new(),
            free: Vec::new(),
        }
    }

    /// Inserts `item`, returning its id: a slot index packed with the slot's
    /// generation, never 0 and never the id just freed.
    fn alloc(&mut self, item: T) -> u32 {
        if let Some(index) = self.free.pop() {
            let slot = &mut self.slots[index as usize];
            debug_assert!(slot.item.is_none());
            slot.item = Some(item);
            pack_id(index, slot.generation)
        } else {
            let index = self.slots.len() as u32;
            assert!(
                index <= SLOT_MASK,
                "too many live {}s: the table holds at most {}",
                self.kind,
                SLOT_MASK + 1
            );
            let generation = 1;
            self.slots.push(Slot {
                generation,
                item: Some(item),
            });
            pack_id(index, generation)
        }
    }

    /// The item `id` names; `Err` once destroyed, or never made.
    fn get(&self, id: u32) -> Result<&T, String> {
        let index = (id & SLOT_MASK) as usize;
        let generation = id >> SLOT_BITS;
        self.slots
            .get(index)
            .filter(|slot| slot.generation == generation)
            .and_then(|slot| slot.item.as_ref())
            .ok_or_else(|| format!("no {} {id}: destroyed, or never made", self.kind))
    }

    fn remove(&mut self, id: u32) -> Option<T> {
        let index = (id & SLOT_MASK) as usize;
        let generation = id >> SLOT_BITS;
        let slot = self.slots.get_mut(index)?;
        if slot.generation != generation {
            return None;
        }
        let item = slot.item.take()?;
        slot.generation = next_generation(slot.generation);
        self.free.push(index as u32);
        Some(item)
    }

    /// Keeps only the items `keep` accepts, freeing the others' slots so
    /// their ids stop naming anything.
    fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        for index in 0..self.slots.len() {
            let remove = match &self.slots[index].item {
                Some(item) => !keep(item),
                None => false,
            };
            if remove {
                let slot = &mut self.slots[index];
                slot.item = None;
                slot.generation = next_generation(slot.generation);
                self.free.push(index as u32);
            }
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.slots.iter().filter(|slot| slot.item.is_some()).count()
    }
}

/// Packs a slot index and generation into an id.
fn pack_id(index: u32, generation: u32) -> u32 {
    debug_assert!(index <= SLOT_MASK);
    debug_assert!(generation != 0 && generation <= GENERATION_MAX);
    (generation << SLOT_BITS) | index
}

/// The next generation of a freed slot, kept non-zero.
fn next_generation(generation: u32) -> u32 {
    if generation >= GENERATION_MAX {
        1
    } else {
        generation + 1
    }
}

#[class]
impl WgpuDevice {
    /// The device `surface`'s view published. Throws until a GPU view of
    /// the surface is mounted (the device is published when NSH prepares
    /// the view, before its first frame).
    pub fn new(surface: &PixiSurface) -> Result<Self, String> {
        Self::of_slot(surface.surface_slot())
    }

    fn of_slot(slot: Arc<SurfaceSlot>) -> Result<Self, String> {
        let (handle, generation) = slot
            .handle()
            .ok_or("the surface's view published no device yet: mount a GPU view of it first")?;
        let Handle { device, queue, .. } = handle;
        Ok(Self {
            device,
            queue,
            slot,
            generation,
            buffers: Table::new("buffer"),
            textures: Table::new("texture"),
            views: Table::new("texture view"),

            samplers: Table::new("sampler"),
            shaders: Table::new("shader module"),
            layouts: Table::new("bind group layout"),
            pipeline_layouts: Table::new("pipeline layout"),
            bind_groups: Table::new("bind group"),
            pipelines: Table::new("render pipeline"),
            compute_pipelines: Table::new("compute pipeline"),
            bundles: Table::new("render bundle"),
            commands: Table::new("command buffer"),
            surface_textures: Vec::with_capacity(2),
            scopes: Vec::new(),
        })
    }

    /// The surface the device is for ([`PixiSurface::id`]).
    #[getter]
    pub fn surface_id(&self) -> u32 {
        self.slot.id()
    }

    /// The device generation the device belongs to
    /// ([`PixiSurface::device_generation`]): once the surface's is another,
    /// NSH opened a device again, and what was made here belongs to the old
    /// one.
    #[getter]
    pub fn device_generation(&self) -> u32 {
        self.generation
    }

    /// Whether the surface's device is still the one this was made for.
    #[getter]
    pub fn is_current(&self) -> bool {
        self.generation == self.slot.device_generation()
    }

    // --- Device info ------------------------------------------------------------------------

    /// The device's limits as a `GPUSupportedLimits` object (JSON).
    pub fn limits_json(&self) -> String {
        convert::limits_json(self.device.limits())
    }

    /// The device's features as WebGPU names them, as a JSON array.
    pub fn features_json(&self) -> String {
        convert::features_json(self.device.features())
    }

    /// The surface's texture format as WebGPU names it (`"bgra8unorm"`,
    /// `"rgba8unorm"`): what the renderer is configured with. Empty until
    /// the view's first frame.
    pub fn preferred_format(&self) -> String {
        self.slot.target().map_or_else(String::new, |target| {
            convert::webgpu_format(target.format).to_owned()
        })
    }

    // --- The surface --------------------------------------------------------------------------

    /// The surface's back buffer to draw this frame into, as
    /// `{ textureId, width, height, format }`: the texture is known by
    /// `textureId` to `createTextureView` (and is not destroyed by
    /// `destroyTexture`). The same until `present`, which makes it the frame
    /// shown; made again when the view's size or format changes. Throws
    /// until the view's first frame reported its size.
    pub fn acquire_surface_texture(&mut self) -> Result<String, String> {
        self.check_current()?;
        let (texture, _view, width, height, format) = self.slot.acquire_backbuffer()?;
        // The surface alternates between two back buffers: keep both ids
        // cached so a swap reuses the id its texture is known by, forgetting
        // entries for another target (a resize) or already destroyed.
        let mut matched = None;
        let mut index = 0;
        while index < self.surface_textures.len() {
            let id = self.surface_textures[index];
            let (valid, same_texture) = match self.textures.get(id) {
                Ok(known) => (
                    known.size.width == width
                        && known.size.height == height
                        && known.format == format,
                    Arc::ptr_eq(&known.raw, &texture),
                ),
                Err(_) => (false, false),
            };
            if !valid {
                self.surface_textures.remove(index);
                self.forget_views_of(id);
                self.textures.remove(id);
                continue;
            }
            if same_texture {
                matched = Some(id);
            }
            index += 1;
        }
        let id = match matched {
            Some(id) => id,
            None => {
                // A new buffer with no cached id: keep at most two surface
                // textures, forgetting the ones this target no longer uses.
                if self.surface_textures.len() >= 2 {
                    while let Some(old) = self.surface_textures.pop() {
                        self.forget_views_of(old);
                        self.textures.remove(old);
                    }
                }
                let id = self.textures.alloc(TextureRes {
                    raw: texture,
                    format,
                    dimension: wgpu::TextureDimension::D2,
                    size: Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    usage: SURFACE_BUFFER_USAGES,
                });
                self.surface_textures.push(id);
                id
            }
        };
        Ok(json!({
            "textureId": id,
            "width": width,
            "height": height,
            "format": convert::webgpu_format(format),
        })
        .to_string())
    }

    /// Makes the back buffer `acquireSurfaceTexture` gave the one the
    /// view's next frame shows, and wakes the view: `false` with nothing to
    /// present.
    pub fn present(&mut self) -> bool {
        self.slot.present_backbuffer()
    }

    // --- The surface --------------------------------------------------------------------------

    /// The width in pixels of the frame `readbackRgba` reads: the last one
    /// presented, 0 until one is.
    #[getter]
    pub fn presented_width(&self) -> u32 {
        self.slot.front().map_or(0, |(_, width, _, _)| width)
    }

    /// The height in pixels of the frame `readbackRgba` reads: the last one
    /// presented, 0 until one is.
    #[getter]
    pub fn presented_height(&self) -> u32 {
        self.slot.front().map_or(0, |(_, _, height, _)| height)
    }

    /// The frame shown now, the last one presented, read back: `width ×
    /// height × 4` bytes of RGBA8, rows from the top, tight (no padding
    /// between the rows). A `Bgra8Unorm` surface (a macOS view's) comes back
    /// as RGBA. The surface's buffer holds premultiplied colors, as PixiJS
    /// renders them and the view shows them; with `unpremultiply` (the
    /// default) their RGB is divided by their alpha, as a browser's
    /// `getImageData` and a PNG hold them, and without it they are as the
    /// GPU holds them. Sync: it waits for the frame and the copy. Throws
    /// when nothing was presented yet (nothing drew into the surface), when
    /// the surface's device changed, or when the copy failed.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn readback_rgba(&self, unpremultiply: Option<bool>) -> Result<Vec<u8>, String> {
        self.check_current()?;
        let (texture, width, height, format) = self
            .slot
            .front()
            .ok_or("nothing was presented into the surface yet: render a frame first")?;
        if width == 0 || height == 0 {
            return Err(format!(
                "the surface's frame is {width} × {height} pixels: nothing to read back"
            ));
        }
        self.read_texture_rgba(
            texture.as_ref(),
            (width, height),
            format,
            unpremultiply.unwrap_or(true),
        )
    }

    /// `readbackTextureRgba`: the pixels of any 2D texture of the device (a
    /// canvas's off-screen image, what `drawImage`/`toDataURL`/`extract` read
    /// after copying into a WebGPU canvas), as tight straight RGBA rows from
    /// the top. Needs `COPY_SRC` on the texture, as a browser's readback does.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn readback_texture_rgba(
        &self,
        texture_id: u32,
        unpremultiply: Option<bool>,
    ) -> Result<Vec<u8>, String> {
        let texture = self.textures.get(texture_id)?;
        if !texture.usage.contains(TextureUsages::COPY_SRC) {
            return Err(format!(
                "texture {texture_id} is not readable: no COPY_SRC usage"
            ));
        }
        if texture.dimension != wgpu::TextureDimension::D2 {
            return Err(format!(
                "texture {texture_id} is {dimension:?}: only a 2D texture can be read back into a canvas",
                dimension = texture.dimension
            ));
        }
        if texture.sample_count != 1 {
            return Err(format!(
                "texture {texture_id} has {} samples: only a single-sample texture can be read back into a canvas",
                texture.sample_count
            ));
        }
        if !matches!(
            texture.format,
            wgpu::TextureFormat::Rgba8Unorm
                | wgpu::TextureFormat::Rgba8UnormSrgb
                | wgpu::TextureFormat::Bgra8Unorm
                | wgpu::TextureFormat::Bgra8UnormSrgb
        ) {
            return Err(format!(
                "texture {texture_id} is {}: only an 8-bit RGBA or BGRA texture can be read back into a canvas",
                convert::webgpu_format(texture.format)
            ));
        }
        let size = texture.mip_size(0);
        if size.width == 0 || size.height == 0 {
            return Err(format!(
                "texture {texture_id} is {} × {} pixels: nothing to read back",
                size.width, size.height
            ));
        }
        self.read_texture_rgba(
            texture.raw.as_ref(),
            (size.width, size.height),
            texture.format,
            unpremultiply.unwrap_or(true),
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn read_texture_rgba(
        &self,
        texture: &wgpu::Texture,
        (width, height): (u32, u32),
        format: wgpu::TextureFormat,
        unpremultiply: bool,
    ) -> Result<Vec<u8>, String> {
        let bgra = matches!(
            format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        // A copy's rows are padded to the alignment; they are stripped below.
        let row = width * 4;
        let bytes_per_row =
            row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nsh-pixijs readback"),
            size: u64::from(bytes_per_row) * u64::from(height),
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nsh-pixijs readback"),
            });
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            TexelCopyBufferInfo {
                buffer: &staging,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        // After the frame on the same queue: the copy reads what it drew.
        self.queue.submit(Some(encoder.finish()));
        let (sent, received) = mpsc::channel();
        staging.slice(..).map_async(MapMode::Read, move |result| {
            let _ = sent.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| format!("the device was lost reading a frame back: {error}"))?;
        received
            .recv_timeout(Duration::from_secs(10))
            .map_err(|_| "the frame's readback was not mapped in 10 s".to_owned())?
            .map_err(|error| format!("the frame's readback failed: {error}"))?;
        let rgba = {
            let copied = staging
                .slice(..)
                .get_mapped_range()
                .expect("the readback is mapped");
            frame_rgba(&copied, (width, height), bytes_per_row, bgra, unpremultiply)
        };
        staging.unmap();
        Ok(rgba)
    }

    // --- Buffers ---------------------------------------------------------------------------------

    /// A buffer of `size` bytes with WebGPU's `GPUBufferUsage` bits, as
    /// WebGPU's `createBuffer`: at creation it is mapped (`getMappedRange`
    /// is TS's own `ArrayBuffer` of `size`, filled by PixiJS), and
    /// `unmap()` writes it with `writeBuffer`, so `COPY_DST` is added when
    /// `mappedAtCreation` was asked for.
    pub fn create_buffer(
        &mut self,
        size: u32,
        usage: u32,
        mapped_at_creation: bool,
        label: Option<String>,
    ) -> Result<u32, String> {
        let mut usage = convert::buffer_usage(usage)?;
        if mapped_at_creation {
            usage |= BufferUsages::COPY_DST;
        }
        if size == 0 {
            return Err("a buffer's size is at least 1 byte".to_owned());
        }
        let raw = Arc::new(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: label.as_deref(),
            size: u64::from(size),
            usage,
            mapped_at_creation: false,
        }));
        Ok(self.buffers.alloc(BufferRes {
            raw,
            size: u64::from(size),
            usage,
        }))
    }

    /// `GPUQueue.writeBuffer`: `data` into buffer `bufferId` at `offset`.
    /// Throws, writing nothing, when the buffer is not `COPY_DST`, when
    /// `offset` or the data's size is not a multiple of 4 bytes, or when
    /// the write would run past the buffer's end.
    pub fn write_buffer(&self, buffer_id: u32, offset: u32, data: Vec<u8>) -> Result<(), String> {
        let buffer = self.buffers.get(buffer_id)?;
        if !buffer.usage.contains(BufferUsages::COPY_DST) {
            return Err(format!(
                "buffer {buffer_id} is not writable: no COPY_DST usage"
            ));
        }
        let offset = u64::from(offset);
        if !offset.is_multiple_of(4) || !(data.len() as u64).is_multiple_of(4) {
            return Err("a buffer write's offset and size are multiples of 4 bytes".to_owned());
        }
        let end = offset.saturating_add(data.len() as u64);
        if end > buffer.size {
            return Err(format!(
                "the write's {} bytes at {offset} run past the end of buffer {buffer_id} ({} bytes)",
                data.len(),
                buffer.size
            ));
        }
        self.queue.write_buffer(&buffer.raw, offset, &data);
        Ok(())
    }

    /// `GPUBuffer.destroy()`.
    pub fn destroy_buffer(&mut self, id: u32) {
        if let Some(buffer) = self.buffers.remove(id) {
            buffer.raw.destroy();
        }
    }

    // --- Textures -------------------------------------------------------------------------------

    /// A texture from a `GPUTextureDescriptor` (JSON), as WebGPU's
    /// `createTexture`; its id.
    pub fn create_texture(&mut self, desc_json: String) -> Result<u32, String> {
        let desc: TextureDesc = convert::parse("createTexture", &desc_json)?;
        let format = convert::texture_format(&desc.format)?;
        let dimension = convert::dimension(&desc.dimension)?;
        let mut usage = convert::texture_usage(desc.usage)?;
        // PixiJS marks every sampled texture render-attached (only a compressed
        // upload skips it). `rg11b10ufloat` is renderable only with the adapter's
        // `rg11b10ufloat-renderable` feature; on a device without it (Apple's
        // Metal adapter, for one), keeping the bit would make the texture invalid
        // instead of sampleable, so the unused attachment bits are dropped.
        if format == wgpu::TextureFormat::Rg11b10Ufloat
            && usage.contains(TextureUsages::RENDER_ATTACHMENT)
            && !self
                .device
                .features()
                .contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE)
        {
            usage.remove(TextureUsages::RENDER_ATTACHMENT | TextureUsages::TRANSIENT_ATTACHMENT);
        }
        let size = desc.size.to_wgpu()?;
        if size.width == 0 || size.height == 0 || size.depth_or_array_layers == 0 {
            return Err("a texture's size is at least 1 in every dimension".to_owned());
        }
        if desc.mip_level_count == 0 {
            return Err("a texture's mipLevelCount is at least 1".to_owned());
        }
        let view_formats = desc
            .view_formats
            .iter()
            .map(|name| convert::texture_format(name))
            .collect::<Result<Vec<_>, _>>()?;
        let raw = Arc::new(self.device.create_texture(&wgpu::TextureDescriptor {
            label: desc.label.as_deref(),
            size,
            mip_level_count: desc.mip_level_count,
            sample_count: desc.sample_count,
            dimension,
            format,
            usage,
            view_formats: &view_formats,
        }));
        Ok(self.textures.alloc(TextureRes {
            raw,
            format,
            dimension,
            size,
            mip_level_count: desc.mip_level_count,
            sample_count: desc.sample_count,
            usage,
        }))
    }

    /// `GPUTexture.createView(desc)`: a view of texture `textureId` from a
    /// `GPUTextureViewDescriptor` (JSON; `null`: all of it), as WebGPU's,
    /// with its defaults: the texture's format, the dimension the texture's
    /// (a 2D one of several layers is a `"2d-array"`), all mips and layers
    /// from `baseMipLevel` and `baseArrayLayer`. The view's id.
    pub fn create_texture_view(
        &mut self,
        texture_id: u32,
        desc_json: Option<String>,
    ) -> Result<u32, String> {
        let texture = self.textures.get(texture_id)?;
        let desc: TextureViewDesc = match desc_json.as_deref() {
            None | Some("") => TextureViewDesc::default(),
            Some(json) => convert::parse("createTextureView", json)?,
        };
        let aspect = match desc.aspect.as_deref() {
            None => TextureAspect::All,
            Some(name) => convert::aspect(name)?,
        };
        // WebGPU resolves an omitted view format from the aspect: a
        // depth-only view of `depth24plus-stencil8` is `depth24plus`.
        let format = match desc.format.as_deref() {
            None => texture
                .format
                .aspect_specific_format(aspect)
                .unwrap_or(texture.format),
            Some(name) => convert::texture_format(name)?,
        };
        let dimension = match desc.dimension.as_deref() {
            Some(name) => convert::view_dimension(name)?,
            None => match texture.dimension {
                wgpu::TextureDimension::D1 => TextureViewDimension::D1,
                wgpu::TextureDimension::D3 => TextureViewDimension::D3,
                wgpu::TextureDimension::D2 if texture.size.depth_or_array_layers > 1 => {
                    TextureViewDimension::D2Array
                }
                wgpu::TextureDimension::D2 => TextureViewDimension::D2,
            },
        };
        let mips = view_range(
            "baseMipLevel",
            "mipLevelCount",
            texture.mip_level_count,
            desc.base_mip_level,
            desc.mip_level_count,
        )
        .map_err(|e| {
            format!(
                "texture {texture_id} has mips 0..{}: {e}",
                texture.mip_level_count
            )
        })?;
        let layers = texture.size.depth_or_array_layers;
        // WebGPU resolves arrayLayerCount to 1, and ignores baseArrayLayer, for
        // 1D/2D/3D views (a 2D view of an array still selects its base layer).
        // Passing the texture's full layer count to a 3D view is invalid: wgpu
        // refuses an array layer count above 1 for D3.
        let (base_array_layer, array_layer_count) = match dimension {
            TextureViewDimension::D1 | TextureViewDimension::D2 => {
                if let Some(count) = desc.array_layer_count
                    && count != 1
                {
                    return Err(format!(
                        "texture {texture_id}: a {dimension:?} view has arrayLayerCount 1, not {count}"
                    ));
                }
                if desc.base_array_layer >= layers {
                    return Err(format!(
                        "texture {texture_id} has {layers} layers: the view's baseArrayLayer {} is outside",
                        desc.base_array_layer
                    ));
                }
                (desc.base_array_layer, None)
            }
            TextureViewDimension::D3 => {
                if let Some(count) = desc.array_layer_count
                    && count != 1
                {
                    return Err(format!(
                        "texture {texture_id}: a {dimension:?} view has arrayLayerCount 1, not {count}"
                    ));
                }
                // The spec ignores the layer range for a 3D view.
                (0, None)
            }
            _ => {
                let layer_count = view_range(
                    "baseArrayLayer",
                    "arrayLayerCount",
                    layers,
                    desc.base_array_layer,
                    desc.array_layer_count,
                )
                .map_err(|e| format!("texture {texture_id} has {layers} layers: {e}"))?;
                (desc.base_array_layer, Some(layer_count))
            }
        };
        let view = Arc::new(texture.raw.create_view(&TextureViewDescriptor {
            label: desc.label.as_deref(),
            format: Some(format),
            dimension: Some(dimension),
            aspect,
            base_mip_level: desc.base_mip_level,
            mip_level_count: Some(mips),
            base_array_layer,
            array_layer_count,
            ..Default::default()
        }));
        Ok(self.views.alloc(ViewRes {
            raw: view,
            texture_id,
            format,
        }))
    }

    /// `GPUTexture.destroy()`.
    pub fn destroy_texture(&mut self, id: u32) {
        self.forget_views_of(id);
        // The surface's back buffers are the surface's to keep: forgotten, not destroyed.
        if let Some(index) = self
            .surface_textures
            .iter()
            .position(|&cached| cached == id)
        {
            self.surface_textures.remove(index);
            self.textures.remove(id);
        } else if let Some(texture) = self.textures.remove(id) {
            texture.raw.destroy();
        }
    }

    /// Forgets every view made from texture `texture_id` (its views die with
    /// it, as WebGPU's do).
    fn forget_views_of(&mut self, texture_id: u32) {
        self.views.retain(|view| view.texture_id != texture_id);
    }

    /// `GPUTextureView.destroy()`.
    pub fn destroy_texture_view(&mut self, id: u32) {
        self.views.remove(id);
    }

    /// `GPUQueue.writeTexture`: `data` into texture `dest.texture` as
    /// `GPUImageCopyTexture` (JSON), laid out as a `GPUImageDataLayout`
    /// (JSON; `null` fields: packed), over `size` (a `GPUExtent3D`). Throws,
    /// writing nothing, when the data is too small for the copy, the texture
    /// is not `COPY_DST`, the copy runs outside its mip level, or the format
    /// has depth or stencil (copy those from a buffer).
    pub fn write_texture(
        &self,
        dest_json: String,
        data: Vec<u8>,
        layout_json: String,
        size_json: String,
    ) -> Result<(), String> {
        let dest: ImageCopyTexture = convert::parse("writeTexture destination", &dest_json)?;
        let layout: DataLayout = convert::parse("writeTexture layout", &layout_json)?;
        let size: Extent = convert::parse("writeTexture size", &size_json)?;
        let texture = self.textures.get(dest.texture)?;
        if !texture.usage.contains(TextureUsages::COPY_DST) {
            return Err(format!(
                "texture {} is not writable: no COPY_DST usage",
                dest.texture
            ));
        }
        if texture.format.has_depth_aspect() || texture.format.has_stencil_aspect() {
            return Err(format!(
                "texture {} has a depth or stencil format: copy it from a buffer",
                dest.texture
            ));
        }
        let size = size.to_wgpu()?;
        let origin = dest.origin.to_wgpu()?;
        self.check_copy(texture, dest.mip_level, origin, size)?;
        let (block_width, block_height) = texture.format.block_dimensions();
        let block_size = texture.format.block_copy_size(None).ok_or_else(|| {
            format!(
                "texture {} ({}) has a format with no block size",
                dest.texture,
                convert::webgpu_format(texture.format)
            )
        })?;
        if size.width % block_width != 0 || size.height % block_height != 0 {
            return Err(format!(
                "a copy of {} is a multiple of {block_width} × {block_height} texels",
                convert::webgpu_format(texture.format)
            ));
        }
        let rows = size.height / block_height;
        let layers = size.depth_or_array_layers;
        let bytes_in_last_row = (size.width / block_width) * block_size;
        let bytes_per_row = layout.bytes_per_row.unwrap_or(bytes_in_last_row);
        if bytes_per_row < bytes_in_last_row {
            return Err(format!(
                "bytesPerRow {bytes_per_row} is less than a row of the copy, {bytes_in_last_row} bytes"
            ));
        }
        let rows_per_image = layout.rows_per_image.unwrap_or(rows);
        let needed = if rows == 0 || layers == 0 {
            0
        } else {
            layout.offset
                + u64::from((layers - 1) * rows_per_image + (rows - 1)) * u64::from(bytes_per_row)
                + u64::from(bytes_in_last_row)
        };
        if (data.len() as u64) < needed {
            return Err(format!(
                "the copy needs {needed} bytes of data, and {} were given",
                data.len()
            ));
        }
        let aspect = match dest.aspect.as_deref() {
            None => TextureAspect::All,
            Some(name) => convert::aspect(name)?,
        };
        self.queue.write_texture(
            TexelCopyTextureInfo {
                texture: &texture.raw,
                mip_level: dest.mip_level,
                origin,
                aspect,
            },
            &data,
            TexelCopyBufferLayout {
                offset: layout.offset,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(rows_per_image),
            },
            size,
        );
        Ok(())
    }

    /// Whether a copy to `texture`'s mip level `level` of `size` texels
    /// from `origin` lies within it.
    fn check_copy(
        &self,
        texture: &TextureRes,
        level: u32,
        origin: wgpu::Origin3d,
        size: Extent3d,
    ) -> Result<(), String> {
        let mip = texture.mip_physical_size(level);
        let inside = level < texture.mip_level_count
            && origin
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
        inside.then_some(()).ok_or_else(|| {
            format!(
                "the copy of {size:?} from ({}, {}, {}) runs outside mip level {level} of the texture ({:?})",
                origin.x, origin.y, origin.z, mip
            )
        })
    }

    /// `copyExternalImageToTexture` of a decoded image: the rows of `bitmap`
    /// from `options.srcOrigin` (a `GPUOrigin3D`; the origin) over
    /// `options.copySize` (a `GPUExtent3D`; `null`: the rest of the image)
    /// into texture `dest.texture` (`GPUImageCopyTexture` JSON: `mipLevel`,
    /// `origin`), flipped when `options.flipY` and premultiplied by their
    /// alpha when `options.premultipliedAlpha`, as WebGPU's does. The image's
    /// RGBA is copied into `rgba8unorm` or `bgra8unorm` (sRGB too) textures;
    /// nothing crosses JS but the call.
    pub fn copy_image_bitmap_to_texture(
        &self,
        bitmap: &NativeImageBitmap,
        dest_json: String,
        options_json: String,
    ) -> Result<(), String> {
        let dest: ImageCopyTexture =
            convert::parse("copyImageBitmapToTexture destination", &dest_json)?;
        let options: BitmapCopy =
            convert::parse("copyImageBitmapToTexture options", &options_json)?;
        let image = bitmap.pixels()?;
        let alpha = if options.premultiplied_alpha {
            image_decode::Alpha::Premultiply
        } else {
            image_decode::Alpha::Keep
        };
        self.copy_image(
            image.as_raw(),
            (image.width(), image.height()),
            &dest,
            &options,
            alpha,
        )
    }

    /// `copyExternalImageToTexture` of a [`NativeCanvas2D`]: its rows from
    /// `options.srcOrigin` over `options.copySize` (`null`: all of it) into
    /// texture `dest.texture` (`GPUImageCopyTexture` JSON), flipped when
    /// `options.flipY`. The canvas's pixels are premultiplied, so with
    /// `options.premultipliedAlpha` (PixiJS's default) they are copied as
    /// they are, never darkened by a second premultiplication, and without it
    /// their RGB is divided by their alpha first, as WebGPU's does. The same
    /// `rgba8unorm` / `bgra8unorm` (sRGB too) textures as an image's.
    pub fn copy_canvas_2d_to_texture(
        &self,
        canvas: &NativeCanvas2D,
        dest_json: String,
        options_json: String,
    ) -> Result<(), String> {
        let dest: ImageCopyTexture =
            convert::parse("copyCanvas2dToTexture destination", &dest_json)?;
        let options: BitmapCopy = convert::parse("copyCanvas2dToTexture options", &options_json)?;
        let (pixels, size) = canvas.pixels()?;
        let alpha = if options.premultiplied_alpha {
            image_decode::Alpha::Keep
        } else {
            image_decode::Alpha::Unpremultiply
        };
        self.copy_image(pixels, size, &dest, &options, alpha)
    }

    /// An image's `data` (RGBA8, `size` a row's pixels and the count, rows
    /// from the top, its alpha dealt with as `alpha`) copied to `dest`, as
    /// `copyExternalImageToTexture` lands it: `options.srcOrigin` over
    /// `options.copySize` (`null`: all of it), flipped when `options.flipY`.
    /// Throws, writing nothing, when the texture is not `COPY_DST` or not
    /// 8-bit RGBA or BGRA, the copy runs outside the image or its mip level,
    /// or is empty.
    fn copy_image(
        &self,
        data: &[u8],
        size: (u32, u32),
        dest: &ImageCopyTexture,
        options: &BitmapCopy,
        alpha: image_decode::Alpha,
    ) -> Result<(), String> {
        let texture = self.textures.get(dest.texture)?;
        if !texture.usage.contains(TextureUsages::COPY_DST) {
            return Err(format!(
                "texture {} is not writable: no COPY_DST usage",
                dest.texture
            ));
        }
        let bgra = match texture.format {
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => false,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb => true,
            _ => {
                return Err(format!(
                    "an image is copied into rgba8unorm or bgra8unorm, not {}",
                    convert::webgpu_format(texture.format)
                ));
            }
        };
        match dest.aspect.as_deref() {
            None | Some("all") => {}
            Some(_) => return Err("an image is copied with aspect \"all\"".to_owned()),
        }
        let copy = options
            .copy_size
            .clone()
            .unwrap_or(Extent::List(vec![size.0, size.1, 1]))
            .to_wgpu()?;
        if copy.depth_or_array_layers != 1 {
            return Err("an image is one layer".to_owned());
        }
        let src = options.src_origin.clone().to_wgpu()?;
        let rows = image_decode::copy_rows_from(
            data,
            size,
            (src.x, src.y),
            (copy.width, copy.height),
            options.flip_y,
            alpha,
            bgra,
        )?;
        let origin = dest.origin.clone().to_wgpu()?;
        self.check_copy(texture, dest.mip_level, origin, copy)?;
        self.queue.write_texture(
            TexelCopyTextureInfo {
                texture: &texture.raw,
                mip_level: dest.mip_level,
                origin,
                aspect: TextureAspect::All,
            },
            &rows.data,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(rows.bytes_per_row),
                rows_per_image: Some(copy.height),
            },
            copy,
        );
        Ok(())
    }

    // --- Samplers --------------------------------------------------------------------------------

    /// A sampler from a `GPUSamplerDescriptor` (JSON); its id.
    pub fn create_sampler(&mut self, desc_json: String) -> Result<u32, String> {
        let desc: SamplerDesc = convert::parse("createSampler", &desc_json)?;
        let address = |mode: &Option<String>| match mode.as_deref() {
            None => Ok(AddressMode::ClampToEdge),
            Some(name) => convert::address_mode(name),
        };
        let filter = |mode: &Option<String>| match mode.as_deref() {
            None => Ok(FilterMode::Nearest),
            Some(name) => convert::filter_mode(name),
        };
        let sampler = Arc::new(
            self.device.create_sampler(&SamplerDescriptor {
                label: desc.label.as_deref(),
                address_mode_u: address(&desc.address_mode_u)?,
                address_mode_v: address(&desc.address_mode_v)?,
                address_mode_w: address(&desc.address_mode_w)?,
                mag_filter: filter(&desc.mag_filter)?,
                min_filter: filter(&desc.min_filter)?,
                mipmap_filter: match desc.mipmap_filter.as_deref() {
                    None => MipmapFilterMode::Nearest,
                    Some(name) => convert::mipmap_filter(name)?,
                },
                lod_min_clamp: desc.lod_min_clamp,
                lod_max_clamp: desc.lod_max_clamp,
                compare: desc
                    .compare
                    .as_deref()
                    .map(convert::compare_function)
                    .transpose()?,
                anisotropy_clamp: desc.max_anisotropy,
                border_color: None,
            }),
        );
        Ok(self.samplers.alloc(sampler))
    }

    /// `GPUSampler.destroy()`.
    pub fn destroy_sampler(&mut self, id: u32) {
        self.samplers.remove(id);
    }

    // --- Shader modules -------------------------------------------------------------------------

    /// A shader module of WGSL `code`, as WebGPU's `createShaderModule`. Its
    /// WGSL is validated here and now: invalid code is reported to the error
    /// scopes pushed (and, uncaptured, to NSH's log), as a browser reports
    /// it, and the module is made all the same (a pipeline of it draws
    /// nothing). Its id.
    pub fn create_shader_module(
        &mut self,
        code: String,
        label: Option<String>,
    ) -> Result<u32, String> {
        let module = Arc::new(self.device.create_shader_module(ShaderModuleDescriptor {
            label: label.as_deref(),
            source: ShaderSource::Wgsl(Cow::Owned(code)),
        }));
        Ok(self.shaders.alloc(module))
    }

    /// `GPUShaderModule.destroy()`.
    pub fn destroy_shader_module(&mut self, id: u32) {
        self.shaders.remove(id);
    }

    // --- Layouts and bind groups ---------------------------------------------------------------

    /// A bind group layout from a `GPUBindGroupLayoutDescriptor` (JSON),
    /// its entries binding ids-free (`buffer`, `sampler`, `texture` or
    /// `storageTexture`); its id.
    pub fn create_bind_group_layout(&mut self, desc_json: String) -> Result<u32, String> {
        let desc: BindGroupLayoutDesc = convert::parse("createBindGroupLayout", &desc_json)?;
        let entries = desc
            .entries
            .iter()
            .map(|entry| {
                let ty = match (
                    &entry.buffer,
                    &entry.sampler,
                    &entry.texture,
                    &entry.storage_texture,
                ) {
                    (Some(buffer), None, None, None) => wgpu::BindingType::Buffer {
                        ty: match buffer.ty.as_deref() {
                            None => wgpu::BufferBindingType::Uniform,
                            Some(name) => convert::buffer_binding_type(name)?,
                        },
                        has_dynamic_offset: buffer.has_dynamic_offset,
                        min_binding_size: buffer.min_binding_size.and_then(wgpu::BufferSize::new),
                    },
                    (None, Some(sampler), None, None) => {
                        wgpu::BindingType::Sampler(convert::sampler_binding_type(&sampler.ty)?)
                    }
                    (None, None, Some(texture), None) => wgpu::BindingType::Texture {
                        sample_type: match texture.sample_type.as_deref() {
                            None => wgpu::TextureSampleType::Float { filterable: true },
                            Some(name) => convert::sample_type(name)?,
                        },
                        view_dimension: texture
                            .view_dimension
                            .as_deref()
                            .map(convert::view_dimension)
                            .transpose()?
                            .unwrap_or(TextureViewDimension::D2),
                        multisampled: texture.multisampled,
                    },
                    (None, None, None, Some(storage)) => wgpu::BindingType::StorageTexture {
                        access: storage
                            .access
                            .as_deref()
                            .map(convert::storage_access)
                            .transpose()?
                            .unwrap_or(wgpu::StorageTextureAccess::WriteOnly),
                        format: convert::texture_format(&storage.format)?,
                        view_dimension: storage
                            .view_dimension
                            .as_deref()
                            .map(convert::view_dimension)
                            .transpose()?
                            .unwrap_or(TextureViewDimension::D2),
                    },
                    _ => {
                        return Err(format!(
                            "binding {}: exactly one of buffer, sampler, texture and storageTexture",
                            entry.binding
                        ));
                    }
                };
                Ok(wgpu::BindGroupLayoutEntry {
                    binding: entry.binding,
                    visibility: convert::shader_stages(entry.visibility)?,
                    ty,
                    count: None,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let layout = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: desc.label.as_deref(),
                entries: &entries,
            },
        ));
        Ok(self.layouts.alloc(layout))
    }

    /// A pipeline layout from a `GPUPipelineLayoutDescriptor` (JSON), its
    /// bind group layouts by id (`null`: an empty slot); its id.
    pub fn create_pipeline_layout(&mut self, desc_json: String) -> Result<u32, String> {
        let desc: PipelineLayoutDesc = convert::parse("createPipelineLayout", &desc_json)?;
        let layouts = desc
            .bind_group_layouts
            .iter()
            .map(|id| {
                id.map(|id| self.layouts.get(id).map(|layout| layout.as_ref()))
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;
        // The layouts borrow the table until the pipeline layout is made.
        let (layout, groups) = {
            let layout = self
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: desc.label.as_deref(),
                    bind_group_layouts: &layouts,
                    immediate_size: 0,
                });
            (Arc::new(layout), layouts.len())
        };
        Ok(self.pipeline_layouts.alloc(PipelineLayoutRes {
            raw: layout,
            groups,
        }))
    }

    /// A bind group from a `GPUBindGroupDescriptor` (JSON): `layout` is a
    /// bind group layout's id, and each entry's `resource` is
    /// `{ "buffer": id, "offset": .., "size": .. }`, `{ "sampler": id }` or
    /// `{ "textureView": id }`. Throws when a buffer binding's `offset` is
    /// not aligned as the device asks (`minUniformBufferOffsetAlignment`
    /// or `minStorageBufferOffsetAlignment`). Its id.
    pub fn create_bind_group(&mut self, desc_json: String) -> Result<u32, String> {
        let desc: BindGroupDesc = convert::parse("createBindGroup", &desc_json)?;
        let layout = self.layouts.get(desc.layout)?.clone();
        let mut entries = Vec::with_capacity(desc.entries.len());
        for entry in &desc.entries {
            let resource = match &entry.resource {
                convert::BindingResource::Buffer {
                    buffer,
                    offset,
                    size,
                } => {
                    let res = self.buffers.get(*buffer)?;
                    self.check_binding_offset(*buffer, *offset, res.usage)?;
                    BindingResource::Buffer(BufferBinding {
                        buffer: res.raw.as_ref(),
                        offset: *offset,
                        size: size.and_then(wgpu::BufferSize::new),
                    })
                }
                convert::BindingResource::Sampler { sampler } => {
                    BindingResource::Sampler(self.samplers.get(*sampler)?.as_ref())
                }
                convert::BindingResource::TextureView { texture_view } => {
                    BindingResource::TextureView(self.views.get(*texture_view)?.raw.as_ref())
                }
            };
            entries.push(wgpu::BindGroupEntry {
                binding: entry.binding,
                resource,
            });
        }
        let group = Arc::new(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: desc.label.as_deref(),
            layout: &layout,
            entries: &entries,
        }));
        Ok(self.bind_groups.alloc(group))
    }

    /// Whether `offset` into `buffer` is aligned as the device asks of it
    /// (256 for uniforms on Metal; a bind group's offset must be).
    fn check_binding_offset(
        &self,
        buffer: u32,
        offset: u64,
        usage: BufferUsages,
    ) -> Result<(), String> {
        let limits = self.device.limits();
        let alignment = if usage.contains(BufferUsages::UNIFORM) {
            limits.min_uniform_buffer_offset_alignment
        } else {
            limits.min_storage_buffer_offset_alignment
        };
        if offset.is_multiple_of(u64::from(alignment)) {
            Ok(())
        } else {
            Err(format!(
                "buffer {buffer}'s binding offset {offset} is not a multiple of {alignment}"
            ))
        }
    }

    /// `GPUBindGroup.destroy()`.
    pub fn destroy_bind_group(&mut self, id: u32) {
        self.bind_groups.remove(id);
    }

    /// `GPUBindGroupLayout.destroy()`.
    pub fn destroy_bind_group_layout(&mut self, id: u32) {
        self.layouts.remove(id);
    }

    /// `GPUPipelineLayout.destroy()`.
    pub fn destroy_pipeline_layout(&mut self, id: u32) {
        self.pipeline_layouts.remove(id);
    }

    // --- Pipelines -------------------------------------------------------------------------------

    /// A render pipeline from a `GPURenderPipelineDescriptor` (JSON):
    /// `layout` is `"auto"`, a pipeline layout's id or
    /// `{ "pipelineLayoutId": id }`; `vertex` and `fragment` name shader
    /// modules by id (`fragment` may be `null`); every state is as the
    /// spec's, with the spec's defaults for what is left out. Throws before
    /// `wgpu` sees what it would refuse to make a pipeline of. Its id.
    pub fn create_render_pipeline(&mut self, desc_json: String) -> Result<u32, String> {
        let desc: RenderPipelineDesc = convert::parse("createRenderPipeline", &desc_json)?;
        let (layout, layout_groups) = self.pipeline_layout(desc.layout)?;
        let module = self.shaders.get(desc.vertex.module)?.clone();
        let vertex_buffers = desc
            .vertex
            .buffers
            .iter()
            .map(|buffer| {
                buffer
                    .as_ref()
                    .map(|buffer| {
                        let step_mode = match buffer.step_mode.as_deref() {
                            None => wgpu::VertexStepMode::Vertex,
                            Some(name) => convert::step_mode(name)?,
                        };
                        let attributes = buffer
                            .attributes
                            .iter()
                            .map(|attribute| {
                                Ok(wgpu::VertexAttribute {
                                    format: convert::vertex_format(&attribute.format)?,
                                    offset: attribute.offset,
                                    shader_location: attribute.shader_location,
                                })
                            })
                            .collect::<Result<Vec<_>, String>>()?;
                        Ok((step_mode, attributes, buffer.array_stride))
                    })
                    .transpose()
            })
            .collect::<Result<Vec<Option<_>>, String>>()?;
        let vertex_buffers = vertex_buffers
            .iter()
            .map(|buffer| {
                buffer
                    .as_ref()
                    .map(
                        |(step_mode, attributes, array_stride)| wgpu::VertexBufferLayout {
                            array_stride: *array_stride,
                            step_mode: *step_mode,
                            attributes,
                        },
                    )
            })
            .collect::<Vec<_>>();
        let vertex_constants = constants_of(&desc.vertex.constants);
        let vertex = VertexState {
            module: &module,
            entry_point: desc.vertex.entry_point.as_deref(),
            compilation_options: compilation_options(&vertex_constants),
            buffers: &vertex_buffers,
        };
        let primitive = PrimitiveState {
            topology: match desc.primitive.topology.as_deref() {
                None => wgpu::PrimitiveTopology::TriangleList,
                Some(name) => convert::topology(name)?,
            },
            strip_index_format: desc
                .primitive
                .strip_index_format
                .as_deref()
                .map(convert::index_format)
                .transpose()?,
            front_face: match desc.primitive.front_face.as_deref() {
                None => wgpu::FrontFace::Ccw,
                Some(name) => convert::front_face(name)?,
            },
            cull_mode: match desc.primitive.cull_mode.as_deref() {
                None | Some("none") => None,
                Some(name) => Some(convert::cull_face(name)?),
            },
            unclipped_depth: desc.primitive.unclipped_depth,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        };
        let depth_stencil = desc
            .depth_stencil
            .as_ref()
            .map(|depth| {
                Ok::<_, String>(wgpu::DepthStencilState {
                    format: convert::texture_format(&depth.format)?,
                    depth_write_enabled: Some(depth.depth_write_enabled),
                    depth_compare: Some(convert::compare_function(&depth.depth_compare)?),
                    stencil: StencilState {
                        front: stencil_face(&depth.stencil_front)?,
                        back: stencil_face(&depth.stencil_back)?,
                        read_mask: depth.stencil_read_mask,
                        write_mask: depth.stencil_write_mask,
                    },
                    bias: wgpu::DepthBiasState {
                        constant: depth.depth_bias,
                        slope_scale: depth.depth_bias_slope_scale,
                        clamp: depth.depth_bias_clamp,
                    },
                })
            })
            .transpose()?;
        // The fragment state's module, constants and targets, owned before
        // the state borrows them.
        let (fragment_module, fragment_constants, fragment_targets): FragmentParts =
            match desc.fragment.as_ref() {
                None => (None, Vec::new(), Vec::new()),
                Some(fragment) => (
                    Some(self.shaders.get(fragment.module)?.clone()),
                    constants_of(&fragment.constants),
                    fragment
                        .targets
                        .iter()
                        .map(|target| {
                            target
                                .as_ref()
                                .map(|target| {
                                    let format = convert::texture_format(&target.format)?;
                                    if !format
                                        .guaranteed_format_features(self.device.features())
                                        .allowed_usages
                                        .contains(TextureUsages::RENDER_ATTACHMENT)
                                    {
                                        return Err(format!(
                                            "{} is not a format a pipeline renders to",
                                            target.format
                                        ));
                                    }
                                    Ok(ColorTargetState {
                                        format,
                                        blend: target
                                            .blend
                                            .as_ref()
                                            .map(|blend| {
                                                Ok::<_, String>(BlendState {
                                                    color: blend_component(&blend.color)?,
                                                    alpha: blend_component(&blend.alpha)?,
                                                })
                                            })
                                            .transpose()?,
                                        write_mask: convert::color_writes(target.write_mask)?,
                                    })
                                })
                                .transpose()
                        })
                        .collect::<Result<Vec<Option<_>>, String>>()?,
                ),
            };
        let fragment = desc.fragment.as_ref().map(|fragment| FragmentState {
            module: fragment_module
                .as_deref()
                .expect("a fragment state names a module"),
            entry_point: fragment.entry_point.as_deref(),
            compilation_options: compilation_options(&fragment_constants),
            targets: &fragment_targets,
        });
        let pipeline = Arc::new(self.device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: desc.label.as_deref(),
                layout: layout.as_deref(),
                vertex,
                primitive,
                depth_stencil,
                multisample: MultisampleState {
                    count: desc.multisample.count,
                    mask: u64::from(desc.multisample.mask),
                    alpha_to_coverage_enabled: desc.multisample.alpha_to_coverage_enabled,
                },
                fragment,
                multiview_mask: None,
                cache: None,
            },
        ));
        Ok(self.pipelines.alloc(PipelineRes {
            raw: Pipeline::Render(pipeline),
            layout_groups,
        }))
    }

    /// `GPURenderPipeline.getBindGroupLayout(index)`: the layout a
    /// `"auto"` pipeline derived at `index` (PixiJS's mipmap generator asks
    /// for it), or the one its layout has there; registered, and its id.
    /// Throws when there is none.
    pub fn render_pipeline_get_bind_group_layout(
        &mut self,
        pipeline_id: u32,
        index: u32,
    ) -> Result<u32, String> {
        if !matches!(self.pipelines.get(pipeline_id)?.raw, Pipeline::Render(_)) {
            return Err(format!("no render pipeline {pipeline_id}"));
        }
        self.register_layout(pipeline_id, index, "render pipeline", true)
    }

    /// A compute pipeline from a `GPUComputePipelineDescriptor` (JSON):
    /// `layout` as a render pipeline's, `compute` its stage (`module` by
    /// id). Its id.
    pub fn create_compute_pipeline(&mut self, desc_json: String) -> Result<u32, String> {
        let desc: ComputePipelineDesc = convert::parse("createComputePipeline", &desc_json)?;
        let (layout, layout_groups) = self.pipeline_layout(desc.layout)?;
        let module = self.shaders.get(desc.compute.module)?.clone();
        let compute_constants = constants_of(&desc.compute.constants);
        let pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: desc.label.as_deref(),
                layout: layout.as_deref(),
                module: &module,
                entry_point: desc.compute.entry_point.as_deref(),
                compilation_options: compilation_options(&compute_constants),
                cache: None,
            },
        ));
        Ok(self.compute_pipelines.alloc(PipelineRes {
            raw: Pipeline::Compute(pipeline),
            layout_groups,
        }))
    }

    /// `GPUComputePipeline.getBindGroupLayout(index)`; its id.
    pub fn compute_pipeline_get_bind_group_layout(
        &mut self,
        pipeline_id: u32,
        index: u32,
    ) -> Result<u32, String> {
        if !matches!(
            self.compute_pipelines.get(pipeline_id)?.raw,
            Pipeline::Compute(_)
        ) {
            return Err(format!("no compute pipeline {pipeline_id}"));
        }
        self.register_layout(pipeline_id, index, "compute pipeline", false)
    }

    /// `GPURenderPipeline.destroy()`.
    pub fn destroy_render_pipeline(&mut self, id: u32) {
        self.pipelines.remove(id);
    }

    /// `GPUComputePipeline.destroy()`.
    pub fn destroy_compute_pipeline(&mut self, id: u32) {
        self.compute_pipelines.remove(id);
    }

    // --- Render bundles -------------------------------------------------------------------------

    /// A render bundle: a `GPURenderBundleEncoder` made from a
    /// `GPURenderBundleEncoderDescriptor` (JSON), recording `ops` (a JSON
    /// array of the pass ops `beginRenderPass` takes), finished. Its id.
    pub fn finish_render_bundle(
        &mut self,
        desc_json: String,
        ops_json: String,
    ) -> Result<u32, String> {
        let desc: convert::RenderBundleEncoderDesc =
            convert::parse("finishRenderBundle", &desc_json)?;
        let bundle = commands::bundle(self, &desc, &ops_json)?;
        Ok(self.bundles.alloc(Arc::new(bundle)))
    }

    /// A render bundle from `desc_json` (a `GPURenderBundleEncoderDescriptor`)
    /// and `ops` (the binary command stream of `src/gpu/command-stream.ts`,
    /// version 1): decoded directly into the `wgpu` encoder without JSON.
    pub fn finish_render_bundle_binary(
        &mut self,
        desc_json: String,
        ops: Vec<u8>,
    ) -> Result<u32, String> {
        let desc: convert::RenderBundleEncoderDesc =
            convert::parse("finishRenderBundle", &desc_json)?;
        let bundle = commands_binary::bundle(self, &desc, &ops)?;
        Ok(self.bundles.alloc(Arc::new(bundle)))
    }

    /// `GPURenderBundle.destroy()`.
    pub fn destroy_render_bundle(&mut self, id: u32) {
        self.bundles.remove(id);
    }

    // --- Commands -------------------------------------------------------------------------------

    /// `GPUCommandEncoder.finish()`: a command encoder recording `ops` (a
    /// JSON array: `beginRenderPass` and `beginComputePass` with the pass's
    /// ops inside, and the copies), finished. The command buffer's id, to
    /// `submit`.
    pub fn finish_command_encoder(&mut self, ops_json: String) -> Result<u32, String> {
        let buffer = commands::encode(self, &ops_json)?;
        Ok(self.commands.alloc(buffer))
    }

    /// `GPUCommandEncoder.finish()` over a binary command stream (version 1,
    /// `src/gpu/command-stream.ts`), decoded directly into `wgpu` commands.
    pub fn finish_command_encoder_binary(&mut self, ops: Vec<u8>) -> Result<u32, String> {
        let buffer = commands_binary::encode(self, &ops)?;
        Ok(self.commands.alloc(buffer))
    }

    /// `GPUQueue.submit(commandIds)`: the command buffers `finishCommandEncoder`
    /// gave, in order; each is submitted once. Then, when `presentAfter`,
    /// `present()`: throws when there is nothing to present.
    pub fn submit(&mut self, command_ids: Vec<u32>, present_after: bool) -> Result<(), String> {
        let mut buffers = Vec::with_capacity(command_ids.len());
        for id in command_ids {
            buffers.push(self.commands.remove(id).ok_or_else(|| {
                format!("no command buffer {id}: submitted already, or never made")
            })?);
        }
        self.queue.submit(buffers);
        if present_after && !self.present() {
            return Err("nothing to present: acquire a surface texture first".to_owned());
        }
        Ok(())
    }

    // --- Error scopes ----------------------------------------------------------------------------

    /// `pushErrorScope(filter)`: `"validation"`, `"out-of-memory"` or
    /// `"internal"`. Until `popErrorScope`, what `wgpu` would refuse is
    /// captured (and not logged), the first error of the kind.
    pub fn push_error_scope(&mut self, filter: String) -> Result<(), String> {
        self.scopes.push(
            self.device
                .push_error_scope(convert::error_filter(&filter)?),
        );
        Ok(())
    }

    /// `popErrorScope()`: the error the scope captured (its message), or
    /// `null` for none. Throws when no scope is pushed.
    pub fn pop_error_scope(&mut self) -> Result<Option<String>, String> {
        let scope = self
            .scopes
            .pop()
            .ok_or_else(|| "no error scope to pop: push one first".to_owned())?;
        Ok(pollster::block_on(scope.pop()).map(|error| error.to_string()))
    }

    // --- Helpers -----------------------------------------------------------------------------------

    /// A pipeline's `layout` (`"auto"`: `None`) and its bind group layout
    /// count, as its descriptor names them.
    fn pipeline_layout(
        &self,
        layout: convert::Layout,
    ) -> Result<(Option<Arc<wgpu::PipelineLayout>>, Option<usize>), String> {
        match layout.0 {
            None => Ok((None, None)),
            Some(id) => {
                let layout = self.pipeline_layouts.get(id)?;
                Ok((Some(layout.raw.clone()), Some(layout.groups)))
            }
        }
    }

    /// Whether the surface still has the device this was made for.
    fn check_current(&self) -> Result<(), String> {
        if self.is_current() {
            Ok(())
        } else {
            Err(format!(
                "the surface's device changed (generation {} -> {}): make a new WgpuDevice",
                self.generation,
                self.slot.device_generation()
            ))
        }
    }

    /// Pipeline `pipeline_id`'s bind group layout at `index`, registered:
    /// its id. `wgpu` panics on an index out of range, so a pipeline of an
    /// explicit layout is checked against its count, and one of `"auto"` is
    /// asked under a caught panic.
    fn register_layout(
        &mut self,
        pipeline_id: u32,
        index: u32,
        what: &str,
        render: bool,
    ) -> Result<u32, String> {
        let table = if render {
            &self.pipelines
        } else {
            &self.compute_pipelines
        };
        let pipeline = table.get(pipeline_id)?;
        let get = |index| match &pipeline.raw {
            Pipeline::Render(pipeline) => pipeline.get_bind_group_layout(index),
            Pipeline::Compute(pipeline) => pipeline.get_bind_group_layout(index),
        };
        let layout = match pipeline.layout_groups {
            Some(groups) => {
                if usize::try_from(index).is_ok_and(|index| index < groups) {
                    get(index)
                } else {
                    return Err(format!(
                        "the {what} {pipeline_id}'s layout has {groups} bind group layouts: none at {index}"
                    ));
                }
            }
            None => catch_unwind(AssertUnwindSafe(|| get(index))).map_err(|_| {
                format!("the {what} {pipeline_id} has no bind group layout at {index}")
            })?,
        };
        let layout = Arc::new(layout);
        Ok(self.layouts.alloc(layout))
    }
}

#[cfg(test)]
impl WgpuDevice {
    /// The device `surface_id` names ([`PixiSurface::id`]).
    pub(crate) fn from_surface_id(surface_id: u32) -> Result<Self, String> {
        crate::surface::slot(surface_id)
            .ok_or_else(|| format!("no surface {surface_id}: dropped, or never made"))
            .and_then(Self::of_slot)
    }
}

// --- What commands.rs reaches --------------------------------------------------------------

impl WgpuDevice {
    /// The device, to encode with.
    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub(crate) fn buffer(&self, id: u32) -> Result<&Arc<wgpu::Buffer>, String> {
        self.buffers.get(id).map(|buffer| &buffer.raw)
    }

    pub(crate) fn texture(&self, id: u32) -> Result<&TextureRes, String> {
        self.textures.get(id)
    }

    pub(crate) fn view(&self, id: u32) -> Result<&ViewRes, String> {
        self.views.get(id)
    }

    pub(crate) fn bind_group(&self, id: u32) -> Result<&Arc<wgpu::BindGroup>, String> {
        self.bind_groups.get(id)
    }

    pub(crate) fn render_pipeline(&self, id: u32) -> Result<&Arc<RenderPipeline>, String> {
        match &self.pipelines.get(id)?.raw {
            Pipeline::Render(pipeline) => Ok(pipeline),
            Pipeline::Compute(_) => Err(format!("no render pipeline {id}")),
        }
    }

    pub(crate) fn compute_pipeline(&self, id: u32) -> Result<&Arc<wgpu::ComputePipeline>, String> {
        match &self.compute_pipelines.get(id)?.raw {
            Pipeline::Compute(pipeline) => Ok(pipeline),
            Pipeline::Render(_) => Err(format!("no compute pipeline {id}")),
        }
    }

    pub(crate) fn bundle(&self, id: u32) -> Result<&Arc<RenderBundle>, String> {
        self.bundles.get(id)
    }
}

impl Drop for WgpuDevice {
    fn drop(&mut self) {
        // The scopes still open go innermost first: `wgpu` panics on a pop
        // that is not of the innermost scope, and a `Vec` drops its items
        // first to last.
        while let Some(scope) = self.scopes.pop() {
            drop(scope.pop());
        }
    }
}

/// The rows of a copied frame (`bytes_per_row` bytes each, of which the
/// first `width × 4` are pixels) as tight RGBA8: BGRA swapped to RGBA when
/// `bgra`, and premultiplied RGB divided by its alpha when `unpremultiply`.
#[cfg(not(target_arch = "wasm32"))]
fn frame_rgba(
    copied: &[u8],
    (width, height): (u32, u32),
    bytes_per_row: u32,
    bgra: bool,
    unpremultiply: bool,
) -> Vec<u8> {
    let row = (width * 4) as usize;
    let mut rgba = Vec::with_capacity(row * height as usize);
    for line in copied[..(bytes_per_row * height) as usize].chunks_exact(bytes_per_row as usize) {
        for &[one, two, three, alpha] in line[..row].as_chunks::<4>().0 {
            let [r, g, b] = if bgra {
                [three, two, one]
            } else {
                [one, two, three]
            };
            if unpremultiply {
                rgba.extend_from_slice(&[
                    image_decode::unpremultiply(r, alpha),
                    image_decode::unpremultiply(g, alpha),
                    image_decode::unpremultiply(b, alpha),
                    alpha,
                ]);
            } else {
                rgba.extend_from_slice(&[r, g, b, alpha]);
            }
        }
    }
    rgba
}

/// A fragment state's module, constants and targets, owned before the
/// state borrows them.
type FragmentParts<'a> = (
    Option<Arc<ShaderModule>>,
    Vec<(&'a str, f64)>,
    Vec<Option<ColorTargetState>>,
);

/// WebGPU's `constants` of a stage, by name (in order, so a shader is
/// compiled the same every time).
fn constants_of(constants: &HashMap<String, f64>) -> Vec<(&str, f64)> {
    let mut constants: Vec<(&str, f64)> = constants
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .collect();
    constants.sort_by(|a, b| a.0.cmp(b.0));
    constants
}

/// `PipelineCompilationOptions` of a stage's `constants`.
fn compilation_options<'a>(constants: &'a [(&'a str, f64)]) -> PipelineCompilationOptions<'a> {
    PipelineCompilationOptions {
        constants,
        zero_initialize_workgroup_memory: true,
    }
}

/// How many mips (or layers) a view of `available` of them takes from
/// `base`: `count`, or all the rest when left out; `Err` when the range is
/// empty or runs past the end.
fn view_range(
    base_name: &str,
    count_name: &str,
    available: u32,
    base: u32,
    count: Option<u32>,
) -> Result<u32, String> {
    let outside = || {
        format!(
            "the view's {base_name} {base} and {count_name} {} are outside",
            count.map_or_else(|| "(left out)".to_owned(), |count| count.to_string())
        )
    };
    let rest = available.checked_sub(base).ok_or_else(outside)?;
    match count {
        Some(count) if count <= rest => Ok(count),
        None if rest > 0 => Ok(rest),
        _ => Err(outside()),
    }
}

/// A `GPUStencilFaceState` with WebGPU's defaults (`"always"`, `"keep"`).
fn stencil_face(face: &convert::StencilFaceState) -> Result<StencilFaceState, String> {
    Ok(StencilFaceState {
        compare: match face.compare.as_deref() {
            None => CompareFunction::Always,
            Some(name) => convert::compare_function(name)?,
        },
        fail_op: match face.fail_op.as_deref() {
            None => wgpu::StencilOperation::Keep,
            Some(name) => convert::stencil_operation(name)?,
        },
        depth_fail_op: match face.depth_fail_op.as_deref() {
            None => wgpu::StencilOperation::Keep,
            Some(name) => convert::stencil_operation(name)?,
        },
        pass_op: match face.pass_op.as_deref() {
            None => wgpu::StencilOperation::Keep,
            Some(name) => convert::stencil_operation(name)?,
        },
    })
}

/// A `GPUBlendComponent`.
fn blend_component(component: &BlendComponent) -> Result<wgpu::BlendComponent, String> {
    Ok(wgpu::BlendComponent {
        src_factor: convert::blend_factor(&component.src_factor)?,
        dst_factor: convert::blend_factor(&component.dst_factor)?,
        operation: match component.operation.as_deref() {
            None => wgpu::BlendOperation::Add,
            Some(name) => convert::blend_operation(name)?,
        },
    })
}
