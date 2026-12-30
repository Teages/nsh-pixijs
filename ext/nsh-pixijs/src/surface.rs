//! A GPU surface shared between NSH's render thread and the thread that
//! draws into it: where a PixiJS scene will render offscreen, from JS's
//! thread, for a GPU view to show.
//!
//! [`PixiSurface`] is what TSX holds (`new PixiSurface()`): it registers a
//! slot in a table under a `u32` id, and is removed when dropped. TSX mounts
//! a view drawn by [`PixiGpuRenderer`] beside it
//! (`gpuView("nsh-pixijs/surface", …)`) and passes the id as the view's
//! `surfaceId` prop. The renderer binds to the slot; when NSH prepares the
//! renderer it publishes the view's `wgpu::Device`, `Queue` and its
//! [`GpuWaker`] into the slot, and each of its frames reports its target
//! (format, size, scale) there, emitting `ready` once per change.
//!
//! Whoever holds the surface draws with the published device into the slot's
//! back buffer, swaps the two buffers and wakes the view: a PixiJS renderer
//! through the `wgpu` bridge (`gpu::WgpuDevice`), which acquires the
//! back buffer ([`SurfaceSlot::acquire_backbuffer`]), draws into it and
//! presents it ([`SurfaceSlot::present_backbuffer`]). Either way the
//! renderer's next frame blits the front buffer into the view's target with
//! one draw call. The device is shared, not copied, so the textures the
//! drawing thread makes are the ones the render thread samples.
//!
//! Both sides only lock the slot's state, briefly and in one piece, so the
//! surface may be drawn from any thread, while the view renders.
//!
//! A surface needs no view: [`PixiSurface::new_headless`] binds one to a
//! device of the process's own (opened once for them all) with a target of
//! the size asked, and [`WgpuDevice::readback_rgba`] reads its front buffer
//! back as RGBA, so a scene renders and its pixels are checked with no
//! window, as a test does.

use std::{
    borrow::Cow,
    collections::HashMap,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicU32, Ordering},
    },
};

use nsh_core::{JsonValue, prelude::*};
use nsh_gpu::{GpuContext, GpuFrame, GpuRenderer, GpuWaker, wgpu};
use serde_json::json;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, Extent3d, FragmentState, Operations,
    PipelineLayoutDescriptor, RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline,
    RenderPipelineDescriptor, Sampler, ShaderModuleDescriptor, ShaderSource, TextureDescriptor,
    TextureDimension, TextureFormat, TextureUsages, TextureView, TextureViewDescriptor,
    VertexState,
};
#[cfg(test)]
use wgpu::{Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor};

/// The name the view's `surfaceId` prop arrives under.
pub(crate) const SURFACE_ID: &str = "surfaceId";

/// The size of the triangle shader's uniforms ([`TRIANGLE_WGSL`]'s `Uniforms`).
#[cfg(test)]
const UNIFORMS_SIZE: u64 = 64;

// --- The table ------------------------------------------------------------------------

fn table() -> &'static Mutex<HashMap<u32, Arc<SurfaceSlot>>> {
    static TABLE: OnceLock<Mutex<HashMap<u32, Arc<SurfaceSlot>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Locks `mutex`, a poisoned one included: nothing in a slot's state can
/// panic in a way that leaves it unfit.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The slot registered as `id`: what a `WgpuDevice` keeps of the surface.
pub(crate) fn slot(id: u32) -> Option<Arc<SurfaceSlot>> {
    lock(table()).get(&id).cloned()
}

// --- The headless device ------------------------------------------------------------

/// The device of headless surfaces, native only: opened once for the process.
#[cfg(not(target_arch = "wasm32"))]
mod headless {
    use std::sync::{Arc, OnceLock};

    use nsh_gpu::wgpu::{self, DeviceDescriptor, RequestAdapterOptions};

    type Device = Result<(Arc<wgpu::Device>, Arc<wgpu::Queue>), String>;

    /// The headless device and queue, opened on the first call and kept for
    /// the process (or the reason none could be, kept as well: a machine
    /// without a GPU answers the same every time).
    pub(crate) fn device() -> Result<(Arc<wgpu::Device>, Arc<wgpu::Queue>), String> {
        static DEVICE: OnceLock<Device> = OnceLock::new();
        DEVICE.get_or_init(open).clone()
    }

    /// As NSH opens a surface's device: the machine's adapter, with all of
    /// its features and limits (a fallback one when none other answers, as
    /// Mesa's lavapipe on a machine without a GPU; the default descriptor
    /// when the adapter refuses its own limits), with no display handle, so
    /// it opens with no window system. What `wgpu` checks outside the error
    /// scopes TS pushes goes to stderr, as it goes to NSH's log for a view's
    /// device (`wgpu`'s own default panics the engine thread).
    fn open() -> Device {
        pollster::block_on(async {
            let instance =
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter = match instance
                .request_adapter(&RequestAdapterOptions::default())
                .await
            {
                Ok(adapter) => adapter,
                Err(_) => instance
                    .request_adapter(&RequestAdapterOptions {
                        force_fallback_adapter: true,
                        ..Default::default()
                    })
                    .await
                    .map_err(|error| format!("no GPU adapter for a headless surface, neither a default one nor a fallback one: {error}"))?,
            };
            // wgpu reports its experimental features in `adapter.features()`
            // too, and refuses a device that asks for them unless the instance
            // enabled them. Asking for everything else keeps the
            // compression and format features; leaving them in used to make
            // the primary request fail and silently open a featureless device.
            let features = adapter
                .features()
                .difference(wgpu::Features::all_experimental_mask());
            let descriptor = DeviceDescriptor {
                label: Some("nsh-pixijs headless"),
                required_features: features,
                required_limits: adapter.limits(),
                ..Default::default()
            };
            let (device, queue) = match adapter.request_device(&descriptor).await {
                Ok(device) => device,
                Err(error) => {
                    // Retry with the adapter's features but the spec's default
                    // limits first (some drivers refuse their own limit set),
                    // and only then with nothing asked for.
                    let with_features = DeviceDescriptor {
                        label: Some("nsh-pixijs headless"),
                        required_features: features,
                        ..Default::default()
                    };
                    match adapter.request_device(&with_features).await {
                        Ok(device) => device,
                        Err(feature_error) => {
                            let bare = DeviceDescriptor {
                                label: Some("nsh-pixijs headless"),
                                ..Default::default()
                            };
                            adapter
                                .request_device(&bare)
                                .await
                                .map_err(|bare_error| {
                                    format!(
                                        "no device for a headless surface: not with the adapter's features and limits ({error}), nor with its features alone ({feature_error}), nor with the defaults ({bare_error})"
                                    )
                                })?
                        }
                    }
                }
            };
            device.on_uncaptured_error(Arc::new(|error| {
                eprintln!("nsh-pixijs: headless device: uncaptured wgpu error: {error}");
            }));
            Ok((Arc::new(device), Arc::new(queue)))
        })
    }
}

// --- The surface ----------------------------------------------------------------------

/// A surface a PixiJS scene draws into offscreen, shown by a GPU view.
///
/// A component makes one (`new PixiSurface()`), draws into it from
/// `requestAnimationFrame` through a `WgpuDevice` and mounts its view with
/// `gpuView("nsh-pixijs/surface", …)`, passing
/// [`PixiSurface::id`] as the view's `surfaceId` prop. Dropping it (or
/// `dispose()`) unregisters it: its view then clears, and draws nothing more.
#[class]
pub struct PixiSurface {
    id: u32,
    slot: Arc<SurfaceSlot>,
}

#[class]
impl PixiSurface {
    /// A surface no view shows, ready at once: bound to a device of the
    /// process's own (opened once, and shared by every headless surface: the
    /// machine's adapter's with all of its features and limits, or a
    /// fallback one's, as Mesa's lavapipe on a machine without a GPU), with
    /// the target `width` × `height` pixels in `Rgba8Unorm` at `scale` pixels
    /// a point (1). A PixiJS renderer draws into it through a `WgpuDevice`
    /// of it (`new WgpuDevice(surface)`, `surface.isReady` being `true`) and
    /// what it presents is read back (`WgpuDevice.readbackRgba`): a scene is
    /// rendered and its pixels checked with no window, as a test does.
    /// Throws when no adapter answers, or the size is empty.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_headless(width: u32, height: u32, scale: Option<f64>) -> Result<Self, String> {
        let target = Target::headless(width, height, scale)?;
        let (device, queue) = headless::device()?;
        let surface = PixiSurface::new();
        surface.slot.bind_headless(device, queue, target);
        Ok(surface)
    }

    /// Resizes a headless surface's target to `width` × `height` pixels at
    /// `scale` pixels a point (1): the device stays (a `WgpuDevice` of it
    /// goes on working), the next frame is drawn into buffers of the new
    /// size, and until it is presented the last frame stays what
    /// `readbackRgba` reads, in its own size. Throws as `newHeadless` does.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn resize_headless(
        &self,
        width: u32,
        height: u32,
        scale: Option<f64>,
    ) -> Result<(), String> {
        self.slot
            .set_target(Target::headless(width, height, scale)?);
        Ok(())
    }

    /// A surface of its own, ready once a view with a device draws it.
    pub fn new() -> Self {
        static NEXT_ID: AtomicU32 = AtomicU32::new(1);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let slot = Arc::new(SurfaceSlot {
            id,
            state: Mutex::new(State::default()),
            submitted_frames: AtomicU32::new(0),
            presented_frames: AtomicU32::new(0),
            device_generation: AtomicU32::new(0),
        });
        lock(table()).insert(id, slot.clone());
        PixiSurface { id, slot }
    }

    /// Its id: the `surfaceId` prop of the view that shows it.
    #[getter]
    pub fn id(&self) -> u32 {
        self.id
    }

    /// Whether the surface can be drawn into: the view prepared a device for
    /// the surface and reported the target it blits into.
    #[getter]
    pub fn is_ready(&self) -> bool {
        let state = lock(&self.slot.state);
        state.handle.is_some() && state.target.is_some()
    }

    /// The target's width in pixels; 0 until the view's first frame.
    #[getter]
    pub fn width(&self) -> u32 {
        lock(&self.slot.state)
            .target
            .map_or(0, |target| target.width)
    }

    /// The target's height in pixels; 0 until the view's first frame.
    #[getter]
    pub fn height(&self) -> u32 {
        lock(&self.slot.state)
            .target
            .map_or(0, |target| target.height)
    }

    /// The target's texture format (`"Rgba8Unorm"`, `"Bgra8Unorm"`); empty
    /// until the view's first frame.
    #[getter]
    pub fn format(&self) -> String {
        lock(&self.slot.state)
            .target
            .map_or_else(String::new, |target| format!("{:?}", target.format))
    }

    /// The target's pixels per point; 0 until the view's first frame.
    #[getter]
    pub fn scale(&self) -> f64 {
        lock(&self.slot.state)
            .target
            .map_or(0.0, |target| f64::from(target.scale))
    }

    /// The target's texture format as WebGPU names it (`"bgra8unorm"`,
    /// `"rgba8unorm"`): what a PixiJS renderer is configured with. Empty
    /// until the view's first frame.
    #[getter]
    pub fn webgpu_format(&self) -> String {
        lock(&self.slot.state)
            .target
            .map_or_else(String::new, |target| {
                crate::gpu::convert::webgpu_format(target.format).to_owned()
            })
    }

    /// The frames submitted to the surface through the `wgpu` bridge.
    #[getter]
    pub fn submitted_frames(&self) -> u32 {
        self.slot.submitted_frames.load(Ordering::Relaxed)
    }

    /// The frames the view blitted from the surface.
    #[getter]
    pub fn presented_frames(&self) -> u32 {
        self.slot.presented_frames.load(Ordering::Relaxed)
    }

    /// The devices the view prepared with for the surface so far: 0 until
    /// it does, then one more whenever NSH opens a device again (a surface
    /// left without GPU views closes its device after a while), which is
    /// when what was made with the old one is no longer usable. A headless
    /// surface's is 1 from the start.
    #[getter]
    pub fn device_generation(&self) -> u32 {
        self.slot.device_generation.load(Ordering::Relaxed)
    }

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
}

#[cfg(test)]
impl PixiSurface {
    /// Draws a frame into the surface's back buffer, with the device the
    /// view published: a triangle turning by `phase` (in turns, any finite
    /// number; its colors turn with it), on a transparent clear. The frame
    /// becomes the one the view's next blit shows, and the view is woken to
    /// render it. Returns `false`, drawing nothing, while the surface is not
    /// ready (`is_ready` is `false`): no view drew it yet.
    ///
    /// Safe to call from any thread, JS's included: the work is encoded and
    /// submitted there, on the render thread's own queue.
    pub fn render_test_frame(&self, phase: f64) -> bool {
        let phase = if phase.is_finite() {
            phase.rem_euclid(1.0) as f32
        } else {
            0.0
        };
        let mut state = lock(&self.slot.state);
        let Some(handle) = state.handle.clone() else {
            return false;
        };
        let Some(target) = state.target else {
            return false;
        };
        if target.width == 0 || target.height == 0 {
            return false;
        }
        let generation = self.slot.device_generation.load(Ordering::Relaxed);
        Buffers::ensure(&mut state, &handle, generation, target);
        let buffers = state.buffers.as_mut().expect("just made");
        let triangle = buffers
            .triangle
            .get_or_insert_with(|| Triangle::new(&handle.device, target.format));
        // The triangle's handles (cheap clones), out of the buffers' borrow.
        let (uniform_buffer, pipeline, bind_group) = (
            triangle.uniforms.clone(),
            triangle.pipeline.clone(),
            triangle.bind_group.clone(),
        );
        let buffers = state.buffers.as_ref().expect("just made");
        let uniforms = Uniforms {
            angle: phase * std::f32::consts::TAU,
            hue: phase,
            aspect: target.height as f32 / target.width as f32,
            colors: [
                hsv(phase, 1.0, 1.0),
                hsv(phase + 1.0 / 3.0, 1.0, 1.0),
                hsv(phase + 2.0 / 3.0, 1.0, 1.0),
            ],
        };
        handle
            .queue
            .write_buffer(&uniform_buffer, 0, &uniforms.bytes());
        let mut encoder = handle
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("nsh-pixijs surface frame"),
            });
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nsh-pixijs triangle"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &buffers.back().view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: clear(),
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        handle.queue.submit(Some(encoder.finish()));
        state.buffers.as_mut().expect("just made").swap();
        state.retained_front = None;
        drop(state);
        self.slot.submitted(&handle);
        true
    }
}
impl Default for PixiSurface {
    fn default() -> Self {
        PixiSurface::new()
    }
}

impl PixiSurface {
    /// The slot the surface and its view's renderer share: what a
    /// `WgpuDevice` keeps of it.
    pub(crate) fn surface_slot(&self) -> Arc<SurfaceSlot> {
        self.slot.clone()
    }
}

impl Drop for PixiSurface {
    fn drop(&mut self) {
        lock(table()).remove(&self.id);
    }
}

// --- The renderer ---------------------------------------------------------------------

/// The renderer of a surface's view (`gpuView("nsh-pixijs/surface", …)`):
/// the view's `surfaceId` prop names the [`PixiSurface`] it shows. It
/// publishes the device NSH prepared it with into the surface, reports each
/// frame's target into it (emitting `ready` when the target first is known
/// or changes) and blits the surface's front buffer into the target, one
/// draw call; with no frame to show yet, it only clears.
///
/// The blit is upright: the front buffer's top row is shown at the top of
/// the view. NSH shows the target's row 0 at the top (the target is the
/// view's own texture), as a texture a renderer drew into directly, so
/// whatever a PixiJS renderer puts at the top of the back buffer is what
/// the view shows on top.
#[derive(Default)]
pub struct PixiGpuRenderer {
    /// The device NSH prepared this renderer with, kept to publish it to
    /// the surface bound after that as well.
    device: Option<Arc<wgpu::Device>>,
    queue: Option<Arc<wgpu::Queue>>,
    waker: Option<GpuWaker>,
    /// The `surfaceId` prop as it came, and the slot it names when it exists.
    surface_id: Option<u32>,
    slot: Option<Arc<SurfaceSlot>>,
    blit: Option<Blit>,
}

impl PixiGpuRenderer {
    /// A renderer for whichever surface the view's `surfaceId` names.
    pub fn new() -> Self {
        Self::default()
    }

    /// Publishes the prepared device into the bound surface, if there is
    /// one: the surface's drawing thread gets it, and what was made with
    /// the device before is dropped there.
    fn publish(&mut self) {
        let (Some(slot), Some(device), Some(queue), Some(waker)) =
            (&self.slot, &self.device, &self.queue, &self.waker)
        else {
            return;
        };
        let mut state = lock(&slot.state);
        state.handle = Some(Handle {
            device: device.clone(),
            queue: queue.clone(),
            waker: waker.clone(),
        });
        // Textures belong to the device that made them.
        state.buffers = None;
        state.retained_front = None;
        // Counted under the lock, so a `WgpuDevice` never pairs a device
        // with the generation of another.
        slot.device_generation.fetch_add(1, Ordering::Relaxed);
        drop(state);
    }

    /// Binds the surface `surface_id` names, now that it may exist.
    fn bind(&mut self) {
        if self.slot.is_none()
            && let Some(slot) = self.surface_id.and_then(slot)
        {
            self.slot = Some(slot);
            self.publish();
        }
    }

    /// The blit for `device` and `format`, made again when either changed.
    fn blit(&mut self, device: &wgpu::Device, format: TextureFormat) -> &mut Blit {
        if self.blit.as_ref().is_none_or(|blit| blit.format != format) {
            self.blit = Some(Blit::new(device, format));
        }
        self.blit.as_mut().expect("just made")
    }
}

impl GpuRenderer for PixiGpuRenderer {
    fn prepare(&mut self, cx: &GpuContext<'_>) {
        self.device = Some(Arc::new(cx.device().clone()));
        self.queue = Some(Arc::new(cx.queue().clone()));
        self.waker = Some(cx.waker());
        // Pipelines and bind groups belong to the device that made them.
        self.blit = None;
        self.publish();
    }

    fn set_prop(&mut self, name: &str, value: Option<&JsonValue>) {
        if name == SURFACE_ID {
            self.surface_id = value
                .and_then(JsonValue::as_u64)
                .map(|id| id as u32)
                .filter(|id| *id != 0);
            self.slot = self.surface_id.and_then(slot);
            self.publish();
        }
    }

    fn render(&mut self, frame: &mut GpuFrame<'_>) {
        // The surface may have been made after the prop came.
        self.bind();
        let target = Target {
            format: frame.format(),
            width: frame.width(),
            height: frame.height(),
            scale: frame.scale(),
        };
        let mut front = None;
        if let Some(slot) = &self.slot {
            let mut state = lock(&slot.state);
            if state.target != Some(target) {
                state.target = Some(target);
                frame.emit(
                    "ready",
                    json!({
                        "width": target.width,
                        "height": target.height,
                        "scale": target.scale,
                        "format": format!("{:?}", target.format),
                    }),
                );
            }
            let generation = slot.device_generation.load(Ordering::Relaxed);
            // The buffer to show, taken out of the lock: which of the two it
            // is names the bind group made for it. Only a presented buffer is
            // blitted; while a resized backbuffer is being drawn, the last
            // presented frame for this device stays shown instead of flashing
            // blank.
            front = state
                .buffers
                .as_ref()
                .filter(|buffers| buffers.generation == generation && buffers.presented)
                .map(|buffers| {
                    let (front, which) = buffers.front();
                    (front.view.clone(), which, generation)
                })
                .or_else(|| {
                    state
                        .retained_front
                        .as_ref()
                        .filter(|retained| retained.generation == generation)
                        .map(|retained| (retained.buffer.view.clone(), retained.which, generation))
                });
        }
        // The target's view, out of the frame: the encoder is borrowed for
        // the pass while the attachment names it.
        let target_view = frame.target().clone();
        let device = frame.device().clone();
        let mut pass = frame.encoder().begin_render_pass(&RenderPassDescriptor {
            label: Some("nsh-pixijs surface blit"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &target_view,
                depth_slice: None,
                resolve_target: None,
                ops: clear(),
            })],
            ..Default::default()
        });
        if let Some((view, which, generation)) = front {
            let blit = self.blit(&device, target.format);
            // The handle, out of the blit's borrow.
            let bind_group = blit.bind_group(&device, generation, which, &view).clone();
            pass.set_pipeline(&blit.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            self.slot
                .as_ref()
                .expect("a front buffer means a slot")
                .presented_frames
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

// --- What the slot holds ----------------------------------------------------------

/// A surface's slot, shared by its [`PixiSurface`], the [`PixiGpuRenderer`]
/// showing it and the `WgpuDevice` a PixiJS renderer draws through.
pub(crate) struct SurfaceSlot {
    id: u32,
    state: Mutex<State>,
    submitted_frames: AtomicU32,
    presented_frames: AtomicU32,
    device_generation: AtomicU32,
}

impl SurfaceSlot {
    /// The id its [`PixiSurface`] is registered as.
    pub(crate) fn id(&self) -> u32 {
        self.id
    }
    /// The devices the view prepared with so far: what the buffers belong
    /// to.
    pub(crate) fn device_generation(&self) -> u32 {
        self.device_generation.load(Ordering::Relaxed)
    }

    /// The view's device, queue and waker, once the view published them,
    /// with the generation they belong to.
    pub(crate) fn handle(&self) -> Option<(Handle, u32)> {
        let state = lock(&self.state);
        let handle = state.handle.clone()?;
        Some((handle, self.device_generation.load(Ordering::Relaxed)))
    }

    /// The view's target, as of its last frame: `None` until it had one.
    pub(crate) fn target(&self) -> Option<Target> {
        lock(&self.state).target
    }

    /// Binds the slot to a headless surface's `device` and `queue`, with no
    /// view to wake, and reports `target` as its target: what a view's
    /// renderer does on `prepare` and its first frame, at once. What was
    /// made with the device before belongs to another, so the buffers go,
    /// and the generation counts one more, as a `WgpuDevice` expects.
    #[cfg(not(target_arch = "wasm32"))]
    fn bind_headless(&self, device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>, target: Target) {
        let mut state = lock(&self.state);
        state.handle = Some(Handle {
            device,
            queue,
            waker: GpuWaker::new(|| {}),
        });
        state.target = Some(target);
        state.buffers = None;
        state.retained_front = None;
        self.device_generation.fetch_add(1, Ordering::Relaxed);
    }

    /// Reports `target` as the slot's target, as a view does each frame:
    /// the next frame's buffers are made for it; until then the last frame
    /// presented stays the one shown.
    #[cfg(not(target_arch = "wasm32"))]
    fn set_target(&self, target: Target) {
        lock(&self.state).target = Some(target);
    }

    /// The frame shown now: the front buffer's texture with its width,
    /// height and format, once one was presented into the current buffers
    /// (the device's and the target's), or the last presented frame retained
    /// across a resize while the new size's first frame is still being drawn;
    /// `None` before the first present, and after the device changed.
    pub(crate) fn front(&self) -> Option<(Arc<wgpu::Texture>, u32, u32, TextureFormat)> {
        let state = lock(&self.state);
        let generation = self.device_generation.load(Ordering::Relaxed);
        if let Some(buffers) = state
            .buffers
            .as_ref()
            .filter(|buffers| buffers.generation == generation && buffers.presented)
        {
            let (front, _) = buffers.front();
            return Some((
                front.texture.clone(),
                buffers.target.width,
                buffers.target.height,
                buffers.target.format,
            ));
        }
        state
            .retained_front
            .as_ref()
            .filter(|retained| retained.generation == generation)
            .map(|retained| {
                (
                    retained.buffer.texture.clone(),
                    retained.target.width,
                    retained.target.height,
                    retained.target.format,
                )
            })
    }

    /// The back buffer to draw the next frame into: its texture, its view,
    /// the target's size and format. The same until [`Self::present_backbuffer`],
    /// and made again when the target or the device changes.
    pub(crate) fn acquire_backbuffer(&self) -> Result<Backbuffer, String> {
        SurfaceSlot::acquire(&mut lock(&self.state), self.device_generation())
    }

    /// Makes the back buffer [`Self::acquire_backbuffer`] gave the one the
    /// view's next frame shows, and wakes the view: `false` with no buffer
    /// acquired, or none left that belongs to the current device.
    pub(crate) fn present_backbuffer(&self) -> bool {
        let mut state = lock(&self.state);
        let generation = self.device_generation.load(Ordering::Relaxed);
        let Some(buffers) = state
            .buffers
            .as_mut()
            .filter(|buffers| buffers.generation == generation)
        else {
            return false;
        };
        buffers.swap();
        state.retained_front = None;
        let handle = state.handle.clone();
        drop(state);
        if let Some(handle) = handle {
            self.submitted(&handle);
            true
        } else {
            false
        }
    }

    /// The acquire, on the locked `state`.
    fn acquire(state: &mut State, generation: u32) -> Result<Backbuffer, String> {
        let handle = state
            .handle
            .clone()
            .ok_or("the surface is not ready: no GPU view is drawing it")?;
        let target = state
            .target
            .filter(|target| target.width > 0 && target.height > 0)
            .ok_or("the surface is not ready: its view has not reported its size")?;
        Buffers::ensure(state, &handle, generation, target);
        let back = state.buffers.as_ref().expect("just made").back();
        Ok((
            back.texture.clone(),
            back.view.clone(),
            target.width,
            target.height,
            target.format,
        ))
    }

    /// Counts a frame submitted with `handle`, and wakes the view to show it.
    fn submitted(&self, handle: &Handle) {
        self.submitted_frames.fetch_add(1, Ordering::Relaxed);
        handle.waker.wake();
    }
}

/// The slot's state, locked as one: what the renderer published, the target
/// it reported, the current buffers made for it, and any previous presented
/// front buffer retained across a resize until the new size presents.
#[derive(Default)]
struct State {
    handle: Option<Handle>,
    target: Option<Target>,
    buffers: Option<Buffers>,
    retained_front: Option<RetainedFront>,
}

/// The last presented front buffer kept alive across a target resize so the
/// view keeps blitting it until the new-size back buffer is actually presented.
struct RetainedFront {
    generation: u32,
    target: Target,
    buffer: SurfaceBuffer,
    which: usize,
}

/// What the renderer publishes for the surface's drawing thread: clones
/// of the view's device, queue and waker, which the drawing thread keeps
/// for as long as it draws.
#[derive(Clone)]
pub(crate) struct Handle {
    pub(crate) device: Arc<wgpu::Device>,
    pub(crate) queue: Arc<wgpu::Queue>,
    waker: GpuWaker,
}

/// The view's target, as of the renderer's last frame.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Target {
    pub(crate) format: TextureFormat,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) scale: f32,
}

impl Target {
    /// A headless surface's target: `width` × `height` pixels in
    /// `Rgba8Unorm` (the format frames are read back in) at `scale` pixels a
    /// point (1). `Err` for an empty size or a scale that is not a positive
    /// number.
    #[cfg(not(target_arch = "wasm32"))]
    fn headless(width: u32, height: u32, scale: Option<f64>) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!(
                "a surface's target is at least 1 × 1 pixel, not {width} × {height}"
            ));
        }
        let scale = scale.unwrap_or(1.0);
        if !(scale.is_finite() && scale > 0.0) {
            return Err(format!(
                "a surface's scale is a positive number of pixels a point, not {scale}"
            ));
        }
        Ok(Target {
            format: TextureFormat::Rgba8Unorm,
            width,
            height,
            scale: scale as f32,
        })
    }
}

/// What the surface's two buffers are for: drawn into by a PixiJS renderer,
/// sampled by the blit, and copied to or from.
pub(crate) const SURFACE_BUFFER_USAGES: TextureUsages = TextureUsages::RENDER_ATTACHMENT
    .union(TextureUsages::TEXTURE_BINDING)
    .union(TextureUsages::COPY_SRC)
    .union(TextureUsages::COPY_DST);

/// The surface's back buffer as acquired: its texture, its view, the
/// target's width and height, and its format.
type Backbuffer = (
    Arc<wgpu::Texture>,
    Arc<wgpu::TextureView>,
    u32,
    u32,
    TextureFormat,
);

/// The surface's two buffers: the frame drawn (`back`) and the one shown
/// (`front`), swapped after each submit, made for one device and target.
struct Buffers {
    generation: u32,
    target: Target,
    a: SurfaceBuffer,
    b: SurfaceBuffer,
    /// Whether `a` is the one shown.
    front_is_a: bool,
    /// Whether a frame was presented into these buffers: until then the
    /// front buffer is one nothing drew, and there is nothing to read back.
    presented: bool,
    /// The triangle's pipeline and what it binds, made when first drawn.
    #[cfg(test)]
    triangle: Option<Triangle>,
}

/// One of the surface's buffers: its texture, and its view (which keeps
/// the texture alive).
struct SurfaceBuffer {
    texture: Arc<wgpu::Texture>,
    view: Arc<wgpu::TextureView>,
}

impl Buffers {
    /// The surface's buffers for the device of `generation`'s `handle` and
    /// for `target`, in `state`: made when there are none for them (none
    /// yet, or ones made for another device or target, now replaced). When
    /// replacing already-presented buffers of the same device, the previous
    /// front buffer is moved into `state.retained_front` so renders that run
    /// before the new-size frame presents do not flash blank.
    fn ensure(state: &mut State, handle: &Handle, generation: u32, target: Target) {
        if state
            .buffers
            .as_ref()
            .is_none_or(|buffers| !buffers.matches(generation, target))
        {
            if let Some(old) = state.buffers.take() {
                if old.generation == generation && old.presented {
                    let old_target = old.target;
                    let (buffer, which) = old.into_front();
                    state.retained_front = Some(RetainedFront {
                        generation,
                        target: old_target,
                        buffer,
                        which,
                    });
                } else if old.generation != generation {
                    state.retained_front = None;
                }
            }
            state.buffers = Some(Buffers::new(&handle.device, generation, target));
        }
    }

    /// Two textures for `target`'s pixels in its format, on `device`.
    fn new(device: &wgpu::Device, generation: u32, target: Target) -> Self {
        let make = || {
            let texture = device.create_texture(&TextureDescriptor {
                label: Some("nsh-pixijs surface buffer"),
                size: Extent3d {
                    width: target.width,
                    height: target.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: target.format,
                usage: SURFACE_BUFFER_USAGES,
                view_formats: &[],
            });
            let view = texture.create_view(&TextureViewDescriptor::default());
            SurfaceBuffer {
                texture: Arc::new(texture),
                view: Arc::new(view),
            }
        };
        Self {
            generation,
            target,
            a: make(),
            b: make(),
            front_is_a: true,
            presented: false,
            #[cfg(test)]
            triangle: None,
        }
    }

    /// Whether the buffers are `generation`'s device's and for `target`.
    fn matches(&self, generation: u32, target: Target) -> bool {
        self.generation == generation && self.target == target
    }

    /// The buffer the blit shows, and which of the two it is.
    fn front(&self) -> (&SurfaceBuffer, usize) {
        if self.front_is_a {
            (&self.a, 0)
        } else {
            (&self.b, 1)
        }
    }

    /// Consumes the pair and returns the front buffer with its slot index.
    fn into_front(self) -> (SurfaceBuffer, usize) {
        if self.front_is_a {
            (self.a, 0)
        } else {
            (self.b, 1)
        }
    }

    /// The buffer the next frame draws into.
    fn back(&self) -> &SurfaceBuffer {
        if self.front_is_a { &self.b } else { &self.a }
    }

    fn swap(&mut self) {
        self.front_is_a = !self.front_is_a;
        self.presented = true;
    }
}

/// The triangle's pipeline and what it binds, for one device and target
/// format.
#[cfg(test)]
struct Triangle {
    uniforms: Buffer,
    pipeline: RenderPipeline,
    bind_group: BindGroup,
}

#[cfg(test)]
impl Triangle {
    /// The triangle's pipeline for `format` and its uniforms, on `device`.
    fn new(device: &wgpu::Device, format: TextureFormat) -> Self {
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("nsh-pixijs triangle.wgsl"),
            source: ShaderSource::Wgsl(Cow::Borrowed(TRIANGLE_WGSL)),
        });
        let uniforms = device.create_buffer(&BufferDescriptor {
            label: Some("nsh-pixijs triangle uniforms"),
            size: UNIFORMS_SIZE,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("nsh-pixijs triangle uniforms"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("nsh-pixijs triangle"),
            layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("nsh-pixijs triangle"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            })),
            vertex: VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("nsh-pixijs triangle uniforms"),
            layout: &layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            }],
        });
        Self {
            uniforms,
            pipeline,
            bind_group,
        }
    }
}

/// The triangle shader's uniforms: the turn, the hue the colors start at,
/// the height-to-width ratio that keeps the triangle round, and a color per
/// corner.
#[cfg(test)]
struct Uniforms {
    angle: f32,
    hue: f32,
    aspect: f32,
    colors: [[f32; 3]; 3],
}

#[cfg(test)]
impl Uniforms {
    /// As [`TRIANGLE_WGSL`]'s `Uniforms`: 4 floats, then three `vec4<f32>`.
    fn bytes(&self) -> [u8; UNIFORMS_SIZE as usize] {
        let mut bytes = [0u8; UNIFORMS_SIZE as usize];
        let mut at = 0;
        let mut put = |values: &[f32]| {
            for value in values {
                bytes[at..at + 4].copy_from_slice(&value.to_ne_bytes());
                at += 4;
            }
        };
        put(&[self.angle, self.hue, self.aspect, 0.0]);
        for color in self.colors {
            put(&[color[0], color[1], color[2], 0.0]);
        }
        bytes
    }
}

/// The color of `hue` (in turns) at `saturation` and `value`, each 0 to 1.
#[cfg(test)]
pub(crate) fn hsv(hue: f32, saturation: f32, value: f32) -> [f32; 3] {
    let hue = hue.rem_euclid(1.0) * 6.0;
    let chroma = saturation * value;
    let x = chroma * (1.0 - (hue % 2.0 - 1.0).abs());
    let [r, g, b] = match hue as u32 {
        0 => [chroma, x, 0.0],
        1 => [x, chroma, 0.0],
        2 => [0.0, chroma, x],
        3 => [0.0, x, chroma],
        4 => [x, 0.0, chroma],
        _ => [chroma, 0.0, x],
    };
    let m = value - chroma;
    [r + m, g + m, b + m]
}

/// The blit's pipeline and what it binds, for one device and target format.
struct Blit {
    format: TextureFormat,
    layout: BindGroupLayout,
    pipeline: RenderPipeline,
    sampler: Sampler,
    /// The bind group made for each of the surface's two buffers, for the
    /// view the buffer has now, so a frame reuses them: made again when the
    /// buffer is (a change of target) or the surface's device changes.
    bound: [Option<(Arc<TextureView>, BindGroup)>; 2],
    bound_generation: u32,
}

impl Blit {
    fn new(device: &wgpu::Device, format: TextureFormat) -> Self {
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("nsh-pixijs blit.wgsl"),
            source: ShaderSource::Wgsl(Cow::Borrowed(BLIT_WGSL)),
        });
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("nsh-pixijs blit"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nsh-pixijs blit"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("nsh-pixijs blit"),
            layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("nsh-pixijs blit"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            })),
            vertex: VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            format,
            layout,
            pipeline,
            sampler,
            bound: [None, None],
            bound_generation: 0,
        }
    }

    /// The bind group of buffer `which` (0 or 1) of the surface's buffers
    /// at `generation`, for its `view`: made on first use and reused while
    /// the view lasts.
    fn bind_group(
        &mut self,
        device: &wgpu::Device,
        generation: u32,
        which: usize,
        view: &Arc<TextureView>,
    ) -> &BindGroup {
        if self.bound_generation != generation {
            self.bound = [None, None];
            self.bound_generation = generation;
        }
        if !self.bound[which]
            .as_ref()
            .is_some_and(|(made_for, _)| Arc::ptr_eq(made_for, view))
        {
            self.bound[which] = Some((
                view.clone(),
                device.create_bind_group(&BindGroupDescriptor {
                    label: Some("nsh-pixijs blit source"),
                    layout: &self.layout,
                    entries: &[
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::TextureView(view),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Sampler(&self.sampler),
                        },
                    ],
                }),
            ));
        }
        &self.bound[which].as_ref().expect("just made").1
    }
}

/// A pass that starts from a transparent target, as the view's frame does.
fn clear() -> Operations<wgpu::Color> {
    Operations {
        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
        store: wgpu::StoreOp::Store,
    }
}

#[cfg(test)]
const TRIANGLE_WGSL: &str = r#"
struct Uniforms {
    angle: f32,
    hue: f32,
    aspect: f32,
    pad: f32,
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Uniforms;

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Out {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(0.0, -0.7),
        vec2<f32>(0.606, 0.35),
        vec2<f32>(-0.606, 0.35)
    );
    var colors = array<vec3<f32>, 3>(u.c0.rgb, u.c1.rgb, u.c2.rgb);
    let c = cos(u.angle);
    let s = sin(u.angle);
    let p = positions[i];
    let turned = vec2<f32>(c * p.x - s * p.y, s * p.x + c * p.y);
    var out: Out;
    out.pos = vec4<f32>(turned.x * u.aspect, turned.y, 0.0, 1.0);
    out.color = colors[i];
    return out;
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
"#;

const BLIT_WGSL: &str = r#"
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Out {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    let p = positions[i];
    var out: Out;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    // The source's top row (v = 0) at the target's top (y = 1): upright.
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    return textureSample(source, samp, in.uv);
}
"#;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::thread;

    use crate::test_support::{Gpu, Target, assert_center, emitted, ready, render, spy};

    use super::*;

    #[test]
    fn a_frame_drawn_on_another_thread_is_blitted_into_the_target() {
        let gpu = Gpu::new();
        let info = gpu.adapter.get_info();
        println!("adapter: {} ({:?})", info.name, info.backend);

        // JS's thread: the surface, known to no view yet.
        let surface = PixiSurface::new();
        assert!(!surface.is_ready());
        assert_eq!(surface.device_generation(), 0);
        assert_eq!(
            (surface.width(), surface.height(), surface.format()),
            (0, 0, String::new()),
        );
        // Nothing to draw with or into: it draws nothing.
        assert!(!surface.render_test_frame(0.5));
        assert_eq!(surface.submitted_frames(), 0);

        // NSH's render thread: the view's renderer, prepared with the device
        // and bound to the surface.
        let (woken, waker) = spy();
        let mut renderer = PixiGpuRenderer::new();
        renderer.prepare(&GpuContext::new(&gpu.device, &gpu.queue).with_waker(waker));
        renderer.set_prop(SURFACE_ID, Some(&json!(surface.id())));
        assert_eq!(surface.device_generation(), 1);
        // The target is not known until the view's first frame.
        assert!(!surface.is_ready());
        assert!(!surface.render_test_frame(0.5));

        let target = Target::new(&gpu, 256, 256);
        let mut events = Vec::new();
        render(&mut renderer, &gpu, &target, &mut events);
        assert_eq!(emitted(&events), vec![ready(256, 256)]);
        assert!(surface.is_ready());
        assert_eq!(
            (surface.width(), surface.height(), surface.format()),
            (256, 256, "Rgba8Unorm".to_owned())
        );
        // Nothing to show yet: the frame only clears.
        assert_eq!(surface.presented_frames(), 0);
        let pixels = target.read(&gpu);
        assert_eq!(Target::pixel(&pixels, 256, 128, 128), [0, 0, 0, 0]);

        // JS's thread, another OS thread: it draws with the device the
        // renderer published, and the view is woken.
        assert!(!woken.load(Ordering::SeqCst));
        let (drawn, submitted, surface) = thread::spawn(move || {
            let drawn = surface.render_test_frame(0.5);
            (drawn, surface.submitted_frames(), surface)
        })
        .join()
        .expect("the drawing thread");
        assert!(drawn);
        assert_eq!(submitted, 1);
        assert!(woken.load(Ordering::SeqCst));
        assert_eq!(surface.submitted_frames(), 1);
        // Not shown until the view renders.
        assert_eq!(surface.presented_frames(), 0);

        // NSH's render thread: woken, it blits the frame in one draw call.
        render(&mut renderer, &gpu, &target, &mut events);
        assert_eq!(
            events.len(),
            1,
            "the target did not change: no other `ready`"
        );
        assert_eq!(surface.presented_frames(), 1);
        let pixels = target.read(&gpu);
        assert_center(Target::pixel(&pixels, 256, 128, 128), 0.5, 256);
        // A corner is the clear.
        assert_eq!(Target::pixel(&pixels, 256, 2, 2), [0, 0, 0, 0]);
        // The triangle's corners have colors of their own: right of the
        // center is not the center's average.
        let right = Target::pixel(&pixels, 256, 160, 128);
        assert_ne!(right[..3], Target::pixel(&pixels, 256, 128, 128)[..3]);
        assert_eq!(right[3], 255);
        // Upright, as the view shows it: turned by half a turn at phase 0.5,
        // the apex (NDC y = 0.7, row 38) is at the top of the readback and
        // the base (y = -0.35, row 173) below the center. On the axis,
        // above the apex and below the base the clear, between the apex and
        // the center the triangle's (a blit flipping rows would have them
        // the other way round).
        assert_eq!(
            Target::pixel(&pixels, 256, 128, 56)[3],
            255,
            "below the apex"
        );
        assert_eq!(Target::pixel(&pixels, 256, 128, 20)[3], 0, "above the apex");
        assert_eq!(
            Target::pixel(&pixels, 256, 128, 200)[3],
            0,
            "below the base"
        );

        // The next frame goes into the other buffer, and is blitted too.
        assert!(surface.render_test_frame(0.75));
        render(&mut renderer, &gpu, &target, &mut events);
        assert_eq!(
            (surface.submitted_frames(), surface.presented_frames()),
            (2, 2)
        );
        assert_center(Target::pixel(&target.read(&gpu), 256, 128, 128), 0.75, 256);
    }

    #[test]
    fn a_resized_target_is_reported_and_drawn_into() {
        let gpu = Gpu::new();
        let surface = PixiSurface::new();
        let (_woken, waker) = spy();
        let mut renderer = PixiGpuRenderer::new();
        renderer.prepare(&GpuContext::new(&gpu.device, &gpu.queue).with_waker(waker));
        renderer.set_prop(SURFACE_ID, Some(&json!(surface.id())));

        let small = Target::new(&gpu, 128, 64);
        let mut events = Vec::new();
        render(&mut renderer, &gpu, &small, &mut events);
        assert_eq!(emitted(&events), vec![ready(128, 64)]);
        assert_eq!((surface.width(), surface.height()), (128, 64));
        assert!(surface.render_test_frame(0.0));
        render(&mut renderer, &gpu, &small, &mut events);
        assert_eq!(surface.presented_frames(), 1);
        let pixels = small.read(&gpu);
        // The triangle keeps its proportions in pixels, so the center of a
        // 2:1 target is inside it too.
        assert_center(Target::pixel(&pixels, 128, 64, 32), 0.0, 64);
        assert_eq!(Target::pixel(&pixels, 128, 2, 2), [0, 0, 0, 0]);

        // The view grows: the new target is reported, and the last frame is
        // shown stretched until the next one, made for the new size (the
        // buffers are made for it by the next frame: the old ones are 128 × 64).
        let large = Target::new(&gpu, 256, 256);
        render(&mut renderer, &gpu, &large, &mut events);
        assert_eq!(emitted(&events), vec![ready(128, 64), ready(256, 256)]);
        assert_eq!((surface.width(), surface.height()), (256, 256));
        assert_eq!(surface.presented_frames(), 2);
        assert_center(Target::pixel(&large.read(&gpu), 256, 128, 128), 0.0, 256);
        assert!(surface.render_test_frame(0.0));
        render(&mut renderer, &gpu, &large, &mut events);
        assert_eq!(surface.presented_frames(), 3);
        // Not stretched any more: the triangle is as tall as wide again.
        let pixels = large.read(&gpu);
        assert_center(Target::pixel(&pixels, 256, 128, 128), 0.0, 256);
        // And as wide as tall: its edges meet the base at ±0.606 and the apex
        // at 0, so at mid-height (y = 0) they are at ±0.404 of the half-width,
        // 90 being inside; the 128 × 64 frame stretched to 256 × 256 spans
        // half that (its aspect halves x), with 90 outside.
        assert_eq!(
            Target::pixel(&pixels, 256, 90, 128)[3],
            255,
            "the new frame, not the last one stretched"
        );
        let below = Target::pixel(&pixels, 256, 128, 230);
        assert_eq!(
            below[3], 0,
            "below the triangle's apex (0.7 × 128 px under the center, at row 218): {below:?}"
        );
        let right = Target::pixel(&pixels, 256, 215, 128);
        assert_eq!(
            right[3], 0,
            "right of the triangle's corner (at 0.606 × 128 px = 78): {right:?}"
        );
    }

    #[test]
    fn a_reopened_device_is_published_and_the_old_buffers_are_dropped() {
        let gpu = Gpu::new();
        let surface = PixiSurface::new();
        let (_woken, waker) = spy();
        let mut renderer = PixiGpuRenderer::new();
        renderer.prepare(&GpuContext::new(&gpu.device, &gpu.queue).with_waker(waker.clone()));
        renderer.set_prop(SURFACE_ID, Some(&json!(surface.id())));
        let target = Target::new(&gpu, 256, 256);
        let mut events = Vec::new();
        render(&mut renderer, &gpu, &target, &mut events);
        assert!(surface.render_test_frame(0.0));
        render(&mut renderer, &gpu, &target, &mut events);
        assert_eq!(surface.presented_frames(), 1);

        // NSH opens a device again (a surface left without GPU views closes
        // its device after a while): the renderer is prepared with it, the
        // surface gets it, and what was made with the old one is dropped.
        let reopened = gpu.reopened();
        renderer.prepare(&GpuContext::new(&reopened.device, &reopened.queue).with_waker(waker));
        assert_eq!(surface.device_generation(), 2);
        let target = Target::new(&reopened, 256, 256);
        // Nothing of the old device is sampled: the frame only clears.
        render(&mut renderer, &reopened, &target, &mut events);
        assert_eq!(emitted(&events), vec![ready(256, 256)]);
        assert_eq!(surface.presented_frames(), 1);
        assert_eq!(
            Target::pixel(&target.read(&reopened), 256, 128, 128),
            [0, 0, 0, 0]
        );
        // Drawn with the new device, the frame is blitted again.
        assert!(surface.render_test_frame(0.0));
        render(&mut renderer, &reopened, &target, &mut events);
        assert_eq!(surface.presented_frames(), 2);
        assert_center(
            Target::pixel(&target.read(&reopened), 256, 128, 128),
            0.0,
            256,
        );
    }

    #[test]
    fn resizing_keeps_the_last_presented_frame_until_the_new_size_presents() {
        let gpu = Gpu::new();
        let surface = PixiSurface::new();
        let (_woken, waker) = spy();
        let mut renderer = PixiGpuRenderer::new();
        renderer.prepare(&GpuContext::new(&gpu.device, &gpu.queue).with_waker(waker));
        renderer.set_prop(SURFACE_ID, Some(&json!(surface.id())));

        let small = Target::new(&gpu, 128, 64);
        let mut events = Vec::new();
        render(&mut renderer, &gpu, &small, &mut events);

        // Acquiring a backbuffer before any frame has ever been presented must
        // not blit the uninitialized front buffer.
        surface.slot.acquire_backbuffer().expect("first backbuffer");
        render(&mut renderer, &gpu, &small, &mut events);
        assert_eq!(surface.presented_frames(), 0);
        assert_eq!(Target::pixel(&small.read(&gpu), 128, 64, 32), [0, 0, 0, 0]);

        // Present a real frame at 128 × 64.
        assert!(surface.render_test_frame(0.0));
        render(&mut renderer, &gpu, &small, &mut events);
        assert_eq!(surface.presented_frames(), 1);
        assert_center(Target::pixel(&small.read(&gpu), 128, 64, 32), 0.0, 64);

        // Resize to 256 × 256 and acquire the new backbuffer (as PixiJS does at
        // the start of a frame, before submit/present). Rendering during that
        // window must still blit the retained 128 × 64 frame instead of blank.
        let large = Target::new(&gpu, 256, 256);
        render(&mut renderer, &gpu, &large, &mut events);
        surface
            .slot
            .acquire_backbuffer()
            .expect("resized backbuffer");
        assert_eq!(
            (surface.presented_width(), surface.presented_height()),
            (128, 64)
        );
        render(&mut renderer, &gpu, &large, &mut events);
        assert_center(Target::pixel(&large.read(&gpu), 256, 128, 128), 0.0, 256);

        // A second intermediate resize before the first resized frame presents
        // still retains the last presented 128 × 64 frame.
        let wider = Target::new(&gpu, 320, 256);
        render(&mut renderer, &gpu, &wider, &mut events);
        surface
            .slot
            .acquire_backbuffer()
            .expect("second resized backbuffer");
        assert_eq!(
            (surface.presented_width(), surface.presented_height()),
            (128, 64)
        );
        render(&mut renderer, &gpu, &wider, &mut events);
        assert_center(Target::pixel(&wider.read(&gpu), 320, 160, 128), 0.0, 256);

        // Once the new-size frame actually presents, the retained frame is
        // replaced by the new size.
        assert!(surface.render_test_frame(0.25));
        assert_eq!(
            (surface.presented_width(), surface.presented_height()),
            (320, 256)
        );
        render(&mut renderer, &gpu, &wider, &mut events);
        assert_center(Target::pixel(&wider.read(&gpu), 320, 160, 128), 0.25, 256);
    }

    #[test]
    fn a_dropped_surface_is_unregistered() {
        let gpu = Gpu::new();
        let surface = PixiSurface::new();
        let other = PixiSurface::new();
        assert_ne!(surface.id(), other.id());
        let gone = surface.id();
        assert!(slot(gone).is_some());
        drop(surface);
        assert!(slot(gone).is_none());

        let (_woken, waker) = spy();
        let mut renderer = PixiGpuRenderer::new();
        renderer.prepare(&GpuContext::new(&gpu.device, &gpu.queue).with_waker(waker));
        // The prop names a surface that no longer exists: the view clears,
        // and reports no surface.
        renderer.set_prop(SURFACE_ID, Some(&json!(gone)));
        let target = Target::new(&gpu, 64, 64);
        let mut events = Vec::new();
        render(&mut renderer, &gpu, &target, &mut events);
        assert!(events.is_empty());
        assert_eq!(Target::pixel(&target.read(&gpu), 64, 32, 32), [0, 0, 0, 0]);

        // A prop that is not a number, removed, or another's changes nothing.
        renderer.set_prop(SURFACE_ID, Some(&json!("x")));
        renderer.set_prop(SURFACE_ID, None);
        renderer.set_prop("other", Some(&json!(1)));
        render(&mut renderer, &gpu, &target, &mut events);
        assert!(events.is_empty());

        // Bound to a surface made after the prop first came.
        renderer.set_prop(SURFACE_ID, Some(&json!(other.id())));
        assert_eq!(other.device_generation(), 1);
        assert!(!other.render_test_frame(0.0));
        render(&mut renderer, &gpu, &target, &mut events);
        assert_eq!(emitted(&events), vec![ready(64, 64)]);
        assert!(other.is_ready());
        assert!(other.render_test_frame(0.0));
        render(&mut renderer, &gpu, &target, &mut events);
        assert_eq!(other.presented_frames(), 1);
        assert_center(Target::pixel(&target.read(&gpu), 64, 32, 32), 0.0, 64);
        let other_gone = other.id();
        drop(other);
        assert!(slot(other_gone).is_none());
    }
}
