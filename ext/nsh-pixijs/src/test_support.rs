//! The tests' GPU: a real device (Metal on macOS) as NSH opens one for a
//! surface's GPU views, the view's target to read a frame back from, and a
//! frame run through a renderer as NSH runs one. Shared by the tests of the
//! surface and of the `wgpu` bridge, which draws into it.

use std::{
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Duration,
};

use nsh_core::JsonValue;
use nsh_gpu::{GpuEvent, GpuFrame, GpuFrameParts, GpuRenderer, GpuWaker, wgpu};
use serde_json::json;
use wgpu::{
    BufferDescriptor, BufferUsages, CommandEncoderDescriptor, Extent3d, TextureDescriptor,
    TextureDimension, TextureFormat, TextureUsages, TextureViewDescriptor,
};

use crate::surface::PixiGpuRenderer;

/// A real device, as NSH opens one for a surface's GPU views: a device
/// of the machine's adapter (Metal on macOS, Mesa lavapipe on headless Linux).
///
/// Tests share one `OnceLock` device (and a second one for device-reopen tests)
/// so Mesa lavapipe does not create and tear down dozens of concurrent Vulkan
/// instances across test threads.
#[derive(Clone)]
pub(crate) struct Gpu {
    pub(crate) adapter: wgpu::Adapter,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
}

static SHARED: OnceLock<Gpu> = OnceLock::new();
static REOPENED: OnceLock<Gpu> = OnceLock::new();

impl Gpu {
    pub(crate) fn with_device(
        adapter: wgpu::Adapter,
        (device, queue): (wgpu::Device, wgpu::Queue),
    ) -> Self {
        Self {
            adapter,
            device,
            queue,
        }
    }

    fn open() -> Self {
        pollster::block_on(async {
            let instance =
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            // The machine's adapter; where none answers (a CI runner's), a
            // fallback one: Mesa's lavapipe, which renders on the CPU.
            let adapter = match instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await
            {
                Ok(adapter) => adapter,
                Err(_) => instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        force_fallback_adapter: true,
                        ..Default::default()
                    })
                    .await
                    .expect("a GPU adapter, neither a default one nor a fallback one"),
            };
            let device = adapter.request_device(&wgpu::DeviceDescriptor::default());
            Self::with_device(adapter, device.await.expect("a device"))
        })
    }

    pub(crate) fn new() -> Self {
        SHARED.get_or_init(Self::open).clone()
    }

    /// Another device of the same adapter, as NSH opening one again.
    pub(crate) fn reopened(&self) -> Self {
        REOPENED
            .get_or_init(|| {
                let device = self
                    .adapter
                    .request_device(&wgpu::DeviceDescriptor::default());
                Self::with_device(
                    self.adapter.clone(),
                    pollster::block_on(device).expect("a second device"),
                )
            })
            .clone()
    }
}

/// The view's target for a frame (a `Rgba8Unorm` one, as the tests report
/// it; a `Bgra8Unorm` one as a macOS view's), with a buffer to read it
/// back into.
pub(crate) struct Target {
    pub(crate) texture: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    staging: wgpu::Buffer,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: TextureFormat,
}

impl Target {
    pub(crate) fn new(gpu: &Gpu, width: u32, height: u32) -> Self {
        Self::new_in(gpu, width, height, TextureFormat::Rgba8Unorm)
    }

    /// A target in `format` (`Rgba8Unorm`, or `Bgra8Unorm` as macOS views
    /// report theirs).
    pub(crate) fn new_in(gpu: &Gpu, width: u32, height: u32, format: TextureFormat) -> Self {
        let texture = gpu.device.create_texture(&TextureDescriptor {
            label: Some("test target"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&TextureViewDescriptor::default());
        let staging = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("test staging"),
            size: u64::from(width) * u64::from(height) * 4,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            texture,
            view,
            staging,
            width,
            height,
            format,
        }
    }

    /// The target's pixels, copied out and mapped: rows of RGBA, top first.
    pub(crate) fn read(&self, gpu: &Gpu) -> Vec<u8> {
        let mut encoder = gpu
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("test read back"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::default(),
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.width * 4),
                    rows_per_image: Some(self.height),
                },
            },
            Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        gpu.queue.submit(Some(encoder.finish()));
        let (sent, received) = mpsc::channel();
        self.staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sent.send(result);
            });
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the device is alive");
        received
            .recv_timeout(Duration::from_secs(10))
            .expect("mapped")
            .expect("the mapping");
        let pixels = self.staging.get_mapped_range(..).expect("mapped").to_vec();
        self.staging.unmap();
        pixels
    }

    /// The RGBA of the pixel at `(x, y)`, from the top left.
    pub(crate) fn pixel(pixels: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let at = ((y * width + x) * 4) as usize;
        pixels[at..at + 4].try_into().expect("four bytes")
    }
}

/// A frame as NSH makes one for the renderer, encoded, submitted and
/// waited for.
pub(crate) fn render(
    renderer: &mut PixiGpuRenderer,
    gpu: &Gpu,
    target: &Target,
    events: &mut Vec<GpuEvent>,
) {
    let mut encoder = gpu
        .device
        .create_command_encoder(&CommandEncoderDescriptor {
            label: Some("test frame"),
        });
    {
        let mut frame = GpuFrame::new(GpuFrameParts::new(
            &gpu.device,
            &gpu.queue,
            &target.view,
            target.format,
            (target.width, target.height),
            1.0,
            Duration::ZERO,
            &mut encoder,
            events,
        ));
        renderer.render(&mut frame);
    }
    gpu.queue.submit(Some(encoder.finish()));
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the device is alive");
}

/// A waker recording that it was woken.
pub(crate) fn spy() -> (Arc<AtomicBool>, GpuWaker) {
    let woken = Arc::new(AtomicBool::new(false));
    let waker = GpuWaker::new({
        let woken = woken.clone();
        move || woken.store(true, Ordering::SeqCst)
    });
    (woken, waker)
}

/// The events a frame emitted, as `(name, data)`.
pub(crate) fn emitted(events: &[GpuEvent]) -> Vec<(String, JsonValue)> {
    events
        .iter()
        .map(|event| (event.name.to_string(), event.data.clone()))
        .collect()
}

/// The `ready` event's `(name, data)` for a `width` × `height` target at
/// scale 1 in `format` (`"Rgba8Unorm"`, `"Bgra8Unorm"`).
pub(crate) fn ready_in(width: u32, height: u32, format: &str) -> (String, JsonValue) {
    (
        "ready".to_owned(),
        json!({ "width": width, "height": height, "scale": 1.0, "format": format }),
    )
}

/// The `ready` event's `(name, data)` for a `width` × `height` `Rgba8Unorm`
/// target at scale 1.
pub(crate) fn ready(width: u32, height: u32) -> (String, JsonValue) {
    ready_in(width, height, "Rgba8Unorm")
}

/// Whether `pixel` is what the triangle's center shows at `phase` in a
/// target `height` pixels tall: opaque, and its corners' colors (a pure
/// hue each) averaged, within what the pixel's center being a fraction of
/// a pixel off the triangle's centroid interpolates.
pub(crate) fn assert_center(pixel: [u8; 4], phase: f32, height: u32) {
    let mut expected = [0f32; 3];
    for corner in 0..3 {
        let color = crate::surface::hsv(phase + corner as f32 / 3.0, 1.0, 1.0);
        for (sum, channel) in expected.iter_mut().zip(color) {
            *sum += channel / 3.0;
        }
    }
    let tolerance = 2 + (255.0 * 3.0 / height as f32).ceil() as i32;
    assert_eq!(pixel[3], 255, "opaque: {pixel:?}");
    for (channel, expected) in expected.iter().enumerate() {
        let expected = (expected * 255.0).round() as i32;
        let got = i32::from(pixel[channel]);
        assert!(
            (got - expected).abs() <= tolerance,
            "channel {channel}: {got}, not the corners' average {expected} ± {tolerance}: {pixel:?}"
        );
    }
}
