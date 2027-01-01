//! The `wgpu` bridge on a real device (Metal on macOS): a PixiJS-style
//! frame through it, from the surface's back buffer to the view's target,
//! and what it refuses before `wgpu` sees it.

use std::{
    io::Cursor,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use image::{ExtendedColorType, ImageEncoder, RgbaImage};
use nsh_gpu::{GpuContext, GpuEvent, GpuRenderer, wgpu};
use serde_json::{Value, json};

use super::{Table, WgpuDevice};
use crate::{
    NativeCanvas2D, NativeImageBitmap, PixiGpuRenderer, PixiSurface,
    surface::SURFACE_ID,
    test_support::{Gpu, Target, emitted, ready, ready_in, render, spy},
};

/// A surface bound to a prepared renderer (so its device is published and
/// its waker spied): the surface, the renderer, the waker's flag, and the
/// `WgpuDevice` of the surface.
fn surface_renderer_device(
    gpu: &Gpu,
) -> (PixiSurface, PixiGpuRenderer, Arc<AtomicBool>, WgpuDevice) {
    let surface = PixiSurface::new();
    let (woken, waker) = spy();
    let mut renderer = PixiGpuRenderer::new();
    renderer.prepare(&GpuContext::new(&gpu.device, &gpu.queue).with_waker(waker));
    renderer.set_prop(SURFACE_ID, Some(&json!(surface.id())));
    let device = WgpuDevice::new(&surface).expect("the surface's device");
    (surface, renderer, woken, device)
}

/// The view reports a 256 × 256 `Rgba8Unorm` target to the surface: the
/// target, and the renderer's events so far (the one `ready`).
fn report_target(renderer: &mut PixiGpuRenderer, gpu: &Gpu) -> (Target, Vec<GpuEvent>) {
    let target = Target::new(gpu, 256, 256);
    let mut events = Vec::new();
    render(renderer, gpu, &target, &mut events);
    assert_eq!(emitted(&events), vec![ready(256, 256)]);
    (target, events)
}

/// A 2 × 2 PNG of four texels, top row red then green, bottom row blue
/// then white with no alpha (a transparent texel, to show the blend keeps
/// the clear color under it).
fn two_by_two_png() -> Vec<u8> {
    let image = RgbaImage::from_fn(2, 2, |x, y| match (x, y) {
        (0, 0) => image::Rgba([255, 0, 0, 255]),
        (1, 0) => image::Rgba([0, 255, 0, 255]),
        (0, 1) => image::Rgba([0, 0, 255, 255]),
        _ => image::Rgba([255, 255, 255, 0]),
    });
    let mut png = Vec::new();
    image::codecs::png::PngEncoder::new(&mut Cursor::new(&mut png))
        .write_image(image.as_raw(), 2, 2, ExtendedColorType::Rgba8)
        .expect("a PNG");
    png
}

/// A quad covering the surface, with the texture's top left at the top
/// left of the surface: positions in clip space, then the uv of each.
const QUAD_WGSL: &str = r#"
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@location(0) pos: vec2<f32>, @location(1) uv: vec2<f32>) -> Out {
    var out: Out;
    out.pos = vec4<f32>(pos, 0.0, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    return textureSample(source, samp, in.uv);
}
"#;

/// `values` as the bytes a `writeBuffer` takes.
fn bytes_of(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

/// What a frame of the textured quad needs: the texture of the PNG (copied
/// in through a `NativeImageBitmap`), its view, a sampler, the vertex and
/// index buffers (`mappedAtCreation` in TS, written with `writeBuffer`),
/// the shader module, the bind group layout, the bind group and the
/// pipeline (alpha blended, an explicit layout): their ids, in that order.
fn quad_resources(device: &mut WgpuDevice) -> Quad {
    let texture = device
        .create_texture(
            json!({ "size": [2, 2], "format": "rgba8unorm", "usage": 0x06, "label": "png" })
                .to_string(),
        )
        .expect("the texture");
    let bitmap = NativeImageBitmap::new(two_by_two_png()).expect("the PNG decodes");
    assert_eq!((bitmap.width(), bitmap.height()), (2, 2));
    device
        .copy_image_bitmap_to_texture(
            &bitmap,
            json!({ "texture": texture, "origin": [0, 0, 0] }).to_string(),
            json!({ "flipY": false, "premultipliedAlpha": false }).to_string(),
        )
        .expect("the image is copied into the texture");
    quad_for_texture(device, texture, false, "rgba8unorm")
}

/// A quad covering the surface, sampling texture `texture` (its top left
/// at the top left of the surface), blended as straight alpha, or as
/// premultiplied (`premultiplied`: PixiJS's text textures) with `one` /
/// `one-minus-src-alpha`, rendering into a `format` target (`"rgba8unorm"`,
/// `"bgra8unorm"`): the view, sampler, buffers, shader, layouts, bind
/// group and pipeline, as [`Quad`].
fn quad_for_texture(
    device: &mut WgpuDevice,
    texture: u32,
    premultiplied: bool,
    format: &str,
) -> Quad {
    let view = device.create_texture_view(texture, None).expect("the view");
    let sampler = device
        .create_sampler(json!({ "magFilter": "nearest", "minFilter": "nearest" }).to_string())
        .expect("the sampler");
    let vertex_buffer = device
        .create_buffer(64, 0x20, true, Some("quad vertices".to_owned()))
        .expect("the vertex buffer: COPY_DST is added for mappedAtCreation");
    device
        .write_buffer(
            vertex_buffer,
            0,
            bytes_of(&[
                -1.0, -1.0, 0.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 0.0,
            ]),
        )
        .expect("the vertices are written");
    let index_buffer = device
        .create_buffer(12, 0x10, true, Some("quad indices".to_owned()))
        .expect("the index buffer");
    device
        .write_buffer(
            index_buffer,
            0,
            [0u16, 1, 2, 0, 2, 3]
                .into_iter()
                .flat_map(|i| i.to_ne_bytes())
                .collect(),
        )
        .expect("the indices are written");
    let module = device
        .create_shader_module(QUAD_WGSL.to_owned(), Some("textured quad".to_owned()))
        .expect("the shader module");
    let layout = device
        .create_bind_group_layout(
            json!({
                "label": "quad",
                "entries": [
                    { "binding": 0, "visibility": 2, "texture": { "sampleType": "float" } },
                    { "binding": 1, "visibility": 2, "sampler": { "type": "filtering" } },
                ],
            })
            .to_string(),
        )
        .expect("the bind group layout");
    let pipeline_layout = device
        .create_pipeline_layout(json!({ "bindGroupLayouts": [layout] }).to_string())
        .expect("the pipeline layout");
    let bind_group = device
        .create_bind_group(
            json!({
                "layout": layout,
                "entries": [
                    { "binding": 0, "resource": { "textureView": view } },
                    { "binding": 1, "resource": { "sampler": sampler } },
                ],
            })
            .to_string(),
        )
        .expect("the bind group");
    let pipeline = device
        .create_render_pipeline(
            json!({
                "label": "textured quad",
                "layout": pipeline_layout,
                "vertex": {
                    "module": module,
                    "entryPoint": "vs",
                    "buffers": [{
                        "arrayStride": 16,
                        "stepMode": "vertex",
                        "attributes": [
                            { "shaderLocation": 0, "offset": 0, "format": "float32x2" },
                            { "shaderLocation": 1, "offset": 8, "format": "float32x2" },
                        ],
                    }],
                },
                "primitive": { "topology": "triangle-list", "cullMode": "none" },
                "fragment": {
                    "module": module,
                    "entryPoint": "fs",
                    "targets": [{
                        "format": format,
                        "blend": {
                            "color": {
                                "srcFactor": if premultiplied { "one" } else { "src-alpha" },
                                "dstFactor": "one-minus-src-alpha",
                            },
                            "alpha": { "srcFactor": "one", "dstFactor": "one-minus-src-alpha" },
                        },
                        "writeMask": 15,
                    }],
                },
            })
            .to_string(),
        )
        .expect("the render pipeline");
    // The pipeline's layout is had back, as PixiJS's mipmap generator asks.
    let again = device
        .render_pipeline_get_bind_group_layout(pipeline, 0)
        .expect("the layout at 0");
    assert!(
        device
            .render_pipeline_get_bind_group_layout(pipeline, 1)
            .is_err()
    );
    assert_ne!(again, layout);
    Quad {
        texture,
        vertex_buffer,
        index_buffer,
        bind_group,
        pipeline,
        layout,
    }
}

/// The ids of a frame of the textured quad.
struct Quad {
    texture: u32,
    vertex_buffer: u32,
    index_buffer: u32,
    bind_group: u32,
    pipeline: u32,
    layout: u32,
}

/// A command buffer drawing the textured quad over the whole of a
/// `size` back buffer view `back_view`, cleared to `clear` (whose channels
/// are exactly representable in 8 bits).
fn quad_frame(
    device: &mut WgpuDevice,
    quad: &Quad,
    back_view: u32,
    size: (u32, u32),
    clear: [f64; 4],
) -> Result<u32, String> {
    let ops = json!([{
        "op": "beginRenderPass",
        "label": "the quad",
        "colorAttachments": [{
            "viewId": back_view,
            "loadOp": "clear",
            "storeOp": "store",
            "clearValue": { "r": clear[0], "g": clear[1], "b": clear[2], "a": clear[3] },
        }],
        "ops": [
            { "op": "setPipeline", "pipeline": quad.pipeline },
            { "op": "setBindGroup", "index": 0, "bindGroup": quad.bind_group, "dynamicOffsets": [] },
            { "op": "setVertexBuffer", "slot": 0, "buffer": quad.vertex_buffer },
            { "op": "setIndexBuffer", "buffer": quad.index_buffer, "format": "uint16" },
            { "op": "setViewport", "x": 0.0, "y": 0.0, "width": size.0 as f32, "height": size.1 as f32 },
            { "op": "setScissorRect", "x": 0, "y": 0, "width": size.0, "height": size.1 },
            { "op": "setStencilReference", "reference": 0 },
            { "op": "drawIndexed", "indexCount": 6 },
        ],
    }])
    .to_string();
    device.finish_command_encoder(ops)
}

/// `clear` as the RGBA the 8-bit target shows it as.
fn clear_as_pixels(clear: [f64; 4]) -> [u8; 4] {
    let mut pixels = [0u8; 4];
    for (channel, value) in pixels.iter_mut().zip(clear) {
        *channel = (value * 255.0).round() as u8;
    }
    pixels
}

/// `acquireSurfaceTexture`, parsed.
fn acquire(device: &mut WgpuDevice) -> Value {
    serde_json::from_str(&device.acquire_surface_texture().expect("the back buffer")).expect("JSON")
}

/// A `textureId` of `acquire`'s JSON.
fn texture_id(acquired: &Value) -> u32 {
    acquired["textureId"].as_u64().expect("a texture id") as u32
}

#[test]
fn a_pixi_style_frame_is_drawn_into_the_surface_and_blitted_into_the_target() {
    let gpu = Gpu::new();
    let (surface, mut renderer, woken, mut device) = surface_renderer_device(&gpu);
    let (target, mut events) = report_target(&mut renderer, &gpu);

    // The device is the view's, for this surface, and knows the target.
    assert!(device.is_current());
    assert_eq!(device.surface_id(), surface.id());
    assert_eq!(device.device_generation(), surface.device_generation());
    assert_eq!(device.preferred_format(), "rgba8unorm");
    let limits: Value = serde_json::from_str(&device.limits_json()).expect("JSON");
    assert!(limits["maxTextureDimension2D"].as_u64().expect("a limit") >= 8192);
    let features: Value = serde_json::from_str(&device.features_json()).expect("JSON");
    assert!(features.is_array());

    // The frame's resources, and the back buffer to draw it into, whose
    // view `createTextureView` makes from the acquired texture's id.
    let quad = quad_resources(&mut device);
    let first = acquire(&mut device);
    assert_eq!(
        (
            first["width"].as_u64(),
            first["height"].as_u64(),
            first["format"].as_str()
        ),
        (Some(256), Some(256), Some("rgba8unorm"))
    );
    let first_back = texture_id(&first);
    let first_texture = device.textures.get(first_back).expect("known").raw.clone();
    let first_view = device
        .create_texture_view(first_back, None)
        .expect("the back buffer's view");

    // Encoded, then submitted with the present: the view is woken, and the
    // surface counts the frame.
    let clear = [0.2, 0.4, 0.6, 1.0];
    let command = quad_frame(&mut device, &quad, first_view, (256, 256), clear).expect("encoded");
    assert!(!woken.load(Ordering::SeqCst));
    device
        .submit(vec![command], true)
        .expect("submitted and presented");
    assert!(woken.load(Ordering::SeqCst));
    assert_eq!(
        (surface.submitted_frames(), surface.presented_frames()),
        (1, 0)
    );
    // A command buffer is submitted once.
    assert!(device.submit(vec![command], false).is_err());

    // The view's renderer blits it upright: the 2 × 2 texture fills the
    // surface a quadrant a texel (nearest), the image's top row on top, as
    // the view shows it; under the texel with no alpha the clear color
    // stays, and everywhere else is the texel's.
    render(&mut renderer, &gpu, &target, &mut events);
    assert_eq!(events.len(), 1, "no other `ready`");
    assert_eq!(surface.presented_frames(), 1);
    let pixels = target.read(&gpu);
    assert_eq!(
        Target::pixel(&pixels, 256, 64, 64),
        [255, 0, 0, 255],
        "top left"
    );
    assert_eq!(
        Target::pixel(&pixels, 256, 192, 64),
        [0, 255, 0, 255],
        "top right"
    );
    assert_eq!(
        Target::pixel(&pixels, 256, 64, 192),
        [0, 0, 255, 255],
        "bottom left"
    );
    assert_eq!(
        Target::pixel(&pixels, 256, 192, 192),
        clear_as_pixels(clear),
        "the clear, under no alpha"
    );

    // The next frame goes into the other buffer, over another clear, and
    // the one after into the first again: two buffers, alternating.
    let second = acquire(&mut device);
    let second_back = texture_id(&second);
    let second_texture = device.textures.get(second_back).expect("known").raw.clone();
    assert!(!Arc::ptr_eq(&first_texture, &second_texture));
    let second_view = device
        .create_texture_view(second_back, None)
        .expect("a view");
    let other_clear = [0.6, 0.4, 0.2, 1.0];
    let command =
        quad_frame(&mut device, &quad, second_view, (256, 256), other_clear).expect("encoded");
    device
        .submit(vec![command], true)
        .expect("submitted and presented");
    render(&mut renderer, &gpu, &target, &mut events);
    assert_eq!(
        (surface.submitted_frames(), surface.presented_frames()),
        (2, 2)
    );
    let pixels = target.read(&gpu);
    assert_eq!(Target::pixel(&pixels, 256, 192, 64), [0, 255, 0, 255]);
    assert_eq!(
        Target::pixel(&pixels, 256, 192, 192),
        clear_as_pixels(other_clear),
        "the new frame, with its clear"
    );
    let third_back = texture_id(&acquire(&mut device));
    let third_texture = device.textures.get(third_back).expect("known").raw.clone();
    assert!(Arc::ptr_eq(&first_texture, &third_texture));
    // Acquiring again before a present gives the same buffer.
    assert_eq!(texture_id(&acquire(&mut device)), third_back);

    // Destroying the surface's texture only forgets it: the surface keeps
    // its buffers, and the frame shown stays (blitted again by the next
    // frame of the view).
    device.destroy_texture(third_back);
    assert!(device.create_texture_view(third_back, None).is_err());
    render(&mut renderer, &gpu, &target, &mut events);
    assert_eq!(surface.presented_frames(), 3);
    assert_eq!(
        Target::pixel(&target.read(&gpu), 256, 64, 64),
        [255, 0, 0, 255]
    );
    // What was destroyed is gone by id; what was not stays.
    device.destroy_texture_view(second_view);
    assert!(
        device
            .create_bind_group(
                json!({
                    "layout": quad.layout,
                    "entries": [{ "binding": 0, "resource": { "textureView": second_view } }],
                })
                .to_string(),
            )
            .is_err()
    );
    device.destroy_buffer(quad.vertex_buffer);
    assert!(
        device
            .write_buffer(quad.vertex_buffer, 0, vec![0; 4])
            .is_err()
    );
    assert!(
        device
            .write_buffer(quad.index_buffer, 0, vec![0; 4])
            .is_ok()
    );
    device.destroy_texture(quad.texture);
}

/// Text drawn in Rust on a `NativeCanvas2D`, uploaded with
/// `copyCanvas2dToTexture` (PixiJS's `premultipliedAlpha: true`), drawn over
/// the surface as PixiJS blends a text texture, and blitted: every canvas
/// pixel shows as itself over the clear, upright, and the opaque red text is
/// exactly red (a second premultiplication would make it `(191, 127, 127)`
/// where the clear shows through a half-transparent red).
#[test]
fn a_canvas_of_text_is_uploaded_upright_and_undarkened() {
    let gpu = Gpu::new();
    let (_surface, mut renderer, _woken, mut device) = surface_renderer_device(&gpu);
    let (target, mut events) = report_target(&mut renderer, &gpu);

    // A 256 × 256 canvas, the surface's size (so a texel is a pixel): a red
    // `L` (a narrow stem above a wide foot, to tell top from bottom), a
    // half-transparent red band under it, an opaque green corner.
    let mut canvas = NativeCanvas2D::new(256, 256);
    canvas.set_font("120px Arial".to_owned());
    canvas.set_fill_color("red".to_owned());
    canvas.fill_text("L".to_owned(), 20.0, 160.0);
    canvas.set_fill_color("rgba(255, 0, 0, 0.5)".to_owned());
    canvas.fill_rect(0.0, 200.0, 256.0, 20.0);
    canvas.set_fill_color("#00ff00".to_owned());
    canvas.fill_rect(240.0, 0.0, 16.0, 16.0);
    let drawn = canvas.rgba();
    assert_eq!(drawn.len(), 256 * 256 * 4);

    let texture = device
        .create_texture(
            json!({ "size": [256, 256], "format": "rgba8unorm", "usage": 0x06, "label": "text" })
                .to_string(),
        )
        .expect("the texture");
    device
        .copy_canvas_2d_to_texture(
            &canvas,
            json!({ "texture": texture, "origin": [0, 0, 0] }).to_string(),
            json!({ "flipY": false, "premultipliedAlpha": true }).to_string(),
        )
        .expect("the canvas is copied into the texture");
    let quad = quad_for_texture(&mut device, texture, true, "rgba8unorm");
    let back_buffer = texture_id(&acquire(&mut device));
    let back = device
        .create_texture_view(back_buffer, None)
        .expect("the back buffer's view");
    let clear = [1.0, 1.0, 1.0, 1.0];
    let command = quad_frame(&mut device, &quad, back, (256, 256), clear).expect("encoded");
    device
        .submit(vec![command], true)
        .expect("submitted and presented");
    render(&mut renderer, &gpu, &target, &mut events);
    let shown = target.read(&gpu);

    // 1:1 and nearest: each canvas pixel, premultiplied, over the white clear.
    let mut mismatches = 0;
    for y in 0..256 {
        for x in 0..256 {
            let [r, g, b, a] = Target::pixel(&drawn, 256, x, y);
            let over_white = |channel: u8| -> u8 {
                ((u32::from(channel) * u32::from(a) + 127) / 255 + u32::from(255 - a)) as u8
            };
            let expected = [over_white(r), over_white(g), over_white(b)];
            let got = Target::pixel(&shown, 256, x, y);
            if got[3] != 255
                || got[..3]
                    .iter()
                    .zip(expected)
                    .any(|(&c, e)| c.abs_diff(e) > 1)
            {
                mismatches += 1;
                assert!(mismatches <= 3, "({x}, {y}): {got:?}, not {expected:?}");
            }
        }
    }
    assert_eq!(mismatches, 0);

    // The text is exactly red (at the middle of its stem), and the half-red band
    // pink: no double premultiplication.
    let red_span = |pixels: &[u8], y: u32| -> (u32, u32) {
        let xs: Vec<u32> = (0..256u32)
            .filter(|&x| Target::pixel(pixels, 256, x, y)[..3] == [255, 0, 0])
            .collect();
        (
            xs.first().copied().unwrap_or(0),
            xs.last().copied().unwrap_or(0),
        )
    };
    let stem = red_span(&drawn, 100);
    assert!(stem.1 > stem.0, "a stem at y = 100: {stem:?}");
    assert_eq!(
        Target::pixel(&shown, 256, (stem.0 + stem.1) / 2, 100),
        [255, 0, 0, 255],
        "the stem"
    );
    assert_eq!(
        Target::pixel(&shown, 256, 247, 7),
        [0, 255, 0, 255],
        "the corner"
    );
    let band = Target::pixel(&shown, 256, 128, 210);
    assert_eq!(band, [255, 127, 127, 255], "a half-red over white");
    assert_eq!(Target::pixel(&drawn, 256, 128, 210), [255, 0, 0, 128]);

    // Upright: the `L`'s foot is its widest row, at the bottom of its ink; above
    // it the stem is narrow, as it is at the top.
    let (top, bottom) = (74u32, 160u32);
    let foot = red_span(&shown, bottom - 4);
    assert!(foot.1 - foot.0 > 50, "the foot is wide: {foot:?}");
    let stem = red_span(&shown, (top + bottom) / 2);
    assert!(
        stem.1 - stem.0 < 30 && stem.1 > stem.0,
        "the stem is narrow: {stem:?}"
    );
    let upper = red_span(&shown, top + 4);
    assert!(upper.1 - upper.0 < 30, "narrow again at the top: {upper:?}");
    assert!(
        red_span(&shown, top - 2) == (0, 0),
        "nothing above the cap height"
    );
}

#[test]
fn a_resized_view_gives_the_bridge_a_new_back_buffer_in_its_size() {
    let gpu = Gpu::new();
    let (surface, mut renderer, _woken, mut device) = surface_renderer_device(&gpu);
    let (small, mut events) = report_target(&mut renderer, &gpu);
    let quad = quad_resources(&mut device);
    let clear = [0.2, 0.4, 0.6, 1.0];
    let back = texture_id(&acquire(&mut device));
    let view = device.create_texture_view(back, None).unwrap();
    let command = quad_frame(&mut device, &quad, view, (256, 256), clear).expect("encoded");
    device.submit(vec![command], true).expect("presented");
    render(&mut renderer, &gpu, &small, &mut events);
    assert_eq!(surface.presented_frames(), 1);

    // The view grows: the last frame is shown stretched until the next one.
    let large = Target::new(&gpu, 512, 128);
    render(&mut renderer, &gpu, &large, &mut events);
    assert_eq!(emitted(&events), vec![ready(256, 256), ready(512, 128)]);
    assert_eq!(
        (surface.width(), surface.height(), surface.scale()),
        (512, 128, 1.0)
    );
    let pixels = large.read(&gpu);
    assert_eq!(
        surface.presented_frames(),
        2,
        "the stretched frame, blitted"
    );
    assert_eq!(
        Target::pixel(&pixels, 512, 128, 32),
        [255, 0, 0, 255],
        "stretched"
    );
    assert_eq!(
        Target::pixel(&pixels, 512, 384, 96),
        clear_as_pixels(clear),
        "stretched, under no alpha"
    );

    // The back buffer is made again for the new size, and the frame drawn
    // into it is the new one (another clear tells it apart).
    let acquired = acquire(&mut device);
    assert_eq!(
        (acquired["width"].as_u64(), acquired["height"].as_u64()),
        (Some(512), Some(128))
    );
    let view = device
        .create_texture_view(texture_id(&acquired), None)
        .unwrap();
    let other_clear = [0.6, 0.4, 0.2, 1.0];
    let command = quad_frame(&mut device, &quad, view, (512, 128), other_clear).expect("encoded");
    device.submit(vec![command], true).expect("presented");
    render(&mut renderer, &gpu, &large, &mut events);
    assert_eq!(surface.presented_frames(), 3);
    let pixels = large.read(&gpu);
    assert_eq!(Target::pixel(&pixels, 512, 128, 32), [255, 0, 0, 255]);
    assert_eq!(Target::pixel(&pixels, 512, 384, 32), [0, 255, 0, 255]);
    assert_eq!(
        Target::pixel(&pixels, 512, 384, 96),
        clear_as_pixels(other_clear),
        "the new frame"
    );
}

#[test]
fn a_changed_device_refuses_the_bridge() {
    let gpu = Gpu::new();
    let (surface, mut renderer, _woken, mut device) = surface_renderer_device(&gpu);
    let (_target, _events) = report_target(&mut renderer, &gpu);
    assert!(device.is_current());
    assert!(texture_id(&acquire(&mut device)) > 0);

    // NSH opens a device again: the bridge has the old one, and says so
    // rather than hand the new device's buffers to it.
    let reopened = gpu.reopened();
    let (_woken, waker) = spy();
    renderer.prepare(&GpuContext::new(&reopened.device, &reopened.queue).with_waker(waker));
    assert_eq!(surface.device_generation(), 2);
    assert!(!device.is_current());
    assert_eq!(device.device_generation(), 1);
    let refused = device
        .acquire_surface_texture()
        .expect_err("the old device");
    assert!(refused.contains("generation 1 -> 2"), "{refused}");
    assert!(!device.present());
    // A new bridge has the new device.
    let new = WgpuDevice::from_surface_id(surface.id()).expect("the new device");
    assert!(new.is_current());
    assert_eq!(new.device_generation(), 2);
    assert!(WgpuDevice::from_surface_id(surface.id() + 100).is_err());
}

#[test]
fn bad_input_throws_instead_of_reaching_wgpu() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    let png = quad_resources(&mut device).texture;

    // Buffers.
    assert!(device.create_buffer(0, 0x40, false, None).is_err());
    assert!(
        device.create_buffer(16, 1 << 10, false, None).is_err(),
        "a wgpu-only usage bit"
    );
    let buffer = device
        .create_buffer(16, 0x40, false, None)
        .expect("a uniform buffer");
    assert!(
        device.write_buffer(buffer, 0, vec![0; 8]).is_err(),
        "no COPY_DST"
    );
    let writable = device
        .create_buffer(16, 0x08, false, None)
        .expect("a copy destination");
    assert!(
        device.write_buffer(writable, 2, vec![0; 4]).is_err(),
        "an unaligned offset"
    );
    assert!(
        device.write_buffer(writable, 0, vec![0; 6]).is_err(),
        "an unaligned size"
    );
    assert!(
        device.write_buffer(writable, 12, vec![0; 8]).is_err(),
        "past the end"
    );
    assert!(device.write_buffer(writable, 12, vec![0; 4]).is_ok());
    assert!(
        device.write_buffer(writable + 100, 0, vec![0; 4]).is_err(),
        "no such buffer"
    );

    // Textures and their views.
    assert!(
        device
            .create_texture(json!({ "size": [4, 4], "format": "rgba8", "usage": 16 }).to_string())
            .is_err()
    );
    assert!(
        device
            .create_texture(
                json!({ "size": [0, 4], "format": "rgba8unorm", "usage": 16 }).to_string()
            )
            .is_err()
    );
    assert!(
        device
            .create_texture(
                json!({ "size": [4, 4], "format": "rgba8unorm", "usage": 1 << 5 }).to_string()
            )
            .is_err()
    );
    assert!(
        device
            .create_texture(
                json!({ "size": [4, 4], "format": "rgba8unorm", "mipLevelCont": 2, "usage": 16 })
                    .to_string()
            )
            .is_err()
    );
    let mips = device
        .create_texture(
            json!({ "size": [4, 4], "format": "rgba8unorm", "mipLevelCount": 3, "usage": 0x06 })
                .to_string(),
        )
        .expect("a mipmapped texture");
    assert!(
        device
            .create_texture_view(
                mips,
                Some(json!({ "baseMipLevel": 2, "mipLevelCount": 2 }).to_string())
            )
            .is_err()
    );
    assert!(
        device
            .create_texture_view(mips, Some(json!({ "baseMipLevel": 5 }).to_string()))
            .is_err()
    );
    assert!(
        device
            .create_texture_view(mips, Some("{}".to_owned()))
            .is_ok()
    );
    assert!(device.create_texture_view(mips, None).is_ok());

    // Texture writes.
    let not_writable = device
        .create_texture(json!({ "size": [4, 4], "format": "rgba8unorm", "usage": 0x4 }).to_string())
        .unwrap();
    assert!(
        device
            .write_texture(
                json!({ "texture": not_writable }).to_string(),
                vec![0; 64],
                "{}".to_string(),
                "[4, 4]".to_string()
            )
            .is_err()
    );
    let depth = device
        .create_texture(
            json!({ "size": [4, 4], "format": "depth24plus", "usage": 0x06 }).to_string(),
        )
        .unwrap();
    assert!(
        device
            .write_texture(
                json!({ "texture": depth }).to_string(),
                vec![0; 64],
                "{}".to_string(),
                "[4, 4]".to_string()
            )
            .is_err()
    );
    assert!(
        device
            .write_texture(
                json!({ "texture": png }).to_string(),
                vec![0; 15],
                "{}".to_string(),
                "[2, 2]".to_string()
            )
            .is_err(),
        "too small"
    );
    assert!(
        device
            .write_texture(
                json!({ "texture": png, "origin": [1, 0, 0] }).to_string(),
                vec![0; 16],
                "{}".to_string(),
                "[2, 2]".to_string()
            )
            .is_err(),
        "outside"
    );
    assert!(
        device
            .write_texture(
                json!({ "texture": png }).to_string(),
                vec![0; 16],
                json!({ "bytesPerRow": 4 }).to_string(),
                "[2, 2]".to_string()
            )
            .is_err(),
        "a row of 2 texels is 8 bytes"
    );
    assert!(
        device
            .write_texture(
                json!({ "texture": png }).to_string(),
                vec![0; 16],
                "{}".to_string(),
                "[1, 2, 3, 4]".to_string()
            )
            .is_err()
    );

    // Images.
    let bitmap = NativeImageBitmap::new(two_by_two_png()).expect("decoded");
    assert!(
        device
            .copy_image_bitmap_to_texture(
                &bitmap,
                json!({ "texture": depth }).to_string(),
                "{}".to_string()
            )
            .is_err()
    );
    assert!(
        device
            .copy_image_bitmap_to_texture(
                &bitmap,
                json!({ "texture": not_writable }).to_string(),
                "{}".to_string()
            )
            .is_err()
    );
    assert!(
        device
            .copy_image_bitmap_to_texture(
                &bitmap,
                json!({ "texture": png }).to_string(),
                json!({ "srcOrigin": [1, 1] }).to_string()
            )
            .is_err(),
        "the copy runs outside the image"
    );
    assert!(
        device
            .copy_image_bitmap_to_texture(
                &bitmap,
                json!({ "texture": png, "mipLevel": 1 }).to_string(),
                "{}".to_string()
            )
            .is_err(),
        "no such mip level"
    );
    let mut closed = NativeImageBitmap::from_rgba(1, 1, vec![0; 4]).unwrap();
    closed.close();
    assert!(
        device
            .copy_image_bitmap_to_texture(
                &closed,
                json!({ "texture": png }).to_string(),
                "{}".to_string()
            )
            .is_err(),
        "a closed image"
    );

    // Canvases: a 0 × 0 one, a copy outside it or its mip level, a texture that is
    // not 8-bit RGBA or not writable, a bad descriptor.
    let mut canvas = NativeCanvas2D::new(4, 4);
    assert!(
        device
            .copy_canvas_2d_to_texture(
                &canvas,
                json!({ "texture": png }).to_string(),
                json!({ "srcOrigin": [1, 1] }).to_string()
            )
            .is_err(),
        "the copy runs outside the canvas"
    );
    assert!(
        device
            .copy_canvas_2d_to_texture(
                &canvas,
                json!({ "texture": png, "mipLevel": 1 }).to_string(),
                "{}".to_string()
            )
            .is_err(),
        "no such mip level"
    );
    assert!(
        device
            .copy_canvas_2d_to_texture(
                &canvas,
                json!({ "texture": png, "aspect": "depth-only" }).to_string(),
                "{}".to_string()
            )
            .is_err()
    );
    assert!(
        device
            .copy_canvas_2d_to_texture(
                &canvas,
                json!({ "texture": depth }).to_string(),
                "{}".to_string()
            )
            .is_err()
    );
    assert!(
        device
            .copy_canvas_2d_to_texture(
                &canvas,
                json!({ "texture": not_writable }).to_string(),
                "{}".to_string()
            )
            .is_err()
    );
    assert!(
        device
            .copy_canvas_2d_to_texture(&canvas, "{".to_string(), "{}".to_string())
            .is_err()
    );
    assert!(
        device
            .copy_canvas_2d_to_texture(
                &canvas,
                json!({ "texture": png }).to_string(),
                json!({ "copySize": [2, 2, 2] }).to_string()
            )
            .is_err(),
        "a canvas is one layer"
    );
    canvas.resize(0, 0);
    assert!(
        device
            .copy_canvas_2d_to_texture(
                &canvas,
                json!({ "texture": png }).to_string(),
                "{}".to_string()
            )
            .is_err(),
        "a 0 × 0 canvas"
    );

    // Pipelines and layouts.
    assert!(device.create_render_pipeline("{".to_string()).is_err());
    assert!(device
        .create_bind_group_layout(
            json!({ "entries": [{ "binding": 0, "visibility": 0, "buffer": { "type": "uniform" } }] })
                .to_string()
        )
        .is_err(), "no stage");
    assert!(device
        .create_bind_group_layout(
            json!({ "entries": [{ "binding": 0, "visibility": 2, "sampler": { "type": "filter" } }] })
                .to_string()
        )
        .is_err());
    assert!(device
        .create_bind_group_layout(
            json!({ "entries": [{ "binding": 0, "visibility": 2, "buffer": { "type": "uniform" }, "sampler": { "type": "filtering" } }] })
                .to_string()
        )
        .is_err(), "one of them");
    assert!(
        device
            .create_pipeline_layout(json!({ "bindGroupLayouts": [404] }).to_string())
            .is_err()
    );
    assert!(
        device
            .render_pipeline_get_bind_group_layout(404, 0)
            .is_err()
    );
    let module = device
        .create_shader_module(QUAD_WGSL.to_owned(), None)
        .unwrap();
    assert!(device
        .create_render_pipeline(
            json!({
                "layout": "auto",
                "vertex": { "module": module, "entryPoint": "vs", "buffers": [] },
                "fragment": { "module": module, "entryPoint": "fs", "targets": [{ "format": "rgba8snorm" }] },
            })
            .to_string()
        )
        .is_err(), "not a format a pipeline renders to");
}

#[test]
fn an_invalid_shader_inside_an_error_scope_is_captured_not_fatal() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);

    // PixiJS compiles shaders inside a scope: the invalid WGSL is made into
    // a module all the same (as a browser does), and the scope has the error.
    device
        .push_error_scope("validation".to_owned())
        .expect("pushed");
    let shader = device.create_shader_module(
        "fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { oops }".to_owned(),
        None,
    );
    assert!(shader.is_ok(), "made all the same: {shader:?}");
    let error = device
        .pop_error_scope()
        .expect("a scope to pop")
        .expect("the invalid shader's error, captured");
    assert!(!error.is_empty());

    // A scope nothing went wrong in: no error.
    device
        .push_error_scope("validation".to_owned())
        .expect("pushed");
    assert_eq!(device.pop_error_scope().expect("a scope to pop"), None);

    // Unknown filters are refused, and a pop without a push throws (the
    // stack is still empty after).
    assert!(device.push_error_scope("panic".to_owned()).is_err());
    assert!(device.pop_error_scope().is_err());
    device
        .push_error_scope("internal".to_owned())
        .expect("pushed");
    device
        .push_error_scope("out-of-memory".to_owned())
        .expect("pushed");
    assert_eq!(device.pop_error_scope().expect("a scope to pop"), None);
    assert_eq!(device.pop_error_scope().expect("a scope to pop"), None);
}

#[test]
fn an_invalid_pipeline_inside_an_error_scope_is_captured_not_fatal() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    let module = device
        .create_shader_module(QUAD_WGSL.to_owned(), None)
        .expect("the module");

    // An entry point the module has none of: `wgpu` refuses the pipeline,
    // the scope has the error, and the bridge hands out the pipeline all
    // the same (as a browser does).
    device
        .push_error_scope("validation".to_owned())
        .expect("pushed");
    let pipeline = device
        .create_render_pipeline(
            json!({
                "layout": "auto",
                "vertex": { "module": module, "entryPoint": "nope", "buffers": [] },
            })
            .to_string(),
        )
        .expect("made all the same");
    let error = device
        .pop_error_scope()
        .expect("a scope to pop")
        .expect("the invalid pipeline's error, captured");
    assert!(!error.is_empty(), "{error}");
    // Its derived layout is asked for under a caught panic: an answer or
    // an error, never a crash.
    let _ = device.render_pipeline_get_bind_group_layout(pipeline, 0);

    // An explicit layout's count is checked without asking `wgpu`, for a
    // compute pipeline too, and the layout of an empty slot is had back.
    let empty = device
        .create_bind_group_layout(json!({ "entries": [] }).to_string())
        .unwrap();
    let pipeline_layout = device
        .create_pipeline_layout(json!({ "bindGroupLayouts": [empty, null] }).to_string())
        .unwrap();
    let compute_module = device
        .create_shader_module(
            "@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) i: vec3<u32>) {}"
                .to_owned(),
            None,
        )
        .unwrap();
    let compute = device
        .create_compute_pipeline(
            json!({
                "layout": { "pipelineLayoutId": pipeline_layout },
                "compute": { "module": compute_module, "entryPoint": "main", "constants": {} },
            })
            .to_string(),
        )
        .unwrap();
    assert!(
        device
            .compute_pipeline_get_bind_group_layout(compute, 2)
            .is_err()
    );
    let of_slot = device
        .compute_pipeline_get_bind_group_layout(compute, 1)
        .unwrap();
    assert_ne!(of_slot, empty);
    assert!(
        device
            .compute_pipeline_get_bind_group_layout(compute, 1)
            .is_ok()
    );
}

#[test]
fn limits_and_features_are_reported_as_webgpu_names() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, device) = surface_renderer_device(&gpu);
    let limits: Value = serde_json::from_str(&device.limits_json()).expect("JSON");
    for key in [
        "maxTextureDimension2D",
        "maxBindGroups",
        "maxBufferSize",
        "minUniformBufferOffsetAlignment",
        "maxComputeWorkgroupSizeX",
    ] {
        assert!(limits[key].is_u64(), "{key}");
    }
    assert!(
        limits.get("maxPushConstantSize").is_none(),
        "no wgpu-only limit"
    );
    let features: Value = serde_json::from_str(&device.features_json()).expect("JSON");
    assert!(
        features
            .as_array()
            .expect("an array")
            .iter()
            .all(|f| f.is_string())
    );
}

#[test]
fn thousands_of_frames_through_the_bridge_keep_the_device() {
    let gpu = Gpu::new();
    let (surface, mut renderer, _woken, mut device) = surface_renderer_device(&gpu);
    let (target, mut events) = report_target(&mut renderer, &gpu);
    let quad = quad_resources(&mut device);
    let clear = [0.2, 0.4, 0.6, 1.0];
    for _ in 0..3000 {
        let back = texture_id(&acquire(&mut device));
        let view = device.create_texture_view(back, None).unwrap();
        let command = quad_frame(&mut device, &quad, view, (256, 256), clear).expect("encoded");
        device
            .submit(vec![command], true)
            .expect("submitted and presented");
        device.destroy_texture_view(view);
        render(&mut renderer, &gpu, &target, &mut events);
    }
    assert_eq!(surface.presented_frames(), 3000);
    // Views do not accumulate per frame (the bridge retires each frame's
    // surface view), and both alternating surface buffers keep stable texture
    // ids: only the PNG's texture and the two live surface textures remain.
    assert_eq!(device.surface_textures.len(), 2);
    assert!(
        device.views.len() <= 4,
        "the surface's per-frame views accumulate: {} views",
        device.views.len()
    );
    assert_eq!(
        device.textures.len(),
        3,
        "the surface's per-frame textures accumulate: {} textures",
        device.textures.len()
    );
}

#[test]
fn table_slots_reuse_indices_with_fresh_generations_and_retain_frees_them() {
    let mut table: Table<u32> = Table::new("widget");
    let first = table.alloc(1);
    let second = table.alloc(2);
    let third = table.alloc(3);
    assert_ne!(first, 0);
    assert_ne!(second, 0);
    assert_ne!(third, 0);
    assert_eq!(table.len(), 3);
    assert_eq!(*table.get(first).expect("known"), 1);

    // Removing an item frees its slot; its id is rejected afterwards.
    assert_eq!(table.remove(first), Some(1));
    assert_eq!(table.remove(first), None);
    assert_eq!(
        table.get(first).expect_err("stale id"),
        format!("no widget {first}: destroyed, or never made")
    );
    assert_eq!(table.len(), 2);

    // Reallocating reuses the freed slot with a new generation: the id
    // differs and the old id still does not name the new item.
    let fourth = table.alloc(4);
    assert_ne!(fourth, first);
    assert_eq!(*table.get(fourth).expect("known"), 4);
    assert!(table.get(first).is_err());
    assert_eq!(table.len(), 3);

    // retain frees the slots it drops, rejecting their ids.
    table.retain(|item| *item != 2);
    assert!(table.get(second).is_err());
    assert_eq!(*table.get(third).expect("kept"), 3);
    assert_eq!(*table.get(fourth).expect("kept"), 4);
    assert_eq!(table.len(), 2);
    let fifth = table.alloc(5);
    assert_ne!(fifth, second);
    assert!(table.get(second).is_err());
    assert_eq!(*table.get(fifth).expect("known"), 5);

    // Reusing freed slots keeps the backing vector bounded across far more
    // allocations than its slots.
    for value in 0..1_100_000u32 {
        let id = table.alloc(value);
        assert!(table.get(id).is_ok());
        assert!(table.remove(id).is_some());
    }
    assert!(
        table.slots.len() <= 4,
        "slots grew unboundedly: {}",
        table.slots.len()
    );
}

#[test]
fn surface_buffers_keep_two_texture_ids_across_frames_and_retire_on_resize() {
    let gpu = Gpu::new();
    let (_surface, mut renderer, _woken, mut device) = surface_renderer_device(&gpu);
    let (_target, mut events) = report_target(&mut renderer, &gpu);

    // The surface alternates between two back buffers: each buffer keeps the
    // same texture id from frame to frame instead of churning through new ids
    // (and forgetting views) every acquire.
    let first = texture_id(&acquire(&mut device));
    let first_view = device
        .create_texture_view(first, None)
        .expect("the first buffer's view");
    assert_eq!(device.surface_textures, vec![first]);
    assert!(device.present());

    let second = texture_id(&acquire(&mut device));
    assert_ne!(first, second);
    let second_view = device
        .create_texture_view(second, None)
        .expect("the second buffer's view");
    assert_eq!(device.surface_textures, vec![first, second]);
    assert!(device.present());

    assert_eq!(
        texture_id(&acquire(&mut device)),
        first,
        "the first buffer is known by the same id after the swap"
    );
    assert!(device.present());
    assert_eq!(
        texture_id(&acquire(&mut device)),
        second,
        "the second buffer is known by the same id after the swap"
    );
    assert!(device.present());
    assert_eq!(device.textures.len(), 2);
    assert_eq!(device.views.len(), 2);

    // A resize makes new buffers: the old surface textures and their views
    // are forgotten before the new buffer is registered.
    let large = Target::new(&gpu, 512, 128);
    render(&mut renderer, &gpu, &large, &mut events);
    let resized = acquire(&mut device);
    assert_eq!(
        (resized["width"].as_u64(), resized["height"].as_u64()),
        (Some(512), Some(128))
    );
    let new_first = texture_id(&resized);
    assert_ne!(new_first, first);
    assert_ne!(new_first, second);
    assert!(device.textures.get(first).is_err());
    assert!(device.textures.get(second).is_err());
    assert!(device.views.get(first_view).is_err());
    assert!(device.views.get(second_view).is_err());
    assert_eq!(device.surface_textures, vec![new_first]);
    assert_eq!(device.textures.len(), 1);
    assert_eq!(device.views.len(), 0);

    // The new size's two buffers stabilize the same way.
    assert!(device.present());
    let new_second = texture_id(&acquire(&mut device));
    assert_ne!(new_second, new_first);
    let new_second_view = device
        .create_texture_view(new_second, None)
        .expect("the new second buffer's view");
    assert!(device.present());
    assert_eq!(texture_id(&acquire(&mut device)), new_first);
    assert!(device.present());
    assert_eq!(texture_id(&acquire(&mut device)), new_second);
    assert_eq!(device.surface_textures, vec![new_first, new_second]);
    assert!(device.views.get(new_second_view).is_ok());

    // Destroying one cached surface texture only forgets it (the surface keeps
    // its buffers): the other buffer stays cached and its view stays valid.
    device.destroy_texture(new_second);
    assert_eq!(device.surface_textures, vec![new_first]);
    assert!(device.textures.get(new_second).is_err());
    assert!(device.textures.get(new_first).is_ok());
    assert!(device.views.get(new_second_view).is_err());
}

#[test]
fn destroying_a_texture_removes_the_views_made_from_it() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    let texture = device
        .create_texture(
            json!({ "size": [4, 4], "format": "rgba8unorm", "usage": 0x06 }).to_string(),
        )
        .expect("a texture");
    let first = device.create_texture_view(texture, None).expect("a view");
    let second = device
        .create_texture_view(texture, Some("{}".to_owned()))
        .expect("another view");
    assert!(device.views.get(first).is_ok());
    assert!(device.views.get(second).is_ok());
    device.destroy_texture(texture);
    assert!(
        device.views.get(first).is_err(),
        "the texture's first view is gone"
    );
    assert!(
        device.views.get(second).is_err(),
        "the texture's second view is gone"
    );
}

#[test]
fn layer_and_cube_textures_keep_every_layer_and_view() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");

    // The descriptor `serialize.ts` sends for a 2D-array or cube texture:
    // `size` as an object with `depthOrArrayLayers`, not a 3-number list.
    let texture = device
        .create_texture(
            json!({
                "size": { "width": 4, "height": 4, "depthOrArrayLayers": 6 },
                "format": "rgba8unorm",
                "usage": 0x16,
                "label": "six layers",
            })
            .to_string(),
        )
        .expect("a six-layer texture");
    assert_eq!(
        device
            .textures
            .get(texture)
            .expect("known")
            .size
            .depth_or_array_layers,
        6
    );

    // A single layer viewed as 2D (PixiJS's render target for `layer: 1`),
    // and all six as a cube: both valid views.
    let layer = device
        .create_texture_view(
            texture,
            Some(
                json!({ "dimension": "2d", "baseArrayLayer": 1, "arrayLayerCount": 1 }).to_string(),
            ),
        )
        .expect("a layer view");
    let cube = device
        .create_texture_view(texture, Some(json!({ "dimension": "cube" }).to_string()))
        .expect("a cube view");
    assert_eq!(
        device
            .views
            .get(layer)
            .expect("known")
            .raw
            .texture()
            .depth_or_array_layers(),
        6
    );

    // Uploading a cube face at z = 1 (as CubeTexture does) lands in layer 1.
    for layer_index in 0..6 {
        device
            .write_texture(
                json!({ "texture": texture, "origin": [0, 0, layer_index] }).to_string(),
                vec![layer_index as u8; 4 * 4 * 4],
                "{}".to_owned(),
                json!({ "width": 4, "height": 4, "depthOrArrayLayers": 1 }).to_string(),
            )
            .unwrap_or_else(|error| panic!("face {layer_index}: {error}"));
    }

    // Opening a render pass on layer 1, as `render-to-array-layer` does.
    let command = device
        .finish_command_encoder(
            json!([{
                "op": "beginRenderPass",
                "label": "layer 1",
                "colorAttachments": [{
                    "viewId": layer,
                    "loadOp": "clear",
                    "storeOp": "store",
                    "clearValue": [1.0, 0.0, 0.0, 1.0],
                }],
                "ops": [],
            }])
            .to_string(),
        )
        .expect("encoded");
    device.submit(vec![command], false).expect("submitted");
    assert_eq!(
        device.pop_error_scope().expect("the scope"),
        None,
        "no validation error for multi-layer textures, cube views or layered passes"
    );
    assert!(device.views.get(cube).is_ok());
}

#[test]
fn a_view_base_array_layer_must_be_inside_the_texture() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    let texture = device
        .create_texture(
            json!({
                "size": { "width": 4, "height": 4, "depthOrArrayLayers": 2 },
                "format": "rgba8unorm",
                "usage": 0x16,
            })
            .to_string(),
        )
        .expect("a two-layer texture");
    assert!(
        device
            .create_texture_view(
                texture,
                Some(json!({ "dimension": "2d", "baseArrayLayer": 1 }).to_string()),
            )
            .is_ok()
    );
    let error = device
        .create_texture_view(
            texture,
            Some(json!({ "dimension": "2d", "baseArrayLayer": 2 }).to_string()),
        )
        .expect_err("base layer 2 is outside 0..2");
    assert!(error.contains("baseArrayLayer"), "{error}");
}

#[test]
fn a_depth_only_view_of_depth_stencil_uses_the_depth_aspect_format() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");
    let depth = device
        .create_texture(
            json!({
                "size": [8, 8],
                "format": "depth24plus-stencil8",
                "usage": 0x16,
                "label": "depth",
            })
            .to_string(),
        )
        .expect("a depth-stencil texture");
    // PixiJS's GpuDepthCopy samples the source with `aspect: "depth-only"`
    // and no explicit format: WebGPU resolves that to `depth24plus`.
    let depth_only = device
        .create_texture_view(depth, Some(json!({"aspect": "depth-only"}).to_string()))
        .expect("a depth-only view");
    assert_eq!(
        device.views.get(depth_only).expect("known").format,
        wgpu::TextureFormat::Depth24Plus
    );
    let all = device
        .create_texture_view(depth, None)
        .expect("a full view");
    assert_eq!(
        device.views.get(all).expect("known").format,
        wgpu::TextureFormat::Depth24PlusStencil8
    );

    let layout = device
        .create_bind_group_layout(
            json!({
                "entries": [{
                    "binding": 0,
                    "visibility": 2,
                    "texture": { "sampleType": "depth", "viewDimension": "2d" },
                }],
            })
            .to_string(),
        )
        .expect("a depth texture layout");
    device
        .create_bind_group(
            json!({
                "layout": layout,
                "entries": [{ "binding": 0, "resource": { "textureView": depth_only } }],
            })
            .to_string(),
        )
        .expect("the depth-only view binds as a depth texture");
    assert_eq!(
        device.pop_error_scope().expect("the scope"),
        None,
        "no validation error for the aspect-resolved view format"
    );
}

#[test]
fn a_render_bundle_from_the_ts_descriptor_draws_into_the_surface() {
    let gpu = Gpu::new();
    let (surface, mut renderer, _woken, mut device) = surface_renderer_device(&gpu);
    let (target, mut events) = report_target(&mut renderer, &gpu);
    let quad = quad_resources(&mut device);

    // The exact JSON shape `serialize.ts` emits for `finishRenderBundle`.
    let descriptor = r#"{"colorFormats":["rgba8unorm"],"sampleCount":1,"depthReadOnly":false,"stencilReadOnly":false}"#;
    let bundle_ops = json!([
        { "op": "setPipeline", "pipeline": quad.pipeline },
        { "op": "setBindGroup", "index": 0, "bindGroup": quad.bind_group, "dynamicOffsets": [] },
        { "op": "setVertexBuffer", "slot": 0, "buffer": quad.vertex_buffer },
        { "op": "setIndexBuffer", "buffer": quad.index_buffer, "format": "uint16" },
        { "op": "drawIndexed", "indexCount": 6 },
    ])
    .to_string();
    let bundle = device
        .finish_render_bundle(descriptor.to_owned(), bundle_ops)
        .expect("the render bundle");

    let back = texture_id(&acquire(&mut device));
    let view = device
        .create_texture_view(back, None)
        .expect("the back buffer's view");
    let clear = [0.2, 0.4, 0.6, 1.0];
    let command_ops = json!([{
        "op": "beginRenderPass",
        "label": "the bundle",
        "colorAttachments": [{
            "viewId": view,
            "loadOp": "clear",
            "storeOp": "store",
            "clearValue": { "r": clear[0], "g": clear[1], "b": clear[2], "a": clear[3] },
        }],
        "ops": [
            { "op": "setViewport", "x": 0.0, "y": 0.0, "width": 256.0, "height": 256.0 },
            { "op": "setScissorRect", "x": 0, "y": 0, "width": 256, "height": 256 },
            { "op": "executeBundles", "bundles": [bundle] },
        ],
    }])
    .to_string();
    let command = device.finish_command_encoder(command_ops).expect("encoded");
    device
        .submit(vec![command], true)
        .expect("submitted and presented");
    render(&mut renderer, &gpu, &target, &mut events);
    assert_eq!(surface.presented_frames(), 1);
    let pixels = target.read(&gpu);
    assert_eq!(
        Target::pixel(&pixels, 256, 64, 64),
        [255, 0, 0, 255],
        "top left, drawn by the bundle"
    );
    assert_eq!(
        Target::pixel(&pixels, 256, 192, 64),
        [0, 255, 0, 255],
        "top right, drawn by the bundle"
    );
    assert_eq!(
        Target::pixel(&pixels, 256, 64, 192),
        [0, 0, 255, 255],
        "bottom left, drawn by the bundle"
    );
    assert_eq!(
        Target::pixel(&pixels, 256, 192, 192),
        clear_as_pixels(clear),
        "the clear, under no alpha"
    );
}

// --- Reading a surface back -------------------------------------------------------------------

/// The pixel at `(x, y)` of the 2 × 2 texture stretched over a surface of
/// `size` (nearest: a quadrant a texel), over the clear `under`: the image's
/// top row on top, its left column on the left, and the clear under the
/// texel with no alpha.
fn stretched_pixel(size: (u32, u32), x: u32, y: u32, under: [u8; 4]) -> [u8; 4] {
    match (x < size.0 / 2, y < size.1 / 2) {
        (true, true) => [255, 0, 0, 255],
        (false, true) => [0, 255, 0, 255],
        (true, false) => [0, 0, 255, 255],
        (false, false) => under,
    }
}

#[test]
fn a_headless_surface_is_ready_at_once_and_reads_back_the_frames_presented_into_it() {
    let surface = PixiSurface::new_headless(128, 128, None).expect("a headless surface");
    // Ready at once, with no view: the target is the size asked, in
    // `Rgba8Unorm` at scale 1, on the headless device (generation 1).
    assert!(surface.is_ready());
    assert_eq!(
        (surface.width(), surface.height(), surface.format()),
        (128, 128, "Rgba8Unorm".to_owned())
    );
    assert_eq!(surface.webgpu_format(), "rgba8unorm");
    assert_eq!(surface.scale(), 1.0);
    assert_eq!(surface.device_generation(), 1);
    assert_eq!(
        (surface.presented_width(), surface.presented_height()),
        (0, 0)
    );

    let mut device = WgpuDevice::new(&surface).expect("the surface's device");
    assert!(device.is_current());
    assert_eq!(device.preferred_format(), "rgba8unorm");
    assert_eq!(
        (device.presented_width(), device.presented_height()),
        (0, 0)
    );
    // Nothing was presented yet: there is no frame to read.
    let none = device
        .readback_rgba(None)
        .expect_err("nothing was presented");
    assert!(none.contains("nothing was presented"), "{none}");

    // A frame: the 2 × 2 texture over the whole surface, a quadrant a texel
    // (a row of 128 pixels is 512 bytes: a multiple of the copy's alignment).
    let quad = quad_resources(&mut device);
    let clear = [0.2, 0.4, 0.6, 1.0];
    let back = texture_id(&acquire(&mut device));
    let view = device
        .create_texture_view(back, None)
        .expect("the back buffer's view");
    let command = quad_frame(&mut device, &quad, view, (128, 128), clear).expect("encoded");
    device
        .submit(vec![command], true)
        .expect("submitted and presented");
    assert_eq!(
        (surface.submitted_frames(), surface.presented_frames()),
        (1, 0)
    );
    assert_eq!(
        (surface.presented_width(), surface.presented_height()),
        (128, 128)
    );
    assert_eq!(device.presented_width(), 128);
    assert_eq!(device.presented_height(), 128);

    // Every pixel exactly: upright, the texture's quadrants, the clear
    // under the texel with no alpha; 128 × 128 × 4 bytes, no padding.
    let rgba = device.readback_rgba(None).expect("read back");
    assert_eq!(rgba.len(), 128 * 128 * 4);
    let under = clear_as_pixels(clear);
    for y in 0..128 {
        for x in 0..128 {
            assert_eq!(
                Target::pixel(&rgba, 128, x, y),
                stretched_pixel((128, 128), x, y, under),
                "({x}, {y})"
            );
        }
    }
    // Opaque: the premultiplied buffer is its own straight form, and the
    // two ways to read it agree (the default unpremultiplies).
    assert_eq!(device.readback_rgba(Some(false)).expect("raw"), rgba);
    assert_eq!(device.readback_rgba(Some(true)).expect("straight"), rgba);

    // A frame over a half-transparent clear (channels exactly representable
    // in 8 bits): the buffer holds it premultiplied, and the straight reading
    // divides by the alpha (255 where that runs past the range).
    let clear = [51.0 / 255.0, 102.0 / 255.0, 153.0 / 255.0, 128.0 / 255.0];
    let back = texture_id(&acquire(&mut device));
    let view = device
        .create_texture_view(back, None)
        .expect("the back buffer's view");
    let command = quad_frame(&mut device, &quad, view, (128, 128), clear).expect("encoded");
    device
        .submit(vec![command], true)
        .expect("submitted and presented");
    let raw = device.readback_rgba(Some(false)).expect("raw");
    assert_eq!(Target::pixel(&raw, 128, 96, 96), [51, 102, 153, 128]);
    assert_eq!(Target::pixel(&raw, 128, 32, 32), [255, 0, 0, 255]);
    let straight = device.readback_rgba(None).expect("straight");
    assert_eq!(Target::pixel(&straight, 128, 96, 96), [102, 203, 255, 128]);
    assert_eq!(Target::pixel(&straight, 128, 32, 32), [255, 0, 0, 255]);
    assert_eq!(straight.len(), 128 * 128 * 4);
}

#[test]
fn a_headless_surface_reads_back_a_width_that_is_not_a_multiple_of_256_without_padding() {
    let (width, height) = (100u32, 75u32);
    let surface = PixiSurface::new_headless(width, height, Some(2.0)).expect("a headless surface");
    assert_eq!(
        (surface.width(), surface.height(), surface.scale()),
        (100, 75, 2.0)
    );
    assert_eq!(surface.format(), "Rgba8Unorm");
    let mut device = WgpuDevice::new(&surface).expect("the surface's device");
    let quad = quad_resources(&mut device);
    let clear = [0.2, 0.4, 0.6, 1.0];
    let acquired = acquire(&mut device);
    assert_eq!(
        (
            acquired["width"].as_u64(),
            acquired["height"].as_u64(),
            acquired["format"].as_str(),
        ),
        (Some(100), Some(75), Some("rgba8unorm"))
    );
    let view = device
        .create_texture_view(texture_id(&acquired), None)
        .expect("the back buffer's view");
    let command = quad_frame(&mut device, &quad, view, (width, height), clear).expect("encoded");
    device
        .submit(vec![command], true)
        .expect("submitted and presented");

    // A row of 100 pixels is 400 bytes: the copy pads it to 512, and the
    // readback strips that, so the frame is exactly 100 × 75 × 4 bytes, tight.
    let rgba = device.readback_rgba(None).expect("read back");
    assert_eq!(
        rgba.len(),
        (width * height * 4) as usize,
        "tight rows: 100 × 75 × 4"
    );
    assert_eq!(
        (surface.presented_width(), surface.presented_height()),
        (100, 75)
    );
    let under = clear_as_pixels(clear);
    for y in 0..height {
        // Row 37's pixel centers sit exactly between the texture's two rows
        // of texels (37.5 / 75 = 0.5): a tie the sampler breaks either way.
        // Every other pixel is exact, the last row and column included: with
        // the padding left in, the rows would shift 112 bytes each.
        if y == 37 {
            continue;
        }
        for x in 0..width {
            assert_eq!(
                Target::pixel(&rgba, width, x, y),
                stretched_pixel((width, height), x, y, under),
                "({x}, {y})"
            );
        }
    }
    assert_eq!(
        Target::pixel(&rgba, width, 99, 74),
        under,
        "the last pixel of the last row"
    );
    assert_eq!(Target::pixel(&rgba, width, 49, 74), [0, 0, 255, 255]);
    assert_eq!(Target::pixel(&rgba, width, 99, 0), [0, 255, 0, 255]);

    // Resized: the device stays, the next frame is of the new size, and
    // until then the last frame is what is read back, in its own size.
    surface.resize_headless(64, 32, None).expect("resized");
    assert!(device.is_current());
    assert_eq!(
        (surface.width(), surface.height(), surface.scale()),
        (64, 32, 1.0)
    );
    assert_eq!(
        device.readback_rgba(None).expect("the last frame").len(),
        100 * 75 * 4
    );
    let acquired = acquire(&mut device);
    assert_eq!(
        (acquired["width"].as_u64(), acquired["height"].as_u64()),
        (Some(64), Some(32))
    );
    let view = device
        .create_texture_view(texture_id(&acquired), None)
        .expect("the back buffer's view");
    let command = quad_frame(&mut device, &quad, view, (64, 32), clear).expect("encoded");
    device
        .submit(vec![command], true)
        .expect("submitted and presented");
    let rgba = device.readback_rgba(None).expect("read back");
    assert_eq!(rgba.len(), 64 * 32 * 4);
    assert_eq!(
        (surface.presented_width(), surface.presented_height()),
        (64, 32)
    );
    for y in 0..32 {
        for x in 0..64 {
            assert_eq!(
                Target::pixel(&rgba, 64, x, y),
                stretched_pixel((64, 32), x, y, under),
                "({x}, {y})"
            );
        }
    }
    // An empty size or a scale that is not a positive number is refused.
    assert!(surface.resize_headless(0, 10, None).is_err());
    assert!(surface.resize_headless(10, 10, Some(f64::NAN)).is_err());
    assert!(surface.resize_headless(10, 10, Some(0.0)).is_err());
    assert_eq!((surface.width(), surface.height()), (64, 32));
    assert!(PixiSurface::new_headless(10, 0, None).is_err());
}

#[test]
fn a_surface_shown_by_a_bgra_view_reads_back_as_rgba() {
    let gpu = Gpu::new();
    let surface = PixiSurface::new();
    let (_woken, waker) = spy();
    let mut renderer = PixiGpuRenderer::new();
    renderer.prepare(&GpuContext::new(&gpu.device, &gpu.queue).with_waker(waker));
    renderer.set_prop(SURFACE_ID, Some(&json!(surface.id())));
    // The target macOS's views report: `Bgra8Unorm`.
    let target = Target::new_in(&gpu, 256, 256, wgpu::TextureFormat::Bgra8Unorm);
    let mut events = Vec::new();
    render(&mut renderer, &gpu, &target, &mut events);
    assert_eq!(emitted(&events), vec![ready_in(256, 256, "Bgra8Unorm")]);
    assert_eq!(surface.webgpu_format(), "bgra8unorm");
    assert!(surface.is_ready());

    let mut device = WgpuDevice::new(&surface).expect("the surface's device");
    assert_eq!(device.preferred_format(), "bgra8unorm");
    let quad = quad_resources(&mut device);
    // The quad's pipeline renders into the surface's own format.
    let quad = quad_for_texture(&mut device, quad.texture, false, "bgra8unorm");
    let clear = [0.2, 0.4, 0.6, 1.0];
    let acquired = acquire(&mut device);
    assert_eq!(acquired["format"].as_str(), Some("bgra8unorm"));
    let view = device
        .create_texture_view(texture_id(&acquired), None)
        .expect("the back buffer's view");
    let command = quad_frame(&mut device, &quad, view, (256, 256), clear).expect("encoded");
    device
        .submit(vec![command], true)
        .expect("submitted and presented");
    // The view blits the frame into its target too.
    render(&mut renderer, &gpu, &target, &mut events);
    assert_eq!(surface.presented_frames(), 1);

    // The readback is RGBA whatever the surface's order: the texture's
    // quadrants, the clear under the texel with no alpha.
    let rgba = device.readback_rgba(None).expect("read back");
    assert_eq!(rgba.len(), 256 * 256 * 4);
    assert_eq!(Target::pixel(&rgba, 256, 64, 64), [255, 0, 0, 255]);
    assert_eq!(Target::pixel(&rgba, 256, 192, 64), [0, 255, 0, 255]);
    assert_eq!(Target::pixel(&rgba, 256, 64, 192), [0, 0, 255, 255]);
    assert_eq!(Target::pixel(&rgba, 256, 192, 192), clear_as_pixels(clear));
    // What the view's target holds is the same frame in BGRA: the readback
    // is it with the byte order undone, pixel for pixel.
    let shown = target.read(&gpu);
    for i in (0..shown.len()).step_by(4) {
        assert_eq!(
            [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]],
            [shown[i + 2], shown[i + 1], shown[i], shown[i + 3]],
            "pixel {}",
            i / 4
        );
    }
}

#[test]
fn textured_3d_volumes_write_render_by_depth_slice_and_copy_regionally() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");
    let volume = device
        .create_texture(
            json!({
                "size": { "width": 4, "height": 4, "depthOrArrayLayers": 4 },
                "dimension": "3d",
                "format": "rgba8unorm",
                "usage": 0x13,
                "label": "volume",
            })
            .to_string(),
        )
        .expect("a 3d texture");
    // PixiJS's sampling view asks for `dimension: "3d"` with no array layer
    // count: the layer count WebGPU resolves is 1, never the volume's depth.
    let view = device
        .create_texture_view(volume, Some(json!({ "dimension": "3d" }).to_string()))
        .expect("a 3d view");
    assert!(
        device
            .create_texture_view(
                volume,
                Some(json!({ "dimension": "3d", "arrayLayerCount": 1 }).to_string()),
            )
            .is_ok()
    );
    assert!(
        device
            .create_texture_view(
                volume,
                Some(json!({ "dimension": "3d", "arrayLayerCount": 4 }).to_string()),
            )
            .is_err(),
        "the volume's layer count is invalid for a 3D view"
    );

    // Upload all four slices in one writeTexture: red, green, blue, yellow.
    let mut data = Vec::new();
    for colour in [
        [255u8, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ] {
        for _ in 0..16 {
            data.extend_from_slice(&colour);
        }
    }
    device
        .write_texture(
            json!({ "texture": volume, "origin": [0, 0, 0] }).to_string(),
            data,
            json!({ "bytesPerRow": 16, "rowsPerImage": 4 }).to_string(),
            json!({ "width": 4, "height": 4, "depthOrArrayLayers": 4 }).to_string(),
        )
        .expect("the volume uploads");

    let probe = device
        .create_texture(
            json!({ "size": [4, 4], "format": "rgba8unorm", "usage": 0x03 }).to_string(),
        )
        .expect("a readback texture");
    let copy = device
        .finish_command_encoder(
            json!([{
                "op": "copyTextureToTexture",
                "source": { "texture": volume, "origin": { "x": 0, "y": 0, "z": 2 } },
                "destination": { "texture": probe, "origin": { "x": 0, "y": 0, "z": 0 } },
                "copySize": { "width": 4, "height": 4, "depthOrArrayLayers": 1 },
            }])
            .to_string(),
        )
        .expect("a regional copy");
    device.submit(vec![copy], false).expect("submitted");
    assert_eq!(
        Target::pixel(
            &device
                .readback_texture_rgba(probe, None)
                .expect("read back"),
            4,
            1,
            1
        ),
        [0, 0, 255, 255],
        "slice 2 copied into the probe"
    );

    // Render a new colour into slice 3 through its depthSlice, as
    // `render-to-3d-slice` does.
    let render = device
        .finish_command_encoder(
            json!([{
                "op": "beginRenderPass",
                "label": "slice 3",
                "colorAttachments": [{
                    "viewId": view,
                    "depthSlice": 3,
                    "loadOp": "clear",
                    "storeOp": "store",
                    "clearValue": [1.0, 0.25, 0.0, 1.0],
                }],
                "ops": [],
            }])
            .to_string(),
        )
        .expect("the slice pass encodes");
    device.submit(vec![render], false).expect("rendered");
    let copy = device
        .finish_command_encoder(
            json!([{
                "op": "copyTextureToTexture",
                "source": { "texture": volume, "origin": { "x": 0, "y": 0, "z": 3 } },
                "destination": { "texture": probe, "origin": { "x": 0, "y": 0, "z": 0 } },
                "copySize": { "width": 4, "height": 4, "depthOrArrayLayers": 1 },
            }])
            .to_string(),
        )
        .expect("the slice copy encodes");
    device.submit(vec![copy], false).expect("submitted");
    assert_eq!(
        Target::pixel(
            &device
                .readback_texture_rgba(probe, None)
                .expect("read back"),
            4,
            2,
            2
        ),
        [255, 64, 0, 255],
        "slice 3 rendered"
    );
    assert_eq!(
        device.pop_error_scope().expect("the scope"),
        None,
        "no validation error for 3D views, slice uploads or depth-slice passes"
    );
}

#[test]
fn a_read_only_depth_attachment_can_be_sampled_in_the_same_pass() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");
    let color = device
        .create_texture(
            json!({ "size": [8, 8], "format": "rgba8unorm", "usage": 0x11 }).to_string(),
        )
        .expect("a colour target");
    let depth = device
        .create_texture(
            json!({ "size": [8, 8], "format": "depth24plus", "usage": 0x14 }).to_string(),
        )
        .expect("a depth texture");
    let color_view = device
        .create_texture_view(color, None)
        .expect("colour view");
    let depth_view = device.create_texture_view(depth, None).expect("depth view");
    let depth_aspect = device
        .create_texture_view(depth, Some(json!({ "aspect": "depth-only" }).to_string()))
        .expect("depth-only view");

    let shader = device
        .create_shader_module(
            r#"
@group(0) @binding(0) var depthTex: texture_depth_2d;
struct Out { @builtin(position) pos: vec4<f32> };
@vertex fn vs(@builtin(vertex_index) index: u32) -> Out {
    var points = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var out: Out;
    out.pos = vec4<f32>(points[index], 0.0, 1.0);
    return out;
}
@fragment fn fs() -> @location(0) vec4<f32> {
    let d = textureLoad(depthTex, vec2<i32>(0, 0), 0);
    return vec4<f32>(d, d, d, 1.0);
}
"#
                .to_owned(),
            Some("depth read".to_owned()),
        )
        .expect("a shader");
    let layout = device
        .create_bind_group_layout(
            json!({
                "entries": [{
                    "binding": 0,
                    "visibility": 2,
                    "texture": { "sampleType": "depth", "viewDimension": "2d" },
                }],
            })
            .to_string(),
        )
        .expect("a layout");
    let pipeline_layout = device
        .create_pipeline_layout(json!({ "bindGroupLayouts": [layout] }).to_string())
        .expect("a pipeline layout");
    let bind_group = device
        .create_bind_group(
            json!({
                "layout": layout,
                "entries": [{ "binding": 0, "resource": { "textureView": depth_aspect } }],
            })
            .to_string(),
        )
        .expect("a bind group");
    let pipeline = device
        .create_render_pipeline(
            json!({
                "label": "depth read",
                "layout": pipeline_layout,
                "vertex": { "module": shader, "entryPoint": "vs", "buffers": [] },
                "fragment": {
                    "module": shader,
                    "entryPoint": "fs",
                    "targets": [{ "format": "rgba8unorm", "writeMask": 15 }],
                },
                "primitive": { "topology": "triangle-list" },
                "depthStencil": {
                    "format": "depth24plus",
                    "depthWriteEnabled": false,
                    "depthCompare": "always",
                },
            })
            .to_string(),
        )
        .expect("a pipeline");

    let command = device
        .finish_command_encoder(
            json!([
                {
                    "op": "beginRenderPass",
                    "label": "write depth",
                    "colorAttachments": [{
                        "viewId": color_view,
                        "loadOp": "clear",
                        "storeOp": "store",
                        "clearValue": [0.0, 0.0, 0.0, 1.0],
                    }],
                    "depthStencilAttachment": {
                        "viewId": depth_view,
                        "depthLoadOp": "clear",
                        "depthStoreOp": "store",
                        "depthClearValue": 0.5,
                    },
                    "ops": [],
                },
                {
                    "op": "beginRenderPass",
                    "label": "read depth only",
                    "colorAttachments": [{
                        "viewId": color_view,
                        "loadOp": "load",
                        "storeOp": "store",
                    }],
                    "depthStencilAttachment": {
                        "viewId": depth_view,
                        "depthReadOnly": true,
                    },
                    "ops": [
                        { "op": "setPipeline", "pipeline": pipeline },
                        { "op": "setBindGroup", "index": 0, "bindGroup": bind_group },
                        { "op": "draw", "vertexCount": 3 },
                    ],
                },
            ])
            .to_string(),
        )
        .expect("the two passes encode");
    device.submit(vec![command], false).expect("submitted");
    let probe = device
        .create_texture(
            json!({ "size": [8, 8], "format": "rgba8unorm", "usage": 0x03 }).to_string(),
        )
        .expect("a probe texture");
    let copy = device
        .finish_command_encoder(
            json!([{
                "op": "copyTextureToTexture",
                "source": { "texture": color },
                "destination": { "texture": probe },
                "copySize": [8, 8, 1],
            }])
            .to_string(),
        )
        .expect("a copy");
    device.submit(vec![copy], false).expect("copied");
    let pixels = device
        .readback_texture_rgba(probe, None)
        .expect("read back");
    let px = Target::pixel(&pixels, 8, 4, 4);
    assert_eq!(px[3], 255);
    assert_eq!(px[0], px[1]);
    assert_eq!(px[1], px[2]);
    assert!((120..=136).contains(&px[0]), "depth 0.5 read as {px:?}");
    assert_eq!(
        device.pop_error_scope().expect("the scope"),
        None,
        "sampling a depth attachment while it is attached read-only is valid"
    );
}

#[test]
fn compressed_textures_write_whole_blocks_at_every_mip_level() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    if !device
        .device
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
    {
        return;
    }
    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");
    // 8 × 8 BC3 with four mips: mip 2 is 2 × 2 texels and mip 3 is 1 × 1,
    // both physically one 4 × 4 block (what PixiJS's compressed uploader writes).
    let texture = device
        .create_texture(
            json!({
                "size": [8, 8],
                "mipLevelCount": 4,
                "format": "bc3-rgba-unorm",
                "usage": 0x06,
            })
            .to_string(),
        )
        .expect("a compressed texture");
    for level in [2, 3] {
        device
            .write_texture(
                json!({ "texture": texture, "mipLevel": level }).to_string(),
                vec![0x55; 16],
                json!({ "bytesPerRow": 16 }).to_string(),
                json!({ "width": 4, "height": 4, "depthOrArrayLayers": 1 }).to_string(),
            )
            .unwrap_or_else(|error| panic!("mip {level}: {error}"));
    }
    assert!(
        device
            .write_texture(
                json!({ "texture": texture, "mipLevel": 2 }).to_string(),
                vec![0; 64],
                json!({ "bytesPerRow": 32 }).to_string(),
                json!({ "width": 8, "height": 8, "depthOrArrayLayers": 1 }).to_string(),
            )
            .is_err(),
        "8 × 8 blocks run past the 4 × 4 physical size of mip 2"
    );
    assert_eq!(
        device.pop_error_scope().expect("the scope"),
        None,
        "no validation error writing compressed small mips"
    );
}

#[test]
fn a_canvas_texture_reads_back_bgra_as_rgba_and_needs_copy_src() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    let texture = device
        .create_texture(
            json!({ "size": [2, 2], "format": "bgra8unorm", "usage": 0x03 }).to_string(),
        )
        .expect("a bgra texture");
    // Premultiplied red at half, in BGRA bytes: B 0, G 0, R 128, A 128.
    let pixels = [0u8, 0, 128, 128].repeat(4);
    device
        .write_texture(
            json!({ "texture": texture }).to_string(),
            pixels,
            json!({ "bytesPerRow": 8, "rowsPerImage": 2 }).to_string(),
            json!({ "width": 2, "height": 2 }).to_string(),
        )
        .expect("the write");
    let raw = device
        .readback_texture_rgba(texture, Some(false))
        .expect("raw readback");
    assert_eq!(Target::pixel(&raw, 2, 0, 0), [128, 0, 0, 128]);
    let straight = device
        .readback_texture_rgba(texture, None)
        .expect("straight readback");
    assert_eq!(Target::pixel(&straight, 2, 1, 1), [255, 0, 0, 128]);
    let no_copy_src = device
        .create_texture(
            json!({ "size": [2, 2], "format": "rgba8unorm", "usage": 0x06 }).to_string(),
        )
        .expect("a sampled texture");
    let error = device
        .readback_texture_rgba(no_copy_src, None)
        .expect_err("readback needs COPY_SRC");
    assert!(error.contains("COPY_SRC"), "{error}");
}

#[test]
fn readback_refuses_a_texture_that_is_not_8_bit_rgba_or_bgra() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    let float = device
        .create_texture(json!({ "size": [2, 2], "format": "r32float", "usage": 0x01 }).to_string())
        .expect("a float texture");
    let error = device
        .readback_texture_rgba(float, None)
        .expect_err("r32float cannot be read back as RGBA8");
    assert!(error.contains("r32float"), "{error}");
}

// --- Binary command stream (version 1) ---------------------------------------------------------

/// A little-endian writer for the v1 binary command stream of
/// `src/gpu/command-stream.ts` (`commands_binary.rs` decodes it). It starts
/// with the version byte.
struct BinStream(Vec<u8>);

impl BinStream {
    fn new() -> Self {
        Self(vec![1])
    }

    fn u8(&mut self, value: u8) -> &mut Self {
        self.0.push(value);
        self
    }

    fn u16(&mut self, value: u16) -> &mut Self {
        self.0.extend_from_slice(&value.to_le_bytes());
        self
    }

    fn u32(&mut self, value: u32) -> &mut Self {
        self.0.extend_from_slice(&value.to_le_bytes());
        self
    }

    fn i32(&mut self, value: i32) -> &mut Self {
        self.0.extend_from_slice(&value.to_le_bytes());
        self
    }

    fn f32(&mut self, value: f32) -> &mut Self {
        self.0.extend_from_slice(&value.to_le_bytes());
        self
    }

    fn f64(&mut self, value: f64) -> &mut Self {
        self.0.extend_from_slice(&value.to_le_bytes());
        self
    }

    fn finish(self) -> Vec<u8> {
        self.0
    }
}

fn bin_color_attachment(
    stream: &mut BinStream,
    view_id: u32,
    resolve_target_id: u32,
    depth_slice: Option<u32>,
    load: u8,
    store: u8,
    clear: [f64; 4],
) {
    stream.u8(1).u32(view_id).u32(resolve_target_id);
    match depth_slice {
        None => {
            stream.u8(0);
        }
        Some(slice) => {
            stream.u8(1).u32(slice);
        }
    }
    stream.u8(load).u8(store);
    if load == 0 || load == 2 {
        for channel in clear {
            stream.f64(channel);
        }
    }
}

fn bin_begin_color_pass(stream: &mut BinStream, view_id: u32, clear: [f64; 4]) {
    stream.u8(0x01).u8(0).u8(1);
    bin_color_attachment(stream, view_id, 0, None, 0, 0, clear);
}

fn bin_set_bind_group(stream: &mut BinStream, index: u32, bind_group: u32, offsets: &[u32]) {
    stream
        .u8(0x11)
        .u32(index)
        .u32(bind_group)
        .u16(offsets.len() as u16);
    for &offset in offsets {
        stream.u32(offset);
    }
}

fn bin_set_vertex_buffer(
    stream: &mut BinStream,
    slot: u32,
    buffer: u32,
    offset: u64,
    size: Option<u64>,
) {
    stream.u8(0x12).u32(slot).u32(buffer).f64(offset as f64);
    match size {
        None => {
            stream.u8(0);
        }
        Some(size) => {
            stream.u8(1).f64(size as f64);
        }
    }
}

fn bin_set_index_buffer(
    stream: &mut BinStream,
    buffer: u32,
    format: u8,
    offset: u64,
    size: Option<u64>,
) {
    stream.u8(0x13).u32(buffer).u8(format).f64(offset as f64);
    match size {
        None => {
            stream.u8(0);
        }
        Some(size) => {
            stream.u8(1).f64(size as f64);
        }
    }
}

fn bin_copy_texture(
    stream: &mut BinStream,
    texture: u32,
    mip_level: u32,
    origin: [u32; 3],
    aspect: u8,
) {
    stream
        .u32(texture)
        .u32(mip_level)
        .u32(origin[0])
        .u32(origin[1])
        .u32(origin[2])
        .u8(aspect);
}

fn bin_copy_extent(stream: &mut BinStream, width: u32, height: u32, depth_or_array_layers: u32) {
    stream.u32(width).u32(height).u32(depth_or_array_layers);
}

/// A buffer's bytes, copied into a staging buffer and mapped.
fn read_buffer_bytes(gpu: &Gpu, device: &WgpuDevice, buffer_id: u32, size: u64) -> Vec<u8> {
    let raw = device.buffer(buffer_id).expect("a known buffer").clone();
    let staging = device.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("test buffer readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test buffer readback"),
        });
    encoder.copy_buffer_to_buffer(&raw, 0, &staging, 0, size);
    gpu.queue.submit(Some(encoder.finish()));
    let (sent, received) = std::sync::mpsc::channel();
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sent.send(result);
        });
    device
        .device()
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the device is alive");
    received
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("mapped")
        .expect("the mapping");
    let bytes = staging.get_mapped_range(..).expect("mapped").to_vec();
    staging.unmap();
    bytes
}

#[test]
fn binary_encoder_matches_json_encoder_pixel_for_pixel() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    let quad = quad_resources(&mut device);
    let size = (64u32, 64u32);
    let clear = [0.2, 0.4, 0.6, 1.0];

    let make_target = |device: &mut WgpuDevice, label: &str| -> (u32, u32) {
        let texture = device
            .create_texture(
                json!({ "size": [size.0, size.1], "format": "rgba8unorm", "usage": 0x11, "label": label })
                    .to_string(),
            )
            .expect("a render target");
        let view = device
            .create_texture_view(texture, None)
            .expect("the target's view");
        (texture, view)
    };
    let (json_target, json_view) = make_target(&mut device, "json target");
    let (binary_target, binary_view) = make_target(&mut device, "binary target");

    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");

    let json_ops = json!([{
        "op": "beginRenderPass",
        "label": "the quad",
        "colorAttachments": [{
            "viewId": json_view,
            "loadOp": "clear",
            "storeOp": "store",
            "clearValue": [clear[0], clear[1], clear[2], clear[3]],
        }],
        "ops": [
            { "op": "setPipeline", "pipeline": quad.pipeline },
            { "op": "setBindGroup", "index": 0, "bindGroup": quad.bind_group },
            { "op": "setVertexBuffer", "slot": 0, "buffer": quad.vertex_buffer },
            { "op": "setVertexBuffer", "slot": 0, "buffer": quad.vertex_buffer, "offset": 0, "size": 64 },
            { "op": "setIndexBuffer", "buffer": quad.index_buffer, "format": "uint16", "offset": 0, "size": 12 },
            { "op": "setViewport", "x": 0.0, "y": 0.0, "width": size.0 as f32, "height": size.1 as f32 },
            { "op": "setScissorRect", "x": 0, "y": 0, "width": size.0, "height": size.1 },
            { "op": "setBlendConstant", "color": [0.25, 0.5, 0.75, 1.0] },
            { "op": "setStencilReference", "reference": 7 },
            { "op": "draw", "vertexCount": 4, "instanceCount": 1, "firstVertex": 0, "firstInstance": 0 },
            { "op": "drawIndexed", "indexCount": 6, "instanceCount": 1, "firstIndex": 0, "baseVertex": 0, "firstInstance": 0 },
        ],
    }])
    .to_string();
    let json_command = device
        .finish_command_encoder(json_ops)
        .expect("the JSON frame encodes");

    let mut stream = BinStream::new();
    bin_begin_color_pass(&mut stream, binary_view, clear);
    stream.u8(0x10).u32(quad.pipeline);
    bin_set_bind_group(&mut stream, 0, quad.bind_group, &[]);
    bin_set_vertex_buffer(&mut stream, 0, quad.vertex_buffer, 0, None);
    bin_set_vertex_buffer(&mut stream, 0, quad.vertex_buffer, 0, Some(64));
    bin_set_index_buffer(&mut stream, quad.index_buffer, 0, 0, Some(12));
    stream
        .u8(0x18) // setViewport
        .f32(0.0)
        .f32(0.0)
        .f32(size.0 as f32)
        .f32(size.1 as f32)
        .f32(0.0)
        .f32(1.0);
    stream.u8(0x19).u32(0).u32(0).u32(size.0).u32(size.1); // setScissorRect
    stream
        .u8(0x1A) // setBlendConstant
        .f64(0.25)
        .f64(0.5)
        .f64(0.75)
        .f64(1.0);
    stream.u8(0x1B).u32(7); // setStencilReference
    stream.u8(0x14).u32(4).u32(1).u32(0).u32(0); // draw
    stream
        .u8(0x15) // drawIndexed
        .u32(6)
        .u32(1)
        .u32(0)
        .i32(0)
        .u32(0);
    stream.u8(0xFF);
    let binary_command = device
        .finish_command_encoder_binary(stream.finish())
        .expect("the binary frame encodes");

    device
        .submit(vec![json_command, binary_command], false)
        .expect("both frames submit");
    assert_eq!(
        device.pop_error_scope().expect("the scope"),
        None,
        "both frames are valid"
    );

    let json_pixels = device
        .readback_texture_rgba(json_target, Some(false))
        .expect("JSON readback");
    let binary_pixels = device
        .readback_texture_rgba(binary_target, Some(false))
        .expect("binary readback");
    assert_eq!(json_pixels.len(), (size.0 * size.1 * 4) as usize);
    assert_eq!(binary_pixels, json_pixels, "identical pixels");

    let expected = [
        ([16, 16], [255, 0, 0, 255]),
        ([48, 16], [0, 255, 0, 255]),
        ([16, 48], [0, 0, 255, 255]),
        ([48, 48], clear_as_pixels(clear)),
    ];
    for ([x, y], color) in expected {
        assert_eq!(
            Target::pixel(&binary_pixels, size.0, x, y),
            color,
            "binary pixel ({x}, {y})"
        );
        assert_eq!(
            Target::pixel(&json_pixels, size.0, x, y),
            color,
            "JSON pixel ({x}, {y})"
        );
    }
}

#[test]
fn binary_depth_pass_clears_stores_and_samples_read_only_depth() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");
    let color = device
        .create_texture(
            json!({ "size": [8, 8], "format": "rgba8unorm", "usage": 0x11 }).to_string(),
        )
        .expect("a colour target");
    let depth = device
        .create_texture(
            json!({ "size": [8, 8], "format": "depth24plus", "usage": 0x14 }).to_string(),
        )
        .expect("a depth texture");
    let color_view = device
        .create_texture_view(color, None)
        .expect("colour view");
    let depth_view = device.create_texture_view(depth, None).expect("depth view");
    let depth_aspect = device
        .create_texture_view(depth, Some(json!({ "aspect": "depth-only" }).to_string()))
        .expect("depth-only view");

    let shader = device
        .create_shader_module(
            r#"
@group(0) @binding(0) var depthTex: texture_depth_2d;
struct Out { @builtin(position) pos: vec4<f32> };
@vertex fn vs(@builtin(vertex_index) index: u32) -> Out {
    var points = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var out: Out;
    out.pos = vec4<f32>(points[index], 0.0, 1.0);
    return out;
}
@fragment fn fs() -> @location(0) vec4<f32> {
    let d = textureLoad(depthTex, vec2<i32>(0, 0), 0);
    return vec4<f32>(d, d, d, 1.0);
}
"#
            .to_owned(),
            Some("depth read".to_owned()),
        )
        .expect("a shader");
    let layout = device
        .create_bind_group_layout(
            json!({
                "entries": [{
                    "binding": 0,
                    "visibility": 2,
                    "texture": { "sampleType": "depth", "viewDimension": "2d" },
                }],
            })
            .to_string(),
        )
        .expect("a layout");
    let pipeline_layout = device
        .create_pipeline_layout(json!({ "bindGroupLayouts": [layout] }).to_string())
        .expect("a pipeline layout");
    let bind_group = device
        .create_bind_group(
            json!({
                "layout": layout,
                "entries": [{ "binding": 0, "resource": { "textureView": depth_aspect } }],
            })
            .to_string(),
        )
        .expect("a bind group");
    let pipeline = device
        .create_render_pipeline(
            json!({
                "label": "depth read",
                "layout": pipeline_layout,
                "vertex": { "module": shader, "entryPoint": "vs", "buffers": [] },
                "fragment": {
                    "module": shader,
                    "entryPoint": "fs",
                    "targets": [{ "format": "rgba8unorm", "writeMask": 15 }],
                },
                "primitive": { "topology": "triangle-list" },
                "depthStencil": {
                    "format": "depth24plus",
                    "depthWriteEnabled": false,
                    "depthCompare": "always",
                },
            })
            .to_string(),
        )
        .expect("a pipeline");

    let mut stream = BinStream::new();
    // First pass: clear and store depth 0.5.
    stream.u8(0x01).u8(1).u8(1);
    bin_color_attachment(&mut stream, color_view, 0, None, 0, 0, [0.0, 0.0, 0.0, 1.0]);
    stream.u32(depth_view);
    stream.u8(0x01 | 0x04).u8(0); // depth load clear, depth store store
    stream.f32(0.5);
    stream.u8(0xFF);
    // Second pass: load the colour, sample the depth read-only.
    stream.u8(0x01).u8(1).u8(1);
    bin_color_attachment(&mut stream, color_view, 0, None, 1, 0, [0.0; 4]);
    stream.u32(depth_view);
    stream.u8(0x10).u8(0); // depthReadOnly
    stream.u8(0x10).u32(pipeline);
    bin_set_bind_group(&mut stream, 0, bind_group, &[]);
    stream.u8(0x14).u32(3).u32(1).u32(0).u32(0);
    stream.u8(0xFF);

    let command = device
        .finish_command_encoder_binary(stream.finish())
        .expect("the binary passes encode");
    device.submit(vec![command], false).expect("submitted");
    assert_eq!(
        device.pop_error_scope().expect("the scope"),
        None,
        "clear-store depth and a read-only depth pass are valid"
    );
    let pixels = device
        .readback_texture_rgba(color, Some(false))
        .expect("read back");
    let px = Target::pixel(&pixels, 8, 4, 4);
    assert_eq!(px[3], 255);
    assert_eq!(px[0], px[1]);
    assert_eq!(px[1], px[2]);
    assert!((120..=136).contains(&px[0]), "depth 0.5 read as {px:?}");
}

#[test]
fn binary_depth_stencil_flags_clear_and_read_only_stencil() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");
    let clear = [51.0 / 255.0, 102.0 / 255.0, 153.0 / 255.0, 1.0];
    let color = device
        .create_texture(
            json!({ "size": [4, 4], "format": "rgba8unorm", "usage": 0x11 }).to_string(),
        )
        .expect("a colour target");
    let depth = device
        .create_texture(
            json!({ "size": [4, 4], "format": "depth24plus-stencil8", "usage": 0x10 }).to_string(),
        )
        .expect("a depth-stencil texture");
    let color_view = device
        .create_texture_view(color, None)
        .expect("colour view");
    let depth_view = device.create_texture_view(depth, None).expect("depth view");

    let mut stream = BinStream::new();
    // Clear both aspects and store them.
    stream.u8(0x01).u8(1).u8(1);
    bin_color_attachment(&mut stream, color_view, 0, None, 0, 0, clear);
    stream.u32(depth_view);
    stream.u8(0x01 | 0x04 | 0x20 | 0x80).u8(0);
    stream.f32(0.25);
    stream.u32(5);
    stream.u8(0xFF);
    // Load colour, read-only depth and stencil.
    stream.u8(0x01).u8(1).u8(1);
    bin_color_attachment(&mut stream, color_view, 0, None, 1, 0, [0.0; 4]);
    stream.u32(depth_view);
    stream.u8(0x10).u8(0x02);
    stream.u8(0xFF);

    let command = device
        .finish_command_encoder_binary(stream.finish())
        .expect("the passes encode");
    device.submit(vec![command], false).expect("submitted");
    assert_eq!(
        device.pop_error_scope().expect("the scope"),
        None,
        "clear/store and read-only depth-stencil flags are valid"
    );
    let pixels = device
        .readback_texture_rgba(color, Some(false))
        .expect("read back");
    assert_eq!(
        Target::pixel(&pixels, 4, 2, 2),
        clear_as_pixels(clear),
        "the second pass loaded the cleared colour"
    );
}

#[test]
fn binary_msaa_attachment_resolves_into_a_single_sample_texture() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");
    let clear = [51.0 / 255.0, 102.0 / 255.0, 153.0 / 255.0, 1.0];
    let msaa = device
        .create_texture(
            json!({ "size": [8, 8], "format": "rgba8unorm", "usage": 0x10, "sampleCount": 4 })
                .to_string(),
        )
        .expect("a 4x MSAA texture");
    let resolved = device
        .create_texture(
            json!({ "size": [8, 8], "format": "rgba8unorm", "usage": 0x11 }).to_string(),
        )
        .expect("a resolve target");
    let msaa_view = device.create_texture_view(msaa, None).expect("MSAA view");
    let resolved_view = device
        .create_texture_view(resolved, None)
        .expect("resolve view");

    let mut stream = BinStream::new();
    stream.u8(0x01).u8(0).u8(1);
    bin_color_attachment(&mut stream, msaa_view, resolved_view, None, 0, 0, clear);
    stream.u8(0xFF);
    let command = device
        .finish_command_encoder_binary(stream.finish())
        .expect("the MSAA pass encodes");
    device.submit(vec![command], false).expect("submitted");
    assert_eq!(
        device.pop_error_scope().expect("the scope"),
        None,
        "no validation error resolving a 4x attachment"
    );
    let pixels = device
        .readback_texture_rgba(resolved, Some(false))
        .expect("read back");
    let expected = clear_as_pixels(clear);
    for y in 0..8 {
        for x in 0..8 {
            assert_eq!(
                Target::pixel(&pixels, 8, x, y),
                expected,
                "resolved pixel ({x}, {y})"
            );
        }
    }
}

#[test]
fn binary_render_pass_targets_a_3d_texture_depth_slice() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");
    let volume = device
        .create_texture(
            json!({
                "size": { "width": 4, "height": 4, "depthOrArrayLayers": 4 },
                "dimension": "3d",
                "format": "rgba8unorm",
                "usage": 0x13,
                "label": "volume",
            })
            .to_string(),
        )
        .expect("a 3d texture");
    let view = device
        .create_texture_view(volume, Some(json!({ "dimension": "3d" }).to_string()))
        .expect("a 3d view");
    let mut data = Vec::new();
    for colour in [
        [255u8, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ] {
        for _ in 0..16 {
            data.extend_from_slice(&colour);
        }
    }
    device
        .write_texture(
            json!({ "texture": volume, "origin": [0, 0, 0] }).to_string(),
            data,
            json!({ "bytesPerRow": 16, "rowsPerImage": 4 }).to_string(),
            json!({ "width": 4, "height": 4, "depthOrArrayLayers": 4 }).to_string(),
        )
        .expect("the volume uploads");
    let probe = device
        .create_texture(
            json!({ "size": [4, 4], "format": "rgba8unorm", "usage": 0x03 }).to_string(),
        )
        .expect("a probe texture");
    let probe_two = device
        .create_texture(
            json!({ "size": [4, 4], "format": "rgba8unorm", "usage": 0x03 }).to_string(),
        )
        .expect("another probe texture");

    let mut stream = BinStream::new();
    stream.u8(0x01).u8(0).u8(1);
    bin_color_attachment(&mut stream, view, 0, Some(3), 0, 0, [1.0, 0.25, 0.0, 1.0]);
    stream.u8(0xFF);
    stream.u8(0x06);
    bin_copy_texture(&mut stream, volume, 0, [0, 0, 3], 0);
    bin_copy_texture(&mut stream, probe, 0, [0, 0, 0], 0);
    bin_copy_extent(&mut stream, 4, 4, 1);
    stream.u8(0x06);
    bin_copy_texture(&mut stream, volume, 0, [0, 0, 2], 0);
    bin_copy_texture(&mut stream, probe_two, 0, [0, 0, 0], 0);
    bin_copy_extent(&mut stream, 4, 4, 1);
    let command = device
        .finish_command_encoder_binary(stream.finish())
        .expect("the slice pass and copies encode");
    device.submit(vec![command], false).expect("submitted");
    let rendered = device
        .readback_texture_rgba(probe, Some(false))
        .expect("read slice 3");
    assert_eq!(
        Target::pixel(&rendered, 4, 2, 2),
        [255, 64, 0, 255],
        "slice 3 rendered through its depthSlice"
    );
    let untouched = device
        .readback_texture_rgba(probe_two, Some(false))
        .expect("read slice 2");
    assert_eq!(
        Target::pixel(&untouched, 4, 1, 1),
        [0, 0, 255, 255],
        "slice 2 was untouched"
    );
    assert_eq!(
        device.pop_error_scope().expect("the scope"),
        None,
        "no validation error for the binary depth-slice pass"
    );
}

#[test]
fn binary_render_bundle_draws_into_a_binary_command_pass() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    let quad = quad_resources(&mut device);
    let target = device
        .create_texture(
            json!({ "size": [64, 64], "format": "rgba8unorm", "usage": 0x11 }).to_string(),
        )
        .expect("a target");
    let view = device
        .create_texture_view(target, None)
        .expect("the target's view");
    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");

    let descriptor = r#"{"colorFormats":["rgba8unorm"],"sampleCount":1,"depthReadOnly":false,"stencilReadOnly":false}"#;
    let mut bundle = BinStream::new();
    bundle.u8(0x10).u32(quad.pipeline);
    bin_set_bind_group(&mut bundle, 0, quad.bind_group, &[]);
    bin_set_vertex_buffer(&mut bundle, 0, quad.vertex_buffer, 0, None);
    bin_set_index_buffer(&mut bundle, quad.index_buffer, 0, 0, None);
    bundle.u8(0x14).u32(4).u32(1).u32(0).u32(0);
    bundle.u8(0x15).u32(6).u32(1).u32(0).i32(0).u32(0);
    bundle.u8(0xFF);
    let bundle = device
        .finish_render_bundle_binary(descriptor.to_owned(), bundle.finish())
        .expect("the binary render bundle");

    let clear = [0.2, 0.4, 0.6, 1.0];
    let mut stream = BinStream::new();
    bin_begin_color_pass(&mut stream, view, clear);
    stream
        .u8(0x18) // setViewport
        .f32(0.0)
        .f32(0.0)
        .f32(64.0)
        .f32(64.0)
        .f32(0.0)
        .f32(1.0);
    stream.u8(0x19).u32(0).u32(0).u32(64).u32(64);
    stream.u8(0x1C).u32(1).u32(bundle);
    stream.u8(0xFF);
    let command = device
        .finish_command_encoder_binary(stream.finish())
        .expect("the command stream encodes");
    device.submit(vec![command], false).expect("submitted");
    assert_eq!(
        device.pop_error_scope().expect("the scope"),
        None,
        "the binary bundle execution is valid"
    );
    let pixels = device
        .readback_texture_rgba(target, Some(false))
        .expect("read back");
    assert_eq!(
        Target::pixel(&pixels, 64, 16, 16),
        [255, 0, 0, 255],
        "top left"
    );
    assert_eq!(
        Target::pixel(&pixels, 64, 48, 16),
        [0, 255, 0, 255],
        "top right"
    );
    assert_eq!(
        Target::pixel(&pixels, 64, 16, 48),
        [0, 0, 255, 255],
        "bottom left"
    );
    assert_eq!(
        Target::pixel(&pixels, 64, 48, 48),
        clear_as_pixels(clear),
        "the clear, under no alpha"
    );
}

#[test]
fn binary_compute_pass_dispatches_directly_and_indirectly() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");
    let module = device
        .create_shader_module(
            r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let i = x + y * 64u;
    out[i] = x | (y << 8u) | ((x + y) << 16u) | (0xFFu << 24u);
}
"#
            .to_owned(),
            Some("binary compute".to_owned()),
        )
        .expect("a shader");
    let layout = device
        .create_bind_group_layout(
            json!({
                "label": "compute out",
                "entries": [{ "binding": 0, "visibility": 4, "buffer": { "type": "storage" } }],
            })
            .to_string(),
        )
        .expect("a layout");
    let pipeline_layout = device
        .create_pipeline_layout(json!({ "bindGroupLayouts": [layout] }).to_string())
        .expect("a pipeline layout");
    let pipeline = device
        .create_compute_pipeline(
            json!({
                "label": "binary compute",
                "layout": { "pipelineLayoutId": pipeline_layout },
                "compute": { "module": module, "entryPoint": "main", "constants": {} },
            })
            .to_string(),
        )
        .expect("a compute pipeline");
    let buffer_a = device
        .create_buffer(1024, 0x84, false, Some("compute a".to_owned()))
        .expect("a storage buffer");
    let buffer_b = device
        .create_buffer(1024, 0x84, false, Some("compute b".to_owned()))
        .expect("another storage buffer");
    let bind_a = device
        .create_bind_group(
            json!({
                "layout": layout,
                "entries": [{ "binding": 0, "resource": { "buffer": buffer_a } }],
            })
            .to_string(),
        )
        .expect("a bind group");
    let bind_b = device
        .create_bind_group(
            json!({
                "layout": layout,
                "entries": [{ "binding": 0, "resource": { "buffer": buffer_b } }],
            })
            .to_string(),
        )
        .expect("another bind group");
    let indirect = device
        .create_buffer(12, 0x108, false, Some("indirect dispatch".to_owned()))
        .expect("an indirect buffer");
    device
        .write_buffer(
            indirect,
            0,
            [4u32, 4, 1]
                .into_iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        )
        .expect("the workgroups are written");
    let texture_a = device
        .create_texture(
            json!({ "size": [4, 4], "format": "rgba8unorm", "usage": 0x03 }).to_string(),
        )
        .expect("a texture");
    let texture_b = device
        .create_texture(
            json!({ "size": [4, 4], "format": "rgba8unorm", "usage": 0x03 }).to_string(),
        )
        .expect("another texture");

    let mut stream = BinStream::new();
    // Direct dispatch.
    stream.u8(0x02);
    stream.u8(0x20).u32(pipeline);
    stream.u8(0x21).u32(0).u32(bind_a).u16(0);
    stream.u8(0x22).u32(4).u32(4).u32(1);
    stream.u8(0xFF);
    // Indirect dispatch.
    stream.u8(0x02);
    stream.u8(0x20).u32(pipeline);
    stream.u8(0x21).u32(0).u32(bind_b).u16(0);
    stream.u8(0x23).u32(indirect).f64(0.0);
    stream.u8(0xFF);
    // Copy each result buffer into its texture.
    for (buffer, texture) in [(buffer_a, texture_a), (buffer_b, texture_b)] {
        stream
            .u8(0x04)
            .u32(buffer)
            .f64(0.0)
            .u8(1)
            .u32(256)
            .u8(1)
            .u32(4);
        bin_copy_texture(&mut stream, texture, 0, [0, 0, 0], 0);
        bin_copy_extent(&mut stream, 4, 4, 1);
    }
    let command = device
        .finish_command_encoder_binary(stream.finish())
        .expect("the compute commands encode");
    device.submit(vec![command], false).expect("submitted");
    assert_eq!(
        device.pop_error_scope().expect("the scope"),
        None,
        "direct and indirect compute dispatches are valid"
    );

    for (label, texture) in [("direct", texture_a), ("indirect", texture_b)] {
        let pixels = device
            .readback_texture_rgba(texture, Some(false))
            .expect("read back");
        for y in 0..4u32 {
            for x in 0..4u32 {
                assert_eq!(
                    Target::pixel(&pixels, 4, x, y),
                    [x as u8, y as u8, (x + y) as u8, 255],
                    "{label} pixel ({x}, {y})"
                );
            }
        }
    }
}

#[test]
fn binary_copy_buffer_to_buffer_and_clear_buffer_work() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");
    let source = device
        .create_buffer(128, 0x0C, false, Some("copy source".to_owned()))
        .expect("a source buffer");
    let destination = device
        .create_buffer(64, 0x0C, false, Some("copy destination".to_owned()))
        .expect("a destination buffer");
    let clear_target = device
        .create_buffer(64, 0x0C, false, Some("clear target".to_owned()))
        .expect("a clear buffer");
    let pattern: Vec<u8> = (0..128u32).map(|i| (i * 7 + 3) as u8).collect();
    device
        .write_buffer(source, 0, pattern.clone())
        .expect("the source is written");
    device
        .write_buffer(destination, 0, vec![0xFF; 64])
        .expect("the destination is filled");
    device
        .write_buffer(clear_target, 0, vec![0xAA; 64])
        .expect("the clear target is filled");

    let mut stream = BinStream::new();
    stream
        .u8(0x03) // copyBufferToBuffer
        .u32(source)
        .f64(16.0)
        .u32(destination)
        .f64(8.0)
        .f64(24.0);
    stream
        .u8(0x07) // clearBuffer: explicit size
        .u32(clear_target)
        .f64(4.0)
        .f64(8.0);
    stream
        .u8(0x07) // clearBuffer: negative size = the rest
        .u32(clear_target)
        .f64(20.0)
        .f64(-1.0);
    let command = device
        .finish_command_encoder_binary(stream.finish())
        .expect("the copies encode");
    device.submit(vec![command], false).expect("submitted");
    assert_eq!(
        device.pop_error_scope().expect("the scope"),
        None,
        "copyBufferToBuffer and clearBuffer are valid"
    );

    let copied = read_buffer_bytes(&gpu, &device, destination, 64);
    assert!(copied[..8].iter().all(|&b| b == 0xFF));
    assert_eq!(copied[8..32], pattern[16..40]);
    assert!(copied[32..].iter().all(|&b| b == 0xFF));

    let cleared = read_buffer_bytes(&gpu, &device, clear_target, 64);
    assert!(cleared[..4].iter().all(|&b| b == 0xAA));
    assert!(cleared[4..12].iter().all(|&b| b == 0));
    assert!(cleared[12..20].iter().all(|&b| b == 0xAA));
    assert!(cleared[20..].iter().all(|&b| b == 0));
}

#[test]
fn binary_texture_copy_ops_produce_expected_pixels() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");
    let make_texture = |device: &mut WgpuDevice, label: &str| -> u32 {
        device
            .create_texture(
                json!({ "size": [4, 4], "format": "rgba8unorm", "usage": 0x03, "label": label })
                    .to_string(),
            )
            .expect("a texture")
    };
    let source_tex = make_texture(&mut device, "texture copy source");
    let buffer_target_tex = make_texture(&mut device, "buffer to texture target");
    let texture_copy_target = make_texture(&mut device, "texture to texture target");
    let mut source_pixels = Vec::with_capacity(64);
    for y in 0..4u32 {
        for x in 0..4u32 {
            source_pixels.extend_from_slice(&[x as u8 * 50, y as u8 * 50, 77, 255]);
        }
    }
    device
        .write_texture(
            json!({ "texture": source_tex }).to_string(),
            source_pixels.clone(),
            "{}".to_owned(),
            json!([4, 4]).to_string(),
        )
        .expect("the source texture is written");
    device
        .write_texture(
            json!({ "texture": texture_copy_target }).to_string(),
            vec![0; 64],
            "{}".to_owned(),
            json!([4, 4]).to_string(),
        )
        .expect("the target texture is zeroed");

    let rows_buffer = device
        .create_buffer(1024, 0x0C, false, Some("row source".to_owned()))
        .expect("a buffer of rows");
    let mut rows_pixels = vec![0u8; 1024];
    for y in 0..4u32 {
        for x in 0..4u32 {
            let at = (y * 256 + x * 4) as usize;
            rows_pixels[at..at + 4].copy_from_slice(&[x as u8 * 10, y as u8 * 10 + 1, 200, 255]);
        }
    }
    device
        .write_buffer(rows_buffer, 0, rows_pixels.clone())
        .expect("the row buffer is written");
    let texture_to_buffer_target = device
        .create_buffer(1024, 0x0C, false, Some("texture readback".to_owned()))
        .expect("a destination buffer");
    device
        .write_buffer(texture_to_buffer_target, 0, vec![0; 1024])
        .expect("the destination buffer is zeroed");

    let mut stream = BinStream::new();
    // copyBufferToTexture with bytesPerRow and rowsPerImage present.
    stream
        .u8(0x04)
        .u32(rows_buffer)
        .f64(0.0)
        .u8(1)
        .u32(256)
        .u8(1)
        .u32(4);
    bin_copy_texture(&mut stream, buffer_target_tex, 0, [0, 0, 0], 0);
    bin_copy_extent(&mut stream, 4, 4, 1);
    // copyTextureToBuffer with a non-zero destination offset.
    stream.u8(0x05);
    bin_copy_texture(&mut stream, source_tex, 0, [0, 0, 0], 0);
    stream
        .u32(texture_to_buffer_target)
        .f64(32.0)
        .u8(1)
        .u32(256)
        .u8(1)
        .u32(4);
    bin_copy_extent(&mut stream, 4, 4, 1);
    // copyTextureToTexture with non-zero source and destination origins.
    stream.u8(0x06);
    bin_copy_texture(&mut stream, source_tex, 0, [1, 2, 0], 0);
    bin_copy_texture(&mut stream, texture_copy_target, 0, [0, 1, 0], 0);
    bin_copy_extent(&mut stream, 2, 1, 1);
    let command = device
        .finish_command_encoder_binary(stream.finish())
        .expect("the copy commands encode");
    device.submit(vec![command], false).expect("submitted");
    assert_eq!(
        device.pop_error_scope().expect("the scope"),
        None,
        "all four texture copy forms are valid"
    );

    let pixels = device
        .readback_texture_rgba(buffer_target_tex, Some(false))
        .expect("read the buffer-to-texture result");
    for y in 0..4u32 {
        for x in 0..4u32 {
            assert_eq!(
                Target::pixel(&pixels, 4, x, y),
                [x as u8 * 10, y as u8 * 10 + 1, 200, 255],
                "copyBufferToTexture pixel ({x}, {y})"
            );
        }
    }

    let copied_bytes = read_buffer_bytes(&gpu, &device, texture_to_buffer_target, 1024);
    assert!(copied_bytes[..32].iter().all(|&b| b == 0));
    for y in 0..4u32 {
        for x in 0..4u32 {
            let at = (32 + y * 256 + x * 4) as usize;
            let expected_at = ((y * 4 + x) * 4) as usize;
            assert_eq!(
                copied_bytes[at..at + 4],
                source_pixels[expected_at..expected_at + 4],
                "copyTextureToBuffer pixel ({x}, {y})"
            );
        }
    }

    let copied_texture = device
        .readback_texture_rgba(texture_copy_target, Some(false))
        .expect("read the texture-to-texture result");
    assert_eq!(
        Target::pixel(&copied_texture, 4, 0, 1),
        [50, 100, 77, 255],
        "copyTextureToTexture first copied texel"
    );
    assert_eq!(
        Target::pixel(&copied_texture, 4, 1, 1),
        [100, 100, 77, 255],
        "copyTextureToTexture second copied texel"
    );
    assert_eq!(
        Target::pixel(&copied_texture, 4, 2, 1),
        [0, 0, 0, 0],
        "beside the copied region"
    );
    assert_eq!(
        Target::pixel(&copied_texture, 4, 0, 0),
        [0, 0, 0, 0],
        "above the copied region"
    );
}

#[test]
fn binary_copy_buffer_to_texture_distinguishes_bytes_per_row_zero_from_absent() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    let texture = device
        .create_texture(
            json!({ "size": [2, 1], "format": "rgba8unorm", "usage": 0x03 }).to_string(),
        )
        .expect("a texture");
    let zero_texture = device
        .create_texture(
            json!({ "size": [2, 1], "format": "rgba8unorm", "usage": 0x03 }).to_string(),
        )
        .expect("another texture");
    let buffer = device
        .create_buffer(16, 0x0C, false, Some("bytes per row source".to_owned()))
        .expect("a buffer");
    let data: Vec<u8> = (1..=16).collect();
    device
        .write_buffer(buffer, 0, data)
        .expect("the buffer is written");

    let mut absent = BinStream::new();
    absent.u8(0x04).u32(buffer).f64(0.0).u8(0).u8(0);
    bin_copy_texture(&mut absent, texture, 0, [0, 0, 0], 0);
    bin_copy_extent(&mut absent, 2, 1, 1);
    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");
    let command = device
        .finish_command_encoder_binary(absent.finish())
        .expect("the absent layout encodes");
    device.submit(vec![command], false).expect("submitted");
    assert_eq!(
        device.pop_error_scope().expect("the scope"),
        None,
        "an omitted bytesPerRow is valid for a single row"
    );
    let pixels = device
        .readback_texture_rgba(texture, Some(false))
        .expect("read back");
    assert_eq!(Target::pixel(&pixels, 2, 0, 0), [1, 2, 3, 4]);
    assert_eq!(Target::pixel(&pixels, 2, 1, 0), [5, 6, 7, 8]);

    let mut zero = BinStream::new();
    zero.u8(0x04).u32(buffer).f64(0.0).u8(1).u32(0).u8(0);
    bin_copy_texture(&mut zero, zero_texture, 0, [0, 0, 0], 0);
    bin_copy_extent(&mut zero, 2, 1, 1);
    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");
    let encoded = device.finish_command_encoder_binary(zero.finish());
    let captured = match encoded {
        Ok(command) => {
            let submitted = device.submit(vec![command], false);
            let scope = device.pop_error_scope().expect("the scope");
            assert!(
                submitted.is_ok(),
                "a validation error belongs to the scope, not submit: {submitted:?}"
            );
            scope
        }
        Err(error) => {
            let scope = device.pop_error_scope().expect("the scope");
            panic!(
                "bytesPerRow Some(0) was rejected by the binary encoder before wgpu: {error}; scope={scope:?}"
            );
        }
    };
    let captured = captured.expect("bytesPerRow Some(0) is a validation error");
    assert!(!captured.is_empty());
}

#[test]
fn binary_stream_rejects_malformed_input_without_panicking() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    let target = device
        .create_texture(
            json!({ "size": [4, 4], "format": "rgba8unorm", "usage": 0x11 }).to_string(),
        )
        .expect("a target texture");
    let view = device
        .create_texture_view(target, None)
        .expect("the target's view");
    let buffer = device
        .create_buffer(16, 0x0C, false, None)
        .expect("a buffer");
    let texture = device
        .create_texture(
            json!({ "size": [4, 4], "format": "rgba8unorm", "usage": 0x03 }).to_string(),
        )
        .expect("a texture");

    let mut cases: Vec<(Vec<u8>, &str)> = vec![
        (vec![], "empty binary command stream"),
        (vec![2], "unsupported binary command stream version 2"),
        (vec![1, 0x99], "unknown command encoder opcode 0x99"),
        (vec![1, 0x01], "truncated binary stream"),
        (vec![1, 0x01, 0], "truncated binary stream"),
        (vec![1, 0x01, 0, 1, 1, 0, 0], "truncated binary stream"),
        (vec![1, 0x01, 0x02], "invalid flags"),
        (vec![1, 0x01, 0, 1, 2], "invalid present byte 2"),
        (vec![1, 0x01, 1, 0], "truncated binary stream"),
        (vec![1, 0x02], "truncated binary stream"),
        (vec![1, 0x02, 0x99], "unknown compute pass opcode 0x99"),
        (vec![1, 0x03, 1, 0], "truncated binary stream"),
        (vec![1, 0x07, 0, 0, 0, 0], "truncated binary stream"),
    ];

    // Copy buffer to buffer missing its offsets/size.
    let mut truncated_copy = BinStream::new();
    truncated_copy.u8(0x03).u32(buffer);
    cases.push((truncated_copy.finish(), "truncated binary stream"));

    let mut bad_depth_slice = BinStream::new();
    bad_depth_slice
        .u8(0x01)
        .u8(0)
        .u8(1)
        .u8(1)
        .u32(view)
        .u32(0)
        .u8(2);
    cases.push((
        bad_depth_slice.finish(),
        "invalid depthSlice presence byte 2",
    ));

    // Begin render pass with a valid color attachment but no END_PASS.
    let mut missing_end = BinStream::new();
    bin_begin_color_pass(&mut missing_end, view, [0.0; 4]);
    cases.push((missing_end.finish(), "truncated binary stream"));

    // Unknown render pass opcode.
    let mut unknown_pass_op = BinStream::new();
    bin_begin_color_pass(&mut unknown_pass_op, view, [0.0; 4]);
    unknown_pass_op.u8(0x99);
    cases.push((unknown_pass_op.finish(), "unknown render pass opcode 0x99"));

    // Truncated setPipeline inside a render pass.
    let mut truncated_op = BinStream::new();
    bin_begin_color_pass(&mut truncated_op, view, [0.0; 4]);
    truncated_op.u8(0x10).u8(0).u8(0);
    cases.push((truncated_op.finish(), "truncated binary stream"));

    // Invalid loadOp byte.
    let mut bad_load = BinStream::new();
    bad_load.u8(0x01).u8(0).u8(1);
    bad_load.u8(1).u32(view).u32(0).u8(0).u8(4).u8(0);
    cases.push((bad_load.finish(), "invalid load op byte 4"));

    // Invalid storeOp byte.
    let mut bad_store = BinStream::new();
    bad_store.u8(0x01).u8(0).u8(1);
    bad_store.u8(1).u32(view).u32(0).u8(0).u8(0).u8(3);
    cases.push((bad_store.finish(), "invalid store op byte 3"));

    // Invalid depth/stencil flags.
    let mut bad_ds_flags2 = BinStream::new();
    bad_ds_flags2.u8(0x01).u8(1).u8(0).u32(view).u8(0).u8(4);
    cases.push((bad_ds_flags2.finish(), "invalid flags2 0x04"));
    let mut inconsistent_depth = BinStream::new();
    inconsistent_depth
        .u8(0x01)
        .u8(1)
        .u8(0)
        .u32(view)
        .u8(0b0000_0010)
        .u8(0);
    cases.push((inconsistent_depth.finish(), "inconsistent depth load flags"));

    // Invalid index format byte.
    let mut bad_index_format = BinStream::new();
    bin_begin_color_pass(&mut bad_index_format, view, [0.0; 4]);
    bad_index_format.u8(0x13).u32(buffer).u8(2);
    cases.push((bad_index_format.finish(), "invalid index format byte 2"));

    // Truncated dynamic offsets list.
    let mut short_offsets = BinStream::new();
    bin_begin_color_pass(&mut short_offsets, view, [0.0; 4]);
    short_offsets.u8(0x11).u32(0).u32(1).u16(2).u32(0);
    cases.push((short_offsets.finish(), "truncated binary stream"));

    // Truncated executeBundles list.
    let mut short_bundles = BinStream::new();
    bin_begin_color_pass(&mut short_bundles, view, [0.0; 4]);
    short_bundles.u8(0x1C).u32(2).u32(1);
    cases.push((short_bundles.finish(), "truncated binary stream"));

    // Invalid texture aspect byte in copyTextureToTexture.
    let mut bad_aspect = BinStream::new();
    bad_aspect
        .u8(0x06)
        .u32(texture)
        .u32(0)
        .u32(0)
        .u32(0)
        .u32(0)
        .u8(3);
    cases.push((bad_aspect.finish(), "invalid texture aspect byte 3"));

    // Invalid f64 offset / size values.
    let mut nan_source_offset = BinStream::new();
    nan_source_offset
        .u8(0x03)
        .u32(buffer)
        .f64(f64::NAN)
        .u32(buffer)
        .f64(0.0)
        .f64(4.0);
    cases.push((
        nan_source_offset.finish(),
        "expected a non-negative whole number",
    ));
    let mut negative_source_offset = BinStream::new();
    negative_source_offset
        .u8(0x03)
        .u32(buffer)
        .f64(-4.0)
        .u32(buffer)
        .f64(0.0)
        .f64(4.0);
    cases.push((
        negative_source_offset.finish(),
        "expected a non-negative whole number",
    ));
    let mut nan_clear_offset = BinStream::new();
    nan_clear_offset
        .u8(0x07)
        .u32(buffer)
        .f64(f64::NAN)
        .f64(-1.0);
    cases.push((
        nan_clear_offset.finish(),
        "expected a non-negative whole number",
    ));
    let mut nan_clear_size = BinStream::new();
    nan_clear_size.u8(0x07).u32(buffer).f64(0.0).f64(f64::NAN);
    cases.push((
        nan_clear_size.finish(),
        "expected a non-negative whole number",
    ));

    // Zero copy extent is rejected by the shared copy helper.
    let mut zero_extent = BinStream::new();
    zero_extent.u8(0x06);
    bin_copy_texture(&mut zero_extent, texture, 0, [0, 0, 0], 0);
    bin_copy_texture(&mut zero_extent, texture, 0, [0, 0, 0], 0);
    bin_copy_extent(&mut zero_extent, 0, 4, 1);
    cases.push((zero_extent.finish(), "at least 1 in every dimension"));

    for (bytes, expected) in cases {
        let error = device
            .finish_command_encoder_binary(bytes)
            .expect_err("the malformed stream must be refused");
        assert!(
            error.contains(expected),
            "expected `{expected}`, got `{error}`"
        );
    }

    let descriptor = r#"{"colorFormats":["rgba8unorm"],"sampleCount":1}"#;
    for (bytes, expected) in [
        (vec![], "empty binary command stream"),
        (vec![2], "unsupported binary command stream version 2"),
        (vec![1], "truncated binary stream"),
        (vec![1, 0x99], "unknown render pass opcode 0x99"),
        (vec![1, 0xFF, 0x00], "trailing bytes after END_PASS"),
    ] {
        let error = device
            .finish_render_bundle_binary(descriptor.to_owned(), bytes)
            .expect_err("the malformed bundle must be refused");
        assert!(
            error.contains(expected),
            "expected `{expected}`, got `{error}`"
        );
    }
}

#[test]
fn binary_multiple_set_bind_group_ops_bind_reused_dynamic_offsets() {
    let gpu = Gpu::new();
    let (_surface, _renderer, _woken, mut device) = surface_renderer_device(&gpu);
    device
        .push_error_scope("validation".to_owned())
        .expect("a scope");
    let module = device
        .create_shader_module(
            r#"
struct Out { @builtin(position) pos: vec4<f32> };
@vertex fn vs(@builtin(vertex_index) index: u32) -> Out {
    var points = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var out: Out;
    out.pos = vec4<f32>(points[index], 0.0, 1.0);
    return out;
}
struct Color { value: vec4<f32> };
@group(0) @binding(0) var<uniform> color_a: Color;
@group(0) @binding(1) var<uniform> color_b: Color;
@group(1) @binding(0) var<uniform> color_c: Color;
@fragment fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(color_a.value.rgb + color_b.value.rgb + color_c.value.rgb, 1.0);
}
"#
            .to_owned(),
            Some("dynamic colors".to_owned()),
        )
        .expect("a shader");
    let layout_a = device
        .create_bind_group_layout(
            json!({
                "label": "two dynamic colors",
                "entries": [
                    { "binding": 0, "visibility": 2, "buffer": { "type": "uniform", "hasDynamicOffset": true } },
                    { "binding": 1, "visibility": 2, "buffer": { "type": "uniform", "hasDynamicOffset": true } },
                ],
            })
            .to_string(),
        )
        .expect("a two-dynamic-offset layout");
    let layout_b = device
        .create_bind_group_layout(
            json!({
                "label": "one dynamic color",
                "entries": [
                    { "binding": 0, "visibility": 2, "buffer": { "type": "uniform", "hasDynamicOffset": true } },
                ],
            })
            .to_string(),
        )
        .expect("a one-dynamic-offset layout");
    let pipeline_layout = device
        .create_pipeline_layout(json!({ "bindGroupLayouts": [layout_a, layout_b] }).to_string())
        .expect("a pipeline layout");
    let pipeline = device
        .create_render_pipeline(
            json!({
                "label": "dynamic colors",
                "layout": pipeline_layout,
                "vertex": { "module": module, "entryPoint": "vs", "buffers": [] },
                "fragment": {
                    "module": module,
                    "entryPoint": "fs",
                    "targets": [{ "format": "rgba8unorm", "writeMask": 15 }],
                },
                "primitive": { "topology": "triangle-list", "cullMode": "none" },
            })
            .to_string(),
        )
        .expect("a pipeline");
    let buffer = device
        .create_buffer(1024, 0x48, false, Some("uniform colors".to_owned()))
        .expect("a uniform buffer");
    let slots = [
        ([1.0f32, 0.0, 0.0, 1.0], 0u32),
        ([0.0, 1.0, 0.0, 1.0], 256),
        ([0.0, 0.0, 1.0, 1.0], 512),
        ([0.0, 0.0, 0.0, 1.0], 768),
    ];
    for (color, offset) in slots {
        device
            .write_buffer(buffer, offset, bytes_of(&color))
            .expect("a uniform slot is written");
    }
    let bind_a = device
        .create_bind_group(
            json!({
                "layout": layout_a,
                "entries": [
                    { "binding": 0, "resource": { "buffer": buffer, "offset": 0, "size": 16 } },
                    { "binding": 1, "resource": { "buffer": buffer, "offset": 0, "size": 16 } },
                ],
            })
            .to_string(),
        )
        .expect("a bind group");
    let bind_b = device
        .create_bind_group(
            json!({
                "layout": layout_b,
                "entries": [
                    { "binding": 0, "resource": { "buffer": buffer, "offset": 0, "size": 16 } },
                ],
            })
            .to_string(),
        )
        .expect("another bind group");
    let target = device
        .create_texture(
            json!({ "size": [64, 32], "format": "rgba8unorm", "usage": 0x11 }).to_string(),
        )
        .expect("a target");
    let view = device
        .create_texture_view(target, None)
        .expect("the target's view");

    let mut stream = BinStream::new();
    bin_begin_color_pass(&mut stream, view, [0.0, 0.0, 0.0, 1.0]);
    stream
        .u8(0x18) // setViewport
        .f32(0.0)
        .f32(0.0)
        .f32(64.0)
        .f32(32.0)
        .f32(0.0)
        .f32(1.0);
    stream.u8(0x10).u32(pipeline);
    // Left half: group 0 has two dynamic offsets, group 1 has one.
    stream.u8(0x19).u32(0).u32(0).u32(32).u32(32);
    bin_set_bind_group(&mut stream, 0, bind_a, &[0, 256]);
    bin_set_bind_group(&mut stream, 1, bind_b, &[512]);
    stream.u8(0x14).u32(3).u32(1).u32(0).u32(0);
    // Right half: a new offset pair, reusing the decoder's scratch Vec.
    stream.u8(0x19).u32(32).u32(0).u32(32).u32(32);
    bin_set_bind_group(&mut stream, 0, bind_a, &[256, 512]);
    bin_set_bind_group(&mut stream, 1, bind_b, &[768]);
    stream.u8(0x14).u32(3).u32(1).u32(0).u32(0);
    stream.u8(0xFF);
    let command = device
        .finish_command_encoder_binary(stream.finish())
        .expect("the dynamic offset stream encodes");
    device.submit(vec![command], false).expect("submitted");
    assert_eq!(
        device.pop_error_scope().expect("the scope"),
        None,
        "multiple setBindGroup ops with different offset counts are valid"
    );
    let pixels = device
        .readback_texture_rgba(target, Some(false))
        .expect("read back");
    assert_eq!(
        Target::pixel(&pixels, 64, 16, 16),
        [255, 255, 255, 255],
        "left half sums the first offsets"
    );
    assert_eq!(
        Target::pixel(&pixels, 64, 48, 16),
        [0, 255, 255, 255],
        "right half sums the second offsets"
    );
}
