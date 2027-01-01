//! Images decoded in Rust for a PixiJS renderer (`NativeImageBitmap`).
//!
//! TS hands the encoded bytes of a PNG, JPEG or WebP to [`NativeImageBitmap`]
//! and gets an id back; the RGBA pixels stay in Rust, so a texture upload
//! copies them straight from memory without the data ever crossing JS. The
//! [`copy_rows_from`] cuts out a region of raw RGBA rows for that upload,
//! flipping rows and scaling alpha (kept, premultiplied or unpremultiplied)
//! as `copyExternalImageToTexture` promises, and orders the bytes for an
//! `rgba8unorm` or `bgra8unorm` destination.

use std::{
    borrow::Cow,
    io::Cursor,
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
};

use image::{
    ExtendedColorType, ImageEncoder, RgbaImage,
    codecs::png::{CompressionType, FilterType, PngEncoder},
};
use nsh_core::prelude::*;

/// The next image's id: one counter for every way of making one.
static NEXT_ID: AtomicU32 = AtomicU32::new(1);

/// An image decoded in Rust, held for a texture upload.
#[class]
pub struct NativeImageBitmap {
    id: u32,
    image: Option<Arc<RgbaImage>>,
}

#[class]
impl NativeImageBitmap {
    /// The image of encoded `bytes` (PNG, JPEG, WebP or SVG), decoded.
    /// SVGs are rasterized at their intrinsic size with `resvg` (`nsh-core`'s
    /// `svg` feature) and their premultiplied pixels turned back to straight
    /// RGBA, as every other decoded image here holds them.
    pub fn new(bytes: Vec<u8>) -> Result<Self, String> {
        let image = if nsh_core::svg::sniff(&bytes) {
            svg_image(&bytes)?
        } else {
            image::load_from_memory(&bytes)
                .map_err(|e| {
                    format!("the image is not a PNG, JPEG, WebP or SVG, or is broken: {e}")
                })?
                .into_rgba8()
        };
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        Ok(NativeImageBitmap {
            id,
            image: Some(Arc::new(image)),
        })
    }

    /// The image of encoded `bytes` (PNG, JPEG, WebP or SVG), decoded off
    /// the JS thread on native; resolves to the image `new` builds.
    pub async fn decode_async(bytes: Vec<u8>) -> Result<Self, String> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            match decode_pool::spawn(move || NativeImageBitmap::new(bytes)).await {
                Ok(decoded) => decoded,
                Err(panic) => Err(panic),
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            NativeImageBitmap::new(bytes)
        }
    }

    /// An image of raw RGBA `data`, `width` × `height`.
    pub fn from_rgba(width: u32, height: u32, data: Vec<u8>) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!("an image of {width} × {height} has no pixels"));
        }
        let expected = usize::try_from(width)
            .ok()
            .and_then(|width| {
                usize::try_from(height)
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| {
                format!("an image of {width} × {height} has more bytes of RGBA than fit memory")
            })?;
        if data.len() != expected {
            return Err(format!(
                "an image of {width} × {height} has {expected} bytes of RGBA, not {}",
                data.len()
            ));
        }
        let image = RgbaImage::from_raw(width, height, data)
            .ok_or_else(|| format!("the RGBA data of {width} × {height} is not an image"))?;
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        Ok(NativeImageBitmap {
            id,
            image: Some(Arc::new(image)),
        })
    }

    /// Its width in pixels; 0 once closed.
    #[getter]
    pub fn width(&self) -> u32 {
        self.image.as_ref().map_or(0, |image| image.width())
    }

    /// Its height in pixels; 0 once closed.
    #[getter]
    pub fn height(&self) -> u32 {
        self.image.as_ref().map_or(0, |image| image.height())
    }

    /// `ImageBitmap.close()`: drops the pixels now.
    pub fn close(&mut self) {
        self.image = None;
    }

    /// The pixels as a PNG file (RGBA8): what `VirtualCanvas.toDataURL` puts
    /// in its `data:` URL. Throws once closed.
    pub fn to_png(&self) -> Result<Vec<u8>, String> {
        let image = self.pixels()?;
        let mut bytes = Vec::new();
        PngEncoder::new_with_quality(
            &mut Cursor::new(&mut bytes),
            CompressionType::Fast,
            FilterType::Adaptive,
        )
        .write_image(
            image.as_raw(),
            image.width(),
            image.height(),
            ExtendedColorType::Rgba8,
        )
        .map_err(|e| format!("the image could not be encoded as PNG: {e}"))?;
        Ok(bytes)
    }
}

#[cfg(test)]
impl NativeImageBitmap {
    /// Its id.
    pub fn id(&self) -> u32 {
        self.id
    }

    /// Whether `close` was called.
    pub fn is_closed(&self) -> bool {
        self.image.is_none()
    }

    /// Its pixels, rows of RGBA from the top left; throws once closed.
    pub fn rgba(&self) -> Result<Vec<u8>, String> {
        self.pixels().map(|image| image.as_raw().clone())
    }
}

/// An SVG document rasterized at its intrinsic size (a point a pixel), in
/// straight RGBA: `resvg` draws premultiplied pixels, which are divided by
/// their alpha here, as `NativeImageBitmap` holds decoded images.
fn svg_image(bytes: &[u8]) -> Result<RgbaImage, String> {
    let raster = nsh_core::svg::rasterize_scaled(bytes, 1.0)
        .map_err(|e| format!("the SVG could not be rasterized: {e}"))?;
    if raster.width == 0 || raster.height == 0 {
        return Err("the SVG is empty".to_owned());
    }
    let mut rgba = Vec::with_capacity(raster.pixels.len());
    for px in raster.pixels.as_chunks::<4>().0 {
        let [r, g, b, a] = *px;
        rgba.extend_from_slice(&[
            unpremultiply(r, a),
            unpremultiply(g, a),
            unpremultiply(b, a),
            a,
        ]);
    }
    RgbaImage::from_raw(raster.width, raster.height, rgba)
        .ok_or_else(|| "the rasterized SVG has the wrong byte count".to_owned())
}

impl NativeImageBitmap {
    /// The decoded pixels; `Err` once closed.
    pub(crate) fn pixels(&self) -> Result<&RgbaImage, String> {
        self.image
            .as_deref()
            .ok_or_else(|| "the image is closed".to_owned())
    }
}

/// Decodes run on a small, lazily started pool of native threads so many
/// images in flight never block the JS thread or create a thread per image.
#[cfg(not(target_arch = "wasm32"))]
mod decode_pool {
    use std::{
        future::Future,
        pin::Pin,
        sync::{
            Arc, Mutex, OnceLock,
            mpsc::{self, Sender},
        },
        task::{Context, Poll, Waker},
        thread,
    };

    type Job = Box<dyn FnOnce() + Send + 'static>;

    /// Sends work to the pool; started once, when the first image decodes
    /// off-thread.
    static POOL: OnceLock<Sender<Job>> = OnceLock::new();

    fn pool() -> &'static Sender<Job> {
        POOL.get_or_init(|| {
            let (sender, receiver) = mpsc::channel::<Job>();
            let receiver = Arc::new(Mutex::new(receiver));
            let workers =
                thread::available_parallelism().map_or(2, |count| count.get().clamp(2, 4));
            for index in 0..workers {
                let receiver = Arc::clone(&receiver);
                let _ = thread::Builder::new()
                    .name(format!("nsh-pixijs-decode-{index}"))
                    .spawn(move || {
                        loop {
                            let job = {
                                let receiver = receiver
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                                receiver.recv()
                            };
                            match job {
                                Ok(job) => job(),
                                Err(_) => break,
                            }
                        }
                    });
            }
            sender
        })
    }

    /// The message of a panic caught in a pool job, as an error JS rejects with.
    fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("unknown panic");
        format!("the image decoder panicked: {message}")
    }

    /// `work`'s result, once a pool thread finishes it; a panic becomes `Err`.
    pub(super) fn spawn<T>(work: impl FnOnce() -> T + Send + 'static) -> OnPool<Result<T, String>>
    where
        T: Send + 'static,
    {
        let shared = Arc::new(Mutex::new(State {
            value: None,
            waker: None,
        }));
        let slot = Arc::clone(&shared);
        let job: Job = Box::new(move || {
            let value =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).map_err(panic_message);
            let waker = {
                let mut state = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                state.value = Some(value);
                state.waker.take()
            };
            if let Some(waker) = waker {
                waker.wake();
            }
        });
        if let Err(mpsc::SendError(job)) = pool().send(job) {
            // No worker took it (a platform without spare threads): run here.
            job();
        }
        OnPool { shared }
    }

    struct State<T> {
        value: Option<T>,
        waker: Option<Waker>,
    }

    /// A future for one job on the pool.
    pub(super) struct OnPool<T> {
        shared: Arc<Mutex<State<T>>>,
    }

    impl<T> Future for OnPool<T> {
        type Output = T;

        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<T> {
            let mut state = self
                .shared
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(value) = state.value.take() {
                Poll::Ready(value)
            } else {
                state.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }
}

/// Rows of an image, copied out for a texture upload.
pub(crate) struct CopiedRows<'a> {
    /// The rows, top first (or flipped), 4 bytes a pixel, `bytes_per_row` a row;
    /// borrowed from the image when no conversion or reordering was needed.
    pub data: Cow<'a, [u8]>,
    /// A row's bytes.
    pub bytes_per_row: u32,
}

/// What becomes of a pixel's alpha on the way to a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Alpha {
    /// The channels are kept as they are (already in the texture's form).
    Keep,
    /// Straight RGB is multiplied by alpha.
    Premultiply,
    /// Premultiplied RGB is divided by alpha (a transparent pixel stays black).
    Unpremultiply,
}

/// A premultiplied `channel` over `alpha` as straight: divided by the alpha
/// (rounded, at most 255); a transparent pixel's channel is 0.
pub(crate) fn unpremultiply(channel: u8, alpha: u8) -> u8 {
    let scaled = u32::from(channel) * 255 + u32::from(alpha) / 2;

    scaled.checked_div(u32::from(alpha)).unwrap_or(0).min(255) as u8
}

/// Rows of `data` (straight or premultiplied RGBA8, `size` the image's pixels,
/// rows from the top) from `src` over `size`, for a texture upload.
pub(crate) fn copy_rows_from<'a>(
    data: &'a [u8],
    size: (u32, u32),
    src: (u32, u32),
    copy: (u32, u32),
    flip_y: bool,
    alpha: Alpha,
    bgra: bool,
) -> Result<CopiedRows<'a>, String> {
    if copy.0 == 0 || copy.1 == 0 {
        return Err(format!("a copy of {} × {} pixels is empty", copy.0, copy.1));
    }
    let fits =
        |start: u32, len: u32, limit: u32| start.checked_add(len).is_some_and(|end| end <= limit);
    if !fits(src.0, copy.0, size.0) || !fits(src.1, copy.1, size.1) {
        return Err(format!(
            "the copy of {} × {} from ({}, {}) runs outside the image ({} × {})",
            copy.0, copy.1, src.0, src.1, size.0, size.1
        ));
    }
    let image_bytes = u64::from(size.0)
        .checked_mul(u64::from(size.1))
        .and_then(|pixels| pixels.checked_mul(4))
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| {
            format!(
                "an image of {} × {} has more bytes of RGBA than fit memory",
                size.0, size.1
            )
        })?;
    if data.len() < image_bytes {
        return Err(format!(
            "the image data has {} bytes of RGBA, not the {image_bytes} its {} × {} pixels need",
            data.len(),
            size.0,
            size.1
        ));
    }
    let bytes_per_row = copy.0 * 4;
    let row_bytes = bytes_per_row as usize;
    let total = row_bytes * copy.1 as usize;

    // The whole image, already in the destination's channel order: borrow it.
    if alpha == Alpha::Keep
        && !bgra
        && !flip_y
        && src == (0, 0)
        && copy == size
        && data.len() >= total
    {
        return Ok(CopiedRows {
            data: Cow::Borrowed(&data[..total]),
            bytes_per_row,
        });
    }

    let image_row_bytes = size.0 as usize * 4;
    let src_x_bytes = src.0 as usize * 4;
    let y_of = |r: u32| {
        if flip_y {
            src.1 + copy.1 - 1 - r
        } else {
            src.1 + r
        }
    };

    // Cropping and/or flipping only: each row is one contiguous slice.
    if alpha == Alpha::Keep && !bgra {
        let mut out = Vec::with_capacity(total);
        for r in 0..copy.1 {
            let start = y_of(r) as usize * image_row_bytes + src_x_bytes;
            out.extend_from_slice(&data[start..start + row_bytes]);
        }
        return Ok(CopiedRows {
            data: Cow::Owned(out),
            bytes_per_row,
        });
    }

    // Alpha scaling and/or BGRA reordering: write pixels into a pre-sized buffer.
    let mut out = vec![0u8; total];
    for r in 0..copy.1 {
        let start = y_of(r) as usize * image_row_bytes + src_x_bytes;
        let src_row = &data[start..start + row_bytes];
        let dst_row = &mut out[r as usize * row_bytes..(r as usize + 1) * row_bytes];
        let src_pixels = src_row.as_chunks::<4>().0;
        let dst_pixels = dst_row.as_chunks_mut::<4>().0;
        for (source, destination) in src_pixels.iter().zip(dst_pixels.iter_mut()) {
            let mut pixel = *source;
            let a = u32::from(pixel[3]);
            let alpha8 = pixel[3];
            match alpha {
                Alpha::Keep => {}
                Alpha::Premultiply => {
                    for channel in &mut pixel[..3] {
                        *channel = ((u32::from(*channel) * a + 127) / 255) as u8;
                    }
                }
                Alpha::Unpremultiply => {
                    for channel in &mut pixel[..3] {
                        *channel = unpremultiply(*channel, alpha8);
                    }
                }
            }
            if bgra {
                pixel.swap(0, 2);
            }
            *destination = pixel;
        }
    }
    Ok(CopiedRows {
        data: Cow::Owned(out),
        bytes_per_row,
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::io::Cursor;

    use image::{
        ExtendedColorType, ImageEncoder, RgbImage, RgbaImage,
        codecs::{jpeg::JpegEncoder, png::PngEncoder, webp::WebPEncoder},
    };

    use super::*;

    /// The 2 × 2 RGBA image the PNG and WebP tests encode.
    fn sample_rgba() -> RgbaImage {
        let pixels: [[u8; 4]; 4] = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [128, 64, 32, 128],
        ];
        RgbaImage::from_fn(2, 2, |x, y| {
            let p = pixels[(y * 2 + x) as usize];
            image::Rgba(p)
        })
    }

    /// A 2 × 2 image encodes to PNG and decodes to its exact pixels.
    #[test]
    fn a_png_decodes_to_exact_pixels() {
        let image = sample_rgba();
        let original = image.as_raw().clone();
        let mut bytes = Vec::new();
        PngEncoder::new(&mut Cursor::new(&mut bytes))
            .write_image(&original, 2, 2, ExtendedColorType::Rgba8)
            .expect("the PNG encodes");
        let bitmap = NativeImageBitmap::new(bytes).expect("the PNG decodes");
        assert_eq!(bitmap.width(), 2);
        assert_eq!(bitmap.height(), 2);
        assert_eq!(bitmap.rgba().expect("the pixels"), original);
        assert!(!bitmap.is_closed());
        assert!(bitmap.id() > 0);
        let other = NativeImageBitmap::from_rgba(1, 1, vec![1, 2, 3, 4]).expect("an image");
        assert_ne!(bitmap.id(), other.id());
    }

    /// A JPEG decodes to its size and roughly its solid color.
    #[test]
    fn a_jpeg_decodes_to_its_size_and_roughly_its_color() {
        let image = RgbImage::from_fn(4, 4, |_, _| image::Rgb([200, 40, 40]));
        let mut bytes = Vec::new();
        JpegEncoder::new(&mut Cursor::new(&mut bytes))
            .write_image(image.as_raw(), 4, 4, ExtendedColorType::Rgb8)
            .expect("the JPEG encodes");
        let bitmap = NativeImageBitmap::new(bytes).expect("the JPEG decodes");
        assert_eq!((bitmap.width(), bitmap.height()), (4, 4));
        let pixels = bitmap.rgba().expect("the pixels");
        assert_eq!(pixels.len(), 4 * 4 * 4);
        for chunk in pixels.as_chunks::<4>().0 {
            for (got, want) in chunk[..3].iter().zip([200, 40, 40i16]) {
                assert!(
                    (i16::from(*got) - want).abs() <= 8,
                    "channel {got} is not within 8 of {want}"
                );
            }
            assert_eq!(chunk[3], 255);
        }
    }

    /// A lossless WebP decodes to its exact pixels.
    #[test]
    fn a_lossless_webp_decodes_to_exact_pixels() {
        let image = sample_rgba();
        let original = image.as_raw().clone();
        let mut bytes = Vec::new();
        WebPEncoder::new_lossless(&mut Cursor::new(&mut bytes))
            .write_image(&original, 2, 2, ExtendedColorType::Rgba8)
            .expect("the WebP encodes");
        let bitmap = NativeImageBitmap::new(bytes).expect("the WebP decodes");
        assert_eq!((bitmap.width(), bitmap.height()), (2, 2));
        assert_eq!(bitmap.rgba().expect("the pixels"), original);
    }

    /// An SVG decodes (rasterized at its intrinsic size by `nsh-core`'s
    /// `resvg`) to straight RGBA of its reported size: a full red rect is exact.
    #[test]
    fn an_svg_decodes_to_its_size_and_pixels() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="4" height="3"><rect width="4" height="3" fill="#ff0000"/></svg>"##;
        let bitmap = NativeImageBitmap::new(svg.as_bytes().to_vec()).expect("the SVG decodes");
        assert_eq!((bitmap.width(), bitmap.height()), (4, 3));
        let pixels = bitmap.rgba().expect("the pixels");
        assert_eq!(pixels.len(), 4 * 3 * 4);
        for pixel in pixels.as_chunks::<4>().0 {
            assert_eq!(pixel, &[255, 0, 0, 255]);
        }
    }

    /// `toPng` writes a PNG that decodes back to the same pixels (what
    /// `VirtualCanvas.toDataURL` encodes).
    #[test]
    fn to_png_round_trips() {
        let original = sample_rgba();
        let bitmap =
            NativeImageBitmap::from_rgba(2, 2, original.as_raw().clone()).expect("a bitmap");
        let png = bitmap.to_png().expect("encodes");
        assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        let decoded = NativeImageBitmap::new(png).expect("the PNG decodes");
        assert_eq!(
            decoded.rgba().expect("the pixels"),
            original.as_raw().clone()
        );
    }

    /// Garbage bytes are refused with a message naming the formats tried.
    #[test]
    fn garbage_is_refused_with_a_message() {
        let error = NativeImageBitmap::new(vec![1, 2, 3])
            .err()
            .expect("an error");
        assert!(error.contains("PNG"), "the message is: {error}");
    }

    /// `from_rgba` checks the byte count against its size.
    #[test]
    fn from_rgba_checks_its_size() {
        assert!(NativeImageBitmap::from_rgba(2, 2, vec![0; 15]).is_err());
        assert!(NativeImageBitmap::from_rgba(0, 1, vec![]).is_err());
        let bitmap = NativeImageBitmap::from_rgba(1, 1, vec![1, 2, 3, 4]).expect("an image");
        assert_eq!(bitmap.rgba().expect("the pixels"), vec![1, 2, 3, 4]);
    }

    /// Closing a bitmap drops its pixels and refuses further reads.
    #[test]
    fn close_drops_the_pixels() {
        let mut bitmap = NativeImageBitmap::from_rgba(1, 1, vec![1, 2, 3, 4]).expect("an image");
        bitmap.close();
        assert!(bitmap.is_closed());
        assert_eq!(bitmap.width(), 0);
        assert_eq!(bitmap.height(), 0);
        assert!(bitmap.rgba().is_err());
        assert!(bitmap.pixels().is_err());
    }

    /// `copy_rows_from` flips rows, scales alpha, swaps to BGRA and crops.
    #[test]
    fn copy_rows_from_flips_scales_alpha_and_swaps() {
        let image = RgbaImage::from_fn(3, 2, |x, y| {
            image::Rgba([(x * 10) as u8, (y * 10) as u8, 5, 255 - (y * 100) as u8])
        });
        let row_0 = [0, 0, 5, 255, 10, 0, 5, 255, 20, 0, 5, 255];
        let row_1 = [0, 10, 5, 155, 10, 10, 5, 155, 20, 10, 5, 155];
        fn copy_rows<'a>(
            image: &'a RgbaImage,
            src: (u32, u32),
            copy: (u32, u32),
            flip_y: bool,
            alpha: Alpha,
            bgra: bool,
        ) -> Result<CopiedRows<'a>, String> {
            copy_rows_from(
                image.as_raw(),
                (image.width(), image.height()),
                src,
                copy,
                flip_y,
                alpha,
                bgra,
            )
        }

        let copied = copy_rows(&image, (0, 0), (3, 2), false, Alpha::Keep, false).expect("copied");
        assert_eq!(copied.bytes_per_row, 12);
        let mut expected = Vec::new();
        expected.extend_from_slice(&row_0);
        expected.extend_from_slice(&row_1);
        assert_eq!(copied.data.as_ref(), expected.as_slice());

        let flipped = copy_rows(&image, (0, 0), (3, 2), true, Alpha::Keep, false).expect("flipped");
        let mut expected = Vec::new();
        expected.extend_from_slice(&row_1);
        expected.extend_from_slice(&row_0);
        assert_eq!(flipped.data.as_ref(), expected.as_slice());

        let one = RgbaImage::from_pixel(1, 1, image::Rgba([200, 100, 50, 128]));
        let premultiplied = copy_rows(&one, (0, 0), (1, 1), false, Alpha::Premultiply, false)
            .expect("premultiplied");
        assert_eq!(&*premultiplied.data, &[100, 50, 25, 128][..]);

        let swapped = copy_rows(&image, (0, 0), (3, 2), false, Alpha::Keep, true).expect("swapped");
        assert_eq!(&swapped.data[..4], &[5, 0, 0, 255]);

        let cropped =
            copy_rows(&image, (1, 1), (2, 1), false, Alpha::Keep, false).expect("cropped");
        assert_eq!(cropped.bytes_per_row, 8);
        assert_eq!(&*cropped.data, &[10, 10, 5, 155, 20, 10, 5, 155][..]);

        // From premultiplied rows: kept, or unpremultiplied (and never brightened
        // past what the alpha allows).
        let premultiplied = [100u8, 50, 25, 128, 0, 0, 0, 0, 10, 10, 5, 155];
        let kept = copy_rows_from(
            &premultiplied,
            (3, 1),
            (0, 0),
            (3, 1),
            false,
            Alpha::Keep,
            false,
        )
        .expect("kept");
        assert_eq!(&*kept.data, &premultiplied[..]);
        let straight = copy_rows_from(
            &premultiplied,
            (3, 1),
            (0, 0),
            (3, 1),
            false,
            Alpha::Unpremultiply,
            false,
        )
        .expect("straight");
        assert_eq!(&straight.data[..8], &[199, 100, 50, 128, 0, 0, 0, 0]);
        assert_eq!(&straight.data[8..], &[16, 16, 8, 155]);
        assert!(
            copy_rows_from(
                &premultiplied,
                (3, 1),
                (2, 0),
                (2, 1),
                false,
                Alpha::Keep,
                false
            )
            .is_err()
        );

        assert!(copy_rows(&image, (2, 0), (2, 1), false, Alpha::Keep, false).is_err());
        assert!(copy_rows(&image, (0, 0), (0, 1), false, Alpha::Keep, false).is_err());
    }

    /// A whole image already in upload form is borrowed from the source with
    /// no allocation or copy.
    #[test]
    fn full_image_copy_is_zero_copy() {
        let pixels = [
            10u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160,
        ];
        let rows = copy_rows_from(&pixels, (2, 2), (0, 0), (2, 2), false, Alpha::Keep, false)
            .expect("copied");
        assert_eq!(rows.bytes_per_row, 8);
        assert!(matches!(&rows.data, Cow::Borrowed(_)));
        assert_eq!(&*rows.data, &pixels[..]);
        assert_eq!(rows.data.as_ptr(), pixels.as_ptr());
    }

    /// Cropping and flipping without a channel conversion copy each row as a
    /// contiguous slice.
    #[test]
    fn row_slice_copy_handles_crops_and_flips() {
        let image = RgbaImage::from_fn(3, 2, |x, y| {
            image::Rgba([(x * 10) as u8, (y * 10) as u8, 5, 255])
        });
        let source = image.as_raw();
        let cropped = copy_rows_from(source, (3, 2), (1, 0), (2, 2), false, Alpha::Keep, false)
            .expect("cropped");
        assert!(matches!(&cropped.data, Cow::Owned(_)));
        assert_eq!(cropped.bytes_per_row, 8);
        assert_eq!(
            &*cropped.data,
            &[10, 0, 5, 255, 20, 0, 5, 255, 10, 10, 5, 255, 20, 10, 5, 255,][..]
        );

        let flipped = copy_rows_from(source, (3, 2), (0, 0), (3, 2), true, Alpha::Keep, false)
            .expect("flipped");
        assert!(matches!(&flipped.data, Cow::Owned(_)));
        assert_eq!(
            &*flipped.data,
            &[
                0, 10, 5, 255, 10, 10, 5, 255, 20, 10, 5, 255, 0, 0, 5, 255, 10, 0, 5, 255, 20, 0,
                5, 255,
            ][..]
        );
    }

    /// The conversion path keeps the exact rounding and channel-swap semantics
    /// of the scalar reference for every alpha mode, BGRA and flip/crop.
    #[test]
    fn conversion_path_matches_scalar_reference() {
        fn scalar_reference(
            data: &[u8],
            size: (u32, u32),
            src: (u32, u32),
            copy: (u32, u32),
            flip_y: bool,
            alpha: Alpha,
            bgra: bool,
        ) -> Vec<u8> {
            let bytes_per_row = copy.0 * 4;
            let mut out = Vec::with_capacity(bytes_per_row as usize * copy.1 as usize);
            for r in 0..copy.1 {
                let y = if flip_y {
                    src.1 + copy.1 - 1 - r
                } else {
                    src.1 + r
                };
                for x in src.0..src.0 + copy.0 {
                    let offset = ((y * size.0 + x) * 4) as usize;
                    let mut pixel = [
                        data[offset],
                        data[offset + 1],
                        data[offset + 2],
                        data[offset + 3],
                    ];
                    let a = u32::from(pixel[3]);
                    let alpha8 = pixel[3];
                    match alpha {
                        Alpha::Keep => {}
                        Alpha::Premultiply => {
                            for channel in &mut pixel[..3] {
                                *channel = ((u32::from(*channel) * a + 127) / 255) as u8;
                            }
                        }
                        Alpha::Unpremultiply => {
                            for channel in &mut pixel[..3] {
                                *channel = unpremultiply(*channel, alpha8);
                            }
                        }
                    }
                    if bgra {
                        pixel.swap(0, 2);
                    }
                    out.extend_from_slice(&pixel);
                }
            }
            out
        }

        let image = RgbaImage::from_fn(3, 2, |x, y| {
            image::Rgba([
                (x * 70 + 10) as u8,
                (y * 80 + 20) as u8,
                (x * 30 + y * 25 + 15) as u8,
                (x * 60 + y * 50 + 55) as u8,
            ])
        });
        let source = image.as_raw().as_slice();
        let size = (3, 2);
        for (src, copy, flip_y) in [
            ((0, 0), (3, 2), false),
            ((0, 0), (3, 2), true),
            ((1, 0), (2, 2), false),
            ((1, 0), (2, 2), true),
        ] {
            for alpha in [Alpha::Keep, Alpha::Premultiply, Alpha::Unpremultiply] {
                for bgra in [false, true] {
                    let got = copy_rows_from(source, size, src, copy, flip_y, alpha, bgra)
                        .expect("copied");
                    let expected = scalar_reference(source, size, src, copy, flip_y, alpha, bgra);
                    assert_eq!(
                        got.data.as_ref(),
                        expected.as_slice(),
                        "src={src:?} copy={copy:?} flip_y={flip_y} alpha={alpha:?} bgra={bgra}"
                    );
                }
            }
        }
    }

    /// The 2 × 2 sample image as PNG bytes.
    fn sample_png() -> Vec<u8> {
        let original = sample_rgba().as_raw().clone();
        let mut bytes = Vec::new();
        PngEncoder::new(&mut Cursor::new(&mut bytes))
            .write_image(&original, 2, 2, ExtendedColorType::Rgba8)
            .expect("the PNG encodes");
        bytes
    }

    /// `decode_async` decodes valid bytes off the JS thread and rejects garbage.
    #[test]
    fn decode_async_decodes_valid_and_refuses_garbage() {
        let original = sample_rgba().as_raw().clone();
        let png = sample_png();
        let bitmap = pollster::block_on(NativeImageBitmap::decode_async(png.clone()))
            .expect("the PNG decodes");
        assert_eq!((bitmap.width(), bitmap.height()), (2, 2));
        assert_eq!(bitmap.rgba().expect("the pixels"), original);

        let error = pollster::block_on(NativeImageBitmap::decode_async(vec![1, 2, 3]))
            .err()
            .expect("an error");
        assert!(error.contains("PNG"), "the message is: {error}");

        // The pool stays usable after an error.
        let again = pollster::block_on(NativeImageBitmap::decode_async(png))
            .expect("the PNG decodes again");
        assert_eq!((again.width(), again.height()), (2, 2));
    }

    /// A panic in a pool job settles as an error and leaves the worker pool
    /// alive for later decodes.
    #[test]
    fn a_panicking_job_reports_an_error_and_keeps_the_pool_alive() {
        let error = pollster::block_on(decode_pool::spawn(|| -> u8 { panic!("boom in decoder") }))
            .expect_err("a panic is an error");
        assert!(error.contains("panicked"), "the message is: {error}");
        assert!(error.contains("boom in decoder"), "the message is: {error}");

        let bitmap = pollster::block_on(NativeImageBitmap::decode_async(sample_png()))
            .expect("the PNG still decodes");
        assert_eq!((bitmap.width(), bitmap.height()), (2, 2));
    }

    /// Truncated pixel data is refused instead of panicking.
    #[test]
    fn truncated_data_is_refused() {
        let data = [0u8; 15];
        let error = copy_rows_from(&data, (2, 2), (0, 0), (2, 2), false, Alpha::Keep, false)
            .err()
            .expect("an error");
        assert!(error.contains("16"), "the message is: {error}");
    }
}
