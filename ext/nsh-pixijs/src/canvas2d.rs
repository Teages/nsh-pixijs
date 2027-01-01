//! A Canvas 2D context for text, in Rust (`NativeCanvas2D`): the `2d`
//! context a PixiJS `Text` draws its texture with, on JS's thread and
//! without a browser's `<canvas>`. Text is shaped by `cosmic-text` over the
//! installed fonts (kerning, ligatures, bold and italic faces, and a CJK or
//! emoji glyph found by script when the font lacks it), its outlines drawn
//! as vectors by `tiny-skia` (filled or stroked, solid or gradient, under
//! the current transform, with a blurred drop shadow), and bitmap glyphs
//! (color emoji) blitted from `swash`. The pixels stay in Rust: a texture
//! upload ([`crate::WgpuDevice::copy_canvas_2d_to_texture`]) copies them
//! without crossing JS, and [`NativeCanvas2D::rgba`] shows them to TS.
//!
//! The state is the Canvas 2D drawing state a text needs: the transform
//! (`save`/`restore`, `scale`, `translate`, `rotate`, `transform`), `font`,
//! `textBaseline`, `textAlign`, `letterSpacing`, `fillStyle`/`strokeStyle`
//! (a color or a gradient), the stroke's
//! `lineWidth`/`lineCap`/`lineJoin`/`miterLimit`, and the shadow's
//! `shadowColor`/`shadowBlur`/`shadowOffsetX`/`shadowOffsetY`. A value a
//! canvas would ignore (an unparsable `font`, an unknown baseline, a
//! non-finite number) is ignored here too, the previous value kept. What a
//! text's canvas needs beside its glyphs is here too, as the same drawing
//! under the transform and the shadow: rectangles (`fillRect`, `strokeRect`),
//! a current path (`beginPath` .. `fill`, `stroke`: `pixi.js`'s `trim` draws
//! a text's canvas into another to find its ink, and a scene draws a line),
//! and `drawImage` of another canvas or of a decoded image
//! ([`crate::NativeImageBitmap`]).
//!
//! Pixels are `tiny-skia`'s: premultiplied RGBA8, rows from the top.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
    sync::{Arc, LazyLock, Mutex, MutexGuard},
};

use cosmic_text::{
    Attrs, AttrsList, CacheKeyFlags, Family, FamilyOwned, FontSystem, Hinting, LayoutLine,
    ShapeLine, Shaping, Stretch, Style, Weight, Wrap,
};
use nsh_core::canvas::CanvasFont;
use nsh_core::prelude::*;
use nsh_core::{
    Color as CssColor, FamilyName, FontVariant, css_font_families,
    font_families as css_font_families_parser,
};
use serde::Deserialize;
use serde_json::json;
use swash::scale::{Render, ScaleContext, Source, StrikeWith, image::Content};
use swash::zeno::{Command, Format, PathData};
use tiny_skia::{
    Color, ColorU8, FillRule, FilterQuality, GradientStop, IntSize, LineCap, LineJoin, Mask, Paint,
    Path, PathBuilder, Pattern, Pixmap, PixmapPaint, PixmapRef, Point, Rect, Shader, SpreadMode,
    Stroke, Transform,
};

use crate::NativeImageBitmap;

/// The system's fonts, loaded once: every canvas shapes through it.
///
/// A poisoned lock is recovered: the font system is caches over font data,
/// nothing a panicking draw could corrupt.
static FONT_SYSTEM: LazyLock<Mutex<FontSystem>> = LazyLock::new(|| {
    let mut font_system = FontSystem::new();
    // Pick the first installed system family for each CSS generic family:
    // fontdb without fontconfig defaults to Windows names (Arial / Times New
    // Roman / Courier New), which are absent on macOS and headless Linux.
    let db = font_system.db_mut();
    let pick = |db: &cosmic_text::fontdb::Database, names: &[&str]| -> Option<String> {
        names.iter().find_map(|candidate| {
            db.faces().find_map(|face| {
                face.families
                    .iter()
                    .find(|(name, _)| name.eq_ignore_ascii_case(candidate))
                    .map(|(name, _)| name.clone())
            })
        })
    };
    if let Some(name) = pick(
        db,
        &[
            "Helvetica",
            "Arial",
            "Segoe UI",
            "DejaVu Sans",
            "Liberation Sans",
            "Noto Sans",
        ],
    ) {
        db.set_sans_serif_family(name);
    }
    if let Some(name) = pick(
        db,
        &[
            "Times",
            "Times New Roman",
            "DejaVu Serif",
            "Liberation Serif",
            "Noto Serif",
        ],
    ) {
        db.set_serif_family(name);
    }
    if let Some(name) = pick(
        db,
        &[
            "Menlo",
            "Consolas",
            "DejaVu Sans Mono",
            "Liberation Mono",
            "Noto Sans Mono",
            "Ubuntu Mono",
        ],
    ) {
        db.set_monospace_family(name);
    }
    Mutex::new(font_system)
});

/// The font system, locked.
fn font_system() -> MutexGuard<'static, FontSystem> {
    FONT_SYSTEM
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The `wght` variation axis, for variable fonts.
const WGHT: swash::Tag = swash::Tag::from_be_bytes(*b"wght");

/// The families of the system font, most preferred first: what `system-ui`
/// is set in where one is installed.
const SYSTEM_FAMILIES: &[&str] = &[".AppleSystemUIFont", "Helvetica Neue"];

/// Black, opaque: the silhouette a shadow is cast from.
const BLACK: [u8; 4] = [0, 0, 0, 255];

/// A CSS color, as RGBA8.
type Rgba = [u8; 4];

/// `channel` at `alpha`, premultiplied (rounded).
fn at_alpha(channel: u8, alpha: u8) -> u8 {
    ((u32::from(channel) * u32::from(alpha) + 127) / 255) as u8
}

/// The families the fonts registered with [`NativeCanvas2D::register_font_as`]
/// go by, lowercased, to the families their bytes name themselves: a
/// `FontFace`'s `family` is what names the font to a canvas, whatever the
/// font calls itself.
static FONT_ALIASES: LazyLock<Mutex<HashMap<String, Vec<String>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The font aliases, locked.
fn font_aliases() -> MutexGuard<'static, HashMap<String, Vec<String>>> {
    FONT_ALIASES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// One face a `FontFace` registered: the fontdb face it resolves to and
/// the weight range its descriptor declares (CSS matches that range, and a
/// variable face is instantiated at the requested weight clamped to it).
#[derive(Clone, Debug)]
struct RegisteredFace {
    face_id: cosmic_text::fontdb::ID,
    weight_min: u16,
    weight_max: u16,
    variable_range: Option<(f32, f32)>,
    intrinsic_weight: u16,
    style: Style,
}

/// The registered faces per CSS family name (lowercased), accumulating as
/// a browser's `document.fonts` does across scene loads.
static REGISTERED_FACES: LazyLock<Mutex<HashMap<String, Vec<RegisteredFace>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The registered faces, locked.
fn registered_faces() -> MutexGuard<'static, HashMap<String, Vec<RegisteredFace>>> {
    REGISTERED_FACES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// One face of a loaded font file, as the database sees it.
#[derive(Clone, Debug)]
struct LoadedFace {
    id: cosmic_text::fontdb::ID,
    families: Vec<String>,
    weight: u16,
    style: Style,
}

/// Decoded font files already in the database, by content hash, so loading
/// the same file for several `FontFace` descriptors reuses its faces.
type LoadedFonts = HashMap<(u64, usize), Vec<LoadedFace>>;
static LOADED_FONTS: LazyLock<Mutex<LoadedFonts>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// The variable `wght` range of a face, cached by face id.
type FaceAxes = HashMap<cosmic_text::fontdb::ID, Option<(f32, f32)>>;
static FACE_AXES: LazyLock<Mutex<FaceAxes>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// A font resolved for shaping: the selected face and its font box metrics
/// in pixels, cached by the canonical CSS font string so repeated measures
/// of the same font (as kerning pair measurement does) do not scan the font
/// database or look up the face again.
struct ResolvedFont {
    selected: Option<SelectedFace>,
    ascent: f32,
    descent: f32,
}

/// Resolved fonts by canonical CSS font string; cleared when a font is
/// registered.
static RESOLVED_FONTS: LazyLock<Mutex<HashMap<String, Arc<ResolvedFont>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// At most this many resolved fonts are kept before the cache is cleared.
const RESOLVED_FONTS_LIMIT: usize = 256;

/// What a measured text is cached by: the canvas state that affects its
/// metrics and the text itself.
#[derive(Clone, Debug, PartialEq, Eq)]
struct MeasureKey {
    font: Arc<str>,
    letter_spacing: u32,
    baseline: TextBaseline,
    align: TextAlign,
    text: String,
}

impl MeasureKey {
    /// Whether this key is `text` in the canvas text state `(font,
    /// letter_spacing, baseline, align)`, comparing borrowed strings with no
    /// allocation.
    fn matches(
        &self,
        font: &str,
        letter_spacing: u32,
        baseline: TextBaseline,
        align: TextAlign,
        text: &str,
    ) -> bool {
        self.letter_spacing == letter_spacing
            && self.baseline == baseline
            && self.align == align
            && &*self.font == font
            && self.text == text
    }
}

/// The hash of a measurement lookup's fields: the same for a stored key and
/// for the borrowed state and text it is looked up by.
fn measure_hash(
    font: &str,
    letter_spacing: u32,
    baseline: TextBaseline,
    align: TextAlign,
    text: &str,
) -> u64 {
    let mut hasher = DefaultHasher::new();
    font.hash(&mut hasher);
    letter_spacing.hash(&mut hasher);
    baseline.hash(&mut hasher);
    align.hash(&mut hasher);
    text.hash(&mut hasher);
    hasher.finish()
}

/// Measured text metrics by canvas text state, bucketed by the hash of the
/// lookup fields so a cache hit compares borrowed strings and allocates
/// nothing; cleared when a font is registered. Kerning pair measurement asks
/// for the same pair twice in a row, and larger text layouts ask for the same
/// strings repeatedly.
#[derive(Default)]
struct MeasureCache {
    buckets: HashMap<u64, Vec<(MeasureKey, TextMetrics)>>,
    entries: usize,
}

impl MeasureCache {
    fn clear(&mut self) {
        self.buckets.clear();
        self.entries = 0;
    }

    fn get(
        &self,
        hash: u64,
        font: &str,
        letter_spacing: u32,
        baseline: TextBaseline,
        align: TextAlign,
        text: &str,
    ) -> Option<TextMetrics> {
        self.buckets
            .get(&hash)?
            .iter()
            .find(|(key, _)| key.matches(font, letter_spacing, baseline, align, text))
            .map(|(_, metrics)| *metrics)
    }

    fn insert(&mut self, hash: u64, key: MeasureKey, metrics: TextMetrics) {
        if self.entries >= MEASURE_CACHE_LIMIT {
            self.evict_half();
        }
        self.buckets.entry(hash).or_default().push((key, metrics));
        self.entries += 1;
    }

    /// Keeps half the entries when the limit is hit, instead of dropping every
    /// measurement at once and cold-starting the next frame.
    fn evict_half(&mut self) {
        let mut drop_next = false;
        let mut removed = 0usize;
        self.buckets.retain(|_, bucket| {
            bucket.retain(|_| {
                let drop = drop_next;
                drop_next = !drop_next;
                if drop {
                    removed += 1;
                }
                !drop
            });
            !bucket.is_empty()
        });
        self.entries -= removed;
    }
}

/// At most this many measured strings are kept before half are evicted.
const MEASURE_CACHE_LIMIT: usize = 32768;

static MEASURE_CACHE: LazyLock<Mutex<MeasureCache>> =
    LazyLock::new(|| Mutex::new(MeasureCache::default()));

/// At most this many scaled glyph outlines or raster glyphs are kept in each
/// map before half are evicted.
const GLYPH_CACHE_LIMIT: usize = 4096;

/// Scaled glyph outlines and rendered color/bitmap glyphs, keyed by the
/// face, weight, glyph, font/raster size and raster kind that determine
/// them; cleared when a font is registered. A hit skips the swash outline
/// extraction or image render for every repeated glyph in every drawn or
/// measured string.
#[derive(Default)]
struct GlyphCache {
    outlines: HashMap<GlyphOutlineKey, Option<Arc<GlyphOutline>>>,
    rasters: HashMap<GlyphRasterKey, Option<Arc<RasterGlyph>>>,
}

impl GlyphCache {
    fn clear(&mut self) {
        self.outlines.clear();
        self.rasters.clear();
    }

    fn insert_outline(&mut self, key: GlyphOutlineKey, outline: Option<Arc<GlyphOutline>>) {
        if self.outlines.len() >= GLYPH_CACHE_LIMIT {
            evict_half(&mut self.outlines);
        }
        self.outlines.insert(key, outline);
    }

    fn insert_raster(&mut self, key: GlyphRasterKey, raster: Option<Arc<RasterGlyph>>) {
        if self.rasters.len() >= GLYPH_CACHE_LIMIT {
            evict_half(&mut self.rasters);
        }
        self.rasters.insert(key, raster);
    }
}

/// Keeps half the entries when a glyph cache reaches its limit.
fn evict_half<K: Eq + Hash, V>(map: &mut HashMap<K, V>) {
    let mut keep = false;
    map.retain(|_, _| {
        keep = !keep;
        keep
    });
}

static GLYPH_CACHE: LazyLock<Mutex<GlyphCache>> =
    LazyLock::new(|| Mutex::new(GlyphCache::default()));

/// Drops cached font resolutions, measurements and glyph artifacts after the
/// font database or a font family/alias changes.
fn clear_font_caches() {
    if let Ok(mut cache) = RESOLVED_FONTS.lock() {
        cache.clear();
    }
    if let Ok(mut cache) = MEASURE_CACHE.lock() {
        cache.clear();
    }
    if let Ok(mut cache) = GLYPH_CACHE.lock() {
        cache.clear();
    }
}

/// The lean of a synthesized italic: 14 degrees.
const TAN_14: f32 = 0.249_328;

/// The TrueType or OpenType data of `bytes`: a WOFF or WOFF2 file
/// decompressed, anything else as it is.
fn font_data(bytes: Vec<u8>) -> Result<Vec<u8>, String> {
    if matches!(bytes.get(..4), Some(b"wOFF" | b"wOF2")) {
        nsh_core::woff::decode(&bytes)
    } else {
        Ok(bytes)
    }
}

/// Parses a CSS color (`#f0a`, `#11223380`, `rgb(10, 20, 30)`,
/// `rgba(10, 20, 30, 0.5)`, `hsl(..)`, `red`, `transparent`); `None` for
/// what is not one, as a canvas ignores it.
fn parse_color(css: &str) -> Option<Rgba> {
    let packed = CssColor::parse(css)?.0;
    Some([
        (packed >> 24) as u8,
        (packed >> 16) as u8,
        (packed >> 8) as u8,
        packed as u8,
    ])
}

/// A color as `tiny-skia`'s.
fn color(rgba: Rgba) -> Color {
    let [r, g, b, a] = rgba;
    Color::from_rgba8(r, g, b, a)
}

/// A finite `f64` as a finite `f32`.
fn finite(value: f64) -> Option<f32> {
    let value = value as f32;
    value.is_finite().then_some(value)
}

/// The rectangle `(x, y, w, h)`: `None` for a negative or non-finite one.
fn rect_from(x: f64, y: f64, w: f64, h: f64) -> Option<Rect> {
    Rect::from_xywh(x as f32, y as f32, w as f32, h as f32)
}

/// `bounds` grown to hold `rect`.
fn include(bounds: &mut Option<Rect>, rect: Option<Rect>) {
    if let (Some(so_far), Some(rect)) = (*bounds, rect) {
        *bounds = Rect::from_ltrb(
            so_far.left().min(rect.left()),
            so_far.top().min(rect.top()),
            so_far.right().max(rect.right()),
            so_far.bottom().max(rect.bottom()),
        );
    } else if rect.is_some() {
        *bounds = rect;
    }
}

// --- The font -------------------------------------------------------------------------------

/// One family of a `font`: a generic one, or a family's name.
#[derive(Clone, Debug, PartialEq, Eq)]
enum FontFamily {
    /// `system-ui` / `sans-serif`.
    System,
    Serif,
    Monospace,
    Cursive,
    Fantasy,
    Named(String),
}

impl FontFamily {
    fn css_name(&self) -> &str {
        match self {
            FontFamily::System => "system-ui",
            FontFamily::Serif => "serif",
            FontFamily::Monospace => "monospace",
            FontFamily::Cursive => "cursive",
            FontFamily::Fantasy => "fantasy",
            FontFamily::Named(name) => name,
        }
    }
}

/// A parsed CSS `font` shorthand.
#[derive(Clone, Debug, PartialEq)]
struct FontSpec {
    /// `Normal`, or `Italic` for `italic` and `oblique` alike (the font
    /// system matches an oblique face to it).
    style: Style,
    /// 100..=900.
    weight: u16,
    /// In pixels.
    size: f32,
    /// Most preferred first; never empty.
    families: Vec<FontFamily>,
    /// `small-caps`: lowercase letters become smaller capitals.
    small_caps: bool,
    /// The canonical CSS shorthand, computed once when parsed.
    css: Arc<str>,
}

impl FontSpec {
    /// A spec with its canonical CSS shorthand computed.
    fn new(
        style: Style,
        weight: u16,
        size: f32,
        families: Vec<FontFamily>,
        small_caps: bool,
    ) -> Self {
        let style_prefix = match style {
            Style::Normal => "",
            Style::Italic => "italic ",
            Style::Oblique => "oblique ",
        };
        let variant = if small_caps { "small-caps " } else { "" };
        let names: Vec<&str> = families.iter().map(|f| f.css_name()).collect();
        let list = css_font_families(&names.join(", "));
        let css: Arc<str> = format!("{style_prefix}{variant}{weight} {size}px {list}").into();
        FontSpec {
            style,
            weight,
            size,
            families,
            small_caps,
            css,
        }
    }

    /// The canvas default, `10px sans-serif`.
    fn default() -> Self {
        FontSpec::new(Style::Normal, 400, 10.0, vec![FontFamily::System], false)
    }

    /// Parses the shorthand (`italic bold 24px "PingFang SC", Arial,
    /// sans-serif`, `600 16px sans-serif`, `12px/1.5 system-ui`); `None`
    /// when invalid, as it is to a canvas.
    fn parse(css: &str) -> Option<FontSpec> {
        let font = CanvasFont::parse(css)?;
        let families: Vec<FontFamily> =
            css_font_families_parser(font.family.as_deref().unwrap_or("sans-serif"))
                .map(|family| match family {
                    FamilyName::System | FamilyName::Rounded => FontFamily::System,
                    FamilyName::Serif => FontFamily::Serif,
                    FamilyName::Monospace => FontFamily::Monospace,
                    FamilyName::Named("cursive") => FontFamily::Cursive,
                    FamilyName::Named("fantasy") => FontFamily::Fantasy,
                    FamilyName::Named(name) => FontFamily::Named(name.to_owned()),
                    _ => FontFamily::System,
                })
                .collect();
        let style = if font.italic {
            Style::Italic
        } else {
            Style::Normal
        };
        let small_caps = font.variant.0 & FontVariant::SMALL_CAPS != 0;
        if families.is_empty() {
            return None;
        }
        Some(FontSpec::new(
            style,
            font.weight,
            font.size.0,
            families,
            small_caps,
        ))
    }

    /// As CSS writes it: `italic 700 24px "PingFang SC", "Arial", system-ui`.
    fn to_css(&self) -> &str {
        &self.css
    }
}

/// A face chosen for a `font`: its database id, its concrete family name,
/// the weight to shape and scale it at (the variable axis value, or the
/// static face's own weight), and whether it has a `wght` axis.
#[derive(Clone, Debug)]
struct SelectedFace {
    id: cosmic_text::fontdb::ID,
    family: String,
    weight: u16,
    /// The requested weight is at least 600 but the matched face is lighter:
    /// a browser synthesizes bold by thickening the glyph outlines.
    fake_bold: bool,
}

/// A candidate face for CSS font matching.
#[derive(Clone, Debug)]
struct Candidate {
    id: cosmic_text::fontdb::ID,
    family: String,
    style: Style,
    weight: u16,
    match_min: u16,
    match_max: u16,
    variable_range: Option<(f32, f32)>,
    order: usize,
}

/// The primary family name and all family names of a face, from the database.
fn installed_family(font_system: &FontSystem, name: &str) -> Option<String> {
    font_system
        .db()
        .faces()
        .flat_map(|face| face.families.iter())
        .find(|(family, _)| family.eq_ignore_ascii_case(name))
        .map(|(family, _)| family.clone())
}

/// The concrete family a generic family resolves to, from the database's
/// default face for it.
fn generic_family_name(font_system: &FontSystem, family: Family<'_>) -> Option<String> {
    let id = font_system.db().query(&cosmic_text::fontdb::Query {
        families: &[family],
        weight: Weight(400),
        stretch: Stretch::Normal,
        style: Style::Normal,
    })?;
    font_system
        .db()
        .face(id)
        .and_then(|face| face.families.first().map(|(name, _)| name.clone()))
}

/// The `wght` axis range of a face, if it is variable; cached.
fn face_variable_range(
    font_system: &mut FontSystem,
    id: cosmic_text::fontdb::ID,
    weight: u16,
) -> Option<(f32, f32)> {
    if let Some(hit) = FACE_AXES
        .lock()
        .ok()
        .and_then(|cache| cache.get(&id).copied())
    {
        return hit;
    }
    let range = font_system.get_font(id, Weight(weight)).and_then(|font| {
        let swash = font.as_swash();
        let axis = swash.variations().find_by_tag(WGHT)?;
        let (min, max) = (axis.min_value(), axis.max_value());
        (min.is_finite() && max.is_finite() && max > min).then_some((min, max))
    });
    if let Ok(mut cache) = FACE_AXES.lock() {
        cache.insert(id, range);
    }
    range
}

/// The system faces of a concrete family, as candidates.
fn system_candidates(
    font_system: &mut FontSystem,
    family: &str,
    start_order: usize,
) -> Vec<Candidate> {
    let mut faces: Vec<(cosmic_text::fontdb::ID, String, u16, Style)> = font_system
        .db()
        .faces()
        .filter(|face| {
            face.families
                .iter()
                .any(|(name, _)| name.eq_ignore_ascii_case(family))
        })
        .map(|face| {
            (
                face.id,
                face.families[0].0.clone(),
                face.weight.0,
                face.style,
            )
        })
        .collect();
    faces.sort_by_key(|(id, ..)| *id);
    let mut out = Vec::with_capacity(faces.len());
    for (offset, (id, name, weight, style)) in faces.into_iter().enumerate() {
        let variable_range = face_variable_range(font_system, id, weight);
        let (match_min, match_max) = match variable_range {
            Some((min, max)) => (
                min.round().clamp(1.0, 1000.0) as u16,
                max.round().clamp(1.0, 1000.0) as u16,
            ),
            None => (weight, weight),
        };
        out.push(Candidate {
            id,
            family: name,
            style,
            weight,
            match_min,
            match_max,
            variable_range,
            order: start_order + offset,
        });
    }
    out
}

/// The CSS font-weight ranking of a candidate range for a requested weight:
/// lower ranks win, then smaller distances (CSS Fonts 4 matching).
fn weight_rank(min: u16, max: u16, requested: u16) -> (u8, u16) {
    if requested >= min && requested <= max {
        return (0, 0);
    }
    if requested < 400 {
        if max < requested {
            (0, requested - max)
        } else {
            (1, min.saturating_sub(requested))
        }
    } else if requested <= 500 {
        if min <= 500 && min >= requested {
            (0, min - requested)
        } else if max < requested {
            (1, requested - max)
        } else {
            (2, min.saturating_sub(500))
        }
    } else if min >= requested {
        (0, min - requested)
    } else {
        (1, requested.saturating_sub(max))
    }
}

/// How well a candidate's style matches: exact first, normal for a
/// synthesized italic next, an italic face for upright text last.
fn style_rank(requested: Style, style: Style) -> u8 {
    let want_italic = matches!(requested, Style::Italic | Style::Oblique);
    let has_italic = matches!(style, Style::Italic | Style::Oblique);
    match (want_italic, has_italic) {
        (true, true) | (false, false) => 0,
        (true, false) => 1,
        (false, true) => 2,
    }
}

/// Gathers the candidates of one family (a named family from the FontFace
/// registry or the database, or a generic family's concrete family).
fn family_candidates(
    font_system: &mut FontSystem,
    family: &FontFamily,
    start_order: usize,
) -> Vec<Candidate> {
    match family {
        FontFamily::Named(name) => {
            let key = name.trim().to_lowercase();
            if let Ok(registry) = REGISTERED_FACES.lock()
                && let Some(faces) = registry.get(&key)
                && !faces.is_empty()
            {
                return faces
                    .iter()
                    .enumerate()
                    .map(|(offset, face)| {
                        let resolved_family = font_system
                            .db()
                            .face(face.face_id)
                            .and_then(|info| info.families.first())
                            .map(|(family, _)| family.clone())
                            .unwrap_or_else(|| name.clone());
                        Candidate {
                            id: face.face_id,
                            family: resolved_family,
                            style: face.style,
                            weight: face.intrinsic_weight,
                            match_min: face.weight_min,
                            match_max: face.weight_max,
                            variable_range: face.variable_range,
                            order: start_order + offset,
                        }
                    })
                    .collect();
            }
            if let Some(installed) = installed_family(font_system, name) {
                return system_candidates(font_system, &installed, start_order);
            }
            let alias_family = {
                let aliases = font_aliases();
                aliases.get(&key).and_then(|families| {
                    families
                        .iter()
                        .find_map(|family| installed_family(font_system, family))
                })
            };
            if let Some(installed) = alias_family {
                return system_candidates(font_system, &installed, start_order);
            }
            Vec::new()
        }
        FontFamily::System => {
            let found = SYSTEM_FAMILIES
                .iter()
                .find_map(|name| installed_family(font_system, name));
            if let Some(found) = found {
                return system_candidates(font_system, &found, start_order);
            }
            match generic_family_name(font_system, Family::SansSerif) {
                Some(found) => system_candidates(font_system, &found, start_order),
                None => Vec::new(),
            }
        }
        FontFamily::Serif => generic_family_name(font_system, Family::Serif)
            .map(|name| system_candidates(font_system, &name, start_order))
            .unwrap_or_default(),
        FontFamily::Monospace => generic_family_name(font_system, Family::Monospace)
            .map(|name| system_candidates(font_system, &name, start_order))
            .unwrap_or_default(),
        FontFamily::Cursive => generic_family_name(font_system, Family::Cursive)
            .map(|name| system_candidates(font_system, &name, start_order))
            .unwrap_or_default(),
        FontFamily::Fantasy => generic_family_name(font_system, Family::Fantasy)
            .map(|name| system_candidates(font_system, &name, start_order))
            .unwrap_or_default(),
    }
}

/// Chooses the face CSS font matching selects for `font`, applying the
/// requested weight (clamped to a registered face's declared range) to a
/// variable font's `wght` axis for both shaping and scaling.
fn select_face(font_system: &mut FontSystem, font: &FontSpec) -> Option<SelectedFace> {
    let mut candidates = Vec::new();
    for family in &font.families {
        let mut found = family_candidates(font_system, family, candidates.len());
        if !found.is_empty() {
            candidates.append(&mut found);
            break;
        }
    }
    if candidates.is_empty() {
        let fallback = generic_family_name(font_system, Family::SansSerif)
            .map(|name| system_candidates(font_system, &name, 0))
            .unwrap_or_default();
        candidates = fallback;
    }
    let best = candidates.into_iter().min_by_key(|candidate| {
        (
            style_rank(font.style, candidate.style),
            weight_rank(candidate.match_min, candidate.match_max, font.weight),
            candidate.order,
        )
    })?;
    let weight = match best.variable_range {
        Some((min, max)) => font.weight.clamp(best.match_min, best.match_max).clamp(
            min.round().clamp(1.0, 1000.0) as u16,
            max.round().clamp(1.0, 1000.0) as u16,
        ),
        None => best.weight,
    };
    Some(SelectedFace {
        id: best.id,
        family: best.family,
        weight,
        fake_bold: font.weight >= 600 && weight < 600,
    })
}

// --- The drawing state -----------------------------------------------------------------------

/// `textBaseline`: where the `y` of a text sits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
enum TextBaseline {
    #[default]
    Alphabetic,
    Top,
    Hanging,
    Middle,
    Ideographic,
    Bottom,
}

impl TextBaseline {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "alphabetic" => TextBaseline::Alphabetic,
            "top" => TextBaseline::Top,
            "hanging" => TextBaseline::Hanging,
            "middle" => TextBaseline::Middle,
            "ideographic" => TextBaseline::Ideographic,
            "bottom" => TextBaseline::Bottom,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            TextBaseline::Alphabetic => "alphabetic",
            TextBaseline::Top => "top",
            TextBaseline::Hanging => "hanging",
            TextBaseline::Middle => "middle",
            TextBaseline::Ideographic => "ideographic",
            TextBaseline::Bottom => "bottom",
        }
    }

    /// How far below the baseline line `self` the alphabetic baseline is
    /// (negative: above it), for a font whose box rises `ascent` over it and
    /// sinks `descent` under it: `top` is the top of the box, `bottom` its
    /// bottom, `middle` the middle of the em square, `hanging` four fifths of
    /// the way up (where browsers hang it in a font without the metric), and
    /// `ideographic` the bottom of the box.
    fn offset(self, ascent: f32, descent: f32) -> f32 {
        match self {
            TextBaseline::Alphabetic => 0.0,
            TextBaseline::Top => ascent,
            TextBaseline::Hanging => ascent * 0.8,
            TextBaseline::Middle => (ascent - descent) / 2.0,
            TextBaseline::Ideographic | TextBaseline::Bottom => -descent,
        }
    }
}

/// `textAlign`: where the `x` of a text sits (left to right text, as
/// PixiJS sets no direction).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
enum TextAlign {
    #[default]
    Start,
    End,
    Left,
    Right,
    Center,
}

impl TextAlign {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "start" => TextAlign::Start,
            "end" => TextAlign::End,
            "left" => TextAlign::Left,
            "right" => TextAlign::Right,
            "center" => TextAlign::Center,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            TextAlign::Start => "start",
            TextAlign::End => "end",
            TextAlign::Left => "left",
            TextAlign::Right => "right",
            TextAlign::Center => "center",
        }
    }

    /// How far left a line of `width` starts from `x`.
    fn shift(self, width: f32) -> f32 {
        match self {
            TextAlign::Start | TextAlign::Left => 0.0,
            TextAlign::End | TextAlign::Right => -width,
            TextAlign::Center => -width / 2.0,
        }
    }
}

/// A color stop of a gradient: `0.0..=1.0`, and its color.
#[derive(Clone, Debug, PartialEq)]
struct Stop {
    offset: f32,
    color: Rgba,
}

/// A gradient as TS describes it (the JSON of `setFillGradient`).
#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
enum GradientDesc {
    Linear {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        stops: Vec<StopDesc>,
    },
    Radial {
        x0: f64,
        y0: f64,
        r0: f64,
        x1: f64,
        y1: f64,
        r1: f64,
        stops: Vec<StopDesc>,
    },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StopDesc {
    offset: f64,
    color: String,
}

/// How a CanvasPattern repeats: both axes, one, or neither.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PatternRepeat {
    Repeat,
    RepeatX,
    RepeatY,
    NoRepeat,
}

impl PatternRepeat {
    fn parse(name: &str) -> Result<Self, String> {
        match name {
            "repeat" => Ok(PatternRepeat::Repeat),
            "repeat-x" => Ok(PatternRepeat::RepeatX),
            "repeat-y" => Ok(PatternRepeat::RepeatY),
            "no-repeat" => Ok(PatternRepeat::NoRepeat),
            _ => Err(format!(
                "createPattern: the repetition is repeat, repeat-x, repeat-y or no-repeat, not {name:?}"
            )),
        }
    }
}

/// A pattern's pixels (premultiplied RGBA), how it repeats and the transform
/// `setTransform` gave it, shared by the pattern object and any paint using it
/// (the transform stays live on the paint, as a browser's CanvasPattern does).
#[derive(Debug)]
struct PatternData {
    pixmap: Pixmap,
    repetition: PatternRepeat,
    transform: Mutex<Transform>,
}

/// A `CanvasPattern` (`createPattern`): a texture's pixels tiled as a paint.
#[class]
pub struct NativeCanvasPattern {
    data: Arc<PatternData>,
}

#[class]
impl NativeCanvasPattern {
    /// A pattern of decoded image `bitmap`'s pixels, repeated as `repeating`
    /// says (`repeat`, `repeat-x`, `repeat-y` or `no-repeat`).
    pub fn new(bitmap: &NativeImageBitmap, repetition: String) -> Result<Self, String> {
        let repetition = PatternRepeat::parse(&repetition)?;
        let image = bitmap.pixels()?;
        let mut data = Vec::with_capacity(image.as_raw().len());
        for px in image.as_raw().as_chunks::<4>().0 {
            let [r, g, b, a] = *px;
            data.extend_from_slice(&[at_alpha(r, a), at_alpha(g, a), at_alpha(b, a), a]);
        }
        let size = IntSize::from_wh(image.width(), image.height())
            .ok_or_else(|| "createPattern: the image is empty".to_owned())?;
        let pixmap = Pixmap::from_vec(data, size)
            .ok_or_else(|| "createPattern: the image's pixels are not a pixmap".to_owned())?;
        Ok(Self {
            data: Arc::new(PatternData {
                pixmap,
                repetition,
                transform: Mutex::new(Transform::identity()),
            }),
        })
    }

    /// A pattern of another canvas's pixels as they are now (a snapshot, as
    /// a browser's `createPattern(canvas, ...)` takes).
    pub fn from_canvas_2d(canvas: &NativeCanvas2D, repetition: String) -> Result<Self, String> {
        let repetition = PatternRepeat::parse(&repetition)?;
        let pixmap = canvas
            .pixmap
            .clone()
            .ok_or_else(|| "createPattern: the canvas has no pixels".to_owned())?;
        Ok(Self {
            data: Arc::new(PatternData {
                pixmap,
                repetition,
                transform: Mutex::new(Transform::identity()),
            }),
        })
    }

    /// `CanvasPattern.setTransform(a, b, c, d, e, f)`: maps the pattern's
    /// pixels into user space, as a canvas's does. A non-finite matrix is ignored.
    pub fn set_transform(&self, a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) {
        if let (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) = (
            finite(a),
            finite(b),
            finite(c),
            finite(d),
            finite(e),
            finite(f),
        ) {
            *self
                .data
                .transform
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                Transform::from_row(a, b, c, d, e, f);
        }
    }
}

/// `fillStyle` or `strokeStyle`: a color, a gradient, or a pattern in user
/// space (the current transform maps it when drawing, as a canvas does).
#[derive(Clone, Debug)]
enum PaintStyle {
    Solid(Rgba),
    Linear {
        start: (f32, f32),
        end: (f32, f32),
        stops: Vec<Stop>,
    },
    Radial {
        start: (f32, f32),
        r0: f32,
        end: (f32, f32),
        r1: f32,
        stops: Vec<Stop>,
    },
    Pattern(Arc<PatternData>),
}

impl PartialEq for PaintStyle {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (PaintStyle::Solid(a), PaintStyle::Solid(b)) => a == b,
            (
                PaintStyle::Linear {
                    start: a_start,
                    end: a_end,
                    stops: a_stops,
                },
                PaintStyle::Linear {
                    start: b_start,
                    end: b_end,
                    stops: b_stops,
                },
            ) => a_start == b_start && a_end == b_end && a_stops == b_stops,
            (
                PaintStyle::Radial {
                    start: a_start,
                    r0: a_r0,
                    end: a_end,
                    r1: a_r1,
                    stops: a_stops,
                },
                PaintStyle::Radial {
                    start: b_start,
                    r0: b_r0,
                    end: b_end,
                    r1: b_r1,
                    stops: b_stops,
                },
            ) => {
                a_start == b_start
                    && a_r0 == b_r0
                    && a_end == b_end
                    && a_r1 == b_r1
                    && a_stops == b_stops
            }
            (PaintStyle::Pattern(a), PaintStyle::Pattern(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl PaintStyle {
    /// The gradient of `json` ({ kind: "linear", x0, y0, x1, y1, stops: [{
    /// offset, color }] } or { kind: "radial", x0, y0, r0, x1, y1, r1,
    /// stops }); `Err` for what a canvas throws for (a negative radius) or
    /// for what is not a gradient at all. Offsets outside `0.0..=1.0` are
    /// clamped, and the stops sorted.
    fn parse_gradient(json: &str) -> Result<PaintStyle, String> {
        let desc: GradientDesc = serde_json::from_str(json)
            .map_err(|e| format!("not a gradient ({{ kind, .., stops }}): {e}"))?;
        let parse_stops = |stops: Vec<StopDesc>| -> Result<Vec<Stop>, String> {
            if stops.is_empty() {
                return Err("a gradient has at least one color stop".to_owned());
            }
            let mut stops: Vec<Stop> = stops
                .into_iter()
                .map(|stop| {
                    if !stop.offset.is_finite() {
                        return Err("a color stop's offset is a number".to_owned());
                    }
                    Ok(Stop {
                        offset: stop.offset.clamp(0.0, 1.0) as f32,
                        color: parse_color(&stop.color).ok_or_else(|| {
                            format!("a color stop's color is not a CSS color: {:?}", stop.color)
                        })?,
                    })
                })
                .collect::<Result<_, _>>()?;
            stops.sort_by(|a, b| a.offset.total_cmp(&b.offset));
            Ok(stops)
        };
        match desc {
            GradientDesc::Linear {
                x0,
                y0,
                x1,
                y1,
                stops,
            } => {
                let (Some(x0), Some(y0), Some(x1), Some(y1)) =
                    (finite(x0), finite(y0), finite(x1), finite(y1))
                else {
                    return Err("a gradient's points are finite numbers".to_owned());
                };
                Ok(PaintStyle::Linear {
                    start: (x0, y0),
                    end: (x1, y1),
                    stops: parse_stops(stops)?,
                })
            }
            GradientDesc::Radial {
                x0,
                y0,
                r0,
                x1,
                y1,
                r1,
                stops,
            } => {
                let (Some(x0), Some(y0), Some(r0), Some(x1), Some(y1), Some(r1)) = (
                    finite(x0),
                    finite(y0),
                    finite(r0),
                    finite(x1),
                    finite(y1),
                    finite(r1),
                ) else {
                    return Err("a gradient's points and radii are finite numbers".to_owned());
                };
                if r0 < 0.0 || r1 < 0.0 {
                    return Err("a gradient's radius is not negative".to_owned());
                }
                Ok(PaintStyle::Radial {
                    start: (x0, y0),
                    r0,
                    end: (x1, y1),
                    r1,
                    stops: parse_stops(stops)?,
                })
            }
        }
    }

    /// As a `tiny-skia` paint, in user space; a degenerate gradient (a
    /// linear one from a point to itself, a radial one of one point) paints
    /// nothing, as a canvas's does. A pattern borrows its pixels for the
    /// paint's lifetime (the data is immutable; only its transform changes).
    fn paint<'a>(&'a self) -> Paint<'a> {
        let shader: Shader<'a> = match self {
            PaintStyle::Solid(rgba) => Shader::SolidColor(color(*rgba)),
            PaintStyle::Linear { start, end, stops } if *start != *end => {
                linear_shader(*start, *end, stops).unwrap_or_else(transparent)
            }
            PaintStyle::Radial {
                start,
                r0,
                end,
                r1,
                stops,
            } if !(*start == *end && *r0 == *r1) => {
                radial_shader(*start, *r0, *end, *r1, stops).unwrap_or_else(transparent)
            }
            PaintStyle::Pattern(data) => {
                let transform = *data
                    .transform
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let spread = match data.repetition {
                    PatternRepeat::NoRepeat => SpreadMode::Pad,
                    PatternRepeat::Repeat | PatternRepeat::RepeatX | PatternRepeat::RepeatY => {
                        SpreadMode::Repeat
                    }
                };
                Pattern::new(
                    data.pixmap.as_ref(),
                    spread,
                    FilterQuality::Bilinear,
                    1.0,
                    transform,
                )
            }
            // A degenerate gradient paints nothing, whatever its stops.
            _ => transparent(),
        };
        Paint {
            shader,
            ..Paint::default()
        }
    }

    /// The color at user-space `(x, y)`: a solid's own, or the gradient's
    /// stops interpolated there (for a glyph that is an alpha mask, which
    /// the shader cannot paint through).
    fn sample(&self, x: f32, y: f32) -> Color {
        match self {
            PaintStyle::Solid(rgba) => color(*rgba),
            PaintStyle::Linear { start, end, stops } => {
                let (dx, dy) = (end.0 - start.0, end.1 - start.1);
                let length = dx * dx + dy * dy;
                let t = if length == 0.0 {
                    0.0
                } else {
                    (((x - start.0) * dx + (y - start.1) * dy) / length).clamp(0.0, 1.0)
                };
                sample_stops(stops, t)
            }
            PaintStyle::Radial {
                start,
                r0,
                end,
                r1,
                stops,
            } => {
                // The parameter of the circle (between the two) through the
                // point: the quadratic of its center and radius along the axis.
                let (dx, dy) = (end.0 - start.0, end.1 - start.1);
                let dr = r1 - r0;
                let (px, py) = (x - start.0, y - start.1);
                let a = dx * dx + dy * dy - dr * dr;
                let b = 2.0 * (px * dx + py * dy - dr * r0);
                let c = px * px + py * py - r0 * r0;
                let t = if a.abs() < 1e-6 {
                    if b.abs() < 1e-6 {
                        f32::from(c > 0.0)
                    } else {
                        -c / b
                    }
                } else {
                    let discriminant = b * b - 4.0 * a * c;
                    if discriminant < 0.0 {
                        0.0
                    } else {
                        let root = discriminant.sqrt();
                        // The smaller root: where the growing circle reaches it.
                        ((-b - root) / (2.0 * a)).min((-b + root) / (2.0 * a))
                    }
                };
                sample_stops(stops, t.clamp(0.0, 1.0))
            }
            PaintStyle::Pattern(data) => {
                let width = data.pixmap.width() as i32;
                let height = data.pixmap.height() as i32;
                if width == 0 || height == 0 {
                    return Color::TRANSPARENT;
                }
                let transform = *data
                    .transform
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let Some(inverse) = transform.invert() else {
                    return Color::TRANSPARENT;
                };
                let point = Point::from_xy(x, y);
                let mut mapped = point;
                inverse.map_point(&mut mapped);
                let wrap = |value: f32, size: i32| -> Option<u32> {
                    let whole = value.floor() as i32;
                    let wrapped = match data.repetition {
                        PatternRepeat::NoRepeat => {
                            if whole < 0 || whole >= size {
                                return None;
                            }
                            whole
                        }
                        PatternRepeat::RepeatX | PatternRepeat::RepeatY if size <= 0 => {
                            return None;
                        }
                        _ => whole.rem_euclid(size),
                    };
                    Some(wrapped as u32)
                };
                let (Some(px), Some(py)) = (wrap(mapped.x, width), wrap(mapped.y, height)) else {
                    return Color::TRANSPARENT;
                };
                let raw = &data.pixmap.data()[((py as usize) * width as usize + px as usize) * 4..];
                let [r, g, b, a] = [raw[0], raw[1], raw[2], raw[3]];
                let straight = |channel: u8| -> u8 {
                    if a == 0 {
                        0
                    } else {
                        ((u32::from(channel) * 255 + u32::from(a) / 2) / u32::from(a)).min(255)
                            as u8
                    }
                };
                Color::from_rgba8(straight(r), straight(g), straight(b), a)
            }
        }
    }

    /// Whether nothing drawn with it shows.
    fn is_invisible(&self) -> bool {
        let clear = |stops: &[Stop]| stops.iter().all(|stop| stop.color[3] == 0);
        match self {
            PaintStyle::Solid([_, _, _, 0]) => true,
            PaintStyle::Solid(_) => false,
            PaintStyle::Linear { start, end, stops } => start == end || clear(stops),
            PaintStyle::Radial {
                start,
                r0,
                end,
                r1,
                stops,
            } => (start == end && r0 == r1) || clear(stops),
            PaintStyle::Pattern(data) => data.pixmap.width() == 0 || data.pixmap.height() == 0,
        }
    }
}

/// The stops' color at `t`, interpolated straight, as the shaders do.
fn sample_stops(stops: &[Stop], t: f32) -> Color {
    let first = &stops[0];
    let last = &stops[stops.len() - 1];
    let (a, b) = if t <= first.offset {
        (first, first)
    } else if t >= last.offset {
        (last, last)
    } else {
        let next = stops
            .iter()
            .position(|stop| stop.offset >= t)
            .unwrap_or(stops.len() - 1);
        (&stops[next - 1], &stops[next])
    };
    if a.offset == b.offset {
        return color(b.color);
    }
    let k = (t - a.offset) / (b.offset - a.offset);
    let mix = |x: u8, y: u8| (f32::from(x) + (f32::from(y) - f32::from(x)) * k).round() as u8;
    let [ar, ag, ab, aa] = a.color;
    let [br, bg, bb, ba] = b.color;
    Color::from_rgba8(mix(ar, br), mix(ag, bg), mix(ab, bb), mix(aa, ba))
}

fn gradient_stops(stops: &[Stop]) -> Vec<GradientStop> {
    stops
        .iter()
        .map(|stop| GradientStop::new(stop.offset, color(stop.color)))
        .collect()
}

fn linear_shader(start: (f32, f32), end: (f32, f32), stops: &[Stop]) -> Option<Shader<'static>> {
    tiny_skia::LinearGradient::new(
        Point::from_xy(start.0, start.1),
        Point::from_xy(end.0, end.1),
        gradient_stops(stops),
        SpreadMode::Pad,
        Transform::identity(),
    )
}

fn radial_shader(
    start: (f32, f32),
    r0: f32,
    end: (f32, f32),
    r1: f32,
    stops: &[Stop],
) -> Option<Shader<'static>> {
    tiny_skia::RadialGradient::new(
        Point::from_xy(start.0, start.1),
        r0,
        Point::from_xy(end.0, end.1),
        r1,
        gradient_stops(stops),
        SpreadMode::Pad,
        Transform::identity(),
    )
}

/// A paint that draws nothing.
fn transparent() -> Shader<'static> {
    Shader::SolidColor(Color::from_rgba8(0, 0, 0, 0))
}

/// How a drawing combines with the destination pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum CompositeOp {
    #[default]
    SourceOver,
    Copy,
}

/// The Canvas 2D drawing state a text needs.
#[derive(Clone, Debug, PartialEq)]
struct CanvasState {
    transform: Transform,
    font: FontSpec,
    text_baseline: TextBaseline,
    text_align: TextAlign,
    fill: PaintStyle,
    stroke: PaintStyle,
    line_width: f32,
    line_cap: LineCap,
    line_join: LineJoin,
    miter_limit: f32,
    shadow_color: Rgba,
    shadow_blur: f32,
    shadow_offset_x: f32,
    shadow_offset_y: f32,
    letter_spacing: f32,
    composite: CompositeOp,
}

impl Default for CanvasState {
    fn default() -> Self {
        CanvasState {
            transform: Transform::identity(),
            font: FontSpec::default(),
            text_baseline: TextBaseline::Alphabetic,
            text_align: TextAlign::Start,
            fill: PaintStyle::Solid(BLACK),
            stroke: PaintStyle::Solid(BLACK),
            line_width: 1.0,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Miter,
            miter_limit: 10.0,
            shadow_color: [0, 0, 0, 0],
            shadow_blur: 0.0,
            shadow_offset_x: 0.0,
            shadow_offset_y: 0.0,
            letter_spacing: 0.0,
            composite: CompositeOp::SourceOver,
        }
    }
}

impl CanvasState {
    /// Whether a drawing casts a shadow: per the HTML Canvas 2D spec,
    /// only when `shadowColor` has non-zero alpha and `shadowBlur > 0`
    /// or either offset is non-zero.
    fn casts_shadow(&self) -> bool {
        self.shadow_color[3] > 0
            && (self.shadow_blur > 0.0
                || self.shadow_offset_x != 0.0
                || self.shadow_offset_y != 0.0)
    }

    /// The stroke `strokeText` draws with.
    fn stroke(&self) -> Stroke {
        Stroke {
            width: self.line_width,
            miter_limit: self.miter_limit,
            line_cap: self.line_cap,
            line_join: self.line_join,
            dash: None,
        }
    }
}

// --- Shaping ---------------------------------------------------------------------------------

/// A text shaped and laid out on one line, with its font's box.
struct Shaped {
    line: LayoutLine,
    /// How far the font's box rises over the alphabetic baseline, in pixels.
    ascent: f32,
    /// How far it sinks under it.
    descent: f32,
    /// The stroke width synthetic bold adds around every glyph outline, in
    /// pixels; zero when the matched face already has the requested weight.
    fake_bold_width: f32,
}

/// The stroke width Skia adds to a glyph for synthetic bold
/// (`SkStdFakeBoldInterp` in `SkScalerContext`): linearly from `size / 24`
/// at 9px to `size / 32` at 36px and beyond.
fn fake_bold_width(size: f32) -> f32 {
    if !size.is_finite() || size <= 0.0 {
        return 0.0;
    }
    let factor = if size <= 9.0 {
        1.0 / 24.0
    } else if size >= 36.0 {
        1.0 / 32.0
    } else {
        let t = (size - 9.0) / 27.0;
        (1.0 / 24.0) + ((1.0 / 32.0) - (1.0 / 24.0)) * t
    };
    size * factor
}

/// The text a canvas draws: its ASCII whitespace (a tab, a newline) as
/// spaces, as `fillText` reads it.
fn canvas_text(text: &str) -> Cow<'_, str> {
    let is_other_whitespace = |c: char| matches!(c, '\t' | '\n' | '\r' | '\x0c');
    if text.contains(is_other_whitespace) {
        Cow::Owned(
            text.chars()
                .map(|c| if is_other_whitespace(c) { ' ' } else { c })
                .collect(),
        )
    } else {
        Cow::Borrowed(text)
    }
}

/// Shapes one run of `text` in a family at a size, tracking it by
/// `letter_spacing` pixels after every glyph (the last one too, as a
/// canvas's `letterSpacing` does, which is why PixiJS takes one spacing off
/// a measured width).
fn shape_segment(
    font_system: &mut FontSystem,
    text: &str,
    family: Family<'_>,
    weight: u16,
    style: Style,
    size: f32,
    letter_spacing: f32,
) -> LayoutLine {
    let tracking = if size > 0.0 {
        letter_spacing / size
    } else {
        0.0
    };
    let attrs = Attrs::new()
        .family(family)
        .weight(Weight(weight))
        .style(style)
        .stretch(Stretch::Normal)
        .letter_spacing(tracking);
    let attrs_list = AttrsList::new(&attrs);
    let shaped = ShapeLine::new(font_system, text, &attrs_list, Shaping::Advanced, 0);
    shaped
        .layout(size, None, Wrap::None, None, None, Hinting::Disabled)
        .into_iter()
        .next()
        .unwrap_or_else(empty_line)
}

/// Whether a character is a combining mark (kept with the letter it
/// follows when splitting small-caps runs).
fn is_combining(c: char) -> bool {
    matches!(
        u32::from(c),
        0x0300..=0x036f
            | 0x1ab0..=0x1aff
            | 0x1dc0..=0x1dff
            | 0x20d0..=0x20ff
            | 0xfe00..=0xfe0f
            | 0xfe20..=0xfe2f
            | 0xe0100..=0xe01ef
    )
}

/// Resolves `font` to its selected face and font box metrics, cached by its
/// canonical CSS string so repeated measurements of the same font do not
/// rescan the font database.
fn resolve_font(font_system: &mut FontSystem, font: &FontSpec) -> Arc<ResolvedFont> {
    let key = font.to_css();
    if let Ok(cache) = RESOLVED_FONTS.lock()
        && let Some(hit) = cache.get(key)
    {
        return hit.clone();
    }
    let selected = select_face(font_system, font);
    let face_id = selected.as_ref().map(|face| face.id);
    let weight = selected.as_ref().map_or(font.weight, |face| face.weight);
    let (ascent, descent) = font_box(font_system, face_id, weight, font);
    let resolved = Arc::new(ResolvedFont {
        selected,
        ascent,
        descent,
    });
    if let Ok(mut cache) = RESOLVED_FONTS.lock() {
        if cache.len() >= RESOLVED_FONTS_LIMIT {
            cache.clear();
        }
        cache.insert(key.to_owned(), resolved.clone());
    }
    resolved
}

/// Shapes `text` (one line) in `font`, tracking it by `letter_spacing`
/// pixels after every glyph. With `small-caps`, lowercase letters are
/// shaped as their uppercase at 0.7 of the size, rounded to whole pixels as
/// Chromium does, with the exact same advances and metrics the drawing uses.
fn shape_text(
    font_system: &mut FontSystem,
    text: &str,
    font: &FontSpec,
    letter_spacing: f32,
) -> Shaped {
    let resolved = resolve_font(font_system, font);
    let selected = resolved.selected.as_ref();
    let family_owned = match selected {
        Some(face) => FamilyOwned::new(Family::Name(&face.family)),
        None => FamilyOwned::new(Family::SansSerif),
    };
    let weight = selected.map_or(font.weight, |face| face.weight);
    let family = family_owned.as_family();

    let line = if font.small_caps {
        let small_size = (font.size * 0.7).round();
        let small_size = if small_size > 0.0 {
            small_size
        } else {
            font.size
        };
        let mut segments: Vec<(bool, String)> = Vec::new();
        let push = |segments: &mut Vec<(bool, String)>, small: bool, ch: char| {
            if let Some((last_small, run)) = segments.last_mut()
                && *last_small == small
            {
                run.push(ch);
                return;
            }
            segments.push((small, ch.to_string()));
        };
        for c in text.chars() {
            if is_combining(c) && !segments.is_empty() {
                segments.last_mut().expect("non-empty").1.push(c);
            } else if c.is_lowercase() {
                for upper in c.to_uppercase() {
                    push(&mut segments, true, upper);
                }
            } else {
                push(&mut segments, false, c);
            }
        }
        let mut line = empty_line();
        let mut pen_x = 0.0;
        for (small, run) in segments {
            let size = if small { small_size } else { font.size };
            let segment = shape_segment(
                font_system,
                &run,
                family,
                weight,
                font.style,
                size,
                letter_spacing,
            );
            let advance = segment.w;
            for mut glyph in segment.glyphs {
                glyph.x += pen_x;
                line.glyphs.push(glyph);
            }
            pen_x += advance;
        }
        line.w = pen_x;
        line
    } else {
        shape_segment(
            font_system,
            text,
            family,
            weight,
            font.style,
            font.size,
            letter_spacing,
        )
    };
    let (ascent, descent) = (resolved.ascent, resolved.descent);
    let fake_bold = selected.is_some_and(|face| face.fake_bold);
    Shaped {
        line,
        ascent,
        descent,
        fake_bold_width: if fake_bold {
            fake_bold_width(font.size)
        } else {
            0.0
        },
    }
}

/// An empty line: what no text lays out to.
fn empty_line() -> LayoutLine {
    LayoutLine {
        w: 0.0,
        max_ascent: 0.0,
        max_descent: 0.0,
        line_height_opt: None,
        glyphs: Vec::new(),
        decorations: Vec::new(),
    }
}

/// The font's box for the chosen face: `(ascent, descent)` in pixels, from
/// the font's own metrics as browsers read them (hhea, or the typo metrics a
/// font marks as the ones to use). A font with no face at all gives the em
/// square's usual share.
fn font_box(
    font_system: &mut FontSystem,
    face_id: Option<cosmic_text::fontdb::ID>,
    weight: u16,
    font: &FontSpec,
) -> (f32, f32) {
    let face = face_id.and_then(|id| font_system.get_font(id, Weight(weight)));
    if let Some(face) = face {
        let metrics = face.metrics();
        let upem = f32::from(metrics.units_per_em);
        let (ascent, descent) = (metrics.ascent / upem, metrics.descent.abs() / upem);
        if ascent.is_finite() && descent.is_finite() && ascent > 0.0 && descent >= 0.0 {
            return (ascent * font.size, descent * font.size);
        }
    }
    (0.8 * font.size, 0.2 * font.size)
}

// --- A drawn text ----------------------------------------------------------------------------

/// How the current transform scales, along each axis.
struct DeviceScale {
    x: f32,
    y: f32,
}

impl DeviceScale {
    fn of(transform: Transform) -> Self {
        let length = |a: f32, b: f32| (a * a + b * b).sqrt();
        DeviceScale {
            x: length(transform.sx, transform.ky),
            y: length(transform.kx, transform.sy),
        }
    }

    /// Whether the transform is a uniform scale (a translation aside), so
    /// an image scaled by it is drawn one pixel per device pixel.
    fn is_uniform(&self, transform: Transform) -> bool {
        transform.kx == 0.0
            && transform.ky == 0.0
            && (self.x - self.y).abs() <= 0.001 * self.x.abs().max(1.0)
    }

    /// The pixels per user unit to scale a bitmap glyph at: the device
    /// scale when uniform, the larger axis otherwise (so nothing is
    /// undersampled); 1 for a transform that flattens the text away.
    fn for_bitmaps(&self, transform: Transform) -> f32 {
        let scale = if self.is_uniform(transform) {
            self.x
        } else {
            self.x.max(self.y)
        };
        if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        }
    }
}

/// A glyph that is an image: a color glyph (emoji) or an alpha mask.
struct GlyphImage {
    /// Premultiplied, as `tiny-skia` draws it: a color glyph's own colors,
    /// a mask's coverage through the paint. Shared when the glyph came from
    /// the raster cache.
    pixmap: Arc<Pixmap>,
    /// The pixels per user unit it was scaled at.
    scale: f32,
    /// Its left edge from the glyph's origin, in its pixels.
    left: f32,
    /// Its top edge over the origin, in its pixels.
    top: f32,
    /// The glyph's origin in user space.
    pen: Point,
}

impl GlyphImage {
    /// Its bounds in user space.
    fn bounds(&self) -> Option<Rect> {
        Rect::from_xywh(
            self.pen.x + self.left / self.scale,
            self.pen.y - self.top / self.scale,
            self.pixmap.width() as f32 / self.scale,
            self.pixmap.height() as f32 / self.scale,
        )
    }
}

/// A text to draw: its glyphs' outlines as one path, and the glyphs with
/// no outline as images, placed in user space.
struct TextRun {
    path: Option<Path>,
    images: Vec<GlyphImage>,
    /// The bounds of everything drawn, user space.
    bounds: Option<Rect>,
    /// The synthetic-bold stroke width in pixels, zero when the run is not
    /// fake-bold.
    fake_bold_width: f32,
}

impl TextRun {
    fn is_empty(&self) -> bool {
        self.path.is_none() && self.images.is_empty()
    }

    /// A run of one rectangle (for `fillRect`).
    fn rect(rect: Rect) -> Self {
        TextRun {
            path: Some(PathBuilder::from_rect(rect)),
            images: Vec::new(),
            bounds: Some(rect),
            fake_bold_width: 0.0,
        }
    }

    /// A run of one path (the current path, for `fill` and `stroke`).
    fn path(path: Path) -> Self {
        TextRun {
            bounds: Some(path.bounds()),
            path: Some(path),
            images: Vec::new(),
            fake_bold_width: 0.0,
        }
    }
}

/// One pre-extracted swash outline command, in the y-up pixel space of its
/// font size (before placement by the pen, y-down flip or synthetic italic).
#[derive(Clone, Copy, Debug)]
enum GlyphCommand {
    MoveTo(f32, f32),
    LineTo(f32, f32),
    QuadTo(f32, f32, f32, f32),
    CurveTo(f32, f32, f32, f32, f32, f32),
    Close,
}

/// What determines a scaled glyph outline: its face, weight along the
/// variable axis, glyph id and font size. The canvas transform does not
/// affect it: glyph outlines are scaled at the font size and placed by the
/// glyph's pen, so transforms only move the pen/path later.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GlyphOutlineKey {
    font_id: cosmic_text::fontdb::ID,
    weight: u16,
    glyph_id: u16,
    size_bits: u32,
}

/// A glyph's outline at one font size, pre-extracted from swash, with its
/// control-point bounds in swash space (`[x_min, x_max, y_min, y_max]`, y up)
/// both plain and with the synthesized italic shear.
struct GlyphOutline {
    commands: Vec<GlyphCommand>,
    plain_bounds: Option<[f32; 4]>,
    italic_bounds: Option<[f32; 4]>,
}

/// Which swash source a raster glyph came from: color outline/bitmap first,
/// or an alpha bitmap strike.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum GlyphRasterKind {
    Color,
    Bitmap,
}

/// What determines a swash-rendered color or bitmap glyph: the face, weight,
/// glyph id, effective raster pixel size (which includes the canvas
/// transform's bitmap scale for drawn text) and source kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GlyphRasterKey {
    kind: GlyphRasterKind,
    font_id: cosmic_text::fontdb::ID,
    weight: u16,
    glyph_id: u16,
    size_bits: u32,
}

/// The pixels of a rendered raster glyph: a color glyph's premultiplied
/// pixmap (paint-independent), or a mask's raw coverage to be colored through
/// the current paint at its pen.
enum GlyphPixels {
    Color(Arc<Pixmap>),
    Mask(Arc<[u8]>),
}

/// A swash-rendered color or bitmap glyph at one raster pixel size, with the
/// placement metrics swash reports for that size.
struct RasterGlyph {
    width: u32,
    height: u32,
    left: i32,
    top: i32,
    pixels: GlyphPixels,
}

/// The scaled outline of `glyph_id` at `size` pixels, cached by face, weight,
/// glyph and size; `None` when there is no outline (an image glyph or a
/// missing glyph), cached too so repeated draws do not retry swash.
fn glyph_outline(
    font_system: &mut FontSystem,
    scale: &mut ScaleContext,
    font_id: cosmic_text::fontdb::ID,
    weight: Weight,
    glyph_id: u16,
    size: f32,
) -> Option<Arc<GlyphOutline>> {
    let key = GlyphOutlineKey {
        font_id,
        weight: weight.0,
        glyph_id,
        size_bits: size.to_bits(),
    };
    if let Ok(cache) = GLYPH_CACHE.lock()
        && let Some(hit) = cache.outlines.get(&key)
    {
        return hit.clone();
    }
    let computed = (|| {
        let face = font_system.get_font(font_id, weight)?;
        let swash = face.as_swash();
        let mut scaler = scaler_for(scale, swash, weight, size);
        let outline = scaler.scale_outline(glyph_id)?;
        let mut commands = Vec::new();
        for command in outline.path().commands() {
            commands.push(match command {
                Command::MoveTo(p) => GlyphCommand::MoveTo(p.x, p.y),
                Command::LineTo(p) => GlyphCommand::LineTo(p.x, p.y),
                Command::QuadTo(c, p) => GlyphCommand::QuadTo(c.x, c.y, p.x, p.y),
                Command::CurveTo(c1, c2, p) => {
                    GlyphCommand::CurveTo(c1.x, c1.y, c2.x, c2.y, p.x, p.y)
                }
                Command::Close => GlyphCommand::Close,
            });
        }
        if commands.is_empty() {
            return None;
        }
        let points = outline.points();
        let bounds = if points.is_empty() {
            None
        } else {
            let mut x0 = f32::INFINITY;
            let mut x1 = f32::NEG_INFINITY;
            let mut y0 = f32::INFINITY;
            let mut y1 = f32::NEG_INFINITY;
            let mut italic_x0 = f32::INFINITY;
            let mut italic_x1 = f32::NEG_INFINITY;
            for point in points {
                x0 = x0.min(point.x);
                x1 = x1.max(point.x);
                y0 = y0.min(point.y);
                y1 = y1.max(point.y);
                let lean = point.x + point.y * TAN_14;
                italic_x0 = italic_x0.min(lean);
                italic_x1 = italic_x1.max(lean);
            }
            Some(([x0, x1, y0, y1], [italic_x0, italic_x1, y0, y1]))
        };
        let (plain_bounds, italic_bounds) = match bounds {
            Some((plain, italic)) => (Some(plain), Some(italic)),
            None => (None, None),
        };
        Some(Arc::new(GlyphOutline {
            commands,
            plain_bounds,
            italic_bounds,
        }))
    })();
    if let Ok(mut cache) = GLYPH_CACHE.lock() {
        cache.insert_outline(key, computed.clone());
    }
    computed
}

/// Swash renders `glyph_id` at `size` raster pixels as a color glyph (color
/// outlines then color bitmaps) or an alpha bitmap strike, cached by face,
/// weight, glyph, raster size and kind. `None` (cached too) when swash has no
/// usable image; a subpixel mask is unusable as a canvas glyph image.
fn glyph_raster(
    font_system: &mut FontSystem,
    scale: &mut ScaleContext,
    font_id: cosmic_text::fontdb::ID,
    weight: Weight,
    glyph_id: u16,
    size: f32,
    kind: GlyphRasterKind,
) -> Option<Arc<RasterGlyph>> {
    let key = GlyphRasterKey {
        kind,
        font_id,
        weight: weight.0,
        glyph_id,
        size_bits: size.to_bits(),
    };
    if let Ok(cache) = GLYPH_CACHE.lock()
        && let Some(hit) = cache.rasters.get(&key)
    {
        return hit.clone();
    }
    let computed = (|| {
        let face = font_system.get_font(font_id, weight)?;
        let swash = face.as_swash();
        let mut scaler = scaler_for(scale, swash, weight, size);
        let image = match kind {
            GlyphRasterKind::Color => Render::new(&[
                Source::ColorOutline(0),
                Source::ColorBitmap(StrikeWith::BestFit),
            ])
            .format(Format::Alpha)
            .render(&mut scaler, glyph_id)?,
            GlyphRasterKind::Bitmap => Render::new(&[Source::Bitmap(StrikeWith::BestFit)])
                .format(Format::Alpha)
                .render(&mut scaler, glyph_id)?,
        };
        let (width, height) = (image.placement.width, image.placement.height);
        if width == 0 || height == 0 {
            return None;
        }
        let pixels = match image.content {
            Content::Color => {
                let mut data = Vec::with_capacity(image.data.len());
                for px in image.data.as_chunks::<4>().0 {
                    let [r, g, b, alpha] = *px;
                    data.extend_from_slice(&[
                        at_alpha(r, alpha),
                        at_alpha(g, alpha),
                        at_alpha(b, alpha),
                        alpha,
                    ]);
                }
                let size = IntSize::from_wh(width, height)?;
                let pixmap = Pixmap::from_vec(data, size)?;
                GlyphPixels::Color(Arc::new(pixmap))
            }
            Content::Mask => GlyphPixels::Mask(Arc::from(image.data.as_slice())),
            Content::SubpixelMask => return None,
        };
        Some(Arc::new(RasterGlyph {
            width,
            height,
            left: image.placement.left,
            top: image.placement.top,
            pixels,
        }))
    })();
    if let Ok(mut cache) = GLYPH_CACHE.lock() {
        cache.insert_raster(key, computed.clone());
    }
    computed
}

/// An image glyph placed for drawing from a cached raster: its color
/// pixels shared, or a mask's coverage colored through `paint` at `pen` and
/// scaled by `scale` pixels per user unit.
fn glyph_image_from_raster(
    raster: &RasterGlyph,
    paint: &PaintStyle,
    pen: Point,
    scale: f32,
) -> Option<GlyphImage> {
    let pixmap = match &raster.pixels {
        GlyphPixels::Color(pixmap) => Arc::clone(pixmap),
        GlyphPixels::Mask(mask) => {
            let (width, height) = (raster.width, raster.height);
            let mut data = Vec::with_capacity((width * height * 4) as usize);
            for (index, value) in mask.iter().enumerate() {
                let (x, y) = (index % width as usize, index / width as usize);
                let user = Point::from_xy(
                    pen.x + (raster.left as f32 + x as f32 + 0.5) / scale,
                    pen.y + (-(raster.top as f32) + y as f32 + 0.5) / scale,
                );
                let mut sampled = paint.sample(user.x, user.y);
                sampled.apply_opacity(f32::from(*value) / 255.0);
                let px = sampled.premultiply().to_color_u8();
                data.extend_from_slice(&[px.red(), px.green(), px.blue(), px.alpha()]);
            }
            let size = IntSize::from_wh(width, height)?;
            let pixmap = Pixmap::from_vec(data, size)?;
            Arc::new(pixmap)
        }
    };
    Some(GlyphImage {
        pixmap,
        scale,
        left: raster.left as f32,
        top: raster.top as f32,
        pen,
    })
}

/// The bounds a cached raster glyph occupies for measurement: the same box
/// [`GlyphImage`] reports, without converting its pixels.
fn raster_measure_bounds(raster: &RasterGlyph, pen: Point, scale: f32) -> Option<Rect> {
    Rect::from_xywh(
        pen.x + raster.left as f32 / scale,
        pen.y - raster.top as f32 / scale,
        raster.width as f32 / scale,
        raster.height as f32 / scale,
    )
}

/// What a laid-out line draws at `origin` under `transform`: every glyph's
/// outline appended to one path (to fill in one pass), and the glyphs with
/// no outline (color emoji, bitmap strikes) as images scaled for the
/// device, a mask colored through `paint`.
fn build_text_run(
    font_system: &mut FontSystem,
    scale: &mut ScaleContext,
    line: &LayoutLine,
    origin: Point,
    transform: Transform,
    paint: &PaintStyle,
    fake_bold_width: f32,
) -> TextRun {
    let device = DeviceScale::of(transform);
    let bitmap_scale = device.for_bitmaps(transform);
    let mut builder = PathBuilder::new();
    let mut images = Vec::new();
    let mut bounds = None;

    for glyph in &line.glyphs {
        let pen = Point::from_xy(
            origin.x + glyph.x + glyph.font_size * glyph.x_offset,
            origin.y + glyph.y - glyph.font_size * glyph.y_offset,
        );
        // A color glyph first, as an image at the device's scale: a bitmap
        // font's emoji carries a placeholder outline too, which must not win.
        let (color, bitmaps) = {
            let Some(face) = font_system.get_font(glyph.font_id, glyph.font_weight) else {
                continue;
            };
            let swash = face.as_swash();
            let scaler = scaler_for(scale, swash, glyph.font_weight, glyph.font_size);
            (
                scaler.has_color_outlines() || scaler.has_color_bitmaps(),
                scaler.has_bitmaps(),
            )
        };
        if color {
            let size = (glyph.font_size * bitmap_scale).max(1.0);
            if let Some(raster) = glyph_raster(
                font_system,
                scale,
                glyph.font_id,
                glyph.font_weight,
                glyph.glyph_id,
                size,
                GlyphRasterKind::Color,
            ) && let Some(glyph_image) =
                glyph_image_from_raster(&raster, paint, pen, size / glyph.font_size)
            {
                include(&mut bounds, glyph_image.bounds());
                images.push(glyph_image);
                continue;
            }
        }
        // The glyph's own outline, as vectors.
        let fake_italic = glyph.cache_key_flags.contains(CacheKeyFlags::FAKE_ITALIC);
        if let Some(outline) = glyph_outline(
            font_system,
            scale,
            glyph.font_id,
            glyph.font_weight,
            glyph.glyph_id,
            glyph.font_size,
        ) && append_outline_commands(&mut builder, &outline, pen, fake_italic)
        {
            continue;
        }
        // An alpha bitmap strike, as an image colored through the paint.
        if bitmaps {
            let size = (glyph.font_size * bitmap_scale).max(1.0);
            if let Some(raster) = glyph_raster(
                font_system,
                scale,
                glyph.font_id,
                glyph.font_weight,
                glyph.glyph_id,
                size,
                GlyphRasterKind::Bitmap,
            ) && let Some(glyph_image) =
                glyph_image_from_raster(&raster, paint, pen, size / glyph.font_size)
            {
                include(&mut bounds, glyph_image.bounds());
                images.push(glyph_image);
            }
        }
    }
    let path = builder.finish();
    include(&mut bounds, path.as_ref().map(Path::bounds));
    if fake_bold_width > 0.0 {
        let half = fake_bold_width / 2.0;
        let grow = |rect: Rect| {
            Rect::from_ltrb(
                rect.left() - half,
                rect.top() - half,
                rect.right() + half,
                rect.bottom() + half,
            )
            .unwrap_or(rect)
        };
        bounds = bounds.map(grow);
    }
    TextRun {
        path,
        images,
        bounds,
        fake_bold_width,
    }
}

/// Measures the ink bounds of a laid-out line without building glyph paths
/// or painting glyph images: outline glyphs use their cached scaled outline
/// bounds and image glyphs their cached rendered placement. This is what
/// `measureText` needs, and reuses the same glyph artifacts `fillText` does.
fn measure_run_ink(
    font_system: &mut FontSystem,
    scale: &mut ScaleContext,
    line: &LayoutLine,
    origin: Point,
    fake_bold_width: f32,
) -> Option<Rect> {
    let mut ink: Option<Rect> = None;
    for glyph in &line.glyphs {
        let pen = Point::from_xy(
            origin.x + glyph.x + glyph.font_size * glyph.x_offset,
            origin.y + glyph.y - glyph.font_size * glyph.y_offset,
        );
        let (color, bitmaps) = {
            let Some(face) = font_system.get_font(glyph.font_id, glyph.font_weight) else {
                continue;
            };
            let swash = face.as_swash();
            let scaler = scaler_for(scale, swash, glyph.font_weight, glyph.font_size);
            (
                scaler.has_color_outlines() || scaler.has_color_bitmaps(),
                scaler.has_bitmaps(),
            )
        };
        if color {
            let size = glyph.font_size.max(1.0);
            if let Some(raster) = glyph_raster(
                font_system,
                scale,
                glyph.font_id,
                glyph.font_weight,
                glyph.glyph_id,
                size,
                GlyphRasterKind::Color,
            ) && let Some(rect) = raster_measure_bounds(&raster, pen, size / glyph.font_size)
            {
                include(&mut ink, Some(rect));
                continue;
            }
        }
        let fake_italic = glyph.cache_key_flags.contains(CacheKeyFlags::FAKE_ITALIC);
        if let Some(outline) = glyph_outline(
            font_system,
            scale,
            glyph.font_id,
            glyph.font_weight,
            glyph.glyph_id,
            glyph.font_size,
        ) && let Some(bounds) = if fake_italic {
            outline.italic_bounds
        } else {
            outline.plain_bounds
        } {
            if let Some(rect) = Rect::from_ltrb(
                pen.x + bounds[0],
                pen.y - bounds[3],
                pen.x + bounds[1],
                pen.y - bounds[2],
            ) {
                include(&mut ink, Some(rect));
            }
            continue;
        }
        if bitmaps {
            let size = glyph.font_size.max(1.0);
            if let Some(raster) = glyph_raster(
                font_system,
                scale,
                glyph.font_id,
                glyph.font_weight,
                glyph.glyph_id,
                size,
                GlyphRasterKind::Bitmap,
            ) && let Some(rect) = raster_measure_bounds(&raster, pen, size / glyph.font_size)
            {
                include(&mut ink, Some(rect));
            }
        }
    }
    if fake_bold_width > 0.0 {
        let half = fake_bold_width / 2.0;
        ink = ink.map(|rect| {
            Rect::from_ltrb(
                rect.left() - half,
                rect.top() - half,
                rect.right() + half,
                rect.bottom() + half,
            )
            .unwrap_or(rect)
        });
    }
    ink
}

/// A scaler of `font` at `size` pixels, unhinted (the outlines are
/// transformed later), at `weight` along the variable axis where there is
/// one.
fn scaler_for<'a>(
    scale: &'a mut ScaleContext,
    font: swash::FontRef<'a>,
    weight: Weight,
    size: f32,
) -> swash::scale::Scaler<'a> {
    let mut builder = scale.builder(font).size(size).hint(false);
    if let Some(axis) = font.variations().find_by_tag(WGHT) {
        let value = f32::from(weight.0).clamp(axis.min_value(), axis.max_value());
        builder = builder.normalized_coords(font.variations().normalized_coords([(WGHT, value)]));
    }
    builder.build()
}

/// A cached outline's commands appended to `builder`, moved to `pen` and
/// turned y-down (swash's outlines are y-up), leaning right by the 14° of a
/// synthesized italic when `fake_italic`; whether any was appended.
fn append_outline_commands(
    builder: &mut PathBuilder,
    outline: &GlyphOutline,
    pen: Point,
    fake_italic: bool,
) -> bool {
    if outline.commands.is_empty() {
        return false;
    }
    let point = |x: f32, y: f32| {
        let lean = if fake_italic { y * TAN_14 } else { 0.0 };
        Point::from_xy(pen.x + x + lean, pen.y - y)
    };
    for command in &outline.commands {
        match *command {
            GlyphCommand::MoveTo(x, y) => {
                let p = point(x, y);
                builder.move_to(p.x, p.y);
            }
            GlyphCommand::LineTo(x, y) => {
                let p = point(x, y);
                builder.line_to(p.x, p.y);
            }
            GlyphCommand::QuadTo(cx, cy, x, y) => {
                let (c, p) = (point(cx, cy), point(x, y));
                builder.quad_to(c.x, c.y, p.x, p.y);
            }
            GlyphCommand::CurveTo(c1x, c1y, c2x, c2y, x, y) => {
                let (c1, c2, p) = (point(c1x, c1y), point(c2x, c2y), point(x, y));
                builder.cubic_to(c1.x, c1.y, c2.x, c2.y, p.x, p.y);
            }
            GlyphCommand::Close => builder.close(),
        }
    }
    true
}

/// A sub-rectangle of `source`, premultiplied as it is: copied pixel for
/// pixel when its edges are whole pixels, resampled otherwise.
fn crop_pixmap(source: PixmapRef, sx: f32, sy: f32, sw: f32, sh: f32) -> Option<Pixmap> {
    let whole = |value: f32| (value - value.round()).abs() < 0.001;
    if whole(sx) && whole(sy) && whole(sw) && whole(sh) {
        let (x, y) = (sx.round(), sy.round());
        let (w, h) = (sw.round(), sh.round());
        if x < 0.0 || y < 0.0 || w <= 0.0 || h <= 0.0 {
            return None;
        }
        let (x, y, w, h) = (x as usize, y as usize, w as u32, h as u32);
        if x + w as usize > source.width() as usize || y + h as usize > source.height() as usize {
            return None;
        }
        let mut data = Vec::with_capacity(w as usize * h as usize * 4);
        let stride = source.width() as usize * 4;
        for row in y..y + h as usize {
            let start = row * stride + x * 4;
            data.extend_from_slice(&source.data()[start..start + w as usize * 4]);
        }
        Pixmap::from_vec(data, IntSize::from_wh(w, h)?)
    } else {
        let out_w = sw.ceil().max(1.0) as u32;
        let out_h = sh.ceil().max(1.0) as u32;
        let mut out = Pixmap::new(out_w, out_h)?;
        let scale_x = out_w as f32 / sw;
        let scale_y = out_h as f32 / sh;
        let pattern = Transform::from_row(scale_x, 0.0, 0.0, scale_y, -sx * scale_x, -sy * scale_y);
        let paint = Paint {
            shader: Pattern::new(
                source,
                SpreadMode::Pad,
                FilterQuality::Bilinear,
                1.0,
                pattern,
            ),
            anti_alias: false,
            ..Paint::default()
        };
        let rect = Rect::from_xywh(0.0, 0.0, out_w as f32, out_h as f32)?;
        out.fill_rect(rect, &paint, Transform::identity(), None);
        Some(out)
    }
}

/// A source rectangle clipped to its image, with the destination rectangle
/// adjusted to the portion that remains.
struct ClippedPixmapDraw {
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
    dx: f32,
    dy: f32,
    dw: f32,
    dh: f32,
}

/// Clips source `(sx, sy, sw, sh)` of a `src_w × src_h` image to its bounds,
/// adjusting destination `(dx, dy, dw, dh)` to the remaining source portion;
/// `None` when nothing remains or the adjusted rectangle is not a finite
/// positive rect.
#[allow(clippy::too_many_arguments)]
fn clip_pixmap_draw(
    src_w: f32,
    src_h: f32,
    sx: f32,
    sy: f32,
    sw: f32,
    sh: f32,
    dx: f32,
    dy: f32,
    dw: f32,
    dh: f32,
) -> Option<ClippedPixmapDraw> {
    if sw <= 0.0 || sh <= 0.0 || dw <= 0.0 || dh <= 0.0 || src_w <= 0.0 || src_h <= 0.0 {
        return None;
    }
    let left = sx.max(0.0);
    let top = sy.max(0.0);
    let right = (sx + sw).min(src_w);
    let bottom = (sy + sh).min(src_h);
    if right <= left || bottom <= top {
        return None;
    }
    let u0 = (left - sx) / sw;
    let u1 = (right - sx) / sw;
    let v0 = (top - sy) / sh;
    let v1 = (bottom - sy) / sh;
    let (dx, dy) = (dx + u0 * dw, dy + v0 * dh);
    let (dw, dh) = ((u1 - u0) * dw, (v1 - v0) * dh);
    if ![dx, dy, dw, dh].iter().all(|value| value.is_finite()) || dw <= 0.0 || dh <= 0.0 {
        return None;
    }
    Some(ClippedPixmapDraw {
        left,
        top,
        right,
        bottom,
        dx,
        dy,
        dw,
        dh,
    })
}

/// Premultiplies the straight RGBA8 region `(x, y, width, height)` of `raw`
/// (a `raw_width`-wide image) into a tight pixmap.
fn premultiply_region(
    raw: &[u8],
    raw_width: u32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> Option<Pixmap> {
    let stride = raw_width as usize * 4;
    let row_len = width as usize * 4;
    let mut data = Vec::with_capacity(width as usize * height as usize * 4);
    for row in y..y.checked_add(height)? {
        let start = (row as usize)
            .checked_mul(stride)?
            .checked_add(x as usize * 4)?;
        let row_bytes = raw.get(start..start.checked_add(row_len)?)?;
        for px in row_bytes.as_chunks::<4>().0 {
            let [r, g, b, a] = *px;
            data.extend_from_slice(&[at_alpha(r, a), at_alpha(g, a), at_alpha(b, a), a]);
        }
    }
    Pixmap::from_vec(data, IntSize::from_wh(width, height)?)
}

/// Draws `run` into `pixmap` under `transform`: its path filled with
/// `paint`, or stroked with it when `stroke` is given; its images blitted
/// (a fill's: a stroke is of an outline, which an image has none of).
fn paint_run(
    pixmap: &mut Pixmap,
    run: &TextRun,
    transform: Transform,
    paint: &PaintStyle,
    stroke: Option<&Stroke>,
) {
    if let Some(path) = &run.path
        && !paint.is_invisible()
    {
        let bold = run.fake_bold_width.max(0.0);
        match stroke {
            None if bold > 0.0 => paint_fake_bold(pixmap, path, transform, paint, bold),
            None => pixmap.fill_path(path, &paint.paint(), FillRule::Winding, transform, None),
            Some(stroke) => {
                let adjusted = (bold > 0.0).then(|| Stroke {
                    width: stroke.width + bold,
                    ..stroke.clone()
                });
                let stroke = adjusted.as_ref().unwrap_or(stroke);
                pixmap.stroke_path(path, &paint.paint(), stroke, transform, None);
            }
        }
    }
    if stroke.is_some() {
        return;
    }
    let device = DeviceScale::of(transform);
    for image in &run.images {
        let blit = device.is_uniform(transform)
            && (image.scale - device.x).abs() <= 0.001 * image.scale.max(1.0);
        if blit {
            // One image pixel per device pixel: where the transform puts the glyph.
            let mut at = image.pen;
            transform.map_point(&mut at);
            pixmap.draw_pixmap(
                (at.x + image.left).round() as i32,
                (at.y - image.top).round() as i32,
                image.pixmap.as_ref().as_ref(),
                &PixmapPaint::default(),
                Transform::identity(),
                None,
            );
        } else {
            // The image is in pixels of `scale` per user unit: so mapped into user
            // space, then by the transform (tiny-skia's `pre_` applies first).
            let ts = transform
                .pre_scale(1.0 / image.scale, 1.0 / image.scale)
                .pre_translate(
                    image.pen.x * image.scale + image.left,
                    image.pen.y * image.scale - image.top,
                );
            pixmap.draw_pixmap(
                0,
                0,
                image.pixmap.as_ref().as_ref(),
                &PixmapPaint::default(),
                ts,
                None,
            );
        }
    }
}

/// Fills `path` with synthetic bold: the outline filled and stroked with
/// Skia's fake-bold width, round joins and caps. An opaque solid paint can
/// draw both directly (the overlap is the same color); any other paint
/// composites the union of the two exactly once, through a coverage mask.
fn paint_fake_bold(
    pixmap: &mut Pixmap,
    path: &Path,
    transform: Transform,
    paint: &PaintStyle,
    width: f32,
) {
    let bold = Stroke {
        width,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Default::default()
    };
    if matches!(paint, PaintStyle::Solid([_, _, _, 255])) {
        let paint = paint.paint();
        pixmap.fill_path(path, &paint, FillRule::Winding, transform, None);
        pixmap.stroke_path(path, &paint, &bold, transform, None);
        return;
    }
    let Some(size) = IntSize::from_wh(pixmap.width(), pixmap.height()) else {
        return;
    };
    let Some(mut coverage) = Pixmap::new(size.width(), size.height()) else {
        return;
    };
    let white = PaintStyle::Solid([255, 255, 255, 255]).paint();
    coverage.fill_path(path, &white, FillRule::Winding, transform, None);
    coverage.stroke_path(path, &white, &bold, transform, None);
    let alpha: Vec<u8> = coverage.pixels().iter().map(|px| px.alpha()).collect();
    let Some(mask) = Mask::from_vec(alpha, size) else {
        return;
    };
    let Some(rect) = Rect::from_xywh(0.0, 0.0, pixmap.width() as f32, pixmap.height() as f32)
    else {
        return;
    };
    let mut paint = paint.paint();
    paint.shader.transform(transform);
    pixmap.fill_rect(rect, &paint, Transform::identity(), Some(&mask));
}

// --- The shadow ------------------------------------------------------------------------------

/// The widths of the three boxes whose passes approximate a Gaussian of
/// standard deviation `sigma` (the classic three-box filter: a box of
/// width `w` has the variance of `(w² - 1) / 12`).
fn box_widths(sigma: f32) -> [usize; 3] {
    if !sigma.is_finite() || sigma <= 0.0 {
        return [1; 3];
    }
    const N: f32 = 3.0;
    let ideal = (12.0 * sigma * sigma / N + 1.0).sqrt();
    let mut lower = ideal.floor() as i64;
    if lower % 2 == 0 {
        lower -= 1;
    }
    let lower = lower.max(1) as usize;
    let upper = lower + 2;
    let lower_count =
        (12.0 * sigma * sigma - N * lower as f32 * lower as f32 - 4.0 * N * lower as f32 - 3.0 * N)
            / (-4.0 * lower as f32 - 4.0);
    let lower_count = lower_count.round().clamp(0.0, N) as usize;
    std::array::from_fn(|i| if i < lower_count { lower } else { upper })
}

/// How far the blur of `sigma` reaches, in pixels.
fn blur_extent(sigma: f32) -> f32 {
    box_widths(sigma)
        .iter()
        .map(|&w| (w - 1) / 2)
        .sum::<usize>() as f32
}

/// Blurs an alpha plane of `width` × `height`, in place: three box passes
/// each way, as a browser's `shadowBlur` does (its sigma is half the blur).
fn blur_alpha(data: &mut [u8], width: usize, height: usize, sigma: f32) {
    let widths = box_widths(sigma);
    if widths.iter().all(|&w| w == 1) {
        return;
    }
    let mut swapped = data.to_vec();
    let mut line = vec![0u8; width.max(height)];
    for radius in widths.iter().map(|&w| (w - 1) / 2).filter(|&r| r > 0) {
        box_pass(data, &mut swapped, width, height, radius, false, &mut line);
        box_pass(&swapped, data, width, height, radius, true, &mut line);
    }
}

/// One box pass over an alpha plane (`radius` pixels each side, averaged),
/// down the lines (`vertical`) or across them, with what lies outside the
/// plane transparent. `line` is scratch, at least the longer side long.
fn box_pass(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    radius: usize,
    vertical: bool,
    line: &mut [u8],
) {
    if width == 0 || height == 0 {
        return;
    }
    let window = (radius * 2 + 1) as u32;
    let (lines, length, stride) = if vertical {
        (width, height, width)
    } else {
        (height, width, 1)
    };
    let between = if vertical { 1 } else { width };
    for l in 0..lines {
        let start = l * between;
        for (i, slot) in line.iter_mut().enumerate().take(length) {
            *slot = src[start + i * stride];
        }
        let mut sum: u32 = line[..(radius + 1).min(length)]
            .iter()
            .map(|&v| u32::from(v))
            .sum();
        for i in 0..length {
            dst[start + i * stride] = (sum / window) as u8;
            if i + radius + 1 < length {
                sum += u32::from(line[i + radius + 1]);
            }
            if i >= radius {
                sum -= u32::from(line[i - radius]);
            }
        }
    }
}

/// Where a shadow of a shape within `bounds` (user space), drawn under
/// `transform` and offset by `offset` device pixels, can show on a canvas
/// of `size`: the top left and size of the plane to render it in, which
/// holds the shape and the blur's reach (`pad`) around it, and no more of
/// it than lies that close to the canvas. `None` when nothing shows.
fn shadow_region(
    bounds: Rect,
    transform: Transform,
    offset: (f32, f32),
    pad: f32,
    size: (f32, f32),
) -> Option<(i32, i32, u32, u32)> {
    let mut corners = [
        Point::from_xy(bounds.left(), bounds.top()),
        Point::from_xy(bounds.right(), bounds.top()),
        Point::from_xy(bounds.left(), bounds.bottom()),
        Point::from_xy(bounds.right(), bounds.bottom()),
    ];
    for corner in &mut corners {
        transform.map_point(corner);
    }
    let (mut left, mut top, mut right, mut bottom) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for corner in corners {
        left = left.min(corner.x);
        top = top.min(corner.y);
        right = right.max(corner.x);
        bottom = bottom.max(corner.y);
    }
    if ![left, top, right, bottom].iter().all(|v| v.is_finite()) {
        return None;
    }
    left += offset.0 - pad;
    top += offset.1 - pad;
    right += offset.0 + pad;
    bottom += offset.1 + pad;
    // No further than a blur's reach outside the canvas matters.
    left = left.max(-pad);
    top = top.max(-pad);
    right = right.min(size.0 + pad);
    bottom = bottom.min(size.1 + pad);
    if right <= left || bottom <= top {
        return None;
    }
    let (x, y) = (left.floor() as i32, top.floor() as i32);
    Some((
        x,
        y,
        (right.ceil() as i32 - x) as u32,
        (bottom.ceil() as i32 - y) as u32,
    ))
}

/// A shadow: `color` wherever `alpha` is, premultiplied.
fn shadow_pixmap(alpha: &[u8], width: u32, height: u32, color: Rgba) -> Option<Pixmap> {
    let base = ColorU8::from_rgba(color[0], color[1], color[2], color[3]).premultiply();
    let mut data = Vec::with_capacity(alpha.len() * 4);
    for &alpha in alpha {
        for channel in [
            at_alpha(base.red(), alpha),
            at_alpha(base.green(), alpha),
            at_alpha(base.blue(), alpha),
            at_alpha(base.alpha(), alpha),
        ] {
            data.push(channel);
        }
    }
    Pixmap::from_vec(data, IntSize::from_wh(width, height)?)
}

// --- The canvas ------------------------------------------------------------------------------

/// A Canvas 2D context for text: a canvas of RGBA pixels (premultiplied,
/// rows from the top) and the Canvas 2D drawing state a text needs, drawn
/// into synchronously, in Rust.
#[class]
pub struct NativeCanvas2D {
    width: u32,
    height: u32,
    pixmap: Option<Pixmap>,
    state: CanvasState,
    stack: Vec<CanvasState>,
    scale: ScaleContext,
    /// The current path (`beginPath` .. `fill`, `stroke`), not of the state.
    path: PathBuilder,
}

#[class]
impl NativeCanvas2D {
    /// A canvas of `width` × `height` pixels, transparent; a 0 × 0 one
    /// draws nothing until resized.
    pub fn new(width: u32, height: u32) -> Self {
        NativeCanvas2D {
            width,
            height,
            pixmap: Pixmap::new(width, height),
            state: CanvasState::default(),
            stack: Vec::new(),
            scale: ScaleContext::new(),
            path: PathBuilder::new(),
        }
    }

    /// Its width in pixels.
    #[getter]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Its height in pixels.
    #[getter]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Resizes to `width` × `height` pixels, transparent again, and resets
    /// the drawing state, the transform stack and the current path, as
    /// setting a canvas's size does.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
        self.pixmap = Pixmap::new(width, height);
        self.state = CanvasState::default();
        self.stack.clear();
        self.path = PathBuilder::new();
    }

    /// Saves the drawing state (the transform, the font and text settings,
    /// the paints, the stroke, the shadow and the composite operation) onto
    /// the stack.
    pub fn save(&mut self) {
        self.stack.push(self.state.clone());
    }

    /// Restores the drawing state last saved; nothing when none was.
    pub fn restore(&mut self) {
        if let Some(state) = self.stack.pop() {
            self.state = state;
        }
    }

    /// The transform as the identity again (the rest of the state kept).
    pub fn reset_transform(&mut self) {
        self.state.transform = Transform::identity();
    }

    /// Scales the transform by `sx` and `sy` (a non-finite pair is ignored).
    pub fn scale(&mut self, sx: f64, sy: f64) {
        if let (Some(sx), Some(sy)) = (finite(sx), finite(sy)) {
            self.state.transform = self.state.transform.pre_scale(sx, sy);
        }
    }

    /// Translates the transform by `x` and `y` (a non-finite pair is ignored).
    pub fn translate(&mut self, x: f64, y: f64) {
        if let (Some(x), Some(y)) = (finite(x), finite(y)) {
            self.state.transform = self.state.transform.pre_translate(x, y);
        }
    }

    /// Sets the transform to the matrix `[a c e; b d f]` of `setTransform`
    /// (a non-finite one is ignored).
    pub fn set_transform(&mut self, a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) {
        if let (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) = (
            finite(a),
            finite(b),
            finite(c),
            finite(d),
            finite(e),
            finite(f),
        ) {
            self.state.transform = Transform::from_row(a, b, c, d, e, f);
        }
    }

    /// Rotates the transform by `angle` radians, clockwise (a non-finite
    /// angle is ignored).
    pub fn rotate(&mut self, angle: f64) {
        if let Some(angle) = finite(angle) {
            self.state.transform = self.state.transform.pre_rotate(angle.to_degrees());
        }
    }

    /// Multiplies the transform by the matrix `[a c e; b d f]` of
    /// `transform`, so that what is drawn next is mapped by it and then by
    /// the transform so far (a non-finite one is ignored).
    pub fn transform(&mut self, a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) {
        if let (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) = (
            finite(a),
            finite(b),
            finite(c),
            finite(d),
            finite(e),
            finite(f),
        ) {
            self.state.transform = self
                .state
                .transform
                .pre_concat(Transform::from_row(a, b, c, d, e, f));
        }
    }

    /// The `font` shorthand the text is set in (`italic bold 24px
    /// "PingFang SC", Arial, sans-serif`, `600 16px sans-serif`); an
    /// invalid one is ignored, the previous font kept, as a canvas does.
    /// The families are tried in order: the first installed sets the text,
    /// and a character none has (a CJK one, an emoji) is found by script,
    /// as browsers fall back.
    pub fn set_font(&mut self, font: String) {
        if let Some(spec) = FontSpec::parse(&font) {
            self.state.font = spec;
        }
    }

    /// The `font` as last set, written out in full (`400 24px "Arial"`,
    /// `italic 700 24px "PingFang SC", "Arial", system-ui`).
    #[getter]
    pub fn font(&self) -> String {
        self.state.font.to_css().to_owned()
    }

    /// `textBaseline`: `alphabetic` (the default), `top`, `hanging`,
    /// `middle`, `ideographic` or `bottom`; another value is ignored.
    pub fn set_text_baseline(&mut self, baseline: String) {
        if let Some(baseline) = TextBaseline::parse(&baseline) {
            self.state.text_baseline = baseline;
        }
    }

    /// The `textBaseline` (as CSS names it).
    #[getter]
    pub fn text_baseline(&self) -> String {
        self.state.text_baseline.name().to_owned()
    }

    /// `textAlign`: `start` (the default), `end`, `left`, `right` or
    /// `center`; another value is ignored. (`start` and `end` are `left`
    /// and `right`: text is left to right.)
    pub fn set_text_align(&mut self, align: String) {
        if let Some(align) = TextAlign::parse(&align) {
            self.state.text_align = align;
        }
    }

    /// The `textAlign`.
    #[getter]
    pub fn text_align(&self) -> String {
        self.state.text_align.name().to_owned()
    }

    /// `fillStyle` as a CSS color (`#f0a`, `#11223380`, `rgb(10, 20, 30)`,
    /// `rgba(10, 20, 30, 0.5)`, `red`, `transparent`); an invalid one is
    /// ignored.
    pub fn set_fill_color(&mut self, css: String) {
        if let Some(rgba) = parse_color(&css) {
            self.state.fill = PaintStyle::Solid(rgba);
        }
    }

    /// `fillStyle` as a gradient, from its JSON: `{ kind: "linear", x0,
    /// y0, x1, y1, stops: [{ offset, color }] }` or `{ kind: "radial", x0,
    /// y0, r0, x1, y1, r1, stops }`, in user space (the transform maps
    /// them when drawing). Throws when the JSON is not a gradient, a stop
    /// has no CSS color or a radius is negative.
    pub fn set_fill_gradient(&mut self, desc_json: String) -> Result<(), String> {
        let gradient = PaintStyle::parse_gradient(&desc_json)?;
        self.state.fill = gradient;
        Ok(())
    }

    /// `strokeStyle` as a CSS color; an invalid one is ignored.
    pub fn set_stroke_color(&mut self, css: String) {
        if let Some(rgba) = parse_color(&css) {
            self.state.stroke = PaintStyle::Solid(rgba);
        }
    }

    /// `strokeStyle` as a gradient (as `setFillGradient` takes one).
    pub fn set_stroke_gradient(&mut self, desc_json: String) -> Result<(), String> {
        let gradient = PaintStyle::parse_gradient(&desc_json)?;
        self.state.stroke = gradient;
        Ok(())
    }

    /// `fillStyle` as a pattern (`createPattern`): its pixels tiled as the
    /// pattern says, with the pattern's transform.
    pub fn set_fill_pattern(&mut self, pattern: &NativeCanvasPattern) {
        self.state.fill = PaintStyle::Pattern(Arc::clone(&pattern.data));
    }

    /// `strokeStyle` as a pattern (as `setFillPattern` takes one).
    pub fn set_stroke_pattern(&mut self, pattern: &NativeCanvasPattern) {
        self.state.stroke = PaintStyle::Pattern(Arc::clone(&pattern.data));
    }

    /// `lineWidth` for `strokeText`: positive, else ignored (the default
    /// is 1).
    pub fn set_line_width(&mut self, width: f64) {
        if let Some(width) = finite(width).filter(|width| *width > 0.0) {
            self.state.line_width = width;
        }
    }

    /// `lineCap`: `butt` (the default), `round` or `square`; another is ignored.
    pub fn set_line_cap(&mut self, cap: String) {
        match cap.as_str() {
            "butt" => self.state.line_cap = LineCap::Butt,
            "round" => self.state.line_cap = LineCap::Round,
            "square" => self.state.line_cap = LineCap::Square,
            _ => {}
        }
    }

    /// `lineJoin`: `miter` (the default), `round` or `bevel`; another is
    /// ignored.
    pub fn set_line_join(&mut self, join: String) {
        match join.as_str() {
            "miter" => self.state.line_join = LineJoin::Miter,
            "round" => self.state.line_join = LineJoin::Round,
            "bevel" => self.state.line_join = LineJoin::Bevel,
            _ => {}
        }
    }

    /// `miterLimit`: positive, else ignored (the default is 10).
    pub fn set_miter_limit(&mut self, limit: f64) {
        if let Some(limit) = finite(limit).filter(|limit| *limit > 0.0) {
            self.state.miter_limit = limit;
        }
    }

    /// The shadow every drawing casts: of `color` (a CSS color; an
    /// invalid one keeps the previous color), blurred by `blur` pixels
    /// (a negative blur is none), `offset_x` and `offset_y` device pixels
    /// down and right of the drawing (not transformed). A transparent
    /// color casts none, and per a canvas's shadow rule so does a shadow
    /// with zero blur and zero offset both.
    pub fn set_shadow(&mut self, color: String, blur: f64, offset_x: f64, offset_y: f64) {
        if let Some(rgba) = parse_color(&color) {
            self.state.shadow_color = rgba;
        }
        self.state.shadow_blur = finite(blur).map_or(0.0, |blur| blur.max(0.0));
        self.state.shadow_offset_x = finite(offset_x).unwrap_or(0.0);
        self.state.shadow_offset_y = finite(offset_y).unwrap_or(0.0);
    }

    /// `letterSpacing` in pixels: added after every glyph, the last one
    /// too, as browsers do (so PixiJS, which measures a width with one
    /// spacing too many, takes one off). Negative tightens. A non-finite
    /// value is ignored.
    pub fn set_letter_spacing(&mut self, px: f64) {
        if let Some(px) = finite(px) {
            self.state.letter_spacing = px;
        }
    }

    /// The `letterSpacing` in pixels.
    #[getter]
    pub fn letter_spacing(&self) -> f64 {
        f64::from(self.state.letter_spacing)
    }

    /// `globalCompositeOperation`: `source-over` (the default) or `copy`
    /// (the whole destination cleared and replaced by the new drawing);
    /// another value is ignored, as a canvas ignores an unknown operation.
    pub fn set_global_composite_operation(&mut self, op: String) {
        match op.as_str() {
            "source-over" => self.state.composite = CompositeOp::SourceOver,
            "copy" => self.state.composite = CompositeOp::Copy,
            _ => {}
        }
    }

    /// Clears a rectangle of the canvas to transparent, under the
    /// transform (a negative size clears nothing).
    pub fn clear_rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        let Some(rect) = rect_from(x, y, w, h) else {
            return;
        };
        let transform = self.state.transform;
        let Some(pixmap) = self.pixmap.as_mut() else {
            return;
        };
        if transform.kx == 0.0 && transform.ky == 0.0 {
            let corner = |x: f32, y: f32| {
                let mut point = Point::from_xy(x, y);
                transform.map_point(&mut point);
                point
            };
            let a = corner(rect.left(), rect.top());
            let b = corner(rect.right(), rect.bottom());
            let (xa, xb) = (a.x.min(b.x), a.x.max(b.x));
            let (ya, yb) = (a.y.min(b.y), a.y.max(b.y));
            if xa.is_finite() && xb.is_finite() && ya.is_finite() && yb.is_finite() {
                let width = pixmap.width() as f32;
                let height = pixmap.height() as f32;
                let x0 = xa.max(0.0);
                let y0 = ya.max(0.0);
                let x1 = xb.min(width);
                let y1 = yb.min(height);
                if x1 <= x0 || y1 <= y0 {
                    return;
                }
                if x0 <= 0.0 && y0 <= 0.0 && x1 >= width && y1 >= height {
                    pixmap.fill(Color::TRANSPARENT);
                    return;
                }
                if x0.fract() == 0.0 && y0.fract() == 0.0 && x1.fract() == 0.0 && y1.fract() == 0.0
                {
                    let ix0 = x0 as usize * 4;
                    let ix1 = x1 as usize * 4;
                    let iy0 = y0 as usize;
                    let iy1 = y1 as usize;
                    let row_bytes = pixmap.width() as usize * 4;
                    let pixels = pixmap.data_mut();
                    for iy in iy0..iy1 {
                        let start = iy * row_bytes;
                        pixels[start + ix0..start + ix1].fill(0);
                    }
                    return;
                }
            }
        }
        let path = PathBuilder::from_rect(rect);
        let Some(mut mask) = Mask::new(pixmap.width(), pixmap.height()) else {
            return;
        };
        mask.fill_path(&path, FillRule::Winding, true, transform);
        let pixels = pixmap.data_mut();
        for (px, coverage) in pixels.as_chunks_mut::<4>().0.iter_mut().zip(mask.data()) {
            let keep = f32::from(255 - coverage) / 255.0;
            for channel in px {
                *channel = (f32::from(*channel) * keep).round() as u8;
            }
        }
    }

    /// Fills a rectangle with `fillStyle`, casting the shadow (a negative
    /// size fills nothing).
    pub fn fill_rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        let Some(rect) = rect_from(x, y, w, h) else {
            return;
        };
        let paint = self.state.fill.clone();
        self.draw_run(&TextRun::rect(rect), &paint, None);
    }

    /// Strokes a rectangle with `strokeStyle` and the line settings,
    /// casting the shadow (a negative size strokes nothing).
    pub fn stroke_rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        let Some(rect) = rect_from(x, y, w, h) else {
            return;
        };
        let paint = self.state.stroke.clone();
        if paint.is_invisible() && !self.state.casts_shadow() {
            return;
        }
        let stroke = self.state.stroke();
        self.draw_run(&TextRun::rect(rect), &paint, Some(&stroke));
    }

    /// Draws the sub-rectangle `(sx, sy, sw, sh)` of another canvas into
    /// `(dx, dy, dw, dh)` with `self.state.transform`, scaled bilinearly,
    /// casting the shadow. Out-of-bounds source pixels are clipped (and the
    /// destination adjusted to match); a non-finite or non-positive size
    /// draws nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_canvas_2d(
        &mut self,
        source: &NativeCanvas2D,
        sx: f64,
        sy: f64,
        sw: f64,
        sh: f64,
        dx: f64,
        dy: f64,
        dw: f64,
        dh: f64,
    ) {
        if let Some(pixmap) = source.pixmap.as_ref() {
            self.draw_pixmap_rect(pixmap.as_ref(), sx, sy, sw, sh, dx, dy, dw, dh);
        }
    }

    /// Draws the sub-rectangle `(sx, sy, sw, sh)` of this canvas into
    /// `(dx, dy, dw, dh)` with `self.state.transform`, copying the source
    /// pixels first so the destination pixels do not race the source (the
    /// bridge cannot lend a canvas to itself). Out-of-bounds source pixels
    /// are clipped (and the destination adjusted to match); a non-finite or
    /// non-positive size draws nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_self(
        &mut self,
        sx: f64,
        sy: f64,
        sw: f64,
        sh: f64,
        dx: f64,
        dy: f64,
        dw: f64,
        dh: f64,
    ) {
        let source = self.pixmap.clone();
        if let Some(pixmap) = source.as_ref() {
            self.draw_pixmap_rect(pixmap.as_ref(), sx, sy, sw, sh, dx, dy, dw, dh);
        }
    }

    /// Draws the sub-rectangle `(sx, sy, sw, sh)` of a decoded image into
    /// `(dx, dy, dw, dh)` with `self.state.transform`, scaled bilinearly,
    /// casting the shadow. The image's straight RGBA is premultiplied for
    /// the canvas; out-of-bounds pixels are clipped as for `drawCanvas2D`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_image_bitmap(
        &mut self,
        source: &NativeImageBitmap,
        sx: f64,
        sy: f64,
        sw: f64,
        sh: f64,
        dx: f64,
        dy: f64,
        dw: f64,
        dh: f64,
    ) {
        if self.pixmap.is_none() {
            return;
        }
        let Ok(image) = source.pixels() else {
            return;
        };
        if image.width() == 0 || image.height() == 0 {
            return;
        }
        let (Some(sx), Some(sy), Some(sw), Some(sh), Some(dx), Some(dy), Some(dw), Some(dh)) = (
            finite(sx),
            finite(sy),
            finite(sw),
            finite(sh),
            finite(dx),
            finite(dy),
            finite(dw),
            finite(dh),
        ) else {
            return;
        };
        let Some(clipped) = clip_pixmap_draw(
            image.width() as f32,
            image.height() as f32,
            sx,
            sy,
            sw,
            sh,
            dx,
            dy,
            dw,
            dh,
        ) else {
            return;
        };
        let raw = image.as_raw();
        let whole = |value: f32| (value - value.round()).abs() < 0.001;
        if whole(clipped.left)
            && whole(clipped.top)
            && whole(clipped.right - clipped.left)
            && whole(clipped.bottom - clipped.top)
        {
            let x = clipped.left.round();
            let y = clipped.top.round();
            let w = (clipped.right - clipped.left).round();
            let h = (clipped.bottom - clipped.top).round();
            if x < 0.0 || y < 0.0 || w <= 0.0 || h <= 0.0 {
                return;
            }
            let (x, y, w, h) = (x as u32, y as u32, w as u32, h as u32);
            if x >= image.width()
                || y >= image.height()
                || w > image.width() - x
                || h > image.height() - y
            {
                return;
            }
            let Some(pixmap) = premultiply_region(raw, image.width(), x, y, w, h) else {
                return;
            };
            self.draw_cropped_pixmap(
                pixmap.as_ref(),
                clipped.dx,
                clipped.dy,
                clipped.dw,
                clipped.dh,
            );
            return;
        }
        // A resampled crop can read one pixel past the rounded source rect
        // on each side; premultiply that tight window and let `crop_pixmap`
        // sample it exactly as it would the full image.
        let x0 = (clipped.left.floor() as i64 - 1).clamp(0, i64::from(image.width())) as u32;
        let y0 = (clipped.top.floor() as i64 - 1).clamp(0, i64::from(image.height())) as u32;
        let x1 = (clipped.right.ceil() as i64 + 1).clamp(0, i64::from(image.width())) as u32;
        let y1 = (clipped.bottom.ceil() as i64 + 1).clamp(0, i64::from(image.height())) as u32;
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let Some(pixmap) = premultiply_region(raw, image.width(), x0, y0, x1 - x0, y1 - y0) else {
            return;
        };
        let Some(cropped) = crop_pixmap(
            pixmap.as_ref(),
            clipped.left - x0 as f32,
            clipped.top - y0 as f32,
            clipped.right - clipped.left,
            clipped.bottom - clipped.top,
        ) else {
            return;
        };
        self.draw_cropped_pixmap(
            cropped.as_ref(),
            clipped.dx,
            clipped.dy,
            clipped.dw,
            clipped.dh,
        );
    }

    /// Starts a new current path, replacing any before.
    pub fn begin_path(&mut self) {
        self.path = PathBuilder::new();
    }

    /// Starts a new subpath at `(x, y)` (a non-finite pair is ignored).
    pub fn move_to(&mut self, x: f64, y: f64) {
        if let (Some(x), Some(y)) = (finite(x), finite(y)) {
            self.path.move_to(x, y);
        }
    }

    /// Adds a line from the current point to `(x, y)` (a non-finite pair is
    /// ignored).
    pub fn line_to(&mut self, x: f64, y: f64) {
        if let (Some(x), Some(y)) = (finite(x), finite(y)) {
            self.path.line_to(x, y);
        }
    }

    /// Adds a closed rectangle to the current path (a negative or
    /// non-finite size is ignored).
    pub fn rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        if let Some(rect) = rect_from(x, y, w, h) {
            self.path.push_rect(rect);
        }
    }

    /// Closes the current subpath.
    pub fn close_path(&mut self) {
        self.path.close();
    }

    /// Fills the current path with `fillStyle`, casting the shadow; the
    /// path stays current.
    pub fn fill(&mut self) {
        let Some(path) = self.path.clone().finish() else {
            return;
        };
        let paint = self.state.fill.clone();
        if paint.is_invisible() && !self.state.casts_shadow() {
            return;
        }
        self.draw_run(&TextRun::path(path), &paint, None);
    }

    /// Strokes the current path with `strokeStyle` and the line settings,
    /// casting the shadow; the path stays current.
    pub fn stroke(&mut self) {
        let Some(path) = self.path.clone().finish() else {
            return;
        };
        let paint = self.state.stroke.clone();
        if paint.is_invisible() && !self.state.casts_shadow() {
            return;
        }
        let stroke = self.state.stroke();
        self.draw_run(&TextRun::path(path), &paint, Some(&stroke));
    }

    /// Measures `text` as `fillText` would draw it, in user space (the
    /// transform does not apply), as `TextMetrics` JSON: `{ width,
    /// actualBoundingBoxAscent, actualBoundingBoxDescent,
    /// actualBoundingBoxLeft, actualBoundingBoxRight, fontBoundingBoxAscent,
    /// fontBoundingBoxDescent }`. The ascent and descent are from the
    /// `textBaseline` line to the ink (positive away from it); the left and
    /// right from the `textAlign` point to the ink; the font box's from the
    /// baseline line to the font's top and bottom. `width` is the advance,
    /// letter spacing after the last glyph included.
    pub fn measure_text(&mut self, text: String) -> String {
        let text = canvas_text(&text);
        let metrics = self.measure(&text);
        json!({
            "width": f64::from(metrics.width),
            "actualBoundingBoxAscent": f64::from(metrics.ascent),
            "actualBoundingBoxDescent": f64::from(metrics.descent),
            "actualBoundingBoxLeft": f64::from(metrics.left),
            "actualBoundingBoxRight": f64::from(metrics.right),
            "fontBoundingBoxAscent": f64::from(metrics.font_ascent),
            "fontBoundingBoxDescent": f64::from(metrics.font_descent),
        })
        .to_string()
    }

    /// Measures `text` as `fillText` would draw it, in user space, as the
    /// seven `TextMetrics` numbers in order: `width`,
    /// `actualBoundingBoxAscent`, `actualBoundingBoxDescent`,
    /// `actualBoundingBoxLeft`, `actualBoundingBoxRight`,
    /// `fontBoundingBoxAscent`, `fontBoundingBoxDescent` (the values
    /// `measureText` writes as JSON, without the serialization).
    pub fn measure_text_values(&mut self, text: String) -> Vec<f64> {
        let text = canvas_text(&text);
        let metrics = self.measure(&text);
        vec![
            f64::from(metrics.width),
            f64::from(metrics.ascent),
            f64::from(metrics.descent),
            f64::from(metrics.left),
            f64::from(metrics.right),
            f64::from(metrics.font_ascent),
            f64::from(metrics.font_descent),
        ]
    }

    /// Fills `text` at `(x, y)` with `fillStyle`: shaped in the font, its
    /// glyphs' outlines filled under the transform, `textAlign` and
    /// `textBaseline` placing it, casting the shadow.
    pub fn fill_text(&mut self, text: String, x: f64, y: f64) {
        self.draw_text(&text, x, y, false);
    }

    /// Strokes `text` at `(x, y)` with `strokeStyle` and the line
    /// settings, as `fillText` places it and casts the shadow. (A glyph
    /// with no outline, a color emoji, is not stroked.)
    pub fn stroke_text(&mut self, text: String, x: f64, y: f64) {
        self.draw_text(&text, x, y, true);
    }

    /// Writes `data` (straight RGBA8, `width` × `height`) at device pixel
    /// `(x, y)` as `putImageData`: the pixels replace the canvas's, with no
    /// transform, shadow, compositing or clipping by the current path; what
    /// falls outside the canvas is clipped (an empty or non-finite write does
    /// nothing). Canvas pixels are premultiplied, so each straight pixel is
    /// premultiplied into it.
    pub fn put_image_data(&mut self, x: f64, y: f64, width: u32, height: u32, data: Vec<u8>) {
        let (Some(x), Some(y)) = (finite(x), finite(y)) else {
            return;
        };
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4));
        if width == 0 || height == 0 || expected != Some(data.len()) {
            return;
        }
        let Some(pixmap) = self.pixmap.as_mut() else {
            return;
        };
        let ox = x.trunc() as i64;
        let oy = y.trunc() as i64;
        let canvas_w = i64::from(pixmap.width());
        let canvas_h = i64::from(pixmap.height());
        let x0 = ox.max(0);
        let y0 = oy.max(0);
        let x1 = ox.saturating_add(i64::from(width)).min(canvas_w);
        let y1 = oy.saturating_add(i64::from(height)).min(canvas_h);
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let stride = pixmap.width() as usize;
        let pixels = pixmap.data_mut();
        for dest_y in y0..y1 {
            for dest_x in x0..x1 {
                let src = (((dest_y - oy) as usize) * width as usize + (dest_x - ox) as usize) * 4;
                let dst = ((dest_y as usize) * stride + dest_x as usize) * 4;
                let [r, g, b, a] = [data[src], data[src + 1], data[src + 2], data[src + 3]];
                pixels[dst] = at_alpha(r, a);
                pixels[dst + 1] = at_alpha(g, a);
                pixels[dst + 2] = at_alpha(b, a);
                pixels[dst + 3] = a;
            }
        }
    }

    /// The pixels as straight (unpremultiplied) RGBA8, rows from the top:
    /// what `getImageData` reads. Empty for a 0 × 0 canvas.
    pub fn rgba(&self) -> Vec<u8> {
        let Some(pixmap) = &self.pixmap else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(pixmap.data().len());
        for px in pixmap.pixels() {
            let px = px.demultiply();
            out.extend_from_slice(&[px.red(), px.green(), px.blue(), px.alpha()]);
        }
        out
    }

    /// The pixels of the sub-rectangle `(x, y, width, height)` as straight
    /// (unpremultiplied) RGBA8, rows from the top: what a region-only
    /// `getImageData` reads. Out-of-bounds pixels are clipped; an empty or
    /// fully out-of-bounds rectangle is empty.
    pub fn rgba_rect(&self, x: u32, y: u32, width: u32, height: u32) -> Vec<u8> {
        let Some(pixmap) = &self.pixmap else {
            return Vec::new();
        };
        let canvas_width = pixmap.width();
        let canvas_height = pixmap.height();
        let x0 = x.min(canvas_width) as usize;
        let y0 = y.min(canvas_height) as usize;
        let x1 = x.saturating_add(width).min(canvas_width) as usize;
        let y1 = y.saturating_add(height).min(canvas_height) as usize;
        if x1 <= x0 || y1 <= y0 {
            return Vec::new();
        }
        let row_width = x1 - x0;
        let mut out = Vec::with_capacity(row_width * (y1 - y0) * 4);
        let stride = canvas_width as usize;
        let pixels = pixmap.pixels();
        for row in y0..y1 {
            let start = row * stride + x0;
            for px in &pixels[start..start + row_width] {
                let px = px.demultiply();
                out.extend_from_slice(&[px.red(), px.green(), px.blue(), px.alpha()]);
            }
        }
        out
    }

    /// Registers a font from its bytes (a TrueType, OpenType or WOFF/WOFF2
    /// file, or a collection), for `font` to name by family; the number of
    /// faces loaded. Throws when the bytes are no font.
    pub fn register_font(bytes: Vec<u8>) -> Result<u32, String> {
        let data = font_data(bytes)?;
        let mut font_system = font_system();
        let faces = load_font_faces(&mut font_system, data);
        clear_font_caches();
        (!faces.is_empty())
            .then_some(faces.len() as u32)
            .ok_or_else(|| {
                "the bytes are not a font (TrueType, OpenType or a collection), or are broken"
                    .to_owned()
            })
    }

    /// Registers a font from its bytes under the name `family` (a
    /// `FontFace`'s `family`), whatever the font calls itself: a TrueType,
    /// OpenType, WOFF or WOFF2 file, or a collection. `font` naming
    /// `family` (trimmed, case-insensitive) finds the loaded faces; the
    /// number of faces loaded. Throws when the bytes are no font.
    pub fn register_font_as(family: String, bytes: Vec<u8>) -> Result<u32, String> {
        register_font_family(family, bytes, None)
    }

    /// Registers a font as a CSS `FontFace` of `family` whose `weight`
    /// descriptor covers `weight_min..=weight_max`: `font` naming the family
    /// matches those faces by CSS weight, and a variable face is shaped and
    /// scaled at the requested weight clamped to that range, as a browser's
    /// `document.fonts` does. `(0, 0)` is the omitted / `auto` descriptor:
    /// a variable face keeps its font's whole `wght` axis and a static face
    /// its own weight. The number of faces the bytes hold; throws when they
    /// are no font.
    pub fn register_font_face(
        family: String,
        bytes: Vec<u8>,
        weight_min: u32,
        weight_max: u32,
    ) -> Result<u32, String> {
        let descriptor = if weight_min == 0 && weight_max == 0 {
            (0, 0)
        } else {
            let min = weight_min.clamp(1, 1000) as u16;
            let max = weight_max.clamp(1, 1000) as u16;
            if min <= max { (min, max) } else { (max, min) }
        };
        register_font_family(family, bytes, Some(descriptor))
    }

    /// Whether the machine's fonts were found (one without any needs
    /// `registerFont`).
    pub fn has_system_fonts() -> bool {
        !font_system().db().is_empty()
    }

    /// The installed families, sorted, for `font` to name.
    pub fn font_families() -> Vec<String> {
        let font_system = font_system();
        let mut names: Vec<String> = font_system
            .db()
            .faces()
            .flat_map(|face| face.families.iter().map(|(name, _)| name.clone()))
            .collect();
        names.sort();
        names.dedup();
        names
    }
}

/// Loads `data` into the font database, reusing the faces if the same bytes
/// were loaded before.
fn load_font_faces(font_system: &mut FontSystem, data: Vec<u8>) -> Vec<LoadedFace> {
    let mut hasher = DefaultHasher::new();
    data.hash(&mut hasher);
    let key = (hasher.finish(), data.len());
    if let Some(faces) = LOADED_FONTS
        .lock()
        .ok()
        .and_then(|cache| cache.get(&key).cloned())
    {
        return faces;
    }
    let before: HashSet<cosmic_text::fontdb::ID> =
        font_system.db().faces().map(|face| face.id).collect();
    let before_len = font_system.db().len();
    font_system.db_mut().load_font_data(data);
    let db = font_system.db();
    if db.len() <= before_len {
        return Vec::new();
    }
    let faces: Vec<LoadedFace> = db
        .faces()
        .filter(|face| !before.contains(&face.id))
        .map(|face| LoadedFace {
            id: face.id,
            families: face.families.iter().map(|(name, _)| name.clone()).collect(),
            weight: face.weight.0,
            style: face.style,
        })
        .collect();
    if let Ok(mut cache) = LOADED_FONTS.lock() {
        cache.insert(key, faces.clone());
    }
    faces
}

/// Registers decoded bytes under a family alias, optionally with the weight
/// range of a `FontFace` descriptor (none: the font's own weights / axis;
/// `(0, 0)`: the omitted / `auto` descriptor, resolved per face to the
/// variable axis or intrinsic weight).
fn register_font_family(
    family: String,
    bytes: Vec<u8>,
    descriptor: Option<(u16, u16)>,
) -> Result<u32, String> {
    let data = font_data(bytes)?;
    let alias = family.trim().to_lowercase();
    let mut font_system = font_system();
    let faces = load_font_faces(&mut font_system, data);
    if faces.is_empty() {
        return Err(
            "the bytes are not a font (TrueType, OpenType, WOFF or WOFF2, or a collection), or are broken"
                .to_owned(),
        );
    }
    let mut families: Vec<String> = Vec::new();
    for face in &faces {
        for name in &face.families {
            if !families.iter().any(|known| known == name) {
                families.push(name.clone());
            }
        }
    }
    if let Some((declared_min, declared_max)) = descriptor {
        let mut candidates = Vec::with_capacity(faces.len());
        for face in &faces {
            let variable_range = face_variable_range(&mut font_system, face.id, face.weight);
            let (weight_min, weight_max) = if declared_min == 0 && declared_max == 0 {
                match variable_range {
                    Some((min, max)) => (
                        min.round().clamp(1.0, 1000.0) as u16,
                        max.round().clamp(1.0, 1000.0) as u16,
                    ),
                    None => (face.weight, face.weight),
                }
            } else {
                (declared_min, declared_max)
            };
            candidates.push(RegisteredFace {
                face_id: face.id,
                weight_min,
                weight_max,
                variable_range,
                intrinsic_weight: face.weight,
                style: face.style,
            });
        }
        if !alias.is_empty() {
            let mut registry = registered_faces();
            let list = registry.entry(alias.clone()).or_default();
            for candidate in candidates {
                if !list.iter().any(|known| {
                    known.face_id == candidate.face_id
                        && known.weight_min == candidate.weight_min
                        && known.weight_max == candidate.weight_max
                        && known.variable_range == candidate.variable_range
                        && known.style == candidate.style
                }) {
                    list.push(candidate);
                }
            }
        }
    }
    if !alias.is_empty() && !families.is_empty() {
        font_aliases().insert(alias, families);
    }
    clear_font_caches();
    Ok(faces.len() as u32)
}

/// The measurements of a text (see [`NativeCanvas2D::measure_text`]).
#[derive(Clone, Copy, Debug)]
struct TextMetrics {
    width: f32,
    ascent: f32,
    descent: f32,
    left: f32,
    right: f32,
    font_ascent: f32,
    font_descent: f32,
}

impl NativeCanvas2D {
    /// The pixels as `tiny-skia` keeps them: premultiplied RGBA8, rows from
    /// the top, with the size; `Err` for a 0 × 0 canvas.
    pub(crate) fn pixels(&self) -> Result<(&[u8], (u32, u32)), String> {
        match &self.pixmap {
            Some(pixmap) if pixmap.width() > 0 && pixmap.height() > 0 => {
                Ok((pixmap.data(), (pixmap.width(), pixmap.height())))
            }
            _ => Err("the canvas is 0 × 0: nothing to copy".to_owned()),
        }
    }

    /// Blits the sub-rectangle `(sx, sy, sw, sh)` of `source` into
    /// `(dx, dy, dw, dh)` under the canvas transform, casting the shadow.
    #[allow(clippy::too_many_arguments)]
    fn draw_pixmap_rect(
        &mut self,
        source: PixmapRef,
        sx: f64,
        sy: f64,
        sw: f64,
        sh: f64,
        dx: f64,
        dy: f64,
        dw: f64,
        dh: f64,
    ) {
        if self.pixmap.is_none() {
            return;
        }
        let (Some(sx), Some(sy), Some(sw), Some(sh), Some(dx), Some(dy), Some(dw), Some(dh)) = (
            finite(sx),
            finite(sy),
            finite(sw),
            finite(sh),
            finite(dx),
            finite(dy),
            finite(dw),
            finite(dh),
        ) else {
            return;
        };
        let Some(clipped) = clip_pixmap_draw(
            source.width() as f32,
            source.height() as f32,
            sx,
            sy,
            sw,
            sh,
            dx,
            dy,
            dw,
            dh,
        ) else {
            return;
        };
        let Some(cropped) = crop_pixmap(
            source,
            clipped.left,
            clipped.top,
            clipped.right - clipped.left,
            clipped.bottom - clipped.top,
        ) else {
            return;
        };
        self.draw_cropped_pixmap(
            cropped.as_ref(),
            clipped.dx,
            clipped.dy,
            clipped.dw,
            clipped.dh,
        );
    }

    /// Draws an already cropped pixmap into `(adj_dx, adj_dy, adj_dw, adj_dh)`
    /// under the canvas transform, casting the shadow.
    fn draw_cropped_pixmap(
        &mut self,
        cropped: PixmapRef,
        adj_dx: f32,
        adj_dy: f32,
        adj_dw: f32,
        adj_dh: f32,
    ) {
        let cw = cropped.width() as f32;
        let ch = cropped.height() as f32;
        let local_to_user = Transform::from_row(adj_dw / cw, 0.0, 0.0, adj_dh / ch, adj_dx, adj_dy);
        if !local_to_user.is_finite() {
            return;
        }
        let paint = PixmapPaint {
            quality: FilterQuality::Bilinear,
            ..PixmapPaint::default()
        };
        let NativeCanvas2D {
            pixmap: Some(pixmap),
            state,
            ..
        } = self
        else {
            return;
        };
        if state.composite == CompositeOp::Copy {
            pixmap.fill(Color::TRANSPARENT);
        }
        if state.casts_shadow() {
            let sigma = state.shadow_blur / 2.0;
            let pad = blur_extent(sigma) + 1.0;
            if let Some(bounds) = Rect::from_xywh(adj_dx, adj_dy, adj_dw, adj_dh)
                && let Some((x, y, width, height)) = shadow_region(
                    bounds,
                    state.transform,
                    (state.shadow_offset_x, state.shadow_offset_y),
                    pad,
                    (pixmap.width() as f32, pixmap.height() as f32),
                )
                && let Some(mut plane) = Pixmap::new(width, height)
            {
                let transform = state
                    .transform
                    .post_translate(
                        state.shadow_offset_x - x as f32,
                        state.shadow_offset_y - y as f32,
                    )
                    .pre_concat(local_to_user);
                plane.draw_pixmap(0, 0, cropped, &paint, transform, None);
                let mut alpha: Vec<u8> = plane.pixels().iter().map(|px| px.alpha()).collect();
                blur_alpha(&mut alpha, width as usize, height as usize, sigma);
                if let Some(shadow) = shadow_pixmap(&alpha, width, height, state.shadow_color) {
                    pixmap.draw_pixmap(
                        x,
                        y,
                        shadow.as_ref(),
                        &PixmapPaint::default(),
                        Transform::identity(),
                        None,
                    );
                }
            }
        }
        let transform = state.transform.pre_concat(local_to_user);
        pixmap.draw_pixmap(0, 0, cropped, &paint, transform, None);
    }

    /// `text` measured at the origin (see [`Self::measure_text`]).
    fn measure(&mut self, text: &str) -> TextMetrics {
        let NativeCanvas2D { state, scale, .. } = self;
        let font_css = state.font.to_css();
        let letter_spacing = state.letter_spacing.to_bits();
        let baseline = state.text_baseline;
        let align = state.text_align;
        let hash = measure_hash(font_css, letter_spacing, baseline, align, text);
        if let Ok(cache) = MEASURE_CACHE.lock()
            && let Some(hit) = cache.get(hash, font_css, letter_spacing, baseline, align, text)
        {
            return hit;
        }
        let metrics = {
            let mut font_system = font_system();
            let shaped = shape_text(&mut font_system, text, &state.font, state.letter_spacing);
            let shift = state.text_align.shift(shaped.line.w);
            let baseline = state.text_baseline.offset(shaped.ascent, shaped.descent);
            // The ink sits where it does from the alphabetic baseline; the baseline
            // line `textBaseline` names is `baseline` below it (negative: above).
            let ink = measure_run_ink(
                &mut font_system,
                scale,
                &shaped.line,
                Point::from_xy(shift, 0.0),
                shaped.fake_bold_width,
            )
            .unwrap_or_else(|| Rect::from_ltrb(0.0, 0.0, 0.0, 0.0).unwrap());
            TextMetrics {
                width: shaped.line.w,
                ascent: -ink.top() - baseline,
                descent: ink.bottom() + baseline,
                left: -ink.left(),
                right: ink.right(),
                font_ascent: shaped.ascent - baseline,
                font_descent: shaped.descent + baseline,
            }
        };
        if let Ok(mut cache) = MEASURE_CACHE.lock() {
            cache.insert(
                hash,
                MeasureKey {
                    font: Arc::clone(&state.font.css),
                    letter_spacing,
                    baseline,
                    align,
                    text: text.to_owned(),
                },
                metrics,
            );
        }
        metrics
    }

    /// `text` drawn at `(x, y)`, stroked when `stroke`.
    fn draw_text(&mut self, text: &str, x: f64, y: f64, stroke: bool) {
        if self.pixmap.is_none() {
            return;
        }
        let text = canvas_text(text);
        let paint = if stroke {
            self.state.stroke.clone()
        } else {
            self.state.fill.clone()
        };
        if paint.is_invisible() && !self.state.casts_shadow() {
            return;
        }
        let mut font_system = font_system();
        let state = &self.state;
        let shaped = shape_text(&mut font_system, &text, &state.font, state.letter_spacing);
        let shift = state.text_align.shift(shaped.line.w);
        // `y` is the `textBaseline` line: the alphabetic baseline sits `offset`
        // below it. Skia rounds a glyph's vertical origin to the nearest device
        // pixel (subpixel positioning is horizontal only), so snap it under a
        // transform with no vertical shear.
        let offset = state.text_baseline.offset(shaped.ascent, shaped.descent);
        let mut baseline_y = y as f32 + offset;
        let transform = state.transform;
        if state.text_baseline == TextBaseline::Alphabetic
            && transform.kx == 0.0
            && transform.sy != 0.0
            && transform.sy.is_finite()
        {
            let device = transform.sy * baseline_y + transform.ty;
            if device.is_finite() {
                baseline_y = (device.round() - transform.ty) / transform.sy;
            }
        }
        let run = build_text_run(
            &mut font_system,
            &mut self.scale,
            &shaped.line,
            Point::from_xy(x as f32 + shift, baseline_y),
            state.transform,
            &paint,
            shaped.fake_bold_width,
        );
        if run.is_empty() {
            return;
        }
        let stroke = stroke.then(|| state.stroke());
        self.draw_run(&run, &paint, stroke.as_ref());
    }

    /// Draws `run` with `paint` (stroked when `stroke`), casting the shadow
    /// first: the silhouette is rendered apart, under the transform and the
    /// offset (which are device pixels, not transformed), blurred, tinted
    /// and composited. It is rendered where the offset puts it on the
    /// canvas, so a drawing far off it (a text PixiJS lifts by its shadow's
    /// distance) still casts its shadow on it.
    fn draw_run(&mut self, run: &TextRun, paint: &PaintStyle, stroke: Option<&Stroke>) {
        let NativeCanvas2D {
            pixmap: Some(pixmap),
            state,
            ..
        } = self
        else {
            return;
        };
        let Some(bounds) = run.bounds else {
            return;
        };
        if state.composite == CompositeOp::Copy {
            pixmap.fill(Color::TRANSPARENT);
        }
        if state.casts_shadow() {
            let sigma = state.shadow_blur / 2.0;
            let pad = blur_extent(sigma) + 1.0;
            let region = shadow_region(
                bounds,
                state.transform,
                (state.shadow_offset_x, state.shadow_offset_y),
                pad,
                (pixmap.width() as f32, pixmap.height() as f32),
            );
            if let Some((x, y, width, height)) = region
                && let Some(mut plane) = Pixmap::new(width, height)
            {
                let transform = state.transform.post_translate(
                    state.shadow_offset_x - x as f32,
                    state.shadow_offset_y - y as f32,
                );
                paint_run(
                    &mut plane,
                    run,
                    transform,
                    &PaintStyle::Solid(BLACK),
                    stroke,
                );
                let mut alpha: Vec<u8> = plane.pixels().iter().map(|px| px.alpha()).collect();
                blur_alpha(&mut alpha, width as usize, height as usize, sigma);
                if let Some(shadow) = shadow_pixmap(&alpha, width, height, state.shadow_color) {
                    pixmap.draw_pixmap(
                        x,
                        y,
                        shadow.as_ref(),
                        &PixmapPaint::default(),
                        Transform::identity(),
                        None,
                    );
                }
            }
        }
        paint_run(pixmap, run, state.transform, paint, stroke);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use serde_json::Value;

    use super::*;

    /// A raw TrueType/OpenType font from the system database and one of
    /// its families, for tests that must work on macOS and Linux alike:
    /// prefers Arial when installed, else the first single-face sfnt.
    fn system_sfnt() -> (Vec<u8>, String) {
        let font_system = font_system();
        let mut fallback: Option<(Vec<u8>, String)> = None;
        for face in font_system.db().faces() {
            let bytes = match &face.source {
                cosmic_text::fontdb::Source::Binary(data) => data.as_ref().as_ref().to_vec(),
                cosmic_text::fontdb::Source::File(path) => match std::fs::read(path) {
                    Ok(bytes) => bytes,
                    Err(_) => continue,
                },
                cosmic_text::fontdb::Source::SharedFile(_, data) => data.as_ref().as_ref().to_vec(),
            };
            if bytes.len() < 4 {
                continue;
            }
            let sfnt = matches!(&bytes[..4], [0, 1, 0, 0] | [b'O', b'T', b'T', b'O']);
            if !sfnt {
                continue;
            }
            let family = face
                .families
                .first()
                .map(|(name, _)| name.clone())
                .unwrap_or_else(|| "sans-serif".to_owned());
            if family.eq_ignore_ascii_case("Arial") {
                return (bytes, family);
            }
            if fallback.is_none() {
                fallback = Some((bytes, family));
            }
        }
        fallback.expect("a system TrueType or OpenType font")
    }

    /// A canvas with a font, 32px Arial unless said (a font every Mac has,
    /// whose metrics these tests lean on: 2048 units per em, rising 1854
    /// and sinking 434).
    fn canvas(width: u32, height: u32, font: &str) -> NativeCanvas2D {
        let mut canvas = NativeCanvas2D::new(width, height);
        canvas.set_font(font.to_owned());
        canvas
    }

    /// `text` measured, parsed.
    fn measured(canvas: &mut NativeCanvas2D, text: &str) -> Value {
        serde_json::from_str(&canvas.measure_text(text.to_owned())).expect("JSON")
    }

    fn metric(metrics: &Value, name: &str) -> f32 {
        metrics[name].as_f64().expect("a number") as f32
    }

    fn near(a: f32, b: f32, tolerance: f32) -> bool {
        (a - b).abs() <= tolerance
    }

    fn pixel(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let at = ((y * width + x) * 4) as usize;
        rgba[at..at + 4].try_into().expect("four bytes")
    }

    /// The bounds of the pixels at least half covered, in pixel coordinates
    /// (`left`, `top`, `right`, `bottom`, the edges outside the pixels):
    /// `None` when no pixel is.
    fn ink(rgba: &[u8], width: u32, height: u32) -> Option<(f32, f32, f32, f32)> {
        let mut bounds: Option<(u32, u32, u32, u32)> = None;
        for y in 0..height {
            for x in 0..width {
                if pixel(rgba, width, x, y)[3] < 128 {
                    continue;
                }
                bounds = Some(match bounds {
                    None => (x, y, x, y),
                    Some((l, t, r, b)) => (l.min(x), t.min(y), r.max(x), b.max(y)),
                });
            }
        }
        bounds.map(|(l, t, r, b)| (l as f32, t as f32, r as f32 + 1.0, b as f32 + 1.0))
    }

    fn count(rgba: &[u8], keep: impl Fn(u8) -> bool) -> usize {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .filter(|px| keep(px[3]))
            .count()
    }

    // --- Fonts and colors -----------------------------------------------------------------------

    /// The machine's fonts are found, with the ones the tests set text in.
    #[test]
    fn the_system_fonts_are_found() {
        assert!(NativeCanvas2D::has_system_fonts());
        let families = NativeCanvas2D::font_families();
        assert!(!families.is_empty(), "system fonts should be discovered");
        #[cfg(target_os = "macos")]
        for family in ["Arial", "Helvetica", "Menlo", "Apple Color Emoji"] {
            assert!(
                families.iter().any(|f| f == family),
                "{family} is installed: {} families",
                families.len()
            );
        }
    }

    /// The `font` shorthand: style, weight, size (with its units) and the
    /// family list, as PixiJS and a page write it; what is invalid is no font.
    #[test]
    fn the_font_shorthand_is_parsed() {
        let named = |name: &str| FontFamily::Named(name.to_owned());
        let spec = FontSpec::parse("italic bold 24px 'PingFang SC', Arial, sans-serif").unwrap();
        assert_eq!(
            spec,
            FontSpec {
                style: Style::Italic,
                weight: 700,
                size: 24.0,
                families: vec![named("PingFang SC"), named("Arial"), FontFamily::System],
                small_caps: false,
                css: "italic 700 24px \"PingFang SC\", \"Arial\", system-ui".into(),
            }
        );
        assert_eq!(
            spec.to_css(),
            "italic 700 24px \"PingFang SC\", \"Arial\", system-ui"
        );
        assert_eq!(FontSpec::parse(spec.to_css()), Some(spec.clone()));
        let spec = FontSpec::parse("600 16px sans-serif").unwrap();
        assert_eq!(
            (spec.style, spec.weight, spec.size),
            (Style::Normal, 600, 16.0)
        );
        assert_eq!(spec.families, vec![FontFamily::System]);
        // PixiJS's own string, an empty fontVariant leaving two spaces.
        let spec =
            FontSpec::parse("normal  400 26px \"Arial\",\"Helvetica Neue\",sans-serif").unwrap();
        assert_eq!((spec.weight, spec.size), (400, 26.0));
        assert_eq!(
            spec.families,
            vec![named("Arial"), named("Helvetica Neue"), FontFamily::System]
        );
        assert_eq!(
            FontSpec::parse("oblique 300 12px/1.5 monospace").unwrap(),
            FontSpec {
                style: Style::Italic,
                weight: 300,
                size: 12.0,
                families: vec![FontFamily::Monospace],
                small_caps: false,
                css: "italic 300 12px monospace".into(),
            }
        );
        assert_eq!(FontSpec::parse("bold 1.5rem serif").unwrap().size, 24.0);
        assert!(near(
            FontSpec::parse("10pt system-ui").unwrap().size,
            40.0 / 3.0,
            0.001
        ));
        let small_caps = FontSpec::parse("italic small-caps bold 12px Arial").unwrap();
        assert_eq!(small_caps.weight, 700);
        assert!(small_caps.small_caps);
        assert_eq!(small_caps.to_css(), "italic small-caps 700 12px \"Arial\"");
        assert_eq!(
            FontSpec::parse("small-caps 12px Arial").unwrap().weight,
            400
        );
        assert_eq!(
            FontSpec::default(),
            FontSpec {
                style: Style::Normal,
                weight: 400,
                size: 10.0,
                families: vec![FontFamily::System],
                small_caps: false,
                css: "400 10px system-ui".into(),
            }
        );
        assert_eq!(
            FontSpec::parse(FontSpec::default().to_css()),
            Some(FontSpec::default())
        );
        for invalid in [
            "",
            "24px",
            "garbage",
            "italic",
            "24 Arial",
            "bold 24px",
            "0px Arial",
            "12px",
            "italic 12px/",
        ] {
            assert!(FontSpec::parse(invalid).is_none(), "{invalid:?}");
        }
    }

    /// A `font` that is invalid is ignored, the previous one kept; so is a
    /// baseline, an alignment or a line setting that is not one.
    #[test]
    fn invalid_settings_are_ignored() {
        let mut canvas = canvas(8, 8, "400 24px Arial");
        canvas.set_font("nonsense".to_owned());
        assert_eq!(canvas.font(), "400 24px \"Arial\"");
        canvas.set_text_baseline("middle".to_owned());
        canvas.set_text_baseline("sideways".to_owned());
        assert_eq!(canvas.text_baseline(), "middle");
        canvas.set_text_align("right".to_owned());
        canvas.set_text_align("justified".to_owned());
        assert_eq!(canvas.text_align(), "right");
        canvas.set_line_width(3.0);
        canvas.set_line_width(0.0);
        canvas.set_line_width(f64::NAN);
        canvas.set_miter_limit(2.0);
        canvas.set_miter_limit(-1.0);
        canvas.set_line_cap("round".to_owned());
        canvas.set_line_cap("pointy".to_owned());
        canvas.set_line_join("bevel".to_owned());
        canvas.set_line_join("sharp".to_owned());
        canvas.set_letter_spacing(2.5);
        canvas.set_letter_spacing(f64::INFINITY);
        assert_eq!(canvas.letter_spacing(), 2.5);
        // The kept settings show in a stroke: a 3px miter-2 round-cap bevel
        // stroke of "l" is a hollow bar wider than the 1px one.
        let stroke = canvas.state.stroke();
        assert_eq!((stroke.width, stroke.miter_limit), (3.0, 2.0));
        assert_eq!(
            (stroke.line_cap, stroke.line_join),
            (LineCap::Round, LineJoin::Bevel)
        );
        assert_eq!(canvas.state.text_align, TextAlign::Right);
    }

    /// CSS colors: the hex forms, `rgb()` and `rgba()`, the named colors and
    /// `transparent`; what is not a color keeps the previous style.
    #[test]
    fn css_colors_are_parsed() {
        assert_eq!(parse_color("#f0a"), Some([255, 0, 170, 255]));
        assert_eq!(parse_color("#112233"), Some([17, 34, 51, 255]));
        assert_eq!(parse_color("#11223380"), Some([17, 34, 51, 128]));
        assert_eq!(parse_color("#f0a0"), Some([255, 0, 170, 0]));
        assert_eq!(parse_color("rgb(10, 20, 30)"), Some([10, 20, 30, 255]));
        assert_eq!(
            parse_color("rgba(10, 20, 30, 0.5)"),
            Some([10, 20, 30, 128])
        );
        assert_eq!(parse_color("rgba(10, 20, 30, 0)"), Some([10, 20, 30, 0]));
        assert_eq!(parse_color("rgb(10 20 30 / 25%)"), Some([10, 20, 30, 64]));
        assert_eq!(parse_color("black"), Some([0, 0, 0, 255]));
        assert_eq!(parse_color("Red"), Some([255, 0, 0, 255]));
        assert_eq!(parse_color("transparent"), Some([0, 0, 0, 0]));
        assert_eq!(parse_color("hsl(120, 100%, 50%)"), Some([0, 255, 0, 255]));
        for invalid in ["", "#12345", "not a color", "rgb(1, 2)", "rgb(300, 0, 0"] {
            assert_eq!(parse_color(invalid), None, "{invalid:?}");
        }
        let mut canvas = NativeCanvas2D::new(1, 1);
        canvas.set_fill_color("red".to_owned());
        canvas.set_fill_color("blurple".to_owned());
        canvas.set_stroke_color("#00ff0080".to_owned());
        canvas.set_stroke_color("#00ff00".to_owned());
        assert_eq!(canvas.state.fill, PaintStyle::Solid([255, 0, 0, 255]));
        assert_eq!(canvas.state.stroke, PaintStyle::Solid([0, 255, 0, 255]));
    }

    /// A gradient's JSON, and what is refused.
    #[test]
    fn gradients_are_parsed() {
        let linear = PaintStyle::parse_gradient(
            r##"{ "kind": "linear", "x0": 0, "y0": 0, "x1": 100, "y1": 0,
                "stops": [ { "offset": 0.2, "color": "#f00" }, { "offset": 1.5, "color": "rgba(0,0,255,0.5)" } ] }"##,
        )
        .unwrap();
        assert_eq!(
            linear,
            PaintStyle::Linear {
                start: (0.0, 0.0),
                end: (100.0, 0.0),
                stops: vec![
                    Stop {
                        offset: 0.2,
                        color: [255, 0, 0, 255]
                    },
                    Stop {
                        offset: 1.0,
                        color: [0, 0, 255, 128]
                    },
                ],
            }
        );
        let radial = PaintStyle::parse_gradient(
            r#"{ "kind": "radial", "x0": 50, "y0": 50, "r0": 0, "x1": 50, "y1": 50, "r1": 40,
                "stops": [{ "offset": 1, "color": "black" }, { "offset": 0, "color": "white" }] }"#,
        )
        .unwrap();
        assert_eq!(
            radial,
            PaintStyle::Radial {
                start: (50.0, 50.0),
                r0: 0.0,
                end: (50.0, 50.0),
                r1: 40.0,
                stops: vec![
                    Stop {
                        offset: 0.0,
                        color: [255, 255, 255, 255]
                    },
                    Stop {
                        offset: 1.0,
                        color: BLACK
                    },
                ],
            }
        );
        for invalid in [
            "{}",
            "{",
            r#"{ "kind": "linear", "x0": 0, "y0": 0, "x1": 1, "y1": 1, "stops": [] }"#,
            r#"{ "kind": "linear", "x0": 0, "y0": 0, "x1": 1, "y1": 1, "stops": [{ "offset": 0, "color": "nope" }] }"#,
            r#"{ "kind": "linear", "x0": 0, "y0": 0, "x1": 1, "y1": 1, "stops": [{ "offset": "0", "color": "red" }] }"#,
            r#"{ "kind": "radial", "x0": 0, "y0": 0, "r0": -1, "x1": 0, "y1": 0, "r1": 10, "stops": [{ "offset": 0, "color": "red" }] }"#,
            r#"{ "kind": "conic", "x0": 0 }"#,
            r#"{ "kind": "linear", "x0": 0, "y0": 0, "x1": 1, "y1": 1, "stops": [{ "offset": 0, "color": "red" }], "extra": 1 }"#,
        ] {
            assert!(PaintStyle::parse_gradient(invalid).is_err(), "{invalid}");
        }
        let mut canvas = NativeCanvas2D::new(1, 1);
        canvas.set_fill_gradient(r#"{ "kind": "linear", "x0": 0, "y0": 0, "x1": 10, "y1": 0, "stops": [{ "offset": 0, "color": "red" }] }"#.to_owned()).unwrap();
        assert!(canvas.set_stroke_gradient("nope".to_owned()).is_err());
        assert_eq!(canvas.state.stroke, PaintStyle::Solid(BLACK));
        assert_eq!(
            canvas.state.fill,
            PaintStyle::Linear {
                start: (0.0, 0.0),
                end: (10.0, 0.0),
                stops: vec![Stop {
                    offset: 0.0,
                    color: [255, 0, 0, 255]
                }],
            }
        );
        // A paint nothing shows through.
        assert!(PaintStyle::Solid([1, 2, 3, 0]).is_invisible());
        assert!(!PaintStyle::Solid([1, 2, 3, 1]).is_invisible());
        let clear = Stop {
            offset: 0.0,
            color: [0, 0, 0, 0],
        };
        assert!(
            PaintStyle::Linear {
                start: (0.0, 0.0),
                end: (0.0, 0.0),
                stops: vec![clear.clone()],
            }
            .is_invisible()
        );
        assert!(
            PaintStyle::Linear {
                start: (0.0, 0.0),
                end: (1.0, 0.0),
                stops: vec![clear],
            }
            .is_invisible()
        );
    }

    // --- Measuring -----------------------------------------------------------------------------

    /// Latin and CJK text measure to their advances, scaling with the size.
    #[test]
    fn text_measures_to_its_advance() {
        let families = NativeCanvas2D::font_families();
        let has_arial = families.iter().any(|f| f == "Arial");
        let mut canvas = canvas(8, 8, "32px Arial");
        let hello = measured(&mut canvas, "Hello");
        assert!(
            metric(&hello, "width") > 40.0,
            "Hello at 32px: {}",
            hello["width"]
        );
        if has_arial {
            assert!(
                near(metric(&hello, "width"), 72.9, 2.5),
                "Hello at 32px: {}",
                hello["width"]
            );
        }
        // Four em: one CJK glyph each, found by script for Arial.
        let cjk = measured(&mut canvas, "你好世界");
        assert!(near(metric(&cjk, "width"), 128.0, 6.0), "{}", cjk["width"]);
        assert!(metric(&cjk, "actualBoundingBoxAscent") > 20.0);
        assert!(metric(&cjk, "actualBoundingBoxDescent") > 2.0);
        // Twice the size, twice the width and ink.
        let mut small = self::canvas(8, 8, "16px Arial");
        let half = measured(&mut small, "Hello");
        assert!(near(
            metric(&hello, "width") / metric(&half, "width"),
            2.0,
            0.02
        ));
        assert!(near(
            metric(&hello, "actualBoundingBoxAscent") / metric(&half, "actualBoundingBoxAscent"),
            2.0,
            0.05
        ));
        assert!(metric(&hello, "fontBoundingBoxAscent") > 18.0, "{hello}");
        assert!(metric(&hello, "fontBoundingBoxDescent") > 2.0, "{hello}");
        if has_arial {
            // Arial's box: 1854 up and 434 down of 2048.
            assert!(
                near(metric(&hello, "fontBoundingBoxAscent"), 28.96, 0.3),
                "{}",
                hello
            );
            assert!(near(metric(&hello, "fontBoundingBoxDescent"), 6.78, 0.3));
        }
        // Nothing measures to nothing.
        let empty = measured(&mut canvas, "");
        for name in [
            "width",
            "actualBoundingBoxAscent",
            "actualBoundingBoxDescent",
            "actualBoundingBoxLeft",
            "actualBoundingBoxRight",
        ] {
            assert_eq!(metric(&empty, name), 0.0, "{name}");
        }
        let spaces = measured(&mut canvas, "   ");
        assert!(metric(&spaces, "width") > 10.0, "{spaces}");
        if has_arial {
            assert!(near(metric(&spaces, "width"), 26.7, 1.0));
        }
        assert_eq!(metric(&spaces, "actualBoundingBoxAscent"), 0.0);
        // The transform does not apply to measuring.
        let mut scaled = self::canvas(8, 8, "32px Arial");
        scaled.scale(3.0, 0.5);
        scaled.translate(100.0, 100.0);
        assert_eq!(measured(&mut scaled, "Hello"), hello);
    }

    /// PixiJS's metrics string rises and sinks: its ascent and descent are
    /// positive from every baseline but shift with it, as the font box does.
    #[test]
    fn font_metrics_string_rises_and_sinks() {
        let mut canvas = canvas(8, 8, "32px Arial");
        let alphabetic = measured(&mut canvas, "|ÉqÅ");
        let ascent = metric(&alphabetic, "actualBoundingBoxAscent");
        let descent = metric(&alphabetic, "actualBoundingBoxDescent");
        let font_ascent = metric(&alphabetic, "fontBoundingBoxAscent");
        let font_descent = metric(&alphabetic, "fontBoundingBoxDescent");
        assert!(ascent > 16.0 && ascent < 42.0, "ascent {ascent}");
        assert!(descent > 3.0 && descent < 12.0, "descent {descent}");
        assert!(font_ascent > 16.0, "font_ascent {font_ascent}");
        assert!(font_descent > 3.0, "font_descent {font_descent}");
        if NativeCanvas2D::font_families().iter().any(|f| f == "Arial") {
            assert!(ascent > 24.0 && ascent < 32.0, "ascent {ascent}");
            assert!(descent > 5.0 && descent < 9.0, "descent {descent}");
            assert!(font_ascent >= ascent - 0.01);
            assert!(font_descent >= descent - 0.01);
        }

        canvas.set_text_baseline("top".to_owned());
        let top = measured(&mut canvas, "|ÉqÅ");
        assert!(metric(&top, "fontBoundingBoxAscent").abs() < 0.01);
        assert!(near(
            metric(&top, "fontBoundingBoxDescent"),
            font_ascent + font_descent,
            0.01
        ));
        assert!(near(
            metric(&top, "actualBoundingBoxAscent"),
            ascent - font_ascent,
            0.01
        ));
        assert!(near(
            metric(&top, "actualBoundingBoxDescent"),
            descent + font_ascent,
            0.01
        ));

        canvas.set_text_baseline("bottom".to_owned());
        let bottom = measured(&mut canvas, "|ÉqÅ");
        assert!(metric(&bottom, "fontBoundingBoxDescent").abs() < 0.01);
        assert!(near(
            metric(&bottom, "fontBoundingBoxAscent"),
            font_ascent + font_descent,
            0.01
        ));
        assert!(near(
            metric(&bottom, "actualBoundingBoxAscent"),
            ascent + font_descent,
            0.01
        ));

        canvas.set_text_baseline("middle".to_owned());
        let middle = measured(&mut canvas, "|ÉqÅ");
        let half = (font_ascent - font_descent) / 2.0;
        assert!(near(
            metric(&middle, "fontBoundingBoxAscent"),
            font_ascent - half,
            0.01
        ));
        assert!(near(
            metric(&middle, "fontBoundingBoxDescent"),
            font_descent + half,
            0.01
        ));

        canvas.set_text_baseline("ideographic".to_owned());
        assert_eq!(measured(&mut canvas, "|ÉqÅ"), bottom);
        // A canvas without the hanging metric hangs at four fifths of the ascent.
        canvas.set_text_baseline("hanging".to_owned());
        let hanging = measured(&mut canvas, "|ÉqÅ");
        assert!(near(
            metric(&hanging, "actualBoundingBoxAscent"),
            ascent - font_ascent * 0.8,
            0.01
        ));
    }

    /// Letter spacing follows every glyph, the last one too (a browser's
    /// `letterSpacing`, which PixiJS corrects for), in measuring.
    #[test]
    fn letter_spacing_widens_the_advance() {
        let mut canvas = canvas(8, 8, "32px Arial");
        let plain = metric(&measured(&mut canvas, "Hello"), "width");
        canvas.set_letter_spacing(4.0);
        let spaced = measured(&mut canvas, "Hello");
        assert!(
            near(metric(&spaced, "width"), plain + 5.0 * 4.0, 0.5),
            "{}",
            spaced["width"]
        );
        // The ink starts where it did: the left of the first glyph is untouched.
        canvas.set_letter_spacing(-2.0);
        assert!(near(
            metric(&measured(&mut canvas, "Hello"), "width"),
            plain - 10.0,
            0.5
        ));
    }

    /// The alignment moves the ink about `x`: the left and right of the box
    /// measured from the alignment point.
    #[test]
    fn alignment_shifts_the_ink_box() {
        let mut canvas = canvas(8, 8, "32px Arial");
        let left = measured(&mut canvas, "Hello");
        let (ll, lr) = (
            metric(&left, "actualBoundingBoxLeft"),
            metric(&left, "actualBoundingBoxRight"),
        );
        let width = metric(&left, "width");
        canvas.set_text_align("center".to_owned());
        let center = measured(&mut canvas, "Hello");
        assert!(near(
            metric(&center, "actualBoundingBoxLeft"),
            width / 2.0 + ll,
            0.01
        ));
        assert!(near(
            metric(&center, "actualBoundingBoxRight"),
            lr - width / 2.0,
            0.01
        ));
        canvas.set_text_align("right".to_owned());
        let right = measured(&mut canvas, "Hello");
        assert!(near(
            metric(&right, "actualBoundingBoxLeft"),
            width + ll,
            0.01
        ));
        assert!(near(
            metric(&right, "actualBoundingBoxRight"),
            lr - width,
            0.01
        ));
        assert_eq!(metric(&right, "width"), width);
        canvas.set_text_align("end".to_owned());
        assert_eq!(measured(&mut canvas, "Hello"), right);
    }

    /// What a canvas reads as text: a tab or a newline is a space.
    #[test]
    fn whitespace_is_read_as_spaces() {
        let mut canvas = canvas(8, 8, "32px Arial");
        assert_eq!(canvas_text("a\tb\nc\rd\u{0c}e"), "a b c d e");
        assert_eq!(canvas_text("a b"), "a b");
        assert_eq!(canvas_text(""), "");
        assert_eq!(canvas_text("\u{00a0}"), "\u{00a0}");
        assert_eq!(
            measured(&mut canvas, "a\nb")["width"],
            measured(&mut canvas, "a b")["width"]
        );
    }

    /// `measure_text_values` returns the seven `TextMetrics` numbers in
    /// JSON order, exactly matching the private metrics and the JSON
    /// `measure_text` writes; the cache keeps and distinguishes canvas text
    /// state.
    #[test]
    fn measure_text_values_match_json_and_private_metrics() {
        let names = [
            "width",
            "actualBoundingBoxAscent",
            "actualBoundingBoxDescent",
            "actualBoundingBoxLeft",
            "actualBoundingBoxRight",
            "fontBoundingBoxAscent",
            "fontBoundingBoxDescent",
        ];
        let mut measurer = canvas(8, 8, "32px Arial");
        for text in ["Hello", "|ÉqÅM", "你好", ""] {
            let values = measurer.measure_text_values(text.to_owned());
            assert_eq!(values.len(), 7, "{text:?}");
            let metrics = measurer.measure(text);
            let expected = [
                f64::from(metrics.width),
                f64::from(metrics.ascent),
                f64::from(metrics.descent),
                f64::from(metrics.left),
                f64::from(metrics.right),
                f64::from(metrics.font_ascent),
                f64::from(metrics.font_descent),
            ];
            assert_eq!(values, expected, "{text:?}");
            let json: Value =
                serde_json::from_str(&measurer.measure_text(text.to_owned())).expect("JSON");
            for (name, value) in names.iter().zip(&values) {
                let parsed = json[*name].as_f64().expect("a number");
                assert!(
                    (*value - parsed).abs() < 1e-3,
                    "{text:?} {name}: {value} vs {parsed}"
                );
            }
            assert_eq!(
                measurer.measure_text_values(text.to_owned()),
                values,
                "{text:?} cache hit"
            );
        }

        let mut state = canvas(8, 8, "32px Arial");
        let base = state.measure_text_values("Hello".to_owned());

        state.set_font("64px Arial".to_owned());
        let bigger = state.measure_text_values("Hello".to_owned());
        assert_ne!(bigger, base);
        assert!(
            bigger[0] > base[0] * 1.8,
            "64px width {} vs {}",
            bigger[0],
            base[0]
        );

        state.set_text_baseline("top".to_owned());
        let top = state.measure_text_values("Hello".to_owned());
        assert_ne!(top, bigger);
        assert!(top[5].abs() < 0.01, "top font ascent {}", top[5]);
        assert!(
            (top[0] - bigger[0]).abs() < 1e-3,
            "width keeps across baselines"
        );

        state.set_text_align("center".to_owned());
        let center = state.measure_text_values("Hello".to_owned());
        assert_ne!(center, top);
        assert!(
            (center[0] - top[0]).abs() < 1e-3,
            "width keeps across aligns"
        );
        assert!(
            (center[3] - top[3]).abs() > 0.01 || (center[4] - top[4]).abs() > 0.01,
            "center shifts the ink box: {} vs {}",
            center[3],
            top[3]
        );

        state.set_letter_spacing(4.0);
        let spaced = state.measure_text_values("Hello".to_owned());
        assert_ne!(spaced, center);
        assert!(
            (spaced[0] - (center[0] + 20.0)).abs() < 0.01,
            "letter spacing widens the advance: {} vs {}",
            spaced[0],
            center[0]
        );

        state.set_font("32px Arial".to_owned());
        state.set_text_baseline("alphabetic".to_owned());
        state.set_text_align("start".to_owned());
        state.set_letter_spacing(0.0);
        assert_eq!(state.measure_text_values("Hello".to_owned()), base);
    }

    /// The measure cache keeps a bounded number of entries and evicts half,
    /// not all, when full; `clear` empties it.
    #[test]
    fn measure_cache_evicts_half_at_the_limit() {
        let metrics = |i: usize| TextMetrics {
            width: i as f32,
            ascent: 1.0,
            descent: 2.0,
            left: 3.0,
            right: 4.0,
            font_ascent: 5.0,
            font_descent: 6.0,
        };
        let key = |i: usize| MeasureKey {
            font: Arc::from("400 16px \"Arial\""),
            letter_spacing: 0,
            baseline: TextBaseline::Alphabetic,
            align: TextAlign::Start,
            text: format!("text {i}"),
        };
        let mut cache = MeasureCache::default();
        for i in 0..MEASURE_CACHE_LIMIT {
            cache.insert(i as u64, key(i), metrics(i));
        }
        assert_eq!(cache.entries, MEASURE_CACHE_LIMIT);

        let newest = MEASURE_CACHE_LIMIT;
        let newest_text = format!("text {newest}");
        let font = "400 16px \"Arial\"";
        cache.insert(newest as u64, key(newest), metrics(newest));
        assert!(
            cache.entries <= MEASURE_CACHE_LIMIT,
            "bounded: {}",
            cache.entries
        );
        assert!(
            cache.entries > MEASURE_CACHE_LIMIT / 4,
            "half retained, not cleared: {}",
            cache.entries
        );
        let got = cache
            .get(
                newest as u64,
                font,
                0,
                TextBaseline::Alphabetic,
                TextAlign::Start,
                &newest_text,
            )
            .expect("the newest entry survives eviction");
        assert_eq!(got.width, newest as f32);
        assert_eq!(got.font_descent, 6.0);

        cache.clear();
        assert_eq!(cache.entries, 0);
        assert!(
            cache
                .get(
                    newest as u64,
                    font,
                    0,
                    TextBaseline::Alphabetic,
                    TextAlign::Start,
                    &newest_text,
                )
                .is_none()
        );
    }

    /// The glyph cache keeps at most `GLYPH_CACHE_LIMIT` outlines and rasters
    /// and evicts half when full; `clear` empties both.
    #[test]
    fn glyph_cache_evicts_half_at_the_limit() {
        let font_id = font_system().db().faces().next().expect("a font face").id;
        let outline_key = |i: usize| GlyphOutlineKey {
            font_id,
            weight: 400,
            glyph_id: i as u16,
            size_bits: i as u32,
        };
        let raster_key = |i: usize| GlyphRasterKey {
            kind: GlyphRasterKind::Color,
            font_id,
            weight: 400,
            glyph_id: i as u16,
            size_bits: i as u32,
        };
        let mut cache = GlyphCache::default();
        for i in 0..GLYPH_CACHE_LIMIT {
            cache.insert_outline(outline_key(i), None);
            cache.insert_raster(raster_key(i), None);
        }
        assert_eq!(cache.outlines.len(), GLYPH_CACHE_LIMIT);
        assert_eq!(cache.rasters.len(), GLYPH_CACHE_LIMIT);
        cache.insert_outline(outline_key(GLYPH_CACHE_LIMIT), None);
        cache.insert_raster(raster_key(GLYPH_CACHE_LIMIT), None);
        for len in [cache.outlines.len(), cache.rasters.len()] {
            assert!(len <= GLYPH_CACHE_LIMIT, "bounded: {len}");
            assert!(
                len > GLYPH_CACHE_LIMIT / 4,
                "half retained, not cleared: {len}"
            );
        }
        assert!(cache.outlines.contains_key(&outline_key(GLYPH_CACHE_LIMIT)));
        assert!(cache.rasters.contains_key(&raster_key(GLYPH_CACHE_LIMIT)));
        cache.clear();
        assert!(cache.outlines.is_empty());
        assert!(cache.rasters.is_empty());
    }

    /// Repeated `fillText`, `strokeText`, synthetic bold, transformed color
    /// glyph drawing and `measureText` hits reuse the same cached glyph
    /// artifacts with bit-identical output; registering a font clears the
    /// glyph cache.
    #[test]
    fn glyph_cache_hits_are_bit_identical_and_font_registration_clears_it() {
        let render = |font: &str, text: &str, stroke: bool, scale: Option<f64>| -> Vec<u8> {
            let mut c = canvas(320, 160, font);
            if let Some(scale) = scale {
                c.scale(scale, scale);
            }
            if stroke {
                c.set_stroke_color("white".to_owned());
                c.set_line_width(2.0);
                c.stroke_text(text.to_owned(), 4.0, 100.0);
            } else {
                c.set_fill_color("white".to_owned());
                c.fill_text(text.to_owned(), 4.0, 100.0);
            }
            c.pixmap.expect("a pixmap").data().to_vec()
        };

        clear_font_caches();
        let fill_first = render("32px Arial", "Cache WAVE lll", false, None);
        let outlines = GLYPH_CACHE.lock().expect("lock").outlines.len();
        assert!(outlines > 0, "fillText cached outlines");
        let fill_second = render("32px Arial", "Cache WAVE lll", false, None);
        assert_eq!(fill_first, fill_second, "repeated fillText pixels");
        assert_eq!(
            GLYPH_CACHE.lock().expect("lock").outlines.len(),
            outlines,
            "the second fillText hits every cached outline"
        );

        clear_font_caches();
        let stroke_first = render("32px Arial", "Stroke WAVE", true, None);
        let stroke_second = render("32px Arial", "Stroke WAVE", true, None);
        assert_eq!(stroke_first, stroke_second, "repeated strokeText pixels");
        assert!(!GLYPH_CACHE.lock().expect("lock").outlines.is_empty());

        clear_font_caches();
        let emoji_font = "80px 'Apple Color Emoji', 'Noto Color Emoji', Arial";
        let emoji_low = render(emoji_font, "😀", false, Some(0.75));
        let emoji_high = render(emoji_font, "😀", false, Some(1.5));
        assert_ne!(emoji_low, emoji_high, "the scale changes the draw");
        let (rasters, _emoji_outlines) = {
            let cache = GLYPH_CACHE.lock().expect("lock");
            (cache.rasters.len(), cache.outlines.len())
        };
        #[cfg(target_os = "macos")]
        assert!(
            rasters >= 2,
            "distinct effective pixel sizes cache separately: {rasters}"
        );
        #[cfg(not(target_os = "macos"))]
        if rasters > 0 {
            assert!(
                rasters >= 2,
                "distinct effective pixel sizes cache separately: {rasters}"
            );
        } else {
            assert!(
                _emoji_outlines > 0,
                "vector emoji fallback still caches outlines"
            );
        }
        assert_eq!(
            emoji_high,
            render(emoji_font, "😀", false, Some(1.5)),
            "repeated scaled color glyph pixels"
        );

        // measureText cache misses reuse the same scaled outlines and give
        // identical metrics before and after clearing the measure cache.
        clear_font_caches();
        let measure = |text: &str| {
            MEASURE_CACHE.lock().expect("lock").clear();
            let mut c = canvas(8, 8, "32px Arial");
            c.measure_text_values(text.to_owned())
        };
        let metrics_first = measure("Cache WAVE lll");
        let outlines = GLYPH_CACHE.lock().expect("lock").outlines.len();
        assert!(outlines > 0, "measureText cached outlines");
        let metrics_second = measure("Cache WAVE lll");
        assert_eq!(metrics_first, metrics_second, "repeated measureText values");
        assert_eq!(
            GLYPH_CACHE.lock().expect("lock").outlines.len(),
            outlines,
            "measureText reuses cached outlines"
        );

        // Synthetic bold uses the same cached outlines; registering a font
        // clears both glyph cache maps.
        let (bytes, _) =
            system_sfnt_with_weight(|weight| weight < 600).expect("a system regular weight font");
        NativeCanvas2D::register_font_face(
            "Nsh Glyph Cache Fake Bold Test".to_owned(),
            bytes,
            400,
            400,
        )
        .expect("single-weight face loads");
        {
            let cache = GLYPH_CACHE.lock().expect("lock");
            assert!(
                cache.outlines.is_empty() && cache.rasters.is_empty(),
                "registering a font clears the glyph cache"
            );
        }
        let bold_font = "700 32px \"Nsh Glyph Cache Fake Bold Test\"";
        let bold_first = render(bold_font, "Bold WAVE", false, None);
        let bold_second = render(bold_font, "Bold WAVE", false, None);
        assert_eq!(bold_first, bold_second, "repeated synthetic bold pixels");
    }

    // --- Drawing -------------------------------------------------------------------------------

    /// Filled text lands where it measured, in its color, solid inside.
    #[test]
    fn filled_text_lands_where_it_measured() {
        let mut canvas = canvas(200, 100, "32px Arial");
        canvas.set_fill_color("red".to_owned());
        canvas.fill_text("Hello".to_owned(), 10.0, 60.0);
        let rgba = canvas.rgba();
        assert_eq!(rgba.len(), 200 * 100 * 4);
        let (left, top, right, bottom) = ink(&rgba, 200, 100).expect("ink");
        let m = measured(&mut canvas, "Hello");
        assert!(
            near(left, 10.0 - metric(&m, "actualBoundingBoxLeft"), 1.5),
            "{left}"
        );
        assert!(
            near(right, 10.0 + metric(&m, "actualBoundingBoxRight"), 1.5),
            "{right}"
        );
        assert!(
            near(top, 60.0 - metric(&m, "actualBoundingBoxAscent"), 1.5),
            "{top}"
        );
        assert!(
            near(bottom, 60.0 + metric(&m, "actualBoundingBoxDescent"), 1.5),
            "{bottom}"
        );
        // The ink is red: opaque inside, red at any coverage (straight alpha
        // keeps the hue), nothing elsewhere.
        let opaque = count(&rgba, |a| a == 255);
        assert!(opaque > 250, "{opaque} opaque pixels");
        for px in rgba.as_chunks::<4>().0 {
            if px[3] > 0 {
                assert_eq!(&px[..3], &[255, 0, 0], "{px:?}");
            }
        }
        assert_eq!(pixel(&rgba, 200, 5, 50), [0, 0, 0, 0]);
        assert_eq!(pixel(&rgba, 200, 199, 99), [0, 0, 0, 0]);
        // The same text, black, over the red: solid black inside, the same ink.
        canvas.set_fill_color("black".to_owned());
        canvas.fill_text("Hello".to_owned(), 10.0, 60.0);
        let rgba = canvas.rgba();
        assert_eq!(ink(&rgba, 200, 100), Some((left, top, right, bottom)));
        for px in rgba.as_chunks::<4>().0 {
            if px[3] == 255 {
                assert_eq!(&px[..3], &[0, 0, 0], "{px:?}");
            }
        }
    }

    /// A stroke is the outline's: hollow, and a line narrower than the glyph
    /// is two bars with the glyph's middle clear.
    #[test]
    fn stroked_text_is_hollow() {
        // Arial's `l` at 128px is a stem 10 pixels wide; a 6px stroke sits 3
        // pixels either side of its edges, leaving its middle 4 clear.
        let mut canvas = canvas(160, 160, "128px Arial");
        canvas.set_stroke_color("black".to_owned());
        canvas.set_line_width(6.0);
        canvas.stroke_text("l".to_owned(), 40.0, 130.0);
        let stroked = canvas.rgba();
        let (left, top, right, bottom) = ink(&stroked, 160, 160).expect("the stroke drew");
        let stem = ((left + right) / 2.0) as u32;
        let column: Vec<u8> = (top as u32..bottom as u32)
            .map(|y| pixel(&stroked, 160, stem, y)[3])
            .collect();
        let opaque = column.iter().filter(|&&a| a == 255).count();
        let clear = column.iter().filter(|&&a| a == 0).count();
        assert!(
            opaque >= 2 && clear > 60,
            "the stem's middle is clear but for the caps: {column:?}"
        );
        assert!(column.contains(&0) && column.contains(&255));
        // Down a row through the stem: two opaque runs with a clear gap between.
        let row: Vec<u8> = (left as u32 - 4..right as u32 + 4)
            .map(|x| pixel(&stroked, 160, x, 60)[3])
            .collect();
        assert!(row.iter().filter(|&&a| a == 255).count() >= 4, "{row:?}");
        assert!(row.contains(&0), "hollow: {row:?}");
        // A filled `l` at the same place is solid across its whole width, inside
        // the stroke's.
        let mut canvas = self::canvas(160, 160, "128px Arial");
        canvas.set_fill_color("black".to_owned());
        canvas.fill_text("l".to_owned(), 40.0, 130.0);
        let filled = canvas.rgba();
        let (fleft, _, fright, _) = ink(&filled, 160, 160).unwrap();
        assert!(
            fleft > left && fright < right,
            "fill {fleft}..{fright}, stroke {left}..{right}"
        );
        for x in fleft as u32..fright as u32 {
            assert!(pixel(&filled, 160, x, 60)[3] >= 128, "solid across, x {x}");
        }
        assert_eq!(
            pixel(&filled, 160, ((fleft + fright) / 2.0) as u32, 60)[3],
            255
        );
    }

    /// `textBaseline` and `textAlign` place the ink; the transform moves and
    /// scales it (HiDPI: `scale(resolution, resolution)` over CSS pixels).
    #[test]
    fn baselines_alignment_and_transforms_place_the_ink() {
        // Top against alphabetic: the ink drops by the font's ascent.
        let mut canvas = canvas(200, 100, "32px Arial");
        canvas.fill_text("Hello".to_owned(), 10.0, 60.0);
        let alphabetic = ink(&canvas.rgba(), 200, 100).unwrap();
        let m = measured(&mut canvas, "Hello");
        let font_ascent = metric(&m, "fontBoundingBoxAscent");
        canvas.set_text_baseline("top".to_owned());
        canvas.clear_rect(0.0, 0.0, 200.0, 100.0);
        canvas.fill_text("Hello".to_owned(), 10.0, 60.0);
        let top = ink(&canvas.rgba(), 200, 100).unwrap();
        let m = measured(&mut canvas, "Hello");
        assert!(near(top.1 - alphabetic.1, font_ascent, 1.5));
        assert!(near(
            top.1,
            60.0 - metric(&m, "actualBoundingBoxAscent"),
            1.5
        ));
        // Bottom: the ink's bottom sits on the line.
        canvas.set_text_baseline("bottom".to_owned());
        canvas.clear_rect(0.0, 0.0, 200.0, 100.0);
        canvas.fill_text("Hello".to_owned(), 10.0, 60.0);
        let bottom = ink(&canvas.rgba(), 200, 100).unwrap();
        let m = measured(&mut canvas, "Hello");
        assert!(near(
            bottom.3,
            60.0 + metric(&m, "actualBoundingBoxDescent"),
            1.5
        ));
        assert!(near(
            bottom.1,
            60.0 - metric(&m, "actualBoundingBoxAscent"),
            1.5
        ));

        // Right-aligned to x = 150: the ink's left edge is where the left-aligned
        // ink starts, moved right by 150 and left by the advance.
        let mut canvas = self::canvas(200, 100, "32px Arial");
        canvas.set_text_align("right".to_owned());
        canvas.fill_text("Hello".to_owned(), 150.0, 60.0);
        let right = ink(&canvas.rgba(), 200, 100).unwrap();
        let m = measured(&mut canvas, "Hello");
        assert!(near(
            right.2,
            150.0 + metric(&m, "actualBoundingBoxRight"),
            1.5
        ));
        assert!(
            near(right.0, 150.0 - metric(&m, "actualBoundingBoxLeft"), 1.5),
            "{}",
            right.0
        );
        assert!(near(
            right.0 - alphabetic.0,
            140.0 - metric(&m, "width"),
            2.0
        ));

        // Resolution 2: the text drawn in CSS pixels is twice the size in pixels,
        // and crisp (solid inside, few edge pixels).
        let mut canvas = self::canvas(400, 200, "32px Arial");
        canvas.scale(2.0, 2.0);
        canvas.fill_text("Hello".to_owned(), 10.0, 60.0);
        let hidpi = ink(&canvas.rgba(), 400, 200).unwrap();
        for (a, b) in [
            (hidpi.0, alphabetic.0 * 2.0),
            (hidpi.1, alphabetic.1 * 2.0),
            (hidpi.2, alphabetic.2 * 2.0),
            (hidpi.3, alphabetic.3 * 2.0),
        ] {
            assert!(near(a, b, 3.0), "{a} vs {b}");
        }
        let rgba = canvas.rgba();
        let opaque = count(&rgba, |a| a == 255) as f32;
        let edge = count(&rgba, |a| a > 0 && a < 255) as f32;
        assert!(opaque / edge > 1.5, "opaque {opaque}, edge {edge}");

        // A letter-spaced drawing is wider by the spacing.
        let mut plain = self::canvas(120, 60, "32px Arial");
        plain.fill_text("ll".to_owned(), 10.0, 50.0);
        let plain = ink(&plain.rgba(), 120, 60).unwrap();
        let mut spaced = self::canvas(120, 60, "32px Arial");
        spaced.set_letter_spacing(10.0);
        spaced.fill_text("ll".to_owned(), 10.0, 50.0);
        let spaced = ink(&spaced.rgba(), 120, 60).unwrap();
        assert!(near(spaced.2 - spaced.0, plain.2 - plain.0 + 10.0, 1.5));

        // CJK and emoji draw: the CJK ink is roughly four em wide; on macOS
        // Apple Color Emoji is a bitmap color font rendered in full color.
        let mut cjk = self::canvas(200, 80, "32px Arial");
        cjk.fill_text("你好世界".to_owned(), 10.0, 60.0);
        let cjk_ink = ink(&cjk.rgba(), 200, 80).expect("CJK ink");
        assert!(near(cjk_ink.2 - cjk_ink.0, 128.0, 12.0), "{cjk_ink:?}");
        assert!(cjk_ink.3 - cjk_ink.1 > 22.0, "{cjk_ink:?}");
        let mut emoji = self::canvas(120, 120, "80px Arial");
        emoji.fill_text("😀".to_owned(), 10.0, 90.0);
        let rgba = emoji.rgba();
        assert!(ink(&rgba, 120, 120).is_some(), "an emoji drew");
        #[cfg(target_os = "macos")]
        {
            assert!(
                rgba.as_chunks::<4>()
                    .0
                    .iter()
                    .any(|px| { px[3] == 255 && (px[0] != px[1] || px[1] != px[2]) }),
                "the emoji is colored"
            );
        }
    }

    /// Gradients paint in user space, under the transform.
    #[test]
    fn gradients_paint_in_user_space() {
        let mut canvas = NativeCanvas2D::new(100, 10);
        canvas
            .set_fill_gradient(
                json!({
                    "kind": "linear", "x0": 0, "y0": 0, "x1": 100, "y1": 0,
                    "stops": [{ "offset": 0, "color": "#ff0000" }, { "offset": 1, "color": "#0000ff" }],
                })
                .to_string(),
            )
            .unwrap();
        canvas.fill_rect(0.0, 0.0, 100.0, 10.0);
        let rgba = canvas.rgba();
        let start = pixel(&rgba, 100, 0, 5);
        assert!(
            start[0] >= 250 && start[1] == 0 && start[2] <= 5 && start[3] == 255,
            "red at the start: {start:?}"
        );
        let far = pixel(&rgba, 100, 99, 5);
        assert!(far[2] >= 250 && far[0] <= 5, "{far:?}");
        let mid = pixel(&rgba, 100, 50, 5);
        assert!(
            near(f32::from(mid[0]), 128.0, 10.0)
                && near(f32::from(mid[2]), 128.0, 10.0)
                && mid[1] == 0,
            "{mid:?}"
        );
        assert_eq!(pixel(&rgba, 100, 0, 0)[3], 255);

        // Under scale(2, 2), a gradient to x = 50 in user units ends at pixel 100.
        let mut canvas = NativeCanvas2D::new(200, 20);
        canvas.scale(2.0, 2.0);
        canvas
            .set_fill_gradient(
                json!({
                    "kind": "linear", "x0": 0, "y0": 0, "x1": 50, "y1": 0,
                    "stops": [{ "offset": 0, "color": "#00ff00" }, { "offset": 1, "color": "#0000ff" }],
                })
                .to_string(),
            )
            .unwrap();
        canvas.fill_rect(0.0, 0.0, 100.0, 10.0);
        let rgba = canvas.rgba();
        let start = pixel(&rgba, 200, 0, 10);
        assert!(
            start[1] >= 250 && start[0] == 0 && start[2] <= 5,
            "{start:?}"
        );
        let far = pixel(&rgba, 200, 99, 19);
        assert!(
            far[2] >= 250 && far[0] == 0 && far[1] <= 5,
            "the gradient ends at device x = 100: {far:?}"
        );
        assert_eq!(
            pixel(&rgba, 200, 150, 19),
            [0, 0, 255, 255],
            "and clamps past it"
        );
        let mid = pixel(&rgba, 200, 50, 10);
        assert!(
            near(f32::from(mid[1]), 128.0, 12.0) && near(f32::from(mid[2]), 128.0, 12.0),
            "{mid:?}"
        );

        // A radial gradient: the center is the first stop, the rim the last, and
        // past the rim the last still.
        let mut canvas = NativeCanvas2D::new(40, 40);
        canvas
            .set_fill_gradient(
                json!({
                    "kind": "radial", "x0": 20, "y0": 20, "r0": 0, "x1": 20, "y1": 20, "r1": 10,
                    "stops": [{ "offset": 0, "color": "#ffffff" }, { "offset": 1, "color": "#000000" }],
                })
                .to_string(),
            )
            .unwrap();
        canvas.fill_rect(0.0, 0.0, 40.0, 40.0);
        let rgba = canvas.rgba();
        let center = pixel(&rgba, 40, 20, 20);
        assert!(
            center[..3].iter().all(|&c| c >= 230) && center[3] == 255,
            "white at the center: {center:?}"
        );
        assert_eq!(pixel(&rgba, 40, 0, 0), [0, 0, 0, 255]);
        let half = pixel(&rgba, 40, 25, 20);
        assert!(
            (100..=130).contains(&half[0]) && half[0] == half[1] && half[1] == half[2],
            "{half:?}"
        );

        // Through text, with a transparent stop in the middle of it.
        let mut canvas = self::canvas(120, 60, "32px Arial");
        canvas
            .set_fill_gradient(
                json!({
                    "kind": "linear", "x0": 0, "y0": 0, "x1": 120, "y1": 0,
                    "stops": [{ "offset": 0, "color": "#ff0000" }, { "offset": 1, "color": "#0000ff" }],
                })
                .to_string(),
            )
            .unwrap();
        canvas.fill_text("Hello".to_owned(), 10.0, 50.0);
        let rgba = canvas.rgba();
        let ink_box = ink(&rgba, 120, 60).unwrap();
        let first = (ink_box.0 + 2.0) as u32;
        let last = ink_box.2 - 3.0;
        let (mut seen_red, mut seen_blue) = (false, false);
        for x in first..last as u32 {
            for y in ink_box.1 as u32..ink_box.3 as u32 {
                let px = pixel(&rgba, 120, x, y);
                if px[3] != 255 {
                    continue;
                }
                if px[0] > 200 && px[2] < 60 {
                    seen_red = true;
                }
                if px[2] > 150 && px[0] < 100 {
                    seen_blue = true;
                }
            }
        }
        assert!(seen_red && seen_blue, "the text runs red to blue");
        // A degenerate gradient paints nothing, as a canvas's does, whatever its
        // stops.
        for degenerate in [
            json!({ "kind": "linear", "x0": 5, "y0": 5, "x1": 5, "y1": 5, "stops": [{ "offset": 0, "color": "red" }] }),
            json!({ "kind": "linear", "x0": 5, "y0": 5, "x1": 5, "y1": 5,
                    "stops": [{ "offset": 0, "color": "red" }, { "offset": 1, "color": "blue" }] }),
            json!({ "kind": "radial", "x0": 5, "y0": 5, "r0": 3, "x1": 5, "y1": 5, "r1": 3,
                    "stops": [{ "offset": 0, "color": "red" }] }),
        ] {
            let mut canvas = self::canvas(40, 40, "32px Arial");
            canvas.set_fill_gradient(degenerate.to_string()).unwrap();
            canvas.fill_rect(0.0, 0.0, 40.0, 40.0);
            assert!(
                canvas.rgba().as_chunks::<4>().0.iter().all(|px| px[3] == 0),
                "{degenerate}"
            );
        }
    }

    /// A shadow is the drawing's silhouette: offset in device pixels (not
    /// transformed), blurred by `shadowBlur`, cast even by a transparent
    /// fill, and drawn under the drawing.
    #[test]
    fn shadows_are_cast_in_device_pixels() {
        // A rectangle's shadow, unblurred: solid, offset, and the fill over it.
        let mut canvas = NativeCanvas2D::new(60, 60);
        canvas.set_fill_color("rgba(255, 0, 0, 0.5)".to_owned());
        canvas.set_shadow("rgba(0, 0, 255, 1)".to_owned(), 0.0, 10.0, 10.0);
        canvas.fill_rect(10.0, 10.0, 20.0, 20.0);
        let rgba = canvas.rgba();
        assert_eq!(
            pixel(&rgba, 60, 12, 12),
            [255, 0, 0, 128],
            "the half-red fill"
        );
        assert_eq!(
            pixel(&rgba, 60, 35, 35),
            [0, 0, 255, 255],
            "the shadow alone"
        );
        assert_eq!(
            pixel(&rgba, 60, 22, 22),
            [128, 0, 127, 255],
            "the fill over the shadow"
        );
        assert_eq!(pixel(&rgba, 60, 5, 5), [0, 0, 0, 0]);
        // Offsets are device pixels: the transform does not scale them.
        let mut canvas = NativeCanvas2D::new(60, 60);
        canvas.scale(2.0, 2.0);
        canvas.set_fill_color("red".to_owned());
        canvas.set_shadow("black".to_owned(), 0.0, 10.0, 0.0);
        canvas.fill_rect(5.0, 5.0, 10.0, 10.0);
        let rgba = canvas.rgba();
        assert_eq!(
            pixel(&rgba, 60, 12, 12),
            [255, 0, 0, 255],
            "the fill, 10..30"
        );
        assert_eq!(
            pixel(&rgba, 60, 35, 12),
            [0, 0, 0, 255],
            "the shadow, 20..40"
        );
        assert_eq!(pixel(&rgba, 60, 8, 12), [0, 0, 0, 0]);
        assert_eq!(pixel(&rgba, 60, 42, 12), [0, 0, 0, 0]);
        // The shadow is cast by a transparent fill too (the silhouette's), and
        // by a stroke.
        let mut canvas = NativeCanvas2D::new(60, 60);
        canvas.set_fill_color("rgba(0, 0, 0, 0)".to_owned());
        canvas.set_shadow("black".to_owned(), 0.0, 5.0, 5.0);
        canvas.fill_rect(10.0, 10.0, 20.0, 20.0);
        let rgba = canvas.rgba();
        assert_eq!(pixel(&rgba, 60, 12, 12), [0, 0, 0, 0]);
        assert_eq!(pixel(&rgba, 60, 16, 16), [0, 0, 0, 255]);
        let mut canvas = self::canvas(80, 80, "64px Arial");
        canvas.set_stroke_color("rgba(0, 0, 0, 0)".to_owned());
        canvas.set_line_width(4.0);
        canvas.set_shadow("black".to_owned(), 0.0, 0.0, 30.0);
        canvas.stroke_text("l".to_owned(), 20.0, 40.0);
        assert!(ink(&canvas.rgba(), 80, 80).is_some());

        // Blurred (sigma 3: boxes of 5, 7 and 7, reaching 8 pixels): the shadow
        // spreads and softens, fading out within its reach.
        let mut canvas = NativeCanvas2D::new(60, 60);
        canvas.set_shadow("black".to_owned(), 6.0, 10.0, 10.0);
        canvas.fill_rect(10.0, 10.0, 20.0, 20.0);
        let rgba = canvas.rgba();
        // The half-lit region is the rectangle under its shadow: 10..30 from the
        // fill, on to 40 from the shadow, a pixel or so past the edge.
        let solid = ink(&rgba, 60, 60).unwrap();
        assert_eq!((solid.0, solid.1), (10.0, 10.0), "{solid:?}");
        assert!(
            (40.0..49.0).contains(&solid.2) && (40.0..49.0).contains(&solid.3),
            "{solid:?}"
        );
        assert_eq!(pixel(&rgba, 60, 30, 30), [0, 0, 0, 255]);
        assert!(
            pixel(&rgba, 60, 26, 30)[3] >= 240,
            "near the edge of the solid"
        );
        assert_eq!(
            pixel(&rgba, 60, 2, 30),
            [0, 0, 0, 0],
            "nothing beyond the blur's reach"
        );
        assert_eq!(pixel(&rgba, 60, 11, 30), [0, 0, 0, 0]);
        let soft = count(&rgba, |a| a > 0 && a < 255);
        assert!(soft > 40, "{soft} soft pixels");
        let just_out = pixel(&rgba, 60, 19, 30)[3];
        assert!(
            just_out > 0 && just_out < 255,
            "the shadow fades out: {just_out}"
        );
        let far_out = pixel(&rgba, 60, 14, 30)[3];
        assert!(
            far_out > 0 && far_out < just_out,
            "{far_out} then {just_out}"
        );
    }

    /// Per the Canvas 2D shadow rule, `shadowBlur == 0` with both offsets
    /// zero casts no shadow: PixiJS's `BitmapFont` resets its shadow to black
    /// with all three zero, which must leave a translucent fill with its own
    /// alpha. A non-zero blur or offset still casts a shadow.
    #[test]
    fn a_zero_blur_zero_offset_shadow_is_not_drawn() {
        let fill = |shadow: Option<(&str, f64, f64, f64)>| {
            let mut canvas = NativeCanvas2D::new(40, 40);
            canvas.set_fill_color("rgba(255, 0, 0, 0.25)".to_owned());
            if let Some((color, blur, x, y)) = shadow {
                canvas.set_shadow(color.to_owned(), blur, x, y);
            }
            canvas.fill_rect(10.0, 10.0, 20.0, 20.0);
            canvas.rgba()
        };
        let plain = fill(None);
        let zero = fill(Some(("black", 0.0, 0.0, 0.0)));
        assert_eq!(zero, plain, "an unblurred, unoffset shadow draws nothing");
        assert_eq!(
            pixel(&zero, 40, 20, 20),
            [255, 0, 0, 64],
            "the translucent fill keeps its own alpha"
        );
        assert_eq!(pixel(&zero, 40, 5, 5), [0, 0, 0, 0]);
        // A non-zero blur casts a shadow even with zero offset.
        let blurred = fill(Some(("black", 4.0, 0.0, 0.0)));
        assert_ne!(
            pixel(&blurred, 40, 20, 20),
            [255, 0, 0, 64],
            "the blurred shadow darkens the fill's pixels"
        );
        assert!(
            pixel(&blurred, 40, 20, 20)[3] > 64,
            "the shadow shows through the translucent fill"
        );
        // A non-zero offset casts a shadow even with zero blur.
        let offset = fill(Some(("black", 0.0, 5.0, 5.0)));
        assert_eq!(
            pixel(&offset, 40, 11, 11),
            [255, 0, 0, 64],
            "the fill alone where the shadow does not reach"
        );
        assert_eq!(
            pixel(&offset, 40, 20, 20),
            [64, 0, 0, 255],
            "the offset shadow under the translucent fill"
        );
        assert_eq!(
            pixel(&offset, 40, 33, 33),
            [0, 0, 0, 255],
            "the offset shadow is drawn"
        );
        assert_eq!(pixel(&offset, 40, 5, 5), [0, 0, 0, 0]);
    }

    /// PixiJS's drop shadow: the text is lifted off the canvas by the
    /// shadow's distance and only the shadow, brought back by its offset,
    /// shows, where the text was meant to be.
    #[test]
    fn a_text_lifted_off_the_canvas_casts_its_shadow_back_on_it() {
        // CanvasTextGenerator, resolution 2 on a 100 × 100 CSS canvas: the text is
        // drawn 200 CSS pixels up (`dsOffsetText`) and the shadow offset 400
        // device pixels down (`dsOffsetShadow`), so the shadow of the text meant
        // for CSS y = 50 is what lands at device y = 100.
        let mut canvas = canvas(200, 200, "32px Arial");
        canvas.scale(2.0, 2.0);
        canvas.set_fill_color("red".to_owned());
        canvas.set_shadow("rgba(0, 0, 0, 1)".to_owned(), 0.0, 0.0, 400.0);
        canvas.fill_text("Hello".to_owned(), 10.0, -150.0);
        let rgba = canvas.rgba();
        let (left, top, _, bottom) = ink(&rgba, 200, 200).expect("the shadow shows");
        let m = measured(&mut canvas, "Hello");
        assert!(
            near(
                top,
                100.0 - 2.0 * metric(&m, "actualBoundingBoxAscent"),
                3.0
            ),
            "{top}"
        );
        assert!(
            near(
                bottom,
                100.0 + 2.0 * metric(&m, "actualBoundingBoxDescent"),
                3.0
            ),
            "{bottom}"
        );
        assert!(
            near(left, 20.0 - 2.0 * metric(&m, "actualBoundingBoxLeft"), 3.0),
            "{left}"
        );
        // Nothing of the lifted text itself, and nothing above the shadow.
        for y in 0..(top as u32 - 2) {
            for x in 0..200 {
                assert_eq!(pixel(&rgba, 200, x, y), [0, 0, 0, 0], "({x}, {y})");
            }
        }
        assert!(
            rgba.as_chunks::<4>()
                .0
                .iter()
                .all(|px| px[3] == 0 || px[..3] == [0, 0, 0])
        );
        // With a distance (the shadow 3 CSS pixels lower) and a blur, in the
        // shadow's color, under the text drawn where it belongs.
        let mut canvas = self::canvas(200, 120, "32px Arial");
        canvas.scale(2.0, 2.0);
        canvas.set_fill_color("#ffff00".to_owned());
        canvas.set_shadow("rgba(255, 0, 0, 1)".to_owned(), 4.0, 2.0, 6.0);
        canvas.fill_text("Hello".to_owned(), 10.0, 50.0);
        let rgba = canvas.rgba();
        let (_, top, right, bottom) = ink(&rgba, 200, 120).expect("ink");
        assert!(
            near(
                bottom,
                100.0 + 2.0 * metric(&m, "actualBoundingBoxDescent") + 6.0,
                5.0
            ),
            "{bottom}"
        );
        assert!(near(
            right,
            20.0 + 2.0 * metric(&m, "actualBoundingBoxRight") + 4.0,
            5.0
        ));
        assert!(top > 100.0 - 2.0 * metric(&m, "actualBoundingBoxAscent") - 6.0);
        assert!(
            rgba.as_chunks::<4>()
                .0
                .iter()
                .any(|px| px[..3] == [255, 255, 0] && px[3] == 255)
        );
        // The blurred shadow of the thin strokes never reaches full opacity, but
        // shows red where the text does not cover it.
        assert!(
            rgba.as_chunks::<4>()
                .0
                .iter()
                .any(|px| px[3] >= 128 && px[0] > 200 && px[1] < 60 && px[2] < 60),
            "a red shadow"
        );
    }

    /// The shadow's blur is three box passes each way, approximating a
    /// Gaussian of half the blur; a shape far off the canvas casts none.
    #[test]
    fn the_blur_is_box_passes() {
        assert_eq!(box_widths(0.0), [1, 1, 1]);
        assert_eq!(box_widths(f64::INFINITY as f32), [1, 1, 1]);
        // The three boxes whose variances sum to the Gaussian's.
        assert_eq!(box_widths(1.0), [1, 1, 3]);
        assert_eq!(box_widths(2.0), [3, 3, 5]);
        assert_eq!(box_widths(4.0), [7, 7, 9]);
        assert_eq!(blur_extent(0.0), 0.0);
        assert_eq!(blur_extent(4.0), 10.0);
        // A single lit pixel spreads into a symmetric bump that keeps most of its
        // mass (each pass rounds down a little), peaking at its center.
        let mut plane = vec![0u8; 9 * 9];
        plane[4 * 9 + 4] = 255;
        blur_alpha(&mut plane, 9, 9, 2.0);
        let mass: u32 = plane.iter().map(|&v| u32::from(v)).sum();
        assert!((150..=255).contains(&mass), "mass {mass}");
        let center = plane[4 * 9 + 4];
        assert!(plane.iter().all(|&v| v <= center), "peaks at the center");
        assert_eq!(plane[4 * 9 + 3], plane[4 * 9 + 5], "symmetric");
        assert_eq!(plane[3 * 9 + 4], plane[5 * 9 + 4], "symmetric");
        assert!(
            center > plane[4 * 9 + 3] && plane[4 * 9 + 3] > 0,
            "{center}, {}",
            plane[4 * 9 + 3]
        );
        assert!(plane[4 * 9 + 2] < plane[4 * 9 + 3], "fades out");
        // A uniform plane stays uniform inside.
        let mut plane = vec![200u8; 20 * 20];
        blur_alpha(&mut plane, 20, 20, 3.0);
        assert_eq!(plane[10 * 20 + 10], 200);
        assert!(plane[0] < 200, "the edge fades out: {}", plane[0]);
        // A drawing entirely off the canvas casts nothing, without a huge plane;
        // one lifted off it, cast back, has a plane of its bounds and the blur's
        // reach.
        let lifted = Rect::from_xywh(0.0, -5000.0, 50.0, 50.0).unwrap();
        assert!(
            shadow_region(
                lifted,
                Transform::identity(),
                (0.0, 0.0),
                12.0,
                (100.0, 100.0)
            )
            .is_none()
        );
        assert_eq!(
            shadow_region(
                lifted,
                Transform::identity(),
                (0.0, 5000.0),
                12.0,
                (100.0, 100.0)
            ),
            Some((-12, -12, 74, 74))
        );
    }

    /// `fillRect` and `clearRect` under the transform; `rgba()` is straight.
    #[test]
    fn rects_and_the_transform() {
        let mut canvas = NativeCanvas2D::new(30, 10);
        canvas.set_fill_color("rgba(255, 0, 0, 0.5)".to_owned());
        canvas.translate(10.0, 0.0);
        canvas.scale(2.0, 2.0);
        canvas.fill_rect(0.0, 0.0, 5.0, 5.0);
        let rgba = canvas.rgba();
        assert_eq!(pixel(&rgba, 30, 15, 5), [255, 0, 0, 128], "straight alpha");
        assert_eq!(pixel(&rgba, 30, 9, 5), [0, 0, 0, 0]);
        assert_eq!(pixel(&rgba, 30, 21, 5), [0, 0, 0, 0]);
        // Drawn again, the two half-reds stack to three quarters, still red.
        canvas.fill_rect(0.0, 0.0, 5.0, 5.0);
        assert_eq!(pixel(&canvas.rgba(), 30, 15, 5), [255, 0, 0, 192]);
        canvas.fill_rect(5.0, 0.0, 5.0, 5.0);
        assert_eq!(pixel(&canvas.rgba(), 30, 25, 5), [255, 0, 0, 128]);
        canvas.clear_rect(0.0, 0.0, 5.0, 5.0);
        assert_eq!(pixel(&canvas.rgba(), 30, 15, 5), [0, 0, 0, 0]);
        assert_eq!(pixel(&canvas.rgba(), 30, 25, 5), [255, 0, 0, 128], "kept");
        canvas.clear_rect(0.0, 0.0, -5.0, 5.0);
        assert_eq!(
            pixel(&canvas.rgba(), 30, 5, 5),
            [0, 0, 0, 0],
            "nothing cleared or drawn"
        );
        // setTransform replaces; a non-finite one is ignored.
        let mut canvas = NativeCanvas2D::new(20, 20);
        canvas.set_transform(0.0, 1.0, 1.0, 0.0, 0.0, 0.0);
        canvas.set_transform(f64::NAN, 1.0, 1.0, 1.0, 0.0, 0.0);
        canvas.fill_rect(2.0, 3.0, 4.0, 4.0);
        let rgba = canvas.rgba();
        assert_eq!(pixel(&rgba, 20, 4, 4), [0, 0, 0, 255], "swapped x and y");
        assert_eq!(pixel(&rgba, 20, 4, 1), [0, 0, 0, 0]);
        canvas.reset_transform();
        canvas.clear_rect(0.0, 0.0, 20.0, 20.0);
        canvas.fill_rect(2.0, 3.0, 4.0, 4.0);
        assert_eq!(pixel(&canvas.rgba(), 20, 3, 5), [0, 0, 0, 255]);
        assert_eq!(pixel(&canvas.rgba(), 20, 1, 5), [0, 0, 0, 0]);
        canvas.scale(f64::NAN, 1.0);
        canvas.translate(1.0, f64::INFINITY);
        canvas.fill_rect(0.0, 0.0, 1.0, 1.0);
        assert_eq!(pixel(&canvas.rgba(), 20, 0, 0), [0, 0, 0, 255]);
    }

    /// Opaque canvas filled edge to edge.
    fn opaque_canvas(width: u32, height: u32) -> NativeCanvas2D {
        let mut canvas = NativeCanvas2D::new(width, height);
        canvas.set_fill_color("red".to_owned());
        canvas.fill_rect(0.0, 0.0, f64::from(width), f64::from(height));
        canvas
    }

    /// `clearRect`'s integer fast paths: full-canvas clears, sub-rect
    /// zeroing under an axis-aligned translate/scale, negative sizes doing
    /// nothing and out-of-bounds rects clipping to the canvas.
    #[test]
    fn clear_rect_clears_pixel_rects_under_axis_aligned_transforms() {
        let transparent =
            |rgba: &[u8]| rgba.as_chunks::<4>().0.iter().all(|px| *px == [0, 0, 0, 0]);
        let mut canvas = opaque_canvas(4, 4);
        canvas.clear_rect(0.0, 0.0, 4.0, 4.0);
        assert!(transparent(&canvas.rgba()), "identity full rect");

        let mut canvas = opaque_canvas(4, 4);
        canvas.clear_rect(-3.0, -3.0, 20.0, 20.0);
        assert!(transparent(&canvas.rgba()), "oversized rect");

        let mut canvas = opaque_canvas(4, 4);
        canvas.clear_rect(1.0, 1.0, -1.0, 1.0);
        canvas.clear_rect(1.0, 1.0, 1.0, -1.0);
        assert!(
            canvas
                .rgba()
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| px[3] == 255),
            "negative sizes clear nothing"
        );

        let mut canvas = opaque_canvas(4, 4);
        canvas.clear_rect(2.0, 2.0, 10.0, 10.0);
        let rgba = canvas.rgba();
        for y in 0..4 {
            for x in 0..4 {
                let expected = if x >= 2 && y >= 2 { 0 } else { 255 };
                assert_eq!(pixel(&rgba, 4, x, y)[3], expected, "({x}, {y})");
            }
        }

        let mut canvas = opaque_canvas(4, 4);
        canvas.clear_rect(-2.0, -2.0, 4.0, 4.0);
        let rgba = canvas.rgba();
        for y in 0..4 {
            for x in 0..4 {
                let expected = if x < 2 && y < 2 { 0 } else { 255 };
                assert_eq!(pixel(&rgba, 4, x, y)[3], expected, "({x}, {y})");
            }
        }

        let mut canvas = opaque_canvas(8, 8);
        canvas.translate(1.0, 1.0);
        canvas.scale(2.0, 2.0);
        canvas.clear_rect(1.0, 1.0, 2.0, 2.0);
        let rgba = canvas.rgba();
        for y in 0..8 {
            for x in 0..8 {
                let inside = (3..7).contains(&x) && (3..7).contains(&y);
                let expected = if inside { 0 } else { 255 };
                assert_eq!(pixel(&rgba, 8, x, y)[3], expected, "({x}, {y})");
            }
        }
    }

    /// Fractional and rotated `clearRect`s take the anti-aliased mask
    /// fallback: fractional edges keep partial alpha instead of a hard
    /// integer cut, and a rotated rect clears its rotated footprint.
    #[test]
    fn clear_rect_fractional_and_rotated_rects_use_the_mask_fallback() {
        let mut canvas = opaque_canvas(4, 4);
        canvas.clear_rect(1.5, 0.0, 1.0, 4.0);
        let rgba = canvas.rgba();
        for y in 0..4 {
            let left = pixel(&rgba, 4, 1, y)[3];
            let right = pixel(&rgba, 4, 2, y)[3];
            assert!(
                (1..=254).contains(&left),
                "left edge (1, {y}) is partially cleared: {left}"
            );
            assert!(
                (1..=254).contains(&right),
                "right edge (2, {y}) is partially cleared: {right}"
            );
            assert_eq!(pixel(&rgba, 4, 0, y)[3], 255, "far left (0, {y})");
            assert_eq!(pixel(&rgba, 4, 3, y)[3], 255, "far right (3, {y})");
        }

        let mut canvas = opaque_canvas(8, 8);
        canvas.translate(4.0, 4.0);
        canvas.rotate(std::f64::consts::FRAC_PI_4);
        canvas.clear_rect(-2.0, -2.0, 4.0, 4.0);
        let rgba = canvas.rgba();
        assert_eq!(pixel(&rgba, 8, 4, 4)[3], 0, "the center is cleared");
        assert_eq!(pixel(&rgba, 8, 0, 0)[3], 255, "the corner is kept");
    }

    /// The state stack, and what resizing resets.
    #[test]
    fn the_state_stack_and_resizing() {
        let mut canvas = canvas(30, 10, "32px Arial");
        canvas.set_fill_color("red".to_owned());
        canvas.save();
        canvas.set_fill_color("blue".to_owned());
        canvas.translate(10.0, 0.0);
        canvas.save();
        canvas.set_font("12px Menlo".to_owned());
        canvas.set_text_align("center".to_owned());
        canvas.set_letter_spacing(3.0);
        canvas.set_shadow("black".to_owned(), 2.0, 1.0, 1.0);
        canvas.fill_rect(0.0, 0.0, 5.0, 5.0);
        assert_eq!(pixel(&canvas.rgba(), 30, 12, 2), [0, 0, 255, 255]);
        // Back to the blue, translated state: the font, alignment, spacing and
        // shadow of before, the fill and transform of the save.
        canvas.restore();
        assert_eq!(canvas.font(), "400 32px \"Arial\"");
        assert_eq!(canvas.text_align(), "start");
        assert_eq!(canvas.letter_spacing(), 0.0);
        assert_eq!(canvas.state.shadow_color, [0, 0, 0, 0]);
        canvas.fill_rect(0.0, 0.0, 5.0, 5.0);
        assert_eq!(
            pixel(&canvas.rgba(), 30, 12, 2),
            [0, 0, 255, 255],
            "still blue, translated"
        );
        // Back to the red, untranslated one.
        canvas.restore();
        canvas.restore();
        assert!(canvas.stack.is_empty());
        canvas.fill_rect(0.0, 0.0, 5.0, 5.0);
        assert_eq!(pixel(&canvas.rgba(), 30, 2, 2), [255, 0, 0, 255]);
        assert_eq!(pixel(&canvas.rgba(), 30, 12, 2), [0, 0, 255, 255]);
        canvas.set_fill_color("lime".to_owned());
        canvas.scale(2.0, 2.0);
        canvas.save();
        canvas.resize(4, 6);
        assert_eq!((canvas.width(), canvas.height()), (4, 6));
        assert_eq!(canvas.state, CanvasState::default());
        canvas.restore();
        assert_eq!(
            canvas.state,
            CanvasState::default(),
            "the stack was cleared too"
        );
        canvas.fill_rect(1.0, 1.0, 2.0, 2.0);
        let rgba = canvas.rgba();
        assert_eq!(rgba.len(), 4 * 6 * 4);
        assert_eq!(pixel(&rgba, 4, 2, 2), [0, 0, 0, 255]);
        assert_eq!(pixel(&rgba, 4, 3, 3), [0, 0, 0, 0]);
    }

    /// A 0 × 0 canvas draws nothing and breaks nothing.
    #[test]
    fn an_empty_canvas_is_safe() {
        let mut canvas = NativeCanvas2D::new(0, 0);
        assert!(canvas.rgba().is_empty());
        assert!(canvas.pixels().is_err());
        canvas.set_font("32px Arial".to_owned());
        canvas.set_shadow("black".to_owned(), 4.0, 2.0, 2.0);
        canvas.fill_text("Hello".to_owned(), 0.0, 20.0);
        canvas.stroke_text("Hello".to_owned(), 0.0, 20.0);
        canvas.fill_rect(0.0, 0.0, 10.0, 10.0);
        canvas.clear_rect(0.0, 0.0, 10.0, 10.0);
        assert!(canvas.rgba().is_empty());
        assert!(
            metric(&measured(&mut canvas, "Hello"), "width") > 60.0,
            "it still measures"
        );
        canvas.resize(0, 5);
        assert!(canvas.rgba().is_empty());
        canvas.resize(5, 0);
        assert!(canvas.rgba().is_empty());
        canvas.resize(2, 2);
        canvas.fill_rect(0.0, 0.0, 2.0, 2.0);
        assert_eq!(canvas.rgba().len(), 16);
        assert_eq!(canvas.rgba()[3], 255);
    }

    /// A font registered from bytes is found by family; garbage is refused.
    #[test]
    fn a_font_is_registered_from_its_bytes() {
        assert!(NativeCanvas2D::register_font(vec![0, 1, 2, 3]).is_err());
        assert!(NativeCanvas2D::register_font(Vec::new()).is_err());
        let (font, family) = system_sfnt();
        let loaded = NativeCanvas2D::register_font(font).expect("the font loads");
        assert_eq!(loaded, 1);
        let mut canvas = canvas(8, 8, &format!("16px \"{family}\""));
        assert!(metric(&measured(&mut canvas, "Hello"), "width") > 30.0);
    }

    /// A 4 × 4 canvas of four opaque quadrants: red, green, blue, yellow.
    fn quadrants() -> NativeCanvas2D {
        let mut canvas = NativeCanvas2D::new(4, 4);
        canvas.set_fill_color("red".to_owned());
        canvas.fill_rect(0.0, 0.0, 2.0, 2.0);
        canvas.set_fill_color("lime".to_owned());
        canvas.fill_rect(2.0, 0.0, 2.0, 2.0);
        canvas.set_fill_color("blue".to_owned());
        canvas.fill_rect(0.0, 2.0, 2.0, 2.0);
        canvas.set_fill_color("yellow".to_owned());
        canvas.fill_rect(2.0, 2.0, 2.0, 2.0);
        canvas
    }

    /// `rgbaRect` reads a clipped sub-rectangle of straight RGBA pixels,
    /// from a full read to edge clipping, empty results and semi-transparent
    /// straight alpha.
    #[test]
    fn rgba_rect_reads_clipped_subrectangles_as_straight_rgba() {
        let canvas = quadrants();
        assert_eq!(canvas.rgba_rect(0, 0, 4, 4), canvas.rgba());
        assert_eq!(
            canvas.rgba_rect(1, 1, 2, 2),
            [
                [255, 0, 0, 255],
                [0, 255, 0, 255],
                [0, 0, 255, 255],
                [255, 255, 0, 255],
            ]
            .concat()
        );
        assert_eq!(canvas.rgba_rect(3, 3, 5, 5), vec![255, 255, 0, 255]);

        let full = canvas.rgba();
        let sub = canvas.rgba_rect(1, 1, 10, 10);
        assert_eq!(sub.len(), 3 * 3 * 4);
        for y in 0..3 {
            for x in 0..3 {
                assert_eq!(
                    pixel(&sub, 3, x, y),
                    pixel(&full, 4, x + 1, y + 1),
                    "({x}, {y})"
                );
            }
        }

        assert!(canvas.rgba_rect(0, 0, 0, 4).is_empty());
        assert!(canvas.rgba_rect(0, 0, 4, 0).is_empty());
        assert!(canvas.rgba_rect(4, 0, 1, 1).is_empty());
        assert!(canvas.rgba_rect(0, 4, 1, 1).is_empty());
        assert!(canvas.rgba_rect(10, 10, 2, 2).is_empty());
        assert!(
            canvas
                .rgba_rect(u32::MAX, u32::MAX, u32::MAX, u32::MAX)
                .is_empty()
        );
        assert!(canvas.rgba_rect(u32::MAX, 0, 10, 10).is_empty());
        assert!(NativeCanvas2D::new(0, 0).rgba_rect(0, 0, 1, 1).is_empty());

        let mut translucent = NativeCanvas2D::new(2, 2);
        translucent.set_fill_color("rgba(255, 0, 0, 0.5)".to_owned());
        translucent.fill_rect(0.0, 0.0, 2.0, 2.0);
        assert_eq!(
            translucent.rgba_rect(0, 0, 1, 1),
            vec![255, 0, 0, 128],
            "straight alpha"
        );
    }

    /// Wraps TrueType/OpenType bytes as an uncompressed WOFF 1 file (each
    /// table stored as it is, its `compLength` equal to its `origLength`).
    fn woff1_from_sfnt(font: &[u8]) -> Vec<u8> {
        let u16_at = |at: usize| u16::from_be_bytes(font[at..at + 2].try_into().unwrap());
        let u32_at = |at: usize| u32::from_be_bytes(font[at..at + 4].try_into().unwrap());
        let num_tables = usize::from(u16_at(4));
        let mut tables = Vec::with_capacity(num_tables);
        for i in 0..num_tables {
            let record = 12 + i * 16;
            let tag = font[record..record + 4].to_vec();
            let checksum = u32_at(record + 4);
            let offset = u32_at(record + 8) as usize;
            let length = u32_at(record + 12) as usize;
            tables.push((tag, checksum, &font[offset..offset + length]));
        }
        tables.sort_by(|a, b| a.0.cmp(&b.0));
        let header_len = 44 + tables.len() * 20;
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        for (_, _, bytes) in &tables {
            offsets.push(header_len + data.len());
            data.extend_from_slice(bytes);
            while data.len() % 4 != 0 {
                data.push(0);
            }
        }
        let total_len = header_len + data.len();
        let mut woff = Vec::with_capacity(total_len);
        woff.extend_from_slice(b"wOFF");
        woff.extend_from_slice(&font[..4]);
        woff.extend_from_slice(&(total_len as u32).to_be_bytes());
        woff.extend_from_slice(&(tables.len() as u16).to_be_bytes());
        woff.extend_from_slice(&0u16.to_be_bytes());
        woff.extend_from_slice(&(font.len() as u32).to_be_bytes());
        woff.extend_from_slice(&1u16.to_be_bytes());
        woff.extend_from_slice(&0u16.to_be_bytes());
        woff.extend_from_slice(&[0u8; 20]);
        for ((tag, checksum, bytes), offset) in tables.iter().zip(offsets) {
            woff.extend_from_slice(tag);
            woff.extend_from_slice(&(offset as u32).to_be_bytes());
            woff.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
            woff.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
            woff.extend_from_slice(&checksum.to_be_bytes());
        }
        woff.extend_from_slice(&data);
        assert_eq!(woff.len(), total_len);
        woff
    }

    /// WOFF 1 and WOFF 2 fonts decode before registration, and a family a
    /// font is registered under finds it whatever it calls itself.
    #[test]
    fn woff_fonts_decode_and_families_alias() {
        assert!(NativeCanvas2D::register_font(b"wOFF".to_vec()).is_err());
        assert!(NativeCanvas2D::register_font(b"wOFFnot-a-font".to_vec()).is_err());
        assert!(NativeCanvas2D::register_font(b"wOF2not-a-font".to_vec()).is_err());
        assert!(NativeCanvas2D::register_font_as("Broken".to_owned(), b"wOFF".to_vec()).is_err());
        let (sfnt, family) = system_sfnt();
        let woff = woff1_from_sfnt(&sfnt);
        assert_eq!(&woff[..4], b"wOFF");
        assert_eq!(
            NativeCanvas2D::register_font(woff.clone()).expect("WOFF loads"),
            1
        );
        assert_eq!(
            NativeCanvas2D::register_font_as("  Nsh WOFF Alias  ".to_owned(), woff)
                .expect("WOFF alias loads"),
            1
        );
        let mut aliased = canvas(8, 8, "16px nsh woff alias");
        let mut plain = canvas(8, 8, &format!("16px \"{family}\""));
        let aliased_width = metric(&measured(&mut aliased, "Hello"), "width");
        let plain_width = metric(&measured(&mut plain, "Hello"), "width");
        assert!(aliased_width > 30.0, "width {aliased_width}");
        assert!(
            near(aliased_width, plain_width, 0.01),
            "alias width {aliased_width} is {family}'s {plain_width}"
        );

        let outfit = std::path::Path::new(
            ".cache/pixi-visual-v8.24.0/tests/visual/assets/fonts/outfit.woff2",
        );
        if outfit.exists() {
            let bytes = std::fs::read(outfit).expect("outfit.woff2");
            assert_eq!(&bytes[..4], b"wOF2");
            assert!(
                NativeCanvas2D::register_font(bytes.clone()).expect("WOFF2 loads") >= 1,
                "outfit.woff2 loads"
            );
            assert!(
                NativeCanvas2D::register_font_as("Nsh Outfit Alias".to_owned(), bytes)
                    .expect("WOFF2 alias loads")
                    >= 1
            );
            let mut aliased = canvas(8, 8, "32px Nsh Outfit Alias");
            assert!(metric(&measured(&mut aliased, "Hello"), "width") > 0.0);
        }
    }

    /// `rotate` and `transform` multiply the canvas transform in order;
    /// non-finite arguments are ignored.
    #[test]
    fn rotate_and_transform_follow_canvas_order() {
        let mut canvas = NativeCanvas2D::new(20, 20);
        canvas.translate(10.0, 10.0);
        canvas.rotate(std::f64::consts::FRAC_PI_2);
        canvas.fill_rect(-5.0, -2.0, 10.0, 4.0);
        let rgba = canvas.rgba();
        assert_eq!(pixel(&rgba, 20, 10, 6), [0, 0, 0, 255], "rotated upright");
        assert_eq!(pixel(&rgba, 20, 6, 10), [0, 0, 0, 0], "not horizontal");

        let mut canvas = NativeCanvas2D::new(20, 20);
        canvas.translate(10.0, 0.0);
        canvas.transform(0.0, 1.0, 1.0, 0.0, 0.0, 0.0);
        canvas.fill_rect(2.0, 3.0, 4.0, 4.0);
        let rgba = canvas.rgba();
        assert_eq!(
            pixel(&rgba, 20, 15, 4),
            [0, 0, 0, 255],
            "swapped then translated"
        );
        assert_eq!(pixel(&rgba, 20, 4, 4), [0, 0, 0, 0]);

        let mut canvas = NativeCanvas2D::new(20, 20);
        canvas.rotate(f64::NAN);
        canvas.transform(f64::INFINITY, 0.0, 0.0, 1.0, 0.0, 0.0);
        canvas.fill_rect(2.0, 3.0, 4.0, 4.0);
        assert_eq!(pixel(&canvas.rgba(), 20, 3, 4), [0, 0, 0, 255]);

        // The path and stroke share the same transform.
        let mut canvas = NativeCanvas2D::new(12, 12);
        canvas.translate(1.0, 1.0);
        canvas.transform(0.0, 1.0, 1.0, 0.0, 0.0, 0.0);
        canvas.set_fill_color("red".to_owned());
        canvas.begin_path();
        canvas.rect(1.0, 2.0, 3.0, 3.0);
        canvas.fill();
        let rgba = canvas.rgba();
        assert_eq!(pixel(&rgba, 12, 4, 3), [255, 0, 0, 255]);
        assert_eq!(pixel(&rgba, 12, 3, 1), [0, 0, 0, 0]);
    }

    /// `drawCanvas2D` crops, scales, clips and transforms a canvas, and
    /// draws nothing for empty or non-finite arguments.
    #[test]
    fn draw_canvas_2d_crops_scales_clips_and_transforms() {
        let source = quadrants();
        let mut scaled = NativeCanvas2D::new(8, 8);
        scaled.draw_canvas_2d(&source, 0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 8.0, 8.0);
        let rgba = scaled.rgba();
        assert_eq!(pixel(&rgba, 8, 1, 1), [255, 0, 0, 255]);
        assert_eq!(pixel(&rgba, 8, 6, 1), [0, 255, 0, 255]);
        assert_eq!(pixel(&rgba, 8, 1, 6), [0, 0, 255, 255]);
        assert_eq!(pixel(&rgba, 8, 6, 6), [255, 255, 0, 255]);

        let mut cropped = NativeCanvas2D::new(4, 4);
        cropped.draw_canvas_2d(&source, 2.0, 0.0, 2.0, 2.0, 0.0, 0.0, 4.0, 4.0);
        let rgba = cropped.rgba();
        assert_eq!(pixel(&rgba, 4, 0, 0), [0, 255, 0, 255]);
        assert_eq!(pixel(&rgba, 4, 3, 3), [0, 255, 0, 255]);

        let mut transformed = NativeCanvas2D::new(10, 10);
        transformed.translate(2.0, 2.0);
        transformed.scale(2.0, 2.0);
        transformed.draw_canvas_2d(&source, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 2.0, 2.0);
        let rgba = transformed.rgba();
        assert_eq!(pixel(&rgba, 10, 3, 3), [255, 0, 0, 255]);
        assert_eq!(pixel(&rgba, 10, 1, 1), [0, 0, 0, 0]);
        assert_eq!(pixel(&rgba, 10, 7, 7), [0, 0, 0, 0]);

        // Out-of-bounds source pixels clip, and the destination shifts to match.
        let mut clipped = NativeCanvas2D::new(4, 4);
        clipped.draw_canvas_2d(&source, -2.0, 0.0, 4.0, 4.0, 0.0, 0.0, 4.0, 4.0);
        let rgba = clipped.rgba();
        assert_eq!(pixel(&rgba, 4, 1, 1), [0, 0, 0, 0], "outside the source");
        assert_eq!(pixel(&rgba, 4, 3, 1), [255, 0, 0, 255]);
        assert_eq!(pixel(&rgba, 4, 3, 3), [0, 0, 255, 255]);

        let mut safe = NativeCanvas2D::new(4, 4);
        safe.draw_canvas_2d(&source, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 4.0);
        safe.draw_canvas_2d(&source, f64::NAN, 0.0, 4.0, 4.0, 0.0, 0.0, 4.0, 4.0);
        safe.draw_canvas_2d(&source, 0.0, f64::INFINITY, 4.0, 4.0, 0.0, 0.0, 4.0, 4.0);
        safe.draw_canvas_2d(&source, 0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0);
        safe.draw_canvas_2d(&source, 99.0, 99.0, 4.0, 4.0, 0.0, 0.0, 4.0, 4.0);
        assert!(
            safe.rgba()
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [0, 0, 0, 0])
        );
    }

    /// `drawCanvas2D` casts its shadow; a 0 × 0 canvas ignores it.
    #[test]
    fn draw_canvas_2d_casts_the_shadow() {
        let mut source = NativeCanvas2D::new(2, 2);
        source.set_fill_color("red".to_owned());
        source.fill_rect(0.0, 0.0, 2.0, 2.0);
        let mut canvas = NativeCanvas2D::new(8, 8);
        canvas.set_shadow("blue".to_owned(), 0.0, 4.0, 4.0);
        canvas.draw_canvas_2d(&source, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 2.0, 2.0);
        let rgba = canvas.rgba();
        assert_eq!(pixel(&rgba, 8, 1, 1), [255, 0, 0, 255]);
        assert_eq!(pixel(&rgba, 8, 5, 5), [0, 0, 255, 255]);

        let mut empty = NativeCanvas2D::new(0, 0);
        empty.set_shadow("blue".to_owned(), 2.0, 1.0, 1.0);
        empty.draw_canvas_2d(&source, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 2.0, 2.0);
        assert!(empty.rgba().is_empty());
    }

    /// `drawImageBitmap` premultiplies straight RGBA and draws under the
    /// transform, clipping and ignoring invalid arguments safely.
    #[test]
    fn draw_image_bitmap_premultiplies_and_draws() {
        let bitmap = NativeImageBitmap::from_rgba(2, 1, vec![255, 0, 0, 128, 0, 255, 0, 255])
            .expect("a bitmap");
        let mut canvas = NativeCanvas2D::new(4, 2);
        canvas.draw_image_bitmap(&bitmap, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0);
        let raw = canvas.pixmap.as_ref().expect("a pixmap").data();
        assert_eq!(&raw[0..4], &[128, 0, 0, 128], "premultiplied red");
        assert_eq!(&raw[4..8], &[0, 255, 0, 255]);
        assert_eq!(&raw[8..12], &[0, 0, 0, 0]);
        let rgba = canvas.rgba();
        assert_eq!(pixel(&rgba, 4, 0, 0), [255, 0, 0, 128], "straight output");
        assert_eq!(pixel(&rgba, 4, 1, 0), [0, 255, 0, 255]);

        let mut transformed = NativeCanvas2D::new(8, 8);
        transformed.translate(2.0, 2.0);
        transformed.scale(2.0, 2.0);
        transformed.draw_image_bitmap(&bitmap, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0);
        let rgba = transformed.rgba();
        assert_eq!(pixel(&rgba, 8, 3, 3), [0, 255, 0, 255]);
        assert_eq!(pixel(&rgba, 8, 7, 7), [0, 0, 0, 0]);

        let mut safe = NativeCanvas2D::new(4, 4);
        safe.draw_image_bitmap(&bitmap, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 4.0);
        safe.draw_image_bitmap(&bitmap, f64::NAN, 0.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0);
        safe.draw_image_bitmap(&bitmap, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 2.0);
        safe.draw_image_bitmap(&bitmap, 50.0, 50.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0);
        assert!(
            safe.rgba()
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [0, 0, 0, 0])
        );
        let mut closed = NativeImageBitmap::from_rgba(1, 1, vec![1, 2, 3, 4]).expect("a bitmap");
        closed.close();
        safe.draw_image_bitmap(&closed, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0);
        assert!(
            safe.rgba()
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [0, 0, 0, 0])
        );
    }

    /// `drawImageBitmap` premultiplies only the tight source region its
    /// clipped sub-rectangle needs: whole, fractional, out-of-bounds and
    /// transformed draws are bit-identical to drawing the same straight
    /// pixels through a full premultiplied canvas pixmap, shadows included.
    #[test]
    fn draw_image_bitmap_crops_bit_identically_to_a_full_pixmap() {
        let (w, h) = (6u32, 5u32);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = (x * 41 + y * 7) as u8;
                let g = (y * 53 + x * 11) as u8;
                let b = ((x + y) * 29 + 13) as u8;
                let a = [0u8, 64, 128, 200, 255][(x as usize + y as usize) % 5];
                rgba.extend_from_slice(&[r, g, b, a]);
            }
        }
        let bitmap = NativeImageBitmap::from_rgba(w, h, rgba.clone()).expect("a bitmap");
        let mut reference = NativeCanvas2D::new(w, h);
        reference.put_image_data(0.0, 0.0, w, h, rgba);

        let cases: [[f64; 8]; 5] = [
            [1.0, 1.0, 3.0, 2.0, 0.0, 0.0, 9.0, 6.0],
            [-1.5, -0.5, 4.0, 3.0, 1.0, 1.0, 7.0, 5.0],
            [3.0, 2.0, 10.0, 10.0, 0.0, 0.0, 8.0, 8.0],
            [0.5, 0.25, 3.75, 2.5, 1.25, 0.75, 6.5, 4.25],
            [0.0, 0.0, 6.0, 5.0, 0.0, 0.0, 6.0, 5.0],
        ];
        for &[sx, sy, sw, sh, dx, dy, dw, dh] in &cases {
            for transform in [false, true] {
                for shadow in [false, true] {
                    let setup = |canvas: &mut NativeCanvas2D| {
                        if transform {
                            canvas.translate(1.5, 0.75);
                            canvas.scale(1.25, 0.8);
                        }
                        if shadow {
                            canvas.set_shadow("blue".to_owned(), 2.0, 1.5, 1.0);
                        }
                    };
                    let mut from_bitmap = NativeCanvas2D::new(32, 32);
                    setup(&mut from_bitmap);
                    from_bitmap.draw_image_bitmap(&bitmap, sx, sy, sw, sh, dx, dy, dw, dh);
                    let mut from_canvas = NativeCanvas2D::new(32, 32);
                    setup(&mut from_canvas);
                    from_canvas.draw_canvas_2d(&reference, sx, sy, sw, sh, dx, dy, dw, dh);
                    let a = from_bitmap.pixmap.as_ref().expect("a pixmap").data();
                    let b = from_canvas.pixmap.as_ref().expect("a pixmap").data();
                    assert_eq!(
                        a, b,
                        "crop ({sx}, {sy}, {sw}, {sh}) -> ({dx}, {dy}, {dw}, {dh}), transform {transform}, shadow {shadow}"
                    );
                }
            }
        }
    }

    /// `strokeRect`, the current path (`beginPath` .. `fill`/`stroke`) and
    /// `rect` draw with strokes and paints; non-finite coordinates are
    /// ignored and the path stays current after filling or stroking.
    #[test]
    fn stroke_rect_and_paths_draw() {
        let mut canvas = NativeCanvas2D::new(20, 20);
        canvas.set_stroke_color("red".to_owned());
        canvas.set_line_width(2.0);
        canvas.stroke_rect(4.0, 4.0, 10.0, 10.0);
        let rgba = canvas.rgba();
        assert_eq!(pixel(&rgba, 20, 4, 9), [255, 0, 0, 255]);
        assert_eq!(pixel(&rgba, 20, 13, 9), [255, 0, 0, 255]);
        assert_eq!(pixel(&rgba, 20, 9, 9), [0, 0, 0, 0], "hollow");

        let mut canvas = NativeCanvas2D::new(10, 10);
        canvas.begin_path();
        canvas.move_to(2.0, 2.0);
        canvas.line_to(8.0, 2.0);
        canvas.line_to(8.0, 8.0);
        canvas.line_to(2.0, 8.0);
        canvas.close_path();
        canvas.fill();
        let rgba = canvas.rgba();
        assert_eq!(pixel(&rgba, 10, 5, 5), [0, 0, 0, 255]);
        assert_eq!(pixel(&rgba, 10, 1, 1), [0, 0, 0, 0]);
        // The path is still current: stroking draws its outline too.
        canvas.set_stroke_color("red".to_owned());
        canvas.set_line_width(2.0);
        canvas.stroke();
        assert_eq!(pixel(&canvas.rgba(), 10, 2, 5)[0], 255);

        let mut canvas = NativeCanvas2D::new(12, 12);
        canvas.set_stroke_color("lime".to_owned());
        canvas.set_line_width(2.0);
        canvas.begin_path();
        canvas.rect(2.0, 2.0, 8.0, 8.0);
        canvas.stroke();
        let rgba = canvas.rgba();
        assert_eq!(pixel(&rgba, 12, 2, 6), [0, 255, 0, 255]);
        assert_eq!(pixel(&rgba, 12, 6, 6), [0, 0, 0, 0]);

        let mut canvas = NativeCanvas2D::new(10, 10);
        canvas.set_stroke_color("blue".to_owned());
        canvas.set_line_width(2.0);
        canvas.begin_path();
        canvas.move_to(1.0, 5.0);
        canvas.line_to(9.0, 5.0);
        canvas.stroke();
        let rgba = canvas.rgba();
        assert_eq!(pixel(&rgba, 10, 5, 5), [0, 0, 255, 255]);
        assert_eq!(pixel(&rgba, 10, 5, 1), [0, 0, 0, 0]);

        let mut empty = NativeCanvas2D::new(8, 8);
        empty.begin_path();
        empty.move_to(f64::NAN, 2.0);
        empty.line_to(f64::INFINITY, 3.0);
        empty.rect(f64::NAN, 0.0, 3.0, 3.0);
        empty.rect(0.0, 0.0, -3.0, 3.0);
        empty.close_path();
        empty.fill();
        empty.stroke();
        assert!(
            empty
                .rgba()
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [0, 0, 0, 0])
        );
    }

    /// `putImageData` replaces device pixels with straight RGBA (premultiplied
    /// into the canvas), ignores the transform and clips to the canvas; a
    /// mismatched byte count is ignored.
    #[test]
    fn put_image_data_replaces_pixels_and_clips() {
        let mut canvas = NativeCanvas2D::new(4, 4);
        canvas.set_fill_color("lime".to_owned());
        canvas.fill_rect(0.0, 0.0, 4.0, 4.0);
        // Half-transparent red, unmultiplied as `ImageData` holds it.
        canvas.put_image_data(1.0, 1.0, 2, 2, [255u8, 0, 0, 128].repeat(4));
        let rgba = canvas.rgba();
        assert_eq!(pixel(&rgba, 4, 0, 0), [0, 255, 0, 255]);
        assert_eq!(pixel(&rgba, 4, 1, 1), [255, 0, 0, 128]);
        assert_eq!(pixel(&rgba, 4, 2, 2), [255, 0, 0, 128]);
        assert_eq!(pixel(&rgba, 4, 3, 3), [0, 255, 0, 255]);

        // The transform does not move `putImageData`, and pixels outside the
        // canvas are clipped while the rest lands.
        canvas.scale(4.0, 4.0);
        canvas.put_image_data(-1.0, -1.0, 2, 2, [0u8, 0, 255, 255].repeat(4));
        let rgba = canvas.rgba();
        assert_eq!(pixel(&rgba, 4, 0, 0), [0, 0, 255, 255]);
        assert_eq!(
            pixel(&rgba, 4, 1, 1),
            [255, 0, 0, 128],
            "the original at (1, 1) stays"
        );

        // A byte count that is not width × height × 4 is ignored.
        canvas.put_image_data(0.0, 0.0, 2, 2, vec![255, 255, 255, 255]);
        assert_eq!(pixel(&canvas.rgba(), 4, 0, 0), [0, 0, 255, 255]);
    }

    /// Extreme finite coordinates saturate rather than overflowing.
    #[test]
    fn put_image_data_with_extreme_coordinates_is_ignored() {
        let mut canvas = NativeCanvas2D::new(2, 2);
        let data = [255u8, 0, 0, 255].repeat(4);
        canvas.put_image_data(1e30, 1e30, 2, 2, data.clone());
        canvas.put_image_data(-1e30, -1e30, 2, 2, data);
        assert!(
            canvas
                .rgba()
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [0, 0, 0, 0])
        );
    }

    /// Measured ink metrics follow font-unit glyph bounds (as browsers
    /// measure them) and weight matching picks the closest face: Arial's
    /// Bold Italic for weight 900, Menlo Regular/Bold for monospace weights.
    #[test]
    fn browser_font_metrics_and_static_weight_matching() {
        let families = NativeCanvas2D::font_families();
        let has_family = |name: &str| families.iter().any(|f| f == name);

        let mut sample = canvas(8, 8, "32px Arial, sans-serif");
        let metrics = measured(&mut sample, "|ÉqÅM");
        assert!(metric(&metrics, "width") > 0.0, "{metrics}");
        assert!(
            metric(&metrics, "actualBoundingBoxAscent") > 16.0,
            "{metrics}"
        );
        assert!(
            metric(&metrics, "actualBoundingBoxDescent") > 2.0,
            "{metrics}"
        );
        if NativeCanvas2D::font_families().iter().any(|f| f == "Arial") {
            assert!(
                near(metric(&metrics, "actualBoundingBoxAscent"), 28.6875, 0.05),
                "{metrics}"
            );
            assert!(
                near(metric(&metrics, "actualBoundingBoxDescent"), 6.734375, 0.05),
                "{metrics}"
            );
            let mut bold_italic_canvas = canvas(8, 8, "italic 900 20px Arial");
            let bold_italic = measured(&mut bold_italic_canvas, "|ÉqÅM");
            assert!(
                near(metric(&bold_italic, "width"), 62.2559, 0.15),
                "{bold_italic}"
            );
            assert!(
                near(
                    metric(&bold_italic, "actualBoundingBoxAscent"),
                    18.0762,
                    0.05
                ),
                "{bold_italic}"
            );
        }

        let mono = |weight: u16| {
            let mut c = canvas(8, 8, &format!("{weight} 28px monospace"));
            let m = measured(&mut c, "100 Weight");
            (metric(&m, "width"), metric(&m, "actualBoundingBoxAscent"))
        };
        let w100 = mono(100);
        let w400 = mono(400);
        let w700 = mono(700);
        let w900 = mono(900);
        assert!(
            near(w100.0, w400.0, 0.01) && near(w100.1, w400.1, 0.01),
            "100 {w100:?} 400 {w400:?}"
        );
        assert!(
            near(w700.0, w900.0, 0.01) && near(w700.1, w900.1, 0.01),
            "700 {w700:?} 900 {w900:?}"
        );
        if has_family("Menlo") {
            assert!(w100.1 < w700.1 - 0.2, "regular and bold differ");
        }
    }

    /// A variable font's requested weight reaches both shaping (advances)
    /// and glyph outlines; a `FontFace` weight descriptor clamps the axis to
    /// its declared range.
    #[test]
    fn variable_font_wght_applies_to_advances_and_ink() {
        let outfit = std::path::Path::new(
            ".cache/pixi-visual-v8.24.0/tests/visual/assets/fonts/outfit.woff2",
        );
        if !outfit.exists() {
            return;
        }
        let bytes = std::fs::read(outfit).expect("outfit.woff2");
        NativeCanvas2D::register_font_face("Nsh Variable Test".to_owned(), bytes.clone(), 100, 900)
            .expect("variable face loads");
        NativeCanvas2D::register_font_face("Nsh Clamped Weight Test".to_owned(), bytes, 400, 400)
            .expect("clamped face loads");
        let measure_and_ink = |family: &str, weight: u16| {
            let font = format!("{weight} 40px \"{family}\"");
            let mut c = canvas(320, 64, &font);
            c.set_fill_color("white".to_owned());
            c.fill_text("Weight".to_owned(), 2.0, 48.0);
            let m = measured(&mut c, "Weight");
            (metric(&m, "width"), count(&c.rgba(), |alpha| alpha > 128))
        };
        let (w200, ink200) = measure_and_ink("Nsh Variable Test", 200);
        let (w800, ink800) = measure_and_ink("Nsh Variable Test", 800);
        assert!(w800 > w200 + 2.0, "advances {w200} → {w800}");
        assert!(ink800 > ink200 + 100, "ink {ink200} → {ink800}");
        let (clamped400, _) = measure_and_ink("Nsh Clamped Weight Test", 400);
        let (clamped900, _) = measure_and_ink("Nsh Clamped Weight Test", 900);
        assert!(
            near(clamped400, clamped900, 0.01),
            "descriptor range clamps 900 to 400: {clamped400} vs {clamped900}"
        );
    }

    /// An omitted / `auto` `FontFace` weight descriptor (`0, 0`) leaves a
    /// variable font's whole `wght` axis usable, so 700 and 900 render bolder
    /// than 400, while an explicit `(400, 400)` descriptor still clamps.
    #[test]
    fn an_auto_font_face_weight_leaves_the_variable_axis_unclamped() {
        let outfit = std::path::Path::new(
            ".cache/pixi-visual-v8.24.0/tests/visual/assets/fonts/outfit.woff2",
        );
        if !outfit.exists() {
            return;
        }
        let bytes = std::fs::read(outfit).expect("outfit.woff2");
        NativeCanvas2D::register_font_face("Nsh Auto Weight Test".to_owned(), bytes.clone(), 0, 0)
            .expect("auto variable face loads");
        NativeCanvas2D::register_font_face("Nsh Auto Clamped Test".to_owned(), bytes, 400, 400)
            .expect("auto clamped face loads");
        let measure_and_ink = |family: &str, weight: u16| {
            let font = format!("{weight} 40px \"{family}\"");
            let mut c = canvas(320, 64, &font);
            c.set_fill_color("white".to_owned());
            c.fill_text("Weight".to_owned(), 2.0, 48.0);
            let m = measured(&mut c, "Weight");
            (metric(&m, "width"), count(&c.rgba(), |alpha| alpha > 128))
        };
        let (w400, ink400) = measure_and_ink("Nsh Auto Weight Test", 400);
        let (w700, ink700) = measure_and_ink("Nsh Auto Weight Test", 700);
        let (w900, ink900) = measure_and_ink("Nsh Auto Weight Test", 900);
        assert!(
            w700 > w400 + 1.0,
            "auto 400 → 700 advances: {w400} → {w700}"
        );
        assert!(
            w900 > w400 + 2.0,
            "auto 400 → 900 advances: {w400} → {w900}"
        );
        assert!(
            ink700 > ink400 + 50,
            "auto 400 → 700 ink: {ink400} → {ink700}"
        );
        assert!(
            ink900 > ink400 + 100,
            "auto 400 → 900 ink: {ink400} → {ink900}"
        );
        let (clamped400, ink_clamped400) = measure_and_ink("Nsh Auto Clamped Test", 400);
        let (clamped900, ink_clamped900) = measure_and_ink("Nsh Auto Clamped Test", 900);
        assert!(
            near(clamped400, clamped900, 0.01),
            "explicit (400, 400) still clamps advances to 400: {clamped400} vs {clamped900}"
        );
        assert!(
            ink_clamped900 > ink_clamped400,
            "clamped 900 gets synthetic bold: ink {ink_clamped400} vs {ink_clamped900}"
        );
    }

    /// A system sfnt face whose own weight matches `keep`.
    fn system_sfnt_with_weight(keep: impl Fn(u16) -> bool) -> Option<(Vec<u8>, String)> {
        let font_system = font_system();
        font_system.db().faces().find_map(|face| {
            if !keep(face.weight.0) {
                return None;
            }
            let bytes = match &face.source {
                cosmic_text::fontdb::Source::Binary(data) => data.as_ref().as_ref().to_vec(),
                cosmic_text::fontdb::Source::File(path) => std::fs::read(path).ok()?,
                cosmic_text::fontdb::Source::SharedFile(_, data) => data.as_ref().as_ref().to_vec(),
            };
            let sfnt = matches!(
                bytes.get(..4),
                Some([0, 1, 0, 0] | [b'O', b'T', b'T', b'O'])
            );
            let family = face
                .families
                .first()
                .map(|(name, _)| name.clone())
                .unwrap_or_else(|| "sans-serif".to_owned());
            sfnt.then_some((bytes, family))
        })
    }

    /// Synthetic bold: a single-weight face asked for `bold` thickens its
    /// glyphs without changing advances, while a face that already has a
    /// bold weight is left alone.
    #[test]
    fn fake_bold_thickens_single_weight_faces_only() {
        let (bytes, _) =
            system_sfnt_with_weight(|weight| weight < 600).expect("a system regular weight font");
        NativeCanvas2D::register_font_face(
            "Nsh Fake Bold Single Weight Test".to_owned(),
            bytes,
            400,
            400,
        )
        .expect("single-weight face loads");
        let render = |family: &str, weight: u16| {
            let font = format!("{weight} 32px \"{family}\"");
            let mut c = canvas(320, 64, &font);
            c.set_fill_color("white".to_owned());
            c.fill_text("Bold".to_owned(), 2.0, 48.0);
            let m = measured(&mut c, "Bold");
            (metric(&m, "width"), count(&c.rgba(), |alpha| alpha > 128))
        };
        let (regular_width, regular_ink) = render("Nsh Fake Bold Single Weight Test", 400);
        let (bold_width, bold_ink) = render("Nsh Fake Bold Single Weight Test", 700);
        assert!(
            near(regular_width, bold_width, 0.01),
            "synthetic bold keeps advances: {regular_width} vs {bold_width}"
        );
        assert!(
            bold_ink > regular_ink,
            "synthetic bold adds ink: {regular_ink} vs {bold_ink}"
        );

        let (bold_bytes, _) =
            system_sfnt_with_weight(|weight| weight >= 600).expect("a system bold font");
        NativeCanvas2D::register_font_face("Nsh Real Bold Test".to_owned(), bold_bytes, 700, 700)
            .expect("bold face loads");
        let (w700, ink700) = render("Nsh Real Bold Test", 700);
        let (w900, ink900) = render("Nsh Real Bold Test", 900);
        assert!(
            near(w700, w900, 0.01) && ink700 == ink900,
            "a real bold face is not thickened again: {w700}/{ink700} vs {w900}/{ink900}"
        );
    }

    /// `small-caps` parses in the shorthand, keeps its CSS spelling, leaves
    /// capitals full size, and draws lowercase as smaller capitals.
    #[test]
    fn small_caps_parses_measures_and_draws_smaller_capitals() {
        let spec = FontSpec::parse("italic small-caps bold 24px Arial").unwrap();
        assert!(spec.small_caps);
        assert_eq!(spec.to_css(), "italic small-caps 700 24px \"Arial\"");
        assert!(!FontSpec::parse("24px Arial").unwrap().small_caps);

        let mut normal = canvas(8, 8, "36px Arial");
        let mut caps = canvas(8, 8, "small-caps 36px Arial");
        let upper_h = metric(&measured(&mut normal, "H"), "width");
        let normal_h = metric(&measured(&mut normal, "h"), "width");
        let caps_h = metric(&measured(&mut caps, "h"), "width");
        let caps_upper_h = metric(&measured(&mut caps, "H"), "width");
        assert!(caps_h > 0.0 && caps_h < normal_h, "h {normal_h} → {caps_h}");
        assert!(near(caps_upper_h, upper_h, 0.01), "H stays full size");
        assert!(
            near(caps_h, upper_h * 25.0 / 36.0, 0.4),
            "h is H at 25px: {caps_h} vs {upper_h}"
        );
        assert!(
            metric(&measured(&mut caps, "hello"), "width")
                < metric(&measured(&mut caps, "HELLO"), "width")
        );
        let mut plain = canvas(160, 64, "40px Arial");
        plain.set_fill_color("white".to_owned());
        plain.fill_text("hello".to_owned(), 2.0, 48.0);
        let mut small = canvas(160, 64, "small-caps 40px Arial");
        small.set_fill_color("white".to_owned());
        small.fill_text("hello".to_owned(), 2.0, 48.0);
        let plain_ink = count(&plain.rgba(), |alpha| alpha > 128);
        let small_ink = count(&small.rgba(), |alpha| alpha > 128);
        assert!(small_ink > 0 && plain_ink > 0);
        assert_ne!(plain_ink, small_ink, "small-caps renders differently");
    }

    /// Patterns tile a bitmap's or a canvas's premultiplied pixels as a fill
    /// and a stroke; `setTransform` moves the pattern in user space.
    #[test]
    fn patterns_tile_pixels_and_follow_set_transform() {
        let red = NativeImageBitmap::from_rgba(1, 1, vec![255, 0, 0, 255]).expect("a bitmap");
        let pattern = NativeCanvasPattern::new(&red, "repeat".to_owned()).expect("a pattern");
        let mut canvas = NativeCanvas2D::new(4, 4);
        canvas.set_fill_pattern(&pattern);
        canvas.fill_rect(0.0, 0.0, 4.0, 4.0);
        let rgba = canvas.rgba();
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(pixel(&rgba, 4, x, y), [255, 0, 0, 255], "({x}, {y})");
            }
        }

        // A pattern of another canvas (green) strokes a rect; its pixels are
        // a snapshot of the canvas at `createPattern`.
        let mut source = NativeCanvas2D::new(2, 2);
        source.set_fill_color("#00ff00".to_owned());
        source.fill_rect(0.0, 0.0, 2.0, 2.0);
        let green = NativeCanvasPattern::from_canvas_2d(&source, "repeat".to_owned())
            .expect("a canvas pattern");
        let mut stroked = NativeCanvas2D::new(8, 8);
        stroked.set_stroke_pattern(&green);
        stroked.set_line_width(2.0);
        stroked.stroke_rect(1.0, 1.0, 6.0, 6.0);
        assert_eq!(pixel(&stroked.rgba(), 8, 4, 1), [0, 255, 0, 255]);

        // The transform shifts the pattern: a 4 × 4 tile with red on its left
        // half and transparent on its right, translated 2 pixels right, puts
        // the red columns at x = 2..4 and leaves x = 0..2 transparent.
        // (A 4 × 4 straight bitmap: red on columns 0 and 1, transparent at 2 and 3.)
        let mut data = vec![0u8; 4 * 4 * 4];
        for y in 0..4 {
            for x in 0..2 {
                let at = (y * 4 + x) * 4;
                data[at..at + 4].copy_from_slice(&[255, 0, 0, 255]);
            }
        }
        let mut tile = NativeImageBitmap::from_rgba(4, 4, data).expect("a tile");
        let shifted = NativeCanvasPattern::new(&tile, "repeat".to_owned()).expect("a pattern");
        tile.close();
        shifted.set_transform(1.0, 0.0, 0.0, 1.0, 2.0, 0.0);
        let mut moved = NativeCanvas2D::new(4, 4);
        moved.set_fill_pattern(&shifted);
        moved.fill_rect(0.0, 0.0, 4.0, 4.0);
        let rgba = moved.rgba();
        assert_eq!(pixel(&rgba, 4, 0, 0)[3], 0, "left of the shifted tile");
        assert_eq!(pixel(&rgba, 4, 3, 0), [255, 0, 0, 255], "inside it");
    }
}
