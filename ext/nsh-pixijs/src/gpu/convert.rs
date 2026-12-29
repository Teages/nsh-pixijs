//! WebGPU's names for things, as TS passes them in JSON, to `wgpu`'s: the
//! enums by their WebGPU strings (`"rgba8unorm"`, `"triangle-list"`, the
//! usage flags by WebGPU's bits), and the descriptors of the resources a
//! PixiJS renderer makes (`GPUTextureDescriptor` and the rest) as JSON in
//! WebGPU's own shape and camelCase, where what WebGPU leaves out gets
//! WebGPU's default. Resources name each other by the ids [`super::WgpuDevice`]
//! gave them (`"module": 3`, `"layout": "auto"`).
//!
//! One table per enum serves both ways: `texture_format` reads WebGPU's
//! name, `webgpu_format` writes it. What `wgpu` has beyond WebGPU (its own
//! features, formats and limits) has no WebGPU name and is not translated:
//! `webgpu_format` gives `""` for it, and `features_json` leaves it out.

use std::{collections::HashMap, fmt};

use nsh_gpu::wgpu;
use serde::Deserialize;
use serde_json::json;
use wgpu::{
    AddressMode, AstcBlock, AstcChannel, BlendFactor, BlendOperation, BufferUsages, ColorWrites,
    CompareFunction, ErrorFilter, Face, FilterMode, FrontFace, IndexFormat, MipmapFilterMode,
    PrimitiveTopology, SamplerBindingType, ShaderStages, StencilOperation, StorageTextureAccess,
    StoreOp, TextureAspect, TextureDimension, TextureFormat, TextureUsages, TextureViewDimension,
    VertexFormat, VertexStepMode,
};

/// The `wgpu` value WebGPU names `name` in `table`.
fn from_name<T: Copy>(
    what: &str,
    table: &'static [(&'static str, T)],
    name: &str,
) -> Result<T, String> {
    table
        .iter()
        .find(|(known, _)| *known == name)
        .map(|(_, value)| *value)
        .ok_or_else(|| format!("unknown {what} `{name}`"))
}

/// WebGPU's name for `value` in `table`.
fn to_name<T: PartialEq>(table: &'static [(&'static str, T)], value: T) -> Option<&'static str> {
    table
        .iter()
        .find(|(_, known)| *known == value)
        .map(|(name, _)| *name)
}

/// A WebGPU string enum: `from` reads WebGPU's name (`Err` for one unknown),
/// `to` writes it.
macro_rules! webgpu_enum {
    ($module:ident, $ty:ty, $what:literal, $from:ident, $to:ident {
        $($name:literal => $variant:expr),* $(,)?
    }) => {
        mod $module {
            use super::*;

            const TABLE: &[(&str, $ty)] = &[$(($name, $variant)),*];

            pub fn $from(name: &str) -> Result<$ty, String> {
                from_name($what, TABLE, name)
            }

            /// WebGPU's name; empty for what it has none for.
            #[allow(dead_code)]
            pub fn $to(value: $ty) -> &'static str {
                to_name(TABLE, value).unwrap_or("")
            }
        }
        // The `to` half is the round trip's (the tests', and messages'),
        // unused as an import in builds without them.
        #[allow(unused_imports)]
        pub use $module::{ $from, $to };
    };
}

// --- Enums ------------------------------------------------------------------------------

webgpu_enum!(texture_formats, TextureFormat, "texture format", texture_format, webgpu_format {
    "r8unorm" => TextureFormat::R8Unorm,
    "r8snorm" => TextureFormat::R8Snorm,
    "r8uint" => TextureFormat::R8Uint,
    "r8sint" => TextureFormat::R8Sint,
    "r16uint" => TextureFormat::R16Uint,
    "r16sint" => TextureFormat::R16Sint,
    "r16float" => TextureFormat::R16Float,
    "rg8unorm" => TextureFormat::Rg8Unorm,
    "rg8snorm" => TextureFormat::Rg8Snorm,
    "rg8uint" => TextureFormat::Rg8Uint,
    "rg8sint" => TextureFormat::Rg8Sint,
    "r32uint" => TextureFormat::R32Uint,
    "r32sint" => TextureFormat::R32Sint,
    "r32float" => TextureFormat::R32Float,
    "rg16uint" => TextureFormat::Rg16Uint,
    "rg16sint" => TextureFormat::Rg16Sint,
    "rg16float" => TextureFormat::Rg16Float,
    "rgba8unorm" => TextureFormat::Rgba8Unorm,
    "rgba8unorm-srgb" => TextureFormat::Rgba8UnormSrgb,
    "rgba8snorm" => TextureFormat::Rgba8Snorm,
    "rgba8uint" => TextureFormat::Rgba8Uint,
    "rgba8sint" => TextureFormat::Rgba8Sint,
    "bgra8unorm" => TextureFormat::Bgra8Unorm,
    "bgra8unorm-srgb" => TextureFormat::Bgra8UnormSrgb,
    "rgb9e5ufloat" => TextureFormat::Rgb9e5Ufloat,
    "rgb10a2uint" => TextureFormat::Rgb10a2Uint,
    "rgb10a2unorm" => TextureFormat::Rgb10a2Unorm,
    "rg11b10ufloat" => TextureFormat::Rg11b10Ufloat,
    "rg32uint" => TextureFormat::Rg32Uint,
    "rg32sint" => TextureFormat::Rg32Sint,
    "rg32float" => TextureFormat::Rg32Float,
    "rgba16uint" => TextureFormat::Rgba16Uint,
    "rgba16sint" => TextureFormat::Rgba16Sint,
    "rgba16float" => TextureFormat::Rgba16Float,
    "rgba32uint" => TextureFormat::Rgba32Uint,
    "rgba32sint" => TextureFormat::Rgba32Sint,
    "rgba32float" => TextureFormat::Rgba32Float,
    "stencil8" => TextureFormat::Stencil8,
    "depth16unorm" => TextureFormat::Depth16Unorm,
    "depth24plus" => TextureFormat::Depth24Plus,
    "depth24plus-stencil8" => TextureFormat::Depth24PlusStencil8,
    "depth32float" => TextureFormat::Depth32Float,
    "depth32float-stencil8" => TextureFormat::Depth32FloatStencil8,
    "bc1-rgba-unorm" => TextureFormat::Bc1RgbaUnorm,
    "bc1-rgba-unorm-srgb" => TextureFormat::Bc1RgbaUnormSrgb,
    "bc2-rgba-unorm" => TextureFormat::Bc2RgbaUnorm,
    "bc2-rgba-unorm-srgb" => TextureFormat::Bc2RgbaUnormSrgb,
    "bc3-rgba-unorm" => TextureFormat::Bc3RgbaUnorm,
    "bc3-rgba-unorm-srgb" => TextureFormat::Bc3RgbaUnormSrgb,
    "bc4-r-unorm" => TextureFormat::Bc4RUnorm,
    "bc4-r-snorm" => TextureFormat::Bc4RSnorm,
    "bc5-rg-unorm" => TextureFormat::Bc5RgUnorm,
    "bc5-rg-snorm" => TextureFormat::Bc5RgSnorm,
    "bc6h-rgb-ufloat" => TextureFormat::Bc6hRgbUfloat,
    "bc6h-rgb-float" => TextureFormat::Bc6hRgbFloat,
    "bc7-rgba-unorm" => TextureFormat::Bc7RgbaUnorm,
    "bc7-rgba-unorm-srgb" => TextureFormat::Bc7RgbaUnormSrgb,
    "etc2-rgb8unorm" => TextureFormat::Etc2Rgb8Unorm,
    "etc2-rgb8unorm-srgb" => TextureFormat::Etc2Rgb8UnormSrgb,
    "etc2-rgb8a1unorm" => TextureFormat::Etc2Rgb8A1Unorm,
    "etc2-rgb8a1unorm-srgb" => TextureFormat::Etc2Rgb8A1UnormSrgb,
    "etc2-rgba8unorm" => TextureFormat::Etc2Rgba8Unorm,
    "etc2-rgba8unorm-srgb" => TextureFormat::Etc2Rgba8UnormSrgb,
    "eac-r11unorm" => TextureFormat::EacR11Unorm,
    "eac-r11snorm" => TextureFormat::EacR11Snorm,
    "eac-rg11unorm" => TextureFormat::EacRg11Unorm,
    "eac-rg11snorm" => TextureFormat::EacRg11Snorm,
    "astc-4x4-unorm" => TextureFormat::Astc { block: AstcBlock::B4x4, channel: AstcChannel::Unorm },
    "astc-4x4-unorm-srgb" => TextureFormat::Astc { block: AstcBlock::B4x4, channel: AstcChannel::UnormSrgb },
    "astc-5x4-unorm" => TextureFormat::Astc { block: AstcBlock::B5x4, channel: AstcChannel::Unorm },
    "astc-5x4-unorm-srgb" => TextureFormat::Astc { block: AstcBlock::B5x4, channel: AstcChannel::UnormSrgb },
    "astc-5x5-unorm" => TextureFormat::Astc { block: AstcBlock::B5x5, channel: AstcChannel::Unorm },
    "astc-5x5-unorm-srgb" => TextureFormat::Astc { block: AstcBlock::B5x5, channel: AstcChannel::UnormSrgb },
    "astc-6x5-unorm" => TextureFormat::Astc { block: AstcBlock::B6x5, channel: AstcChannel::Unorm },
    "astc-6x5-unorm-srgb" => TextureFormat::Astc { block: AstcBlock::B6x5, channel: AstcChannel::UnormSrgb },
    "astc-6x6-unorm" => TextureFormat::Astc { block: AstcBlock::B6x6, channel: AstcChannel::Unorm },
    "astc-6x6-unorm-srgb" => TextureFormat::Astc { block: AstcBlock::B6x6, channel: AstcChannel::UnormSrgb },
    "astc-8x5-unorm" => TextureFormat::Astc { block: AstcBlock::B8x5, channel: AstcChannel::Unorm },
    "astc-8x5-unorm-srgb" => TextureFormat::Astc { block: AstcBlock::B8x5, channel: AstcChannel::UnormSrgb },
    "astc-8x6-unorm" => TextureFormat::Astc { block: AstcBlock::B8x6, channel: AstcChannel::Unorm },
    "astc-8x6-unorm-srgb" => TextureFormat::Astc { block: AstcBlock::B8x6, channel: AstcChannel::UnormSrgb },
    "astc-8x8-unorm" => TextureFormat::Astc { block: AstcBlock::B8x8, channel: AstcChannel::Unorm },
    "astc-8x8-unorm-srgb" => TextureFormat::Astc { block: AstcBlock::B8x8, channel: AstcChannel::UnormSrgb },
    "astc-10x5-unorm" => TextureFormat::Astc { block: AstcBlock::B10x5, channel: AstcChannel::Unorm },
    "astc-10x5-unorm-srgb" => TextureFormat::Astc { block: AstcBlock::B10x5, channel: AstcChannel::UnormSrgb },
    "astc-10x6-unorm" => TextureFormat::Astc { block: AstcBlock::B10x6, channel: AstcChannel::Unorm },
    "astc-10x6-unorm-srgb" => TextureFormat::Astc { block: AstcBlock::B10x6, channel: AstcChannel::UnormSrgb },
    "astc-10x8-unorm" => TextureFormat::Astc { block: AstcBlock::B10x8, channel: AstcChannel::Unorm },
    "astc-10x8-unorm-srgb" => TextureFormat::Astc { block: AstcBlock::B10x8, channel: AstcChannel::UnormSrgb },
    "astc-10x10-unorm" => TextureFormat::Astc { block: AstcBlock::B10x10, channel: AstcChannel::Unorm },
    "astc-10x10-unorm-srgb" => TextureFormat::Astc { block: AstcBlock::B10x10, channel: AstcChannel::UnormSrgb },
    "astc-12x10-unorm" => TextureFormat::Astc { block: AstcBlock::B12x10, channel: AstcChannel::Unorm },
    "astc-12x10-unorm-srgb" => TextureFormat::Astc { block: AstcBlock::B12x10, channel: AstcChannel::UnormSrgb },
    "astc-12x12-unorm" => TextureFormat::Astc { block: AstcBlock::B12x12, channel: AstcChannel::Unorm },
    "astc-12x12-unorm-srgb" => TextureFormat::Astc { block: AstcBlock::B12x12, channel: AstcChannel::UnormSrgb },
});

webgpu_enum!(vertex_formats, VertexFormat, "vertex format", vertex_format, webgpu_vertex_format {
    "uint8x2" => VertexFormat::Uint8x2,
    "uint8x4" => VertexFormat::Uint8x4,
    "sint8x2" => VertexFormat::Sint8x2,
    "sint8x4" => VertexFormat::Sint8x4,
    "unorm8x2" => VertexFormat::Unorm8x2,
    "unorm8x4" => VertexFormat::Unorm8x4,
    "snorm8x2" => VertexFormat::Snorm8x2,
    "snorm8x4" => VertexFormat::Snorm8x4,
    "uint16x2" => VertexFormat::Uint16x2,
    "uint16x4" => VertexFormat::Uint16x4,
    "sint16x2" => VertexFormat::Sint16x2,
    "sint16x4" => VertexFormat::Sint16x4,
    "unorm16x2" => VertexFormat::Unorm16x2,
    "unorm16x4" => VertexFormat::Unorm16x4,
    "snorm16x2" => VertexFormat::Snorm16x2,
    "snorm16x4" => VertexFormat::Snorm16x4,
    "float16x2" => VertexFormat::Float16x2,
    "float16x4" => VertexFormat::Float16x4,
    "float32" => VertexFormat::Float32,
    "float32x2" => VertexFormat::Float32x2,
    "float32x3" => VertexFormat::Float32x3,
    "float32x4" => VertexFormat::Float32x4,
    "uint32" => VertexFormat::Uint32,
    "uint32x2" => VertexFormat::Uint32x2,
    "uint32x3" => VertexFormat::Uint32x3,
    "uint32x4" => VertexFormat::Uint32x4,
    "sint32" => VertexFormat::Sint32,
    "sint32x2" => VertexFormat::Sint32x2,
    "sint32x3" => VertexFormat::Sint32x3,
    "sint32x4" => VertexFormat::Sint32x4,
    "unorm10-10-10-2" => VertexFormat::Unorm10_10_10_2,
    "unorm8x4-bgra" => VertexFormat::Unorm8x4Bgra,
});

webgpu_enum!(compare_functions, CompareFunction, "compare function", compare_function, webgpu_compare_function {
    "never" => CompareFunction::Never,
    "always" => CompareFunction::Always,
    "less" => CompareFunction::Less,
    "less-equal" => CompareFunction::LessEqual,
    "greater" => CompareFunction::Greater,
    "greater-equal" => CompareFunction::GreaterEqual,
    "equal" => CompareFunction::Equal,
    "not-equal" => CompareFunction::NotEqual,
});

webgpu_enum!(stencil_operations, StencilOperation, "stencil operation", stencil_operation, webgpu_stencil_operation {
    "keep" => StencilOperation::Keep,
    "zero" => StencilOperation::Zero,
    "replace" => StencilOperation::Replace,
    "invert" => StencilOperation::Invert,
    "increment-clamp" => StencilOperation::IncrementClamp,
    "decrement-clamp" => StencilOperation::DecrementClamp,
    "increment-wrap" => StencilOperation::IncrementWrap,
    "decrement-wrap" => StencilOperation::DecrementWrap,
});

webgpu_enum!(blend_factors, BlendFactor, "blend factor", blend_factor, webgpu_blend_factor {
    "zero" => BlendFactor::Zero,
    "one" => BlendFactor::One,
    "src" => BlendFactor::Src,
    "one-minus-src" => BlendFactor::OneMinusSrc,
    "src-alpha" => BlendFactor::SrcAlpha,
    "one-minus-src-alpha" => BlendFactor::OneMinusSrcAlpha,
    "dst" => BlendFactor::Dst,
    "one-minus-dst" => BlendFactor::OneMinusDst,
    "dst-alpha" => BlendFactor::DstAlpha,
    "one-minus-dst-alpha" => BlendFactor::OneMinusDstAlpha,
    "src-alpha-saturated" => BlendFactor::SrcAlphaSaturated,
    "constant" => BlendFactor::Constant,
    "one-minus-constant" => BlendFactor::OneMinusConstant,
    "src1" => BlendFactor::Src1,
    "one-minus-src1" => BlendFactor::OneMinusSrc1,
    "src1-alpha" => BlendFactor::Src1Alpha,
    "one-minus-src1-alpha" => BlendFactor::OneMinusSrc1Alpha,
});

webgpu_enum!(blend_operations, BlendOperation, "blend operation", blend_operation, webgpu_blend_operation {
    "add" => BlendOperation::Add,
    "subtract" => BlendOperation::Subtract,
    "reverse-subtract" => BlendOperation::ReverseSubtract,
    "min" => BlendOperation::Min,
    "max" => BlendOperation::Max,
});

webgpu_enum!(front_faces, FrontFace, "front face", front_face, webgpu_front_face {
    "ccw" => FrontFace::Ccw,
    "cw" => FrontFace::Cw,
});

webgpu_enum!(cull_faces, Face, "cull mode", cull_face, webgpu_cull_face {
    "front" => Face::Front,
    "back" => Face::Back,
});

webgpu_enum!(topologies, PrimitiveTopology, "primitive topology", topology, webgpu_topology {
    "point-list" => PrimitiveTopology::PointList,
    "line-list" => PrimitiveTopology::LineList,
    "line-strip" => PrimitiveTopology::LineStrip,
    "triangle-list" => PrimitiveTopology::TriangleList,
    "triangle-strip" => PrimitiveTopology::TriangleStrip,
});

webgpu_enum!(index_formats, IndexFormat, "index format", index_format, webgpu_index_format {
    "uint16" => IndexFormat::Uint16,
    "uint32" => IndexFormat::Uint32,
});

webgpu_enum!(step_modes, VertexStepMode, "step mode", step_mode, webgpu_step_mode {
    "vertex" => VertexStepMode::Vertex,
    "instance" => VertexStepMode::Instance,
});

webgpu_enum!(view_dimensions, TextureViewDimension, "texture view dimension", view_dimension, webgpu_view_dimension {
    "1d" => TextureViewDimension::D1,
    "2d" => TextureViewDimension::D2,
    "2d-array" => TextureViewDimension::D2Array,
    "cube" => TextureViewDimension::Cube,
    "cube-array" => TextureViewDimension::CubeArray,
    "3d" => TextureViewDimension::D3,
});

webgpu_enum!(aspects, TextureAspect, "texture aspect", aspect, webgpu_aspect {
    "all" => TextureAspect::All,
    "stencil-only" => TextureAspect::StencilOnly,
    "depth-only" => TextureAspect::DepthOnly,
});

webgpu_enum!(dimensions, TextureDimension, "texture dimension", dimension, webgpu_dimension {
    "1d" => TextureDimension::D1,
    "2d" => TextureDimension::D2,
    "3d" => TextureDimension::D3,
});

webgpu_enum!(filter_modes, FilterMode, "filter mode", filter_mode, webgpu_filter_mode {
    "nearest" => FilterMode::Nearest,
    "linear" => FilterMode::Linear,
});

webgpu_enum!(mipmap_filters, MipmapFilterMode, "mipmap filter", mipmap_filter, webgpu_mipmap_filter {
    "nearest" => MipmapFilterMode::Nearest,
    "linear" => MipmapFilterMode::Linear,
});

webgpu_enum!(address_modes, AddressMode, "address mode", address_mode, webgpu_address_mode {
    "clamp-to-edge" => AddressMode::ClampToEdge,
    "repeat" => AddressMode::Repeat,
    "mirror-repeat" => AddressMode::MirrorRepeat,
});

webgpu_enum!(sampler_types, SamplerBindingType, "sampler binding type", sampler_binding_type, webgpu_sampler_binding_type {
    "filtering" => SamplerBindingType::Filtering,
    "non-filtering" => SamplerBindingType::NonFiltering,
    "comparison" => SamplerBindingType::Comparison,
});

webgpu_enum!(store_ops, StoreOp, "store op", store_op, webgpu_store_op {
    "store" => StoreOp::Store,
    "discard" => StoreOp::Discard,
});

/// A `GPULoadOp`: the attachment starts from what it had, from its clear
/// value, or from whatever is fastest (its clear value on every backend).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
pub enum Load {
    /// What it had.
    Load,
    /// Its clear value.
    Clear,
    /// Whatever is fastest: wgpu clears, as the WebGPU spec lets it.
    Discard,
}

/// `"load"`, `"clear"` or `"discard"`.
pub fn load_op(name: &str) -> Result<Load, String> {
    match name {
        "load" => Ok(Load::Load),
        "clear" => Ok(Load::Clear),
        "discard" => Ok(Load::Discard),
        _ => Err(format!("unknown load op `{name}`")),
    }
}

/// `Load` as `wgpu`'s, for attachments of `T` cleared to `clear`.
pub fn load_op_wgpu<T>(load: Load, clear: T) -> wgpu::LoadOp<T> {
    match load {
        Load::Load => wgpu::LoadOp::Load,
        Load::Clear | Load::Discard => wgpu::LoadOp::Clear(clear),
    }
}

webgpu_enum!(error_filters, ErrorFilter, "error filter", error_filter, webgpu_error_filter {
    "validation" => ErrorFilter::Validation,
    "out-of-memory" => ErrorFilter::OutOfMemory,
    "internal" => ErrorFilter::Internal,
});

/// The features WebGPU names, and their names: what `features_json` reports.
const FEATURES: &[(wgpu::Features, &str)] = &[
    (wgpu::Features::DEPTH_CLIP_CONTROL, "depth-clip-control"),
    (
        wgpu::Features::DEPTH32FLOAT_STENCIL8,
        "depth32float-stencil8",
    ),
    (
        wgpu::Features::TEXTURE_COMPRESSION_BC,
        "texture-compression-bc",
    ),
    (
        wgpu::Features::TEXTURE_COMPRESSION_ETC2,
        "texture-compression-etc2",
    ),
    (
        wgpu::Features::TEXTURE_COMPRESSION_ASTC,
        "texture-compression-astc",
    ),
    (wgpu::Features::TIMESTAMP_QUERY, "timestamp-query"),
    (
        wgpu::Features::INDIRECT_FIRST_INSTANCE,
        "indirect-first-instance",
    ),
    (wgpu::Features::SHADER_F16, "shader-f16"),
    (
        wgpu::Features::RG11B10UFLOAT_RENDERABLE,
        "rg11b10ufloat-renderable",
    ),
    (wgpu::Features::BGRA8UNORM_STORAGE, "bgra8unorm-storage"),
    (wgpu::Features::FLOAT32_FILTERABLE, "float32-filterable"),
    (wgpu::Features::FLOAT32_BLENDABLE, "float32-blendable"),
    (wgpu::Features::DUAL_SOURCE_BLENDING, "dual-source-blending"),
    (wgpu::Features::CLIP_DISTANCES, "clip-distances"),
];

// --- Flags --------------------------------------------------------------------------------

/// `GPUBufferUsage` bits (WebGPU's: `MAP_READ` is 1, `COPY_DST` is 8, ...),
/// the same `wgpu`'s `BufferUsages` has.
pub fn buffer_usage(bits: u32) -> Result<BufferUsages, String> {
    // WebGPU's bits are the first ten; `wgpu` adds its own beyond them.
    const WEBGPU_BITS: u32 = 0x3ff;
    if bits & !WEBGPU_BITS != 0 {
        return Err(format!("unknown buffer usage bits `{bits:#b}`"));
    }
    BufferUsages::from_bits(bits).ok_or_else(|| format!("unknown buffer usage bits `{bits:#b}`"))
}

/// `GPUTextureUsage` bits (`COPY_SRC` is 1, `RENDER_ATTACHMENT` is 16).
pub fn texture_usage(bits: u32) -> Result<TextureUsages, String> {
    // WebGPU's bits are the first five; `wgpu` adds its own beyond them.
    const WEBGPU_BITS: u32 = 0x1f;
    if bits & !WEBGPU_BITS != 0 {
        return Err(format!("unknown texture usage bits `{bits:#b}`"));
    }
    TextureUsages::from_bits(bits).ok_or_else(|| format!("unknown texture usage bits `{bits:#b}`"))
}

/// `GPUShaderStage` bits (`VERTEX` is 1, `FRAGMENT` 2, `COMPUTE` 4); 0 is
/// not a stage.
pub fn shader_stages(bits: u32) -> Result<ShaderStages, String> {
    match ShaderStages::from_bits(bits) {
        Some(stages) if !stages.is_empty() => Ok(stages),
        _ => Err(format!("unknown shader stage bits `{bits:#b}`")),
    }
}

/// `GPUColorWrite` bits (`RED` is 1, `ALPHA` is 8; 0 writes nothing).
pub fn color_writes(bits: u32) -> Result<ColorWrites, String> {
    ColorWrites::from_bits(bits).ok_or_else(|| format!("unknown color write bits `{bits:#b}`"))
}

// --- The small values -----------------------------------------------------------------------

fn one() -> u32 {
    1
}

fn one_u16() -> u16 {
    1
}

fn all_bits() -> u32 {
    u32::MAX
}

/// `GPUExtent3D` as WebGPU writes it: a width; `[width, height,
/// depthOrArrayLayers]` with each after the first left out; or `{ width,
/// height, depthOrArrayLayers }`, the last two 1 when left out.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum Extent {
    /// The width alone.
    Width(u32),
    /// One to three of width, height and depth or layers.
    List(Vec<u32>),
    /// By name.
    Fields {
        width: u32,
        #[serde(default = "one")]
        height: u32,
        #[serde(default = "one", rename = "depthOrArrayLayers")]
        depth_or_array_layers: u32,
    },
}

impl Extent {
    /// As `wgpu`'s: `Err` for a list of more than three numbers.
    #[allow(clippy::wrong_self_convention)]
    pub fn to_wgpu(self) -> Result<wgpu::Extent3d, String> {
        let (width, height, depth_or_array_layers) = match self {
            Extent::Width(width) => (width, 1, 1),
            Extent::List(list) => match list.as_slice() {
                [width] => (*width, 1, 1),
                [width, height] => (*width, *height, 1),
                [width, height, depth_or_array_layers] => (*width, *height, *depth_or_array_layers),
                _ => {
                    return Err(format!(
                        "an extent is one to three numbers, not {}",
                        list.len()
                    ));
                }
            },
            Extent::Fields {
                width,
                height,
                depth_or_array_layers,
            } => (width, height, depth_or_array_layers),
        };
        Ok(wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers,
        })
    }
}

/// `GPUOrigin3D` as WebGPU writes it: `{ x, y, z }` (each 0 when left out),
/// or `[x, y, z]` with each left out 0.
#[derive(Debug, Default, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum Origin {
    /// Nothing given, or all zero.
    #[default]
    None,
    /// One to three of x, y and z.
    List(Vec<u32>),
    /// By name.
    Fields {
        #[serde(default)]
        x: u32,
        #[serde(default)]
        y: u32,
        #[serde(default)]
        z: u32,
    },
}

impl Origin {
    /// As `wgpu`'s: `Err` for a list of more than three numbers.
    #[allow(clippy::wrong_self_convention)]
    pub fn to_wgpu(self) -> Result<wgpu::Origin3d, String> {
        let (x, y, z) = match self {
            Origin::None => (0, 0, 0),
            Origin::List(list) => match list.as_slice() {
                [] => (0, 0, 0),
                [x] => (*x, 0, 0),
                [x, y] => (*x, *y, 0),
                [x, y, z] => (*x, *y, *z),
                _ => {
                    return Err(format!(
                        "an origin is up to three numbers, not {}",
                        list.len()
                    ));
                }
            },
            Origin::Fields { x, y, z } => (x, y, z),
        };
        Ok(wgpu::Origin3d { x, y, z })
    }
}

/// `GPUColor` as WebGPU writes it: `{ r, g, b, a }` (`a` 1 when left out),
/// or `[r, g, b, a]` (`[r, g, b]`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum Color {
    /// Three or four of r, g, b and a.
    List(Vec<f64>),
    /// By name.
    Fields {
        r: f64,
        g: f64,
        b: f64,
        #[serde(default = "one_f64")]
        a: f64,
    },
}

impl Color {
    /// As `wgpu`'s: `Err` for a list of other than three or four numbers.
    #[allow(clippy::wrong_self_convention)]
    pub fn to_wgpu(self) -> Result<wgpu::Color, String> {
        let (r, g, b, a) = match self {
            Color::List(list) => match list.as_slice() {
                [r, g, b] => (*r, *g, *b, 1.0),
                [r, g, b, a] => (*r, *g, *b, *a),
                _ => {
                    return Err(format!(
                        "a color is three or four numbers, not {}",
                        list.len()
                    ));
                }
            },
            Color::Fields { r, g, b, a } => (r, g, b, a),
        };
        Ok(wgpu::Color { r, g, b, a })
    }
}

fn one_f64() -> f64 {
    1.0
}

/// A pipeline's `layout`: `"auto"`, a pipeline layout's id, or
/// `{ "pipelineLayoutId": id }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Layout(pub Option<u32>);

impl<'de> Deserialize<'de> for Layout {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = Layout;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(r#""auto", a pipeline layout id, or { "pipelineLayoutId": id }"#)
            }

            fn visit_u64<E: serde::de::Error>(self, id: u64) -> Result<Layout, E> {
                u32::try_from(id)
                    .map(|id| Layout(Some(id)))
                    .map_err(|_| E::custom("a pipeline layout id that fits a u32"))
            }

            fn visit_str<E: serde::de::Error>(self, name: &str) -> Result<Layout, E> {
                if name == "auto" {
                    Ok(Layout(None))
                } else {
                    Err(E::unknown_variant(name, &["auto"]))
                }
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> Result<Layout, A::Error> {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase", deny_unknown_fields)]
                struct Named {
                    pipeline_layout_id: u32,
                }
                Named::deserialize(serde::de::value::MapAccessDeserializer::new(map))
                    .map(|named| Layout(Some(named.pipeline_layout_id)))
            }
        }

        deserializer.deserialize_any(Visitor)
    }
}

// --- Descriptors ----------------------------------------------------------------------------

/// Reads a descriptor TS passed as JSON, naming the call in its error.
pub fn parse<'a, T: Deserialize<'a>>(what: &str, json: &'a str) -> Result<T, String> {
    serde_json::from_str(json).map_err(|e| format!("{what}: {e}"))
}

/// `GPUTextureDescriptor`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TextureDesc {
    pub label: Option<String>,
    pub size: Extent,
    #[serde(default = "one")]
    pub mip_level_count: u32,
    #[serde(default = "one")]
    pub sample_count: u32,
    #[serde(default = "dimension_2d")]
    pub dimension: String,
    pub format: String,
    pub usage: u32,
    #[serde(default)]
    pub view_formats: Vec<String>,
}

fn dimension_2d() -> String {
    "2d".to_owned()
}

/// `GPUTextureViewDescriptor`; `{}` is a view of all of the texture.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TextureViewDesc {
    pub label: Option<String>,
    pub format: Option<String>,
    pub dimension: Option<String>,
    pub aspect: Option<String>,
    #[serde(default)]
    pub base_mip_level: u32,
    pub mip_level_count: Option<u32>,
    #[serde(default)]
    pub base_array_layer: u32,
    pub array_layer_count: Option<u32>,
}

/// `GPUSamplerDescriptor`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SamplerDesc {
    pub label: Option<String>,
    pub address_mode_u: Option<String>,
    pub address_mode_v: Option<String>,
    pub address_mode_w: Option<String>,
    pub mag_filter: Option<String>,
    pub min_filter: Option<String>,
    pub mipmap_filter: Option<String>,
    #[serde(default)]
    pub lod_min_clamp: f32,
    #[serde(default = "lod_max")]
    pub lod_max_clamp: f32,
    pub compare: Option<String>,
    #[serde(default = "one_u16")]
    pub max_anisotropy: u16,
}

fn lod_max() -> f32 {
    32.0
}

/// `GPUBindGroupLayoutDescriptor`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BindGroupLayoutDesc {
    pub label: Option<String>,
    pub entries: Vec<BindGroupLayoutEntry>,
}

/// One entry of it: `binding`, `visibility` (stage bits) and what it binds,
/// one of `buffer`, `sampler`, `texture` and `storageTexture`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BindGroupLayoutEntry {
    pub binding: u32,
    pub visibility: u32,
    pub buffer: Option<LayoutBuffer>,
    pub sampler: Option<LayoutSampler>,
    pub texture: Option<LayoutTexture>,
    pub storage_texture: Option<LayoutStorageTexture>,
}

/// A `GPUBufferBindingLayout` (`type` is `"uniform"` when left out).
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LayoutBuffer {
    #[serde(rename = "type")]
    pub ty: Option<String>,
    #[serde(default)]
    pub has_dynamic_offset: bool,
    pub min_binding_size: Option<u64>,
}

/// A `GPUSamplerBindingLayout`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayoutSampler {
    #[serde(rename = "type")]
    pub ty: String,
}

/// A `GPUTextureBindingLayout` (`sampleType` `"float"`, `viewDimension`
/// `"2d"` when left out).
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LayoutTexture {
    pub sample_type: Option<String>,
    pub view_dimension: Option<String>,
    #[serde(default)]
    pub multisampled: bool,
}

/// A `GPUStorageTextureBindingLayout` (`access` `"write-only"`,
/// `viewDimension` `"2d"` when left out).
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LayoutStorageTexture {
    pub access: Option<String>,
    pub format: String,
    pub view_dimension: Option<String>,
}

/// A `GPUBufferBindingType`: `"uniform"`, `"storage"` or `"read-only-storage"`.
pub fn buffer_binding_type(name: &str) -> Result<wgpu::BufferBindingType, String> {
    match name {
        "uniform" => Ok(wgpu::BufferBindingType::Uniform),
        "storage" => Ok(wgpu::BufferBindingType::Storage { read_only: false }),
        "read-only-storage" => Ok(wgpu::BufferBindingType::Storage { read_only: true }),
        _ => Err(format!("unknown buffer binding type `{name}`")),
    }
}

/// A `GPUTextureSampleType`: `"float"`, `"unfilterable-float"`, `"depth"`,
/// `"sint"` or `"uint"`.
pub fn sample_type(name: &str) -> Result<wgpu::TextureSampleType, String> {
    match name {
        "float" => Ok(wgpu::TextureSampleType::Float { filterable: true }),
        "unfilterable-float" => Ok(wgpu::TextureSampleType::Float { filterable: false }),
        "depth" => Ok(wgpu::TextureSampleType::Depth),
        "sint" => Ok(wgpu::TextureSampleType::Sint),
        "uint" => Ok(wgpu::TextureSampleType::Uint),
        _ => Err(format!("unknown texture sample type `{name}`")),
    }
}

webgpu_enum!(storage_accesses, StorageTextureAccess, "storage texture access", storage_access, webgpu_storage_access {
    "write-only" => StorageTextureAccess::WriteOnly,
    "read-only" => StorageTextureAccess::ReadOnly,
    "read-write" => StorageTextureAccess::ReadWrite,
});

/// `GPUPipelineLayoutDescriptor`: the bind group layouts by id, `null`
/// for an empty slot.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PipelineLayoutDesc {
    pub label: Option<String>,
    pub bind_group_layouts: Vec<Option<u32>>,
}

/// `GPUBindGroupDescriptor`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BindGroupDesc {
    pub label: Option<String>,
    pub layout: u32,
    pub entries: Vec<BindGroupEntry>,
}

/// One entry of it.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BindGroupEntry {
    pub binding: u32,
    pub resource: BindingResource,
}

/// What an entry binds, by id: `{ "buffer": id, "offset": .., "size": .. }`,
/// `{ "sampler": id }` or `{ "textureView": id }`.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum BindingResource {
    /// A buffer, from `offset` (0) for `size` bytes (the rest when `null`).
    Buffer {
        buffer: u32,
        #[serde(default)]
        offset: u64,
        size: Option<u64>,
    },
    /// A sampler.
    Sampler { sampler: u32 },
    /// A texture view.
    TextureView {
        #[serde(rename = "textureView")]
        texture_view: u32,
    },
}

/// A `GPUProgrammableStage`: the shader module by id, its entry point
/// (`null`: the module's one) and its constants.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ProgrammableStage {
    pub module: u32,
    pub entry_point: Option<String>,
    #[serde(default)]
    pub constants: HashMap<String, f64>,
}

/// A `GPUVertexState`: the stage and its vertex buffer layouts, `null`
/// for a slot none is bound to.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VertexState {
    pub module: u32,
    pub entry_point: Option<String>,
    #[serde(default)]
    pub constants: HashMap<String, f64>,
    pub buffers: Vec<Option<VertexBufferLayout>>,
}

/// A `GPUVertexBufferLayout` (`stepMode` `"vertex"` when left out).
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VertexBufferLayout {
    pub array_stride: u64,
    pub step_mode: Option<String>,
    pub attributes: Vec<VertexAttribute>,
}

/// A `GPUVertexAttribute`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VertexAttribute {
    pub format: String,
    pub offset: u64,
    pub shader_location: u32,
}

/// A `GPUPrimitiveState`, every field of which WebGPU defaults (`"triangle-list"`,
/// `"ccw"`, `"none"`).
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PrimitiveState {
    pub topology: Option<String>,
    pub strip_index_format: Option<String>,
    pub front_face: Option<String>,
    pub cull_mode: Option<String>,
    #[serde(default)]
    pub unclipped_depth: bool,
}

/// A `GPUStencilFaceState` (`"always"`, `"keep"` × 3 when left out).
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StencilFaceState {
    pub compare: Option<String>,
    pub fail_op: Option<String>,
    pub depth_fail_op: Option<String>,
    pub pass_op: Option<String>,
}

/// A `GPUDepthStencilState`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DepthStencilState {
    pub format: String,
    pub depth_write_enabled: bool,
    pub depth_compare: String,
    #[serde(default)]
    pub stencil_front: StencilFaceState,
    #[serde(default)]
    pub stencil_back: StencilFaceState,
    #[serde(default = "all_bits")]
    pub stencil_read_mask: u32,
    #[serde(default = "all_bits")]
    pub stencil_write_mask: u32,
    #[serde(default)]
    pub depth_bias: i32,
    #[serde(default)]
    pub depth_bias_slope_scale: f32,
    #[serde(default)]
    pub depth_bias_clamp: f32,
}

/// A `GPUMultisampleState` (`count` 1, `mask` all bits).
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MultisampleState {
    #[serde(default = "one")]
    pub count: u32,
    #[serde(default = "all_bits")]
    pub mask: u32,
    #[serde(default)]
    pub alpha_to_coverage_enabled: bool,
}

impl Default for MultisampleState {
    fn default() -> Self {
        Self {
            count: 1,
            mask: u32::MAX,
            alpha_to_coverage_enabled: false,
        }
    }
}

/// A `GPUFragmentState`: the stage and its targets, `null` for one the
/// pipeline writes nothing to.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FragmentState {
    pub module: u32,
    pub entry_point: Option<String>,
    #[serde(default)]
    pub constants: HashMap<String, f64>,
    pub targets: Vec<Option<ColorTargetState>>,
}

/// A `GPUColorTargetState` (`writeMask` all channels).
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ColorTargetState {
    pub format: String,
    pub blend: Option<BlendState>,
    #[serde(default = "all_bits")]
    pub write_mask: u32,
}

/// A `GPUBlendState`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlendState {
    pub color: BlendComponent,
    pub alpha: BlendComponent,
}

/// A `GPUBlendComponent` (`operation` `"add"` when left out).
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BlendComponent {
    pub src_factor: String,
    pub dst_factor: String,
    pub operation: Option<String>,
}

/// A `GPURenderPipelineDescriptor`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RenderPipelineDesc {
    pub label: Option<String>,
    #[serde(default)]
    pub layout: Layout,
    pub vertex: VertexState,
    #[serde(default)]
    pub primitive: PrimitiveState,
    pub depth_stencil: Option<DepthStencilState>,
    #[serde(default)]
    pub multisample: MultisampleState,
    pub fragment: Option<FragmentState>,
}

/// A `GPUComputePipelineDescriptor`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ComputePipelineDesc {
    pub label: Option<String>,
    #[serde(default)]
    pub layout: Layout,
    pub compute: ProgrammableStage,
}

/// A `GPURenderBundleEncoderDescriptor`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RenderBundleEncoderDesc {
    pub label: Option<String>,
    pub color_formats: Vec<Option<String>>,
    pub depth_stencil_format: Option<String>,
    #[serde(default = "one")]
    pub sample_count: u32,
    #[serde(default)]
    pub depth_read_only: bool,
    #[serde(default)]
    pub stencil_read_only: bool,
}

/// A `GPUImageCopyTexture`: the texture by id.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ImageCopyTexture {
    pub texture: u32,
    #[serde(default)]
    pub mip_level: u32,
    #[serde(default)]
    pub origin: Origin,
    pub aspect: Option<String>,
}

/// A `GPUImageDataLayout`: where the rows of a copy start in the data and
/// how far apart they are (`null`: packed).
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DataLayout {
    #[serde(default)]
    pub offset: u64,
    pub bytes_per_row: Option<u32>,
    pub rows_per_image: Option<u32>,
}

/// A `GPUImageCopyBuffer`: the buffer by id, and the data's layout.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ImageCopyBuffer {
    pub buffer: u32,
    #[serde(default)]
    pub offset: u64,
    pub bytes_per_row: Option<u32>,
    pub rows_per_image: Option<u32>,
}

impl ImageCopyBuffer {
    /// Its layout.
    pub fn layout(&self) -> wgpu::TexelCopyBufferLayout {
        wgpu::TexelCopyBufferLayout {
            offset: self.offset,
            bytes_per_row: self.bytes_per_row,
            rows_per_image: self.rows_per_image,
        }
    }
}

/// What `copyImageBitmapToTexture` copies of an image: where the rows start
/// in it and how many (`null`: all of it), and whether they are flipped and
/// premultiplied on the way.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BitmapCopy {
    #[serde(default)]
    pub src_origin: Origin,
    pub copy_size: Option<Extent>,
    #[serde(default)]
    pub flip_y: bool,
    #[serde(default)]
    pub premultiplied_alpha: bool,
}

// --- Limits and features -----------------------------------------------------------------------

/// The device's limits as a `GPUSupportedLimits` object (JSON), the WebGPU
/// ones of them, with `wgpu`'s `maxBindGroupsPlusVertexBuffers`,
/// `maxNonSamplerBindings` and `maxImmediateSize` beside.
pub fn limits_json(limits: wgpu::Limits) -> String {
    json!({
        "maxTextureDimension1D": limits.max_texture_dimension_1d,
        "maxTextureDimension2D": limits.max_texture_dimension_2d,
        "maxTextureDimension3D": limits.max_texture_dimension_3d,
        "maxTextureArrayLayers": limits.max_texture_array_layers,
        "maxBindGroups": limits.max_bind_groups,
        "maxBindingsPerBindGroup": limits.max_bindings_per_bind_group,
        "maxBufferSize": limits.max_buffer_size,
        "maxDynamicUniformBuffersPerPipelineLayout": limits.max_dynamic_uniform_buffers_per_pipeline_layout,
        "maxDynamicStorageBuffersPerPipelineLayout": limits.max_dynamic_storage_buffers_per_pipeline_layout,
        // WebGPU devices default to 16 sampled textures and 16 samplers per
        // shader stage unless higher limits are requested; PixiJS's batch
        // shader generates one WGSL binding and `switch` branch per slot up to
        // `min(maxSampledTexturesPerShaderStage, maxSamplersPerShaderStage)`.
        // Vulkan adapters (including Mesa lavapipe) advertise hundreds of
        // thousands here, which explodes PixiJS's WGSL shader size and OOMs JS.
        "maxSampledTexturesPerShaderStage": limits.max_sampled_textures_per_shader_stage.min(16),
        "maxSamplersPerShaderStage": limits.max_samplers_per_shader_stage.min(16),
        "maxStorageBuffersPerShaderStage": limits.max_storage_buffers_per_shader_stage,
        "maxStorageTexturesPerShaderStage": limits.max_storage_textures_per_shader_stage,
        "maxUniformBuffersPerShaderStage": limits.max_uniform_buffers_per_shader_stage,
        "maxUniformBufferBindingSize": limits.max_uniform_buffer_binding_size,
        "maxStorageBufferBindingSize": limits.max_storage_buffer_binding_size,
        "minUniformBufferOffsetAlignment": limits.min_uniform_buffer_offset_alignment,
        "minStorageBufferOffsetAlignment": limits.min_storage_buffer_offset_alignment,
        "maxVertexBuffers": limits.max_vertex_buffers,
        "maxVertexAttributes": limits.max_vertex_attributes,
        "maxVertexBufferArrayStride": limits.max_vertex_buffer_array_stride,
        "maxInterStageShaderVariables": limits.max_inter_stage_shader_variables,
        "maxColorAttachments": limits.max_color_attachments,
        "maxColorAttachmentBytesPerSample": limits.max_color_attachment_bytes_per_sample,
        "maxComputeWorkgroupStorageSize": limits.max_compute_workgroup_storage_size,
        "maxComputeInvocationsPerWorkgroup": limits.max_compute_invocations_per_workgroup,
        "maxComputeWorkgroupSizeX": limits.max_compute_workgroup_size_x,
        "maxComputeWorkgroupSizeY": limits.max_compute_workgroup_size_y,
        "maxComputeWorkgroupSizeZ": limits.max_compute_workgroup_size_z,
        "maxComputeWorkgroupsPerDimension": limits.max_compute_workgroups_per_dimension,
        "maxBindGroupsPlusVertexBuffers": limits.max_bind_groups_plus_vertex_buffers,
        "maxNonSamplerBindings": limits.max_non_sampler_bindings,
        "maxImmediateSize": limits.max_immediate_size,
    })
    .to_string()
}

/// The device's features WebGPU has names for, as a JSON array of them.
pub fn features_json(features: wgpu::Features) -> String {
    json!(
        FEATURES
            .iter()
            .filter(|(feature, _)| features.contains(*feature))
            .map(|(_, name)| *name)
            .collect::<Vec<_>>()
    )
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The texture format table round-trips WebGPU's names.
    #[test]
    fn texture_format_round_trips() {
        assert_eq!(
            texture_format("bgra8unorm").expect("bgra8unorm"),
            TextureFormat::Bgra8Unorm
        );
        assert_eq!(webgpu_format(TextureFormat::Bgra8Unorm), "bgra8unorm");
        assert_eq!(
            texture_format("rgba8unorm").expect("rgba8unorm"),
            TextureFormat::Rgba8Unorm
        );
        assert_eq!(webgpu_format(TextureFormat::Rgba8Unorm), "rgba8unorm");
        assert_eq!(
            texture_format("depth24plus-stencil8").expect("depth24plus-stencil8"),
            TextureFormat::Depth24PlusStencil8
        );
        assert_eq!(
            webgpu_format(TextureFormat::Depth24PlusStencil8),
            "depth24plus-stencil8"
        );
        let astc = TextureFormat::Astc {
            block: AstcBlock::B4x4,
            channel: AstcChannel::Unorm,
        };
        assert_eq!(texture_format("astc-4x4-unorm").expect("astc"), astc);
        assert_eq!(webgpu_format(astc), "astc-4x4-unorm");
    }

    /// Every ASTC footprint WebGPU names (all fourteen) parses and round-trips,
    /// both linear and sRGB, including the square footprints PixiJS's ASTC
    /// uploader probes.
    #[test]
    fn every_astc_footprint_round_trips() {
        for footprint in [
            "4x4", "5x4", "5x5", "6x5", "6x6", "8x5", "8x6", "8x8", "10x5", "10x6", "10x8",
            "10x10", "12x10", "12x12",
        ] {
            for suffix in ["", "-srgb"] {
                let name = format!("astc-{footprint}-unorm{suffix}");
                let format =
                    texture_format(&name).unwrap_or_else(|error| panic!("{name}: {error}"));
                assert_eq!(webgpu_format(format), name);
            }
        }
        assert!(texture_format("astc-7x7-unorm").is_err());
    }

    /// The vertex format table round-trips WebGPU's names.
    #[test]
    fn vertex_format_round_trips() {
        assert_eq!(
            vertex_format("unorm10-10-10-2").expect("packed"),
            VertexFormat::Unorm10_10_10_2
        );
        assert_eq!(
            webgpu_vertex_format(VertexFormat::Unorm10_10_10_2),
            "unorm10-10-10-2"
        );
        assert_eq!(
            vertex_format("float32x2").expect("float32x2"),
            VertexFormat::Float32x2
        );
        assert_eq!(webgpu_vertex_format(VertexFormat::Float32x2), "float32x2");
    }

    /// The compare, stencil, blend and face tables round-trip their names.
    #[test]
    fn pipeline_enums_round_trip() {
        assert_eq!(
            compare_function("greater-equal").expect("compare"),
            CompareFunction::GreaterEqual
        );
        assert_eq!(
            webgpu_compare_function(CompareFunction::GreaterEqual),
            "greater-equal"
        );
        assert_eq!(
            stencil_operation("increment-wrap").expect("stencil"),
            StencilOperation::IncrementWrap
        );
        assert_eq!(
            webgpu_stencil_operation(StencilOperation::IncrementWrap),
            "increment-wrap"
        );
        assert_eq!(
            blend_factor("one-minus-src-alpha").expect("blend factor"),
            BlendFactor::OneMinusSrcAlpha
        );
        assert_eq!(
            webgpu_blend_factor(BlendFactor::OneMinusSrcAlpha),
            "one-minus-src-alpha"
        );
        assert_eq!(
            blend_operation("reverse-subtract").expect("blend op"),
            BlendOperation::ReverseSubtract
        );
        assert_eq!(
            webgpu_blend_operation(BlendOperation::ReverseSubtract),
            "reverse-subtract"
        );
        assert_eq!(front_face("ccw").expect("front face"), FrontFace::Ccw);
        assert_eq!(webgpu_front_face(FrontFace::Ccw), "ccw");
        assert_eq!(cull_face("back").expect("cull face"), Face::Back);
        assert_eq!(webgpu_cull_face(Face::Back), "back");
        assert_eq!(
            topology("triangle-strip").expect("topology"),
            PrimitiveTopology::TriangleStrip
        );
        assert_eq!(
            webgpu_topology(PrimitiveTopology::TriangleStrip),
            "triangle-strip"
        );
        assert_eq!(
            index_format("uint32").expect("index format"),
            IndexFormat::Uint32
        );
        assert_eq!(webgpu_index_format(IndexFormat::Uint32), "uint32");
        assert_eq!(
            step_mode("instance").expect("step mode"),
            VertexStepMode::Instance
        );
        assert_eq!(webgpu_step_mode(VertexStepMode::Instance), "instance");
    }

    /// The remaining enum tables round-trip their names.
    #[test]
    fn resource_enums_round_trip() {
        assert_eq!(
            view_dimension("2d-array").expect("view dimension"),
            TextureViewDimension::D2Array
        );
        assert_eq!(
            webgpu_view_dimension(TextureViewDimension::D2Array),
            "2d-array"
        );
        assert_eq!(
            aspect("stencil-only").expect("aspect"),
            TextureAspect::StencilOnly
        );
        assert_eq!(webgpu_aspect(TextureAspect::StencilOnly), "stencil-only");
        assert_eq!(dimension("3d").expect("dimension"), TextureDimension::D3);
        assert_eq!(webgpu_dimension(TextureDimension::D3), "3d");
        assert_eq!(filter_mode("linear").expect("filter"), FilterMode::Linear);
        assert_eq!(webgpu_filter_mode(FilterMode::Linear), "linear");
        assert_eq!(
            mipmap_filter("nearest").expect("mipmap filter"),
            MipmapFilterMode::Nearest
        );
        assert_eq!(webgpu_mipmap_filter(MipmapFilterMode::Nearest), "nearest");
        assert_eq!(
            address_mode("mirror-repeat").expect("address mode"),
            AddressMode::MirrorRepeat
        );
        assert_eq!(
            webgpu_address_mode(AddressMode::MirrorRepeat),
            "mirror-repeat"
        );
        assert_eq!(
            sampler_binding_type("comparison").expect("sampler type"),
            SamplerBindingType::Comparison
        );
        assert_eq!(
            webgpu_sampler_binding_type(SamplerBindingType::Comparison),
            "comparison"
        );
        assert_eq!(
            storage_access("read-only").expect("storage access"),
            StorageTextureAccess::ReadOnly
        );
        assert_eq!(
            webgpu_storage_access(StorageTextureAccess::ReadOnly),
            "read-only"
        );
        assert_eq!(store_op("discard").expect("store op"), StoreOp::Discard);
        assert_eq!(webgpu_store_op(StoreOp::Discard), "discard");
        assert_eq!(
            error_filter("out-of-memory").expect("error filter"),
            ErrorFilter::OutOfMemory
        );
        assert_eq!(
            webgpu_error_filter(ErrorFilter::OutOfMemory),
            "out-of-memory"
        );
    }

    /// Binding, sample, load and store helpers read WebGPU's names.
    #[test]
    fn binding_and_load_helpers() {
        assert_eq!(
            buffer_binding_type("read-only-storage").expect("binding type"),
            wgpu::BufferBindingType::Storage { read_only: true }
        );
        assert_eq!(
            sample_type("unfilterable-float").expect("sample type"),
            wgpu::TextureSampleType::Float { filterable: false }
        );
        assert_eq!(load_op("discard").expect("load op"), Load::Discard);
        assert_eq!(load_op_wgpu(Load::Clear, 1.5f32), wgpu::LoadOp::Clear(1.5));
        assert_eq!(load_op_wgpu(Load::Load, 1.5f32), wgpu::LoadOp::Load);
    }

    /// Unknown enum names are refused with a message naming them.
    #[test]
    fn unknown_names_are_refused() {
        for (error, bad) in [
            (texture_format("rgba8").unwrap_err(), "rgba8"),
            (vertex_format("float32x5").unwrap_err(), "float32x5"),
            (
                blend_factor("src-alpha-saturate").unwrap_err(),
                "src-alpha-saturate",
            ),
            (stencil_operation("keep!").unwrap_err(), "keep!"),
            (error_filter("panic").unwrap_err(), "panic"),
        ] {
            assert!(error.starts_with("unknown "), "the message is: {error}");
            assert!(error.contains(bad), "the message is: {error}");
        }
    }

    /// Usage and stage flags accept WebGPU's bits and refuse wgpu-only ones.
    #[test]
    fn flag_bits_are_checked() {
        assert_eq!(
            buffer_usage(0x60).expect("vertex+uniform"),
            BufferUsages::VERTEX | BufferUsages::UNIFORM
        );
        assert_eq!(
            buffer_usage(0x28).expect("vertex+copy-dst"),
            BufferUsages::VERTEX | BufferUsages::COPY_DST
        );
        assert!(buffer_usage(1 << 10).is_err());
        assert_eq!(
            texture_usage(0x14).expect("binding+attachment"),
            TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT
        );
        assert!(texture_usage(1 << 5).is_err());
        assert_eq!(
            shader_stages(7).expect("all stages"),
            ShaderStages::VERTEX | ShaderStages::FRAGMENT | ShaderStages::COMPUTE
        );
        assert!(shader_stages(0).is_err());
        assert_eq!(color_writes(0).expect("no channels"), ColorWrites::empty());
        assert!(color_writes(16).is_err());
    }

    /// Extents take WebGPU's three shapes and drop nothing.
    #[test]
    fn extents_parse() {
        let extent = |json: &str| {
            parse::<Extent>("extent", json)
                .expect("an extent")
                .to_wgpu()
        };
        assert_eq!(
            extent("256").expect("width"),
            wgpu::Extent3d {
                width: 256,
                height: 1,
                depth_or_array_layers: 1
            }
        );
        assert_eq!(
            extent("[2,3]").expect("two"),
            wgpu::Extent3d {
                width: 2,
                height: 3,
                depth_or_array_layers: 1
            }
        );
        assert_eq!(
            extent("[2,3,4]").expect("three"),
            wgpu::Extent3d {
                width: 2,
                height: 3,
                depth_or_array_layers: 4
            }
        );
        assert_eq!(
            extent(r#"{"width":8,"height":4}"#).expect("fields"),
            wgpu::Extent3d {
                width: 8,
                height: 4,
                depth_or_array_layers: 1
            }
        );
        assert_eq!(
            extent(r#"{"width":8,"height":4,"depthOrArrayLayers":6}"#).expect("layers"),
            wgpu::Extent3d {
                width: 8,
                height: 4,
                depth_or_array_layers: 6
            }
        );
        let four = parse::<Extent>("extent", "[1,2,3,4]").expect("four numbers parse");
        assert!(four.to_wgpu().is_err());
    }

    /// Origins default their missing components to zero.
    #[test]
    fn origins_parse() {
        let origin = |json: &str| {
            parse::<Origin>("origin", json)
                .expect("an origin")
                .to_wgpu()
        };
        assert_eq!(
            origin("{}").expect("empty"),
            wgpu::Origin3d { x: 0, y: 0, z: 0 }
        );
        assert_eq!(
            origin("[1,2]").expect("two"),
            wgpu::Origin3d { x: 1, y: 2, z: 0 }
        );
        assert_eq!(
            origin(r#"{"y":5}"#).expect("fields"),
            wgpu::Origin3d { x: 0, y: 5, z: 0 }
        );
        let four = parse::<Origin>("origin", "[1,2,3,4]").expect("four numbers parse");
        assert!(four.to_wgpu().is_err());
    }

    /// Colors default alpha to one and require three or four channels.
    #[test]
    fn colors_parse() {
        let named = parse::<Color>("color", r#"{"r":1,"g":0,"b":0.5}"#).expect("color");
        assert_eq!(named.to_wgpu().expect("color").a, 1.0);
        let list = parse::<Color>("color", "[0.1,0.2,0.3,0.4]")
            .expect("color")
            .to_wgpu()
            .expect("color");
        assert_eq!(
            list,
            wgpu::Color {
                r: 0.1,
                g: 0.2,
                b: 0.3,
                a: 0.4
            }
        );
        let two = parse::<Color>("color", "[1,2]").expect("two numbers parse");
        assert!(two.to_wgpu().is_err());
    }

    /// A pipeline layout is `"auto"`, an id, or `{"pipelineLayoutId": id}`.
    #[test]
    fn layouts_parse() {
        assert_eq!(
            parse::<Layout>("layout", "\"auto\"").expect("auto"),
            Layout(None)
        );
        assert_eq!(parse::<Layout>("layout", "7").expect("id"), Layout(Some(7)));
        assert_eq!(
            parse::<Layout>("layout", r#"{"pipelineLayoutId":3}"#).expect("named"),
            Layout(Some(3))
        );
        assert!(parse::<Layout>("layout", r#"{"id":3}"#).is_err());
        assert!(parse::<Layout>("layout", "\"atuo\"").is_err());
    }

    /// A full render pipeline descriptor takes WebGPU's defaults for what is left out.
    #[test]
    fn render_pipeline_desc_defaults() {
        let json = r#"{
            "layout": "auto",
            "vertex": {
                "module": 1,
                "entryPoint": "vs_main",
                "buffers": [{
                    "arrayStride": 8,
                    "attributes": [{"format":"float32x2","offset":0,"shaderLocation":0}]
                }]
            },
            "primitive": {"topology":"triangle-strip","stripIndexFormat":"uint32"},
            "depthStencil": {
                "format": "depth24plus",
                "depthWriteEnabled": false,
                "depthCompare": "less",
                "stencilFront": {}
            },
            "fragment": {
                "module": 2,
                "entryPoint": "fs_main",
                "targets": [
                    null,
                    {
                        "format": "bgra8unorm",
                        "blend": {
                            "color": {"srcFactor":"src-alpha","dstFactor":"one-minus-src-alpha"},
                            "alpha": {"srcFactor":"one","dstFactor":"one-minus-src-alpha","operation":"add"}
                        }
                    }
                ]
            }
        }"#;
        let desc = parse::<RenderPipelineDesc>("createRenderPipeline", json).expect("a pipeline");
        assert!(desc.primitive.front_face.is_none());
        assert_eq!(desc.multisample.count, 1);
        assert_eq!(desc.multisample.mask, u32::MAX);
        let depth = desc.depth_stencil.expect("a depth stencil");
        assert!(depth.stencil_front.compare.is_none());
        let targets = desc.fragment.expect("a fragment").targets;
        assert_eq!(targets.len(), 2);
        assert!(targets[0].is_none());
        let target = targets[1].as_ref().expect("the second target");
        assert_eq!(target.write_mask, u32::MAX);
        assert_eq!(
            desc.vertex.buffers[0].as_ref().expect("a buffer").step_mode,
            None
        );
    }

    /// Descriptors reject misspelled keys and default what WebGPU leaves out.
    #[test]
    fn descriptors_default_and_reject_unknown_keys() {
        let misspelled = parse::<TextureDesc>(
            "createTexture",
            r#"{"size":[4,4],"format":"rgba8unorm","usage":16,"mipLevelCont":1}"#,
        );
        let error = misspelled.expect_err("an error");
        assert!(error.contains("mipLevelCont"), "the message is: {error}");

        let texture = parse::<TextureDesc>(
            "createTexture",
            r#"{"size":[4,4],"format":"rgba8unorm","usage":16}"#,
        )
        .expect("a texture");
        assert_eq!(texture.mip_level_count, 1);
        assert_eq!(texture.sample_count, 1);
        assert_eq!(texture.dimension, "2d");

        let group = parse::<BindGroupDesc>(
            "createBindGroup",
            r#"{"layout":1,"entries":[
                {"binding":0,"resource":{"buffer":1,"offset":256,"size":null}},
                {"binding":1,"resource":{"sampler":2}}
            ]}"#,
        )
        .expect("a bind group");
        assert!(matches!(
            group.entries[0].resource,
            BindingResource::Buffer {
                buffer: 1,
                offset: 256,
                size: None
            }
        ));
        assert!(matches!(
            group.entries[1].resource,
            BindingResource::Sampler { sampler: 2 }
        ));

        let sampler = parse::<SamplerDesc>("createSampler", r#"{"label":"s"}"#).expect("a sampler");
        assert_eq!(sampler.lod_max_clamp, 32.0);
        assert_eq!(sampler.max_anisotropy, 1);
    }

    /// Limits serialize as JSON with WebGPU's names, and features as a list.
    #[test]
    fn limits_and_features_serialize() {
        let limits: serde_json::Value =
            serde_json::from_str(&limits_json(wgpu::Limits::default())).expect("valid JSON");
        assert!(limits.get("maxTextureDimension2D").is_some());
        assert!(limits.get("minUniformBufferOffsetAlignment").is_some());

        // Vulkan / lavapipe adapters advertise huge per-stage texture/sampler
        // limits; clamp to WebGPU's 16-slot default so PixiJS batch shaders stay
        // bounded, while keeping smaller limits intact.
        let vulkan = wgpu::Limits {
            max_sampled_textures_per_shader_stage: 500_000,
            max_samplers_per_shader_stage: 4_000,
            ..wgpu::Limits::default()
        };
        let clamped: serde_json::Value =
            serde_json::from_str(&limits_json(vulkan)).expect("valid JSON");
        assert_eq!(clamped["maxSampledTexturesPerShaderStage"], 16);
        assert_eq!(clamped["maxSamplersPerShaderStage"], 16);

        let small = wgpu::Limits {
            max_sampled_textures_per_shader_stage: 8,
            max_samplers_per_shader_stage: 8,
            ..wgpu::Limits::default()
        };
        let kept: serde_json::Value =
            serde_json::from_str(&limits_json(small)).expect("valid JSON");
        assert_eq!(kept["maxSampledTexturesPerShaderStage"], 8);
        assert_eq!(kept["maxSamplersPerShaderStage"], 8);

        assert_eq!(features_json(wgpu::Features::empty()), "[]");
        let features: serde_json::Value = serde_json::from_str(&features_json(
            wgpu::Features::TEXTURE_COMPRESSION_ASTC | wgpu::Features::SHADER_F16,
        ))
        .expect("valid JSON");
        let names = features.as_array().expect("a JSON array");
        assert!(names.iter().any(|name| name == "texture-compression-astc"));
        assert!(names.iter().any(|name| name == "shader-f16"));
        assert!(!names.iter().any(|name| name == "texture-compression-bc"));
    }
}
