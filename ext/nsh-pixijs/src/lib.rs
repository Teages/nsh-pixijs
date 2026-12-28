//! The Rust of `nsh-pixijs`: the count itself, which `src/index.tsx` draws,
//! the GPU surface a PixiJS scene draws into (`surface`), the `wgpu` bridge
//! a PixiJS renderer draws through (`gpu`), its image decoder
//! (`image_decode`) and its Canvas 2D for text (`canvas2d`).
//!
//! It lives in `ext/nsh-pixijs/src/lib.rs`, where `nsh init --template
//! mixed` puts an app's Rust; the `[lib] path` in `Cargo.toml` names it, since
//! a standalone nshm keeps one package at its root.
//!
//! TSX imports what `#[native_module]` registers from `nsh-pixijs/native`,
//! the specifier below. Its TypeScript declarations are generated from these
//! types, doc comments included, into an app's `.nsh/types`.

mod canvas2d;
mod gpu;
mod image_decode;
mod surface;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod test_support;

use nsh_core::prelude::*;
use nsh_gpu::GpuRegistry;

pub use canvas2d::{NativeCanvas2D, NativeCanvasPattern};
pub use gpu::WgpuDevice;
pub use image_decode::NativeImageBitmap;
pub use surface::{PixiGpuRenderer, PixiSurface};

/// What the crate exports to TSX, imported from `nsh-pixijs/native`.
#[native_module("nsh-pixijs/native")]
fn native(registry: &mut Registry) {
    registry.class::<Counter>();
    registry.class::<PixiSurface>();
    registry.class::<WgpuDevice>();
    registry.class::<NativeImageBitmap>();
    registry.class::<NativeCanvas2D>();
    registry.class::<NativeCanvasPattern>();
    registry.gpu_renderer("nsh-pixijs/surface", PixiGpuRenderer::new);
}

/// A count kept in Rust.
#[class]
pub struct Counter {
    count: u32,
}

#[class]
impl Counter {
    /// A counter at 0.
    pub fn new() -> Self {
        Counter { count: 0 }
    }

    /// Adds one; the new count.
    pub fn increment(&mut self) -> u32 {
        self.count += 1;
        self.count
    }

    /// The count.
    #[getter]
    pub fn count(&self) -> u32 {
        self.count
    }
}

impl Default for Counter {
    fn default() -> Self {
        Counter::new()
    }
}

#[cfg(test)]
mod tests {
    use super::{Counter, registry};

    #[test]
    fn counts_up_from_zero() {
        let mut counter = Counter::new();
        assert_eq!(counter.count(), 0);
        assert_eq!(counter.increment(), 1);
        assert_eq!(counter.count(), 1);
    }

    #[test]
    fn the_set_registers_the_counter_the_surface_and_its_renderer() {
        let registry = registry();
        assert!(
            registry
                .registered_gpu_renderer("nsh-pixijs/surface")
                .is_some()
        );
        assert!(
            registry
                .registered_gpu_renderer("nsh-pixijs/other")
                .is_none()
        );
    }

    #[test]
    fn the_set_registers_the_bridge_and_the_image_decoder() {
        let registry = registry();
        let names: Vec<&str> = registry.class_specs().iter().map(|c| c.name).collect();
        for class in [
            "Counter",
            "PixiSurface",
            "WgpuDevice",
            "NativeImageBitmap",
            "NativeCanvas2D",
        ] {
            assert!(names.contains(&class), "{class} is registered: {names:?}");
        }
    }
}
