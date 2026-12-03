//! Application entry point. The event loop is in `application`.
//!
//! Reading guide to the external crates (libraries) in Cargo.toml:
//! SDL3 creates the window and reports input; gltf reads the scene file; glam
//! supplies the 3D math. ash exposes Vulkan calls, vk-mem manages their memory,
//! shaderc compiles GLSL into SPIR-V, and bytemuck views suitable Rust data as
//! bytes for GPU upload. Follow application -> nodeworld -> renderer/scene_gpu
//! and renderer to see how the pieces connect. A crate is Rust's library unit;
//! names such as `ash::vk` identify items provided by that crate.
mod application;
mod camera;
mod diagnostics;
mod nodeworld;
mod renderer;
mod resources;
mod utils;

/// Start the application and report errors with a nonzero process exit status.
fn main() {
    if let Err(error) = application::run() {
        eprintln!("Error: {error}");
        std::process::exit(1);
    }
}
