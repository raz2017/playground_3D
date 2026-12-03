//! CPU scene resources and scalar-layout GPU records.
//! The `gltf` importer fills these ordinary Rust values; `scene_gpu` uploads
//! them. `bytemuck` checks that types marked Pod can safely be viewed as bytes,
//! but it cannot check that Rust fields agree with the GLSL shader declarations.
use crate::nodeworld::Node;
use bytemuck::{Pod, Zeroable};

// These three structs are copied directly into GPU buffers. repr(C) fixes field
// order/layout; GLSL's `scalar` layout must agree with their sizes and offsets.
// Pod means plain data with no padding or references; Zeroable permits all-zero
// initialization. Copy makes assignment copy the value rather than move ownership.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Material {
    pub base_color: [f32; 4],
    pub roughness: f32,
    pub texture: u32,
    pub roughness_texture: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct RenderItem {
    pub wvp: [f32; 16],
    pub world: [f32; 16],
    pub material: u32,
}

/// One indexed triangle batch. Offsets refer to the scene's shared geometry arrays.
pub struct Primitive {
    pub first_index: u32,
    pub index_count: u32,
    pub vertex_offset: i32,
    pub material: u32,
}

/// An image plus sampling rules. Multiple textures can reuse one image.
#[derive(Clone)]
pub struct Texture {
    pub image: usize,
    pub mag: ash::vk::Filter,
    pub min: ash::vk::Filter,
    pub wrap_u: ash::vk::SamplerAddressMode,
    pub wrap_v: ash::vk::SamplerAddressMode,
}

#[derive(Clone)]
pub struct Image {
    pub srgb: bool,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Light {
    pub kind: u32,
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub direction: [f32; 3],
    pub intensity: f32,
    pub intensity_factor: f32,
    pub range: f32,
    pub inner: f32,
    pub outer: f32,
}

/// CPU-owned data, independent of Vulkan allocations. GPU upload borrows these
/// arrays as bytes; meshes and nodes retain indices into the shared collections.
pub struct Scene {
    pub lights: Vec<Light>,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub materials: Vec<Material>,
    pub images: Vec<Image>,
    pub textures: Vec<Texture>,
    pub meshes: Vec<Vec<Primitive>>,
    pub nodes: Vec<Node>,
    pub roots: Vec<usize>,
}
