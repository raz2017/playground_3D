use crate::nodeworld::Node;
use bytemuck::{Pod, Zeroable};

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

pub struct Primitive {
    pub first_index: u32,
    pub index_count: u32,
    pub vertex_offset: i32,
    pub material: u32,
}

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
