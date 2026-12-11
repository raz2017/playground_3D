#version 460

// Vertex stage: fetch scene data through GPU buffer addresses, then transform each vertex.
// Outputs are interpolated for the fragment shader, except the flat material index.

// shaderc compiles this GLSL source to SPIR-V when the Rust renderer builds
// the pipeline. These extensions allow GPU addresses, 64-bit integers, and
// scalar data layout; the device must enable the corresponding Vulkan features.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// Push constants are a small block of values supplied when recording a draw.
// The layout and field order must match FrameConstants in renderer/scene_gpu.rs
// and the fragment shader. Addresses point to GPU buffers, not CPU memory.
layout(push_constant, scalar) uniform FrameConstants
{
    uint64_t vertexBufferAddress;
    uint64_t materialBufferAddress;
    uint64_t renderItemBufferAddress;
    uint64_t lightsBufferAddress;
    vec3 camPosition;
	uint numDirLights;
	uint numPointLights;
	uint numSpotLights;
} frameConsts;

// One vertex in the uploaded Rust Vertex array. UV is a 2D texture coordinate;
// the normal is a direction used to calculate how light strikes the surface.
struct Vertex
{
    vec3 position;
    vec3 color;
    vec3 normal;
    vec2 uv;
};

// A buffer reference lets the shader interpret a device address as an array.
// `readonly` means this shader only reads it. Scalar layout must match Rust.
layout(buffer_reference, scalar) readonly buffer VertexPtr
{
    Vertex vertices[];
};

// One record per drawn instance: model-to-world and model-to-clip transforms,
// plus the material used by its primitive. wvp = projection * view * world.
struct RenderItem
{
    mat4x4 wvp;
    mat4x4 worldMatrix;
    uint materialIndex;
};

layout(buffer_reference, scalar) readonly buffer RenderItemPtr
{
    RenderItem renderItems[];
};

// Locations connect these outputs to matching fragment-shader inputs. Rasterization
// interpolates position, color, normal, and UV across each triangle. `flat` keeps
// the integer material index constant instead of interpolating it.
layout (location = 0) out vec3 outFragW;
layout (location = 1) out vec3 outColor;
layout (location = 2) out vec3 outNormal;
layout (location = 3) out vec2 outUV;
layout (location = 4) out flat uint outMaterialIndex;

// Fetch the indexed vertex and instance record, then produce clip-space position and world-space shading inputs.
void main()
{
    // For an indexed draw, gl_VertexIndex identifies the vertex after applying
    // the index buffer and vertex offset. This renderer pulls vertices itself
    // from a buffer address instead of declaring Vulkan vertex input attributes.
    VertexPtr vBuffer = VertexPtr(frameConsts.vertexBufferAddress);
    Vertex v = vBuffer.vertices[gl_VertexIndex];

    // The indirect draw's firstInstance selects the matching render-item record;
    // gl_InstanceIndex includes that first-instance value.
    RenderItemPtr riBuffer = RenderItemPtr(frameConsts.renderItemBufferAddress);
    RenderItem ri = riBuffer.renderItems[gl_InstanceIndex];
    outMaterialIndex = ri.materialIndex;

    // Vulkan uses gl_Position in clip space for clipping and rasterization.
    // The fragment shader instead needs the surface position in world space.
    gl_Position = ri.wvp * vec4(v.position, 1.0);
    outFragW = (ri.worldMatrix * vec4(v.position, 1.0)).xyz;
    outColor = v.color;
    // Inverse transpose keeps normals perpendicular to the surface when its
    // world transform includes non-uniform scale. Normalize after interpolation.
    outNormal = mat3x3(transpose(inverse(ri.worldMatrix))) * v.normal;
    outUV = v.uv;
}
