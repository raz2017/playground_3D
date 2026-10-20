# Vulkan glTF Viewer

A Rust application for exploring glTF scenes with Vulkan. It renders textured geometry with punctual lights, material roughness, specular highlights, and tone mapping. Navigate with a first-person camera or orbit around the scene.

![The viewer rendering the bundled scene](docs/screenshot.png)

## Getting started

On Windows, install the Rust MSVC toolchain, Visual Studio C++ build tools and Windows SDK, CMake, and the Vulkan SDK. A Vulkan 1.3-capable GPU and driver with the required rendering features are needed. The first build may take a while because Cargo builds SDL3 from source.

```powershell
cargo run
cargo run -- --model assets/demo.gltf
cargo run -- --help
```

The first command opens the bundled scene. Use `--model path/to/scene.gltf` or a `.glb` file to load another scene; keep external glTF buffers and textures at their referenced paths. The viewer uses the scene's first camera when available. Pass `--orbit` to orbit the origin instead.

## Controls

- **WASD / mouse:** move and look; **Space:** jump while walking.
- **Grave (backtick):** switch between walking and flying; **F7:** orbit mode. In orbit mode, **W/S** zoom and **Up/Down** change pitch.
- **F:** flashlight; **F2:** reload shaders; **F11:** fullscreen; **F12:** FPS counter.
- **Tab:** release or capture the mouse; **Escape:** quit.

## Development

Run `cargo test` to check camera behavior, scene import, and renderer data layouts. `cargo run -- --smoke-test` opens a window and exercises rendering, camera movement, resizing, and fullscreen transitions. Debug builds enable Vulkan validation by default; pass `--no-validation` to disable it.

The scene loader and camera live in `src/nodeworld.rs` and `src/camera.rs`; Vulkan rendering is in `src/renderer.rs` and `src/renderer/`, with GLSL shaders in `src/shaders/`.
