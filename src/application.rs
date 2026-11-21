
use crate::renderer::{Renderer, Result, validation_errors};
use sdl3::{
    event::{Event, WindowEvent},
    keyboard::{Keycode, Scancode},
    video::FullscreenType,
};
use std::time::{Duration, Instant};

use crate::{diagnostics, resources::Scene};

pub fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--help") {
        println!(
            "Vulkan glTF viewer\n\nEscape / close window: quit\nF12: toggle FPS diagnostics\nMouse: look around\nWASD: move / strafe\nSpace: jump while walking\nGrave (`): toggle walk / fly\nF: toggle flashlight\nF2: reload shaders from src/shaders\nF7: orbit mode\nF11: toggle fullscreen\nTab: release / capture mouse\n--orbit: orbit the origin (W / S zoom, Up / Down pitch)\n--model PATH: load a .gltf or .glb scene (default: bundled demo)\n--frames N: exit after N submitted frames\n--smoke-test: render 120 frames, resize, minimize, restore, toggle fullscreen, then exit\n--no-validation: disable Vulkan validation"
        );
        return Ok(());
    }
    let smoke = args.iter().any(|arg| arg == "--smoke-test");
    let mut limit = smoke.then_some(120_u64);
    let mut validation = cfg!(debug_assertions) || smoke;
    let mut model = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("assets/scene-demo/modular-demo.gltf");
    let mut orbit = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model = args
                    .get(i)
                    .ok_or("--model requires a .gltf or .glb path")?
                    .into();
            }
            "--frames" => {
                i += 1;
                let count = args
                    .get(i)
                    .ok_or("--frames requires a positive integer")?
                    .parse::<u64>()?;
                if count == 0 {
                    return Err("--frames must be greater than zero".into());
                }
                limit = Some(count);
            }
            "--no-validation" => validation = false,
            "--orbit" => orbit = true,
            "--smoke-test" => (),
            arg => return Err(format!("Unknown argument: {arg}; use --help").into()),
        }
        i += 1;
    }
    Application::initialize(&model, validation, orbit)?.run(smoke, limit)
}

struct Application {
    renderer: Renderer,
    window: sdl3::video::Window,
    sdl: sdl3::Sdl,
    camera: crate::camera::Camera,
}

impl Application {
    fn load_data(model: &std::path::Path, orbit: bool) -> Result<(Scene, crate::camera::Camera)> {
        let scene = Scene::load_gltf(model)?;
        let mut camera = scene.initial_camera()?;
        if orbit {
            camera.orbit();
        }
        Ok((scene, camera))
    }

    fn initialize(model: &std::path::Path, validation: bool, orbit: bool) -> Result<Self> {
        let (scene, camera) = Self::load_data(model, orbit)?;
        let sdl = sdl3::init()?;
        let video = sdl.video()?;
        let window = video
            .window("Modern Vulkan — Rust", 1920, 1080)
            .vulkan()
            .resizable()
            .high_pixel_density()
            .position_centered()
            .build()?;
        let mouse = sdl.mouse();
        let capture_mouse = true;
        mouse.set_relative_mouse_mode(&window, capture_mouse);
        if !mouse.relative_mouse_mode(&window) {
            return Err(format!("Cannot enable relative mouse mode: {}", sdl3::get_error()).into());
        }
        let renderer = Renderer::new(&window, validation, scene)?;
        Ok(Self {
            renderer,
            window,
            sdl,
            camera,
        })
    }

    fn run(self, smoke: bool, limit: Option<u64>) -> Result<()> {
        let Self {
            sdl,
            mut window,
            mut camera,
            mut renderer,
        } = self;
        let mouse = sdl.mouse();
        let mut capture_mouse = true;
        let mut events = sdl.event_pump()?;
        let started = Instant::now();
        let mut ticks = 0;
        let mut minimized = false;
        let mut diagnostics = diagnostics::Diagnostics::new();
        let mut previous_time = Instant::now();
        let mut smoothed_mouse = glam::Vec2::ZERO;
        'running: loop {
            let mut mouse_delta = glam::Vec2::ZERO;
            for event in events.poll_iter() {
                match event {
                    Event::Quit { .. }
                    | Event::KeyDown {
                        keycode: Some(Keycode::Escape),
                        ..
                    } => break 'running,
                    Event::KeyDown {
                        keycode: Some(Keycode::F12),
                        repeat: false,
                        ..
                    } => diagnostics.toggle(),
                    Event::MouseMotion { xrel, yrel, .. }
                        if capture_mouse && window.has_input_focus() && !minimized =>
                    {
                        mouse_delta += glam::Vec2::new(xrel, yrel);
                    }
                    Event::KeyDown {
                        scancode: Some(Scancode::Space),
                        repeat: false,
                        ..
                    } if window.has_input_focus() && !minimized => camera.jump(),
                    Event::KeyUp {
                        scancode: Some(Scancode::Grave),
                        ..
                    } => {
                        camera.set_flying(!camera.fly);
                        println!(
                            "Camera movement: {}",
                            if camera.fly { "fly" } else { "walk" }
                        );
                    }
                    Event::KeyUp {
                        scancode: Some(Scancode::F2),
                        ..
                    } => match renderer.reload_shaders() {
                        Ok(()) => println!("Shaders reloaded"),
                        Err(error) => {
                            eprintln!("Shader reload failed; keeping previous pipeline: {error}")
                        }
                    },
                    Event::KeyUp {
                        scancode: Some(Scancode::F),
                        ..
                    } => renderer.toggle_flashlight(),
                    Event::KeyUp {
                        scancode: Some(Scancode::F7),
                        ..
                    } => camera.orbit(),
                    Event::KeyUp {
                        scancode: Some(Scancode::F11),
                        ..
                    } => {
                        window.set_fullscreen(window.fullscreen_state() == FullscreenType::Off)?;
                        renderer.request_resize();
                    }
                    Event::KeyUp {
                        scancode: Some(Scancode::Tab),
                        ..
                    } => {
                        capture_mouse = !capture_mouse;
                        mouse.set_relative_mouse_mode(&window, capture_mouse);
                    }
                    Event::Window { win_event, .. } => match win_event {
                        WindowEvent::FocusLost => mouse.set_relative_mouse_mode(&window, false),
                        WindowEvent::FocusGained => {
                            mouse.set_relative_mouse_mode(&window, capture_mouse)
                        }
                        WindowEvent::Minimized => minimized = true,
                        WindowEvent::Restored | WindowEvent::Maximized => {
                            minimized = false;
                            renderer.request_resize();
                        }
                        WindowEvent::Resized(..) | WindowEvent::PixelSizeChanged(..) => {
                            renderer.request_resize()
                        }
                        _ => (),
                    },
                    _ => (),
                }
            }
            if smoke {
                match ticks {
                    5 | 45 | 75 => diagnostics.toggle(),
                    10 => camera.jump(),
                    12 => renderer.reload_shaders()?,
                    13 | 14 => renderer.toggle_flashlight(),
                    20 => {
                        window.set_size(900, 600)?;
                        renderer.request_resize();
                    }
                    40 => {
                        window.set_size(1920, 1080)?;
                        renderer.request_resize();
                    }
                    60 => {
                        window.minimize();
                        minimized = true;
                        println!("Smoke test: minimize");
                    }
                    70 => {
                        window.restore();
                        minimized = false;
                        renderer.request_resize();
                        println!("Smoke test: restore");
                    }
                    80 => {
                        window.set_fullscreen(true)?;
                        renderer.request_resize();
                        println!("Smoke test: fullscreen");
                    }
                    90 => {
                        window.set_fullscreen(false)?;
                        renderer.request_resize();
                        println!("Smoke test: windowed");
                    }
                    95 => {
                        mouse.set_relative_mouse_mode(&window, false);
                        mouse.set_relative_mouse_mode(&window, true);
                        camera.set_flying(true);
                    }
                    105 => camera.set_flying(false),
                    _ => (),
                }
                if started.elapsed() > Duration::from_secs(30) {
                    return Err("Smoke test timed out".into());
                }
            }
            ticks += 1;
            let now = Instant::now();
            let delta = now.duration_since(previous_time).as_secs_f32().min(0.1);
            previous_time = now;
            if window.has_input_focus() && !minimized && capture_mouse {
                let alpha = 1.0 - (-delta / 0.030).exp();
                smoothed_mouse += (mouse_delta - smoothed_mouse) * alpha;
                camera.mouse_look(smoothed_mouse.x, smoothed_mouse.y);
            } else {
                smoothed_mouse = glam::Vec2::ZERO;
            }
            if window.has_input_focus() && !minimized {
                camera.update(&events.keyboard_state(), delta);
            }
            if smoke {
                camera.mouse_look(-0.5, if ticks < 100 { -0.2 } else { 0.2 });
                camera.move_axes(0.25, 0.5, 0.0, delta);
            }
            let (width, height) = window.size_in_pixels();
            if minimized || width == 0 || height == 0 {
                diagnostics.reset();
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
            let previous_frames = renderer.submitted_frames();
            renderer.render(width, height, diagnostics.label(), &camera)?;
            if renderer.submitted_frames() > previous_frames {
                diagnostics.record_frame(Instant::now());
            }
            if limit.is_some_and(|count| renderer.submitted_frames() >= count) {
                break;
            }
        }
        if smoke
            && (ticks <= 105
                || renderer.submitted_frames() < 120
                || renderer.swapchain_creations() < 6)
        {
            return Err(
                "Smoke test exited before completing rendering and window lifecycle checks".into(),
            );
        }
        println!(
            "Rendered {} frames; {} swapchain creations",
            renderer.submitted_frames(),
            renderer.swapchain_creations()
        );
        Self::shutdown(renderer)
    }

    fn shutdown(renderer: Renderer) -> Result<()> {
        drop(renderer);
        let errors = validation_errors();
        if errors != 0 {
            return Err(format!("Vulkan validation reported {errors} error(s)").into());
        }
        println!("Clean shutdown; validation errors: {errors}");
        Ok(())
    }
}
