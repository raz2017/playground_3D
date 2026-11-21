//! Application entry point. The event loop is in `application`.
mod application;
mod camera;
mod diagnostics;
mod nodeworld;
mod renderer;
mod resources;
mod utils;

fn main() {
    if let Err(error) = application::run() {
        eprintln!("Error: {error}");
        std::process::exit(1);
    }
}
