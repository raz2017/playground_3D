//! Application entry point; the event loop is in `application`.
mod application;
mod camera;
mod debug_trace;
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
