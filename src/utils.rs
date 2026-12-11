//! File utilities used by the application.
use crate::renderer::Result;

/// Read editable shader sources for live pipeline reload.
pub fn read_shader_sources() -> Result<(String, String)> {
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders");
    Ok((
        std::fs::read_to_string(base.join("shader.vert"))?,
        std::fs::read_to_string(base.join("shader.frag"))?,
    ))
}
