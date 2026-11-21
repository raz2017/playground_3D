use crate::renderer::Result;

pub fn read_shader_sources() -> Result<(String, String)> {
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders");
    Ok((
        std::fs::read_to_string(base.join("shader.vert"))?,
        std::fs::read_to_string(base.join("shader.frag"))?,
    ))
}
