pub mod color;
pub mod coords;
pub mod cpu_backend;
pub mod embed;
pub mod gpu_backend;
pub mod ir;
pub mod layout;
pub mod lighting;
pub mod mesh3d;
pub mod postfx;
pub mod primitives;
pub mod radiance;
pub mod raymarch3d;
pub mod splat2d;
pub mod vision;

pub use gpu_backend::{probe_gpu_devices, GpuAdapterInfo};
pub use ir::SceneGraph;
pub use layout::ResolvedNode;

#[derive(Debug, Clone)]
pub struct RenderOutput {
    pub width: u32,
    pub height: u32,
    /// H * W * 4 bytes (sRGB RGBA u8)
    pub rgba: Vec<u8>,
    /// H * W f32 (0.0 background .. 1.0 nearest)
    pub depth: Vec<f32>,
    /// H * W * 3 bytes ([-1,1] mapped to [0,255])
    pub normals: Vec<u8>,
    /// H * W u32 (1-based node index; 0 = background)
    pub masks: Vec<u32>,
    pub backend_used: String,
    pub render_ms: f64,
    pub warnings: Vec<String>,
    pub node_pixel_counts: Vec<u32>,
}

pub fn render_scene_auto(
    scene: &SceneGraph,
    width: u32,
    height: u32,
    device: &str,
    gpu_index: Option<usize>,
    threads: Option<usize>,
) -> Result<RenderOutput, String> {
    if raymarch3d::should_use_raymarch3d(scene) {
        return raymarch3d::render_3d(scene, width, height);
    }
    let resolved = layout::resolve_scene(scene, width, height)?;
    let mut warnings = resolved.warnings;

    match device {
        "cpu" => {
            let mut out = cpu_backend::render_cpu(&resolved.scene, &resolved.nodes, width, height, threads)?;
            out.warnings.splice(0..0, warnings);
            Ok(out)
        }
        "gpu" => {
            let mut out = gpu_backend::render_gpu(&resolved.scene, &resolved.nodes, width, height, gpu_index)?;
            out.warnings.splice(0..0, warnings);
            Ok(out)
        }
        "auto" | "npu" => {
            if device == "npu" {
                warnings.push(
                    "NPU does not execute branching SDF/Bezier shaders; routing render to GPU/CPU.".to_string(),
                );
            }
            match gpu_backend::render_gpu(&resolved.scene, &resolved.nodes, width, height, gpu_index) {
                Ok(mut out) => {
                    out.warnings.splice(0..0, warnings);
                    Ok(out)
                }
                Err(gpu_err) => {
                    warnings.push(format!("GPU backend unavailable ({gpu_err}); fell back to rust-cpu."));
                    let mut out = cpu_backend::render_cpu(&resolved.scene, &resolved.nodes, width, height, threads)?;
                    out.warnings.splice(0..0, warnings);
                    Ok(out)
                }
            }
        }
        other => Err(format!("Unsupported device '{other}'. Expected one of: auto, gpu, cpu, npu.")),
    }
}
