use graphaxis_core::mesh3d::{render_mesh3d, MeshCameraCfg, MeshMatCfg};
use graphaxis_core::splat2d::{fit_2dgs, render_2dgs, Gaussian2D};
use graphaxis_core::{probe_gpu_devices, render_scene_auto, SceneGraph};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

#[pyfunction]
#[pyo3(signature = (scene_json, width, height, device="auto", gpu_index=None, threads=None))]
fn render_scene<'py>(
    py: Python<'py>,
    scene_json: &str,
    width: u32,
    height: u32,
    device: &str,
    gpu_index: Option<usize>,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let scene: SceneGraph = serde_json::from_str(scene_json)
        .map_err(|e| PyValueError::new_err(format!("Invalid scene JSON: {e}")))?;

    let out = render_scene_auto(&scene, width, height, device, gpu_index, threads)
        .map_err(PyValueError::new_err)?;

    let depth_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            out.depth.as_ptr() as *const u8,
            out.depth.len() * std::mem::size_of::<f32>(),
        )
    };
    let mask_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            out.masks.as_ptr() as *const u8,
            out.masks.len() * std::mem::size_of::<u32>(),
        )
    };

    let d = PyDict::new(py);
    d.set_item("width", out.width)?;
    d.set_item("height", out.height)?;
    d.set_item("rgba", PyBytes::new(py, &out.rgba))?;
    d.set_item("depth", PyBytes::new(py, depth_bytes))?;
    d.set_item("normals", PyBytes::new(py, &out.normals))?;
    d.set_item("masks", PyBytes::new(py, mask_bytes))?;
    d.set_item("backend_used", out.backend_used)?;
    d.set_item("render_ms", out.render_ms)?;
    d.set_item("warnings", out.warnings)?;
    d.set_item("node_pixel_counts", out.node_pixel_counts)?;
    Ok(d)
}

#[pyfunction]
fn probe_hardware<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let gpus = PyList::empty(py);
    for info in probe_gpu_devices() {
        let g = PyDict::new(py);
        g.set_item("index", info.index)?;
        g.set_item("name", info.name)?;
        g.set_item("backend", info.backend)?;
        g.set_item("device_type", info.device_type)?;
        gpus.append(g)?;
    }
    let d = PyDict::new(py);
    d.set_item("native_available", true)?;
    d.set_item("cpu_cores", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))?;
    d.set_item("gpus", gpus)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (gaussians_json, width, height, bg_rgb=(0.0, 0.0, 0.0), transparent_bg=false))]
fn render_2dgs_native<'py>(
    py: Python<'py>,
    gaussians_json: &str,
    width: u32,
    height: u32,
    bg_rgb: (f32, f32, f32),
    transparent_bg: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let gaussians: Vec<Gaussian2D> = serde_json::from_str(gaussians_json)
        .map_err(|e| PyValueError::new_err(format!("Invalid gaussians JSON: {e}")))?;
    let (rgba, render_ms) = render_2dgs(
        &gaussians,
        width,
        height,
        [bg_rgb.0, bg_rgb.1, bg_rgb.2],
        transparent_bg,
    )
    .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("width", width)?;
    d.set_item("height", height)?;
    d.set_item("rgba", PyBytes::new(py, &rgba))?;
    d.set_item("render_ms", render_ms)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (rgba, width, height, n_gaussians=1024, steps=80, seed=42))]
fn fit_2dgs_native<'py>(
    py: Python<'py>,
    rgba: &[u8],
    width: u32,
    height: u32,
    n_gaussians: usize,
    steps: u32,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let res = fit_2dgs(rgba, width, height, n_gaussians, steps, seed)
        .map_err(PyValueError::new_err)?;
    let gaussians_json = serde_json::to_string(&res.gaussians)
        .map_err(|e| PyValueError::new_err(format!("Failed serializing gaussians: {e}")))?;
    let d = PyDict::new(py);
    d.set_item("gaussians_json", gaussians_json)?;
    d.set_item("rgba", PyBytes::new(py, &res.rgba))?;
    d.set_item("background", vec![res.background[0], res.background[1], res.background[2]])?;
    d.set_item("psnr", res.psnr)?;
    d.set_item("fit_ms", res.fit_ms)?;
    d.set_item("steps_run", res.steps_run)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (mesh_bytes, format, width, height, cam_json="{}", mat_json="{}", tex_rgba=None, tex_w=0, tex_h=0, hdri_rgba=None, hdri_w=0, hdri_h=0))]
fn render_mesh3d_native<'py>(
    py: Python<'py>,
    mesh_bytes: &[u8],
    format: &str,
    width: u32,
    height: u32,
    cam_json: &str,
    mat_json: &str,
    tex_rgba: Option<&[u8]>,
    tex_w: u32,
    tex_h: u32,
    hdri_rgba: Option<&[u8]>,
    hdri_w: u32,
    hdri_h: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let cam: MeshCameraCfg = serde_json::from_str(cam_json)
        .map_err(|e| PyValueError::new_err(format!("Invalid mesh camera JSON: {e}")))?;
    let mat: MeshMatCfg = serde_json::from_str(mat_json)
        .map_err(|e| PyValueError::new_err(format!("Invalid mesh material JSON: {e}")))?;
    let tex = tex_rgba.map(|b| (b, tex_w, tex_h));
    let hdri = hdri_rgba.map(|b| (b, hdri_w, hdri_h));
    let out = render_mesh3d(mesh_bytes, format, width, height, &cam, &mat, tex, hdri)
        .map_err(PyValueError::new_err)?;
    let depth_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            out.depth.as_ptr() as *const u8,
            out.depth.len() * std::mem::size_of::<f32>(),
        )
    };
    let mask_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            out.masks.as_ptr() as *const u8,
            out.masks.len() * std::mem::size_of::<u32>(),
        )
    };
    let d = PyDict::new(py);
    d.set_item("width", out.width)?;
    d.set_item("height", out.height)?;
    d.set_item("rgba", PyBytes::new(py, &out.rgba))?;
    d.set_item("depth", PyBytes::new(py, depth_bytes))?;
    d.set_item("normals", PyBytes::new(py, &out.normals))?;
    d.set_item("masks", PyBytes::new(py, mask_bytes))?;
    d.set_item("triangle_count", out.triangle_count)?;
    d.set_item("bvh_nodes", out.bvh_nodes)?;
    d.set_item("render_ms", out.render_ms)?;
    Ok(d)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(render_scene, m)?)?;
    m.add_function(wrap_pyfunction!(probe_hardware, m)?)?;
    m.add_function(wrap_pyfunction!(render_2dgs_native, m)?)?;
    m.add_function(wrap_pyfunction!(fit_2dgs_native, m)?)?;
    m.add_function(wrap_pyfunction!(render_mesh3d_native, m)?)?;
    Ok(())
}
