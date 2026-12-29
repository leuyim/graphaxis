use graphaxis_core::embed::{binary_quantize, embed_text, embed_texts_batch, search_cosine_topk};
use graphaxis_core::mesh3d::{render_mesh3d, MeshCameraCfg, MeshMatCfg};
use graphaxis_core::splat2d::{fit_2dgs, render_2dgs, Gaussian2D};
use graphaxis_core::vision::{point_segment_fullres, refine_dark_panels_fullres, rgb_guided_filter};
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

#[pyfunction]
#[pyo3(signature = (rgb, alpha_f32, width, height, radius=3, eps=1.5e-4))]
fn guided_filter_native<'py>(
    py: Python<'py>,
    rgb: &[u8],
    alpha_f32: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    eps: f32,
) -> PyResult<Bound<'py, PyBytes>> {
    let n = width * height;
    if alpha_f32.len() != n * 4 {
        return Err(PyValueError::new_err("alpha_f32 byte length must equal width*height*4"));
    }
    let mut p = Vec::with_capacity(n);
    for chunk in alpha_f32.chunks_exact(4) {
        p.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    let out = rgb_guided_filter(rgb, &p, width, height, radius, eps)
        .map_err(PyValueError::new_err)?;
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * std::mem::size_of::<f32>())
    };
    Ok(PyBytes::new(py, bytes))
}

#[pyfunction]
#[pyo3(signature = (rgb, width, height, pos_pts, neg_pts, threshold=0.28, edge_weight=1.4))]
fn point_segment_native<'py>(
    py: Python<'py>,
    rgb: &[u8],
    width: usize,
    height: usize,
    pos_pts: Vec<(f32, f32)>,
    neg_pts: Vec<(f32, f32)>,
    threshold: f32,
    edge_weight: f32,
) -> PyResult<Bound<'py, PyDict>> {
    let (mask, alpha) = point_segment_fullres(rgb, width, height, &pos_pts, &neg_pts, threshold, edge_weight)
        .map_err(PyValueError::new_err)?;
    let alpha_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(alpha.as_ptr() as *const u8, alpha.len() * std::mem::size_of::<f32>())
    };
    let d = PyDict::new(py);
    d.set_item("mask", PyBytes::new(py, &mask))?;
    d.set_item("alpha", PyBytes::new(py, alpha_bytes))?;
    Ok(d)
}

#[pyfunction]
fn refine_dark_panels_native<'py>(
    py: Python<'py>,
    rgb: &[u8],
    core_mask: &[u8],
    roi_mask: &[u8],
    exclude_mask: &[u8],
    width: usize,
    height: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let alpha = refine_dark_panels_fullres(rgb, core_mask, roi_mask, exclude_mask, width, height)
        .map_err(PyValueError::new_err)?;
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(alpha.as_ptr() as *const u8, alpha.len() * std::mem::size_of::<f32>())
    };
    Ok(PyBytes::new(py, bytes))
}

#[pyfunction]
#[pyo3(signature = (text, dim=64))]
fn embed_text_native(text: &str, dim: usize) -> Vec<f32> {
    embed_text(text, dim)
}

#[pyfunction]
#[pyo3(signature = (texts, dim=64))]
fn embed_texts_batch_native<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    dim: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let mat = embed_texts_batch(&texts, dim);
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(mat.as_ptr() as *const u8, mat.len() * std::mem::size_of::<f32>())
    };
    Ok(PyBytes::new(py, bytes))
}

#[pyfunction]
fn binary_quantize_native<'py>(
    py: Python<'py>,
    matrix_f32: &[u8],
    dim: usize,
) -> PyResult<(Bound<'py, PyBytes>, usize)> {
    if matrix_f32.len() % 4 != 0 {
        return Err(PyValueError::new_err("matrix_f32 byte length must be a multiple of 4"));
    }
    let floats: Vec<f32> = matrix_f32
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let (packed, wpv) = binary_quantize(&floats, dim).map_err(PyValueError::new_err)?;
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(packed.as_ptr() as *const u8, packed.len() * std::mem::size_of::<u64>())
    };
    Ok((PyBytes::new(py, bytes), wpv))
}

#[pyfunction]
#[pyo3(signature = (query, matrix_f32, dim, top_k=10, min_score=-1.0, use_bq_prefilter=true, prefilter_factor=8))]
fn search_vectors_native(
    query: Vec<f32>,
    matrix_f32: &[u8],
    dim: usize,
    top_k: usize,
    min_score: f32,
    use_bq_prefilter: bool,
    prefilter_factor: usize,
) -> PyResult<Vec<(usize, f32)>> {
    if matrix_f32.len() % 4 != 0 {
        return Err(PyValueError::new_err("matrix_f32 byte length must be a multiple of 4"));
    }
    let mat: Vec<f32> = matrix_f32
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    search_cosine_topk(&query, &mat, dim, top_k, min_score, use_bq_prefilter, prefilter_factor)
        .map_err(PyValueError::new_err)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(render_scene, m)?)?;
    m.add_function(wrap_pyfunction!(probe_hardware, m)?)?;
    m.add_function(wrap_pyfunction!(render_2dgs_native, m)?)?;
    m.add_function(wrap_pyfunction!(fit_2dgs_native, m)?)?;
    m.add_function(wrap_pyfunction!(render_mesh3d_native, m)?)?;
    m.add_function(wrap_pyfunction!(guided_filter_native, m)?)?;
    m.add_function(wrap_pyfunction!(point_segment_native, m)?)?;
    m.add_function(wrap_pyfunction!(refine_dark_panels_native, m)?)?;
    m.add_function(wrap_pyfunction!(embed_text_native, m)?)?;
    m.add_function(wrap_pyfunction!(embed_texts_batch_native, m)?)?;
    m.add_function(wrap_pyfunction!(binary_quantize_native, m)?)?;
    m.add_function(wrap_pyfunction!(search_vectors_native, m)?)?;
    Ok(())
}
