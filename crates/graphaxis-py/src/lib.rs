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

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(render_scene, m)?)?;
    m.add_function(wrap_pyfunction!(probe_hardware, m)?)?;
    Ok(())
}
