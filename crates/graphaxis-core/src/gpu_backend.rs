//! Headless WebGPU / Vulkan compute backend via `wgpu`.

use crate::ir::SceneGraph;
use crate::layout::ResolvedNode;
use crate::lighting::{resolve_background, resolve_lights};
use crate::postfx;
use crate::RenderOutput;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;
use wgpu::util::DeviceExt;

struct CachedResolutionBuffers {
    rgba_buf: wgpu::Buffer,
    depth_buf: wgpu::Buffer,
    normals_buf: wgpu::Buffer,
    masks_buf: wgpu::Buffer,
    rb_rgba: wgpu::Buffer,
    rb_depth: wgpu::Buffer,
    rb_normals: wgpu::Buffer,
    rb_masks: wgpu::Buffer,
}

struct CachedGpuContext {
    info: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    res_buffers: HashMap<(u32, u32), CachedResolutionBuffers>,
}

static GPU_CACHE: OnceLock<Mutex<HashMap<Option<usize>, CachedGpuContext>>> = OnceLock::new();

fn build_gpu_context(gpu_index: Option<usize>) -> Result<CachedGpuContext, String> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
        ..Default::default()
    });
    let adapters = instance.enumerate_adapters(
        wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
    );
    if adapters.is_empty() {
        return Err("No Vulkan/Metal/DX12 GPU adapter available".to_string());
    }

    let adapter = if let Some(idx) = gpu_index {
        adapters
            .into_iter()
            .nth(idx)
            .ok_or_else(|| format!("GPU index {idx} out of range"))?
    } else {
        adapters
            .into_iter()
            .min_by_key(|a| match a.get_info().device_type {
                wgpu::DeviceType::DiscreteGpu => 0,
                wgpu::DeviceType::IntegratedGpu => 1,
                wgpu::DeviceType::VirtualGpu => 2,
                wgpu::DeviceType::Other => 3,
                wgpu::DeviceType::Cpu => 4,
            })
            .ok_or_else(|| "No GPU adapter found".to_string())?
    };

    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu && gpu_index.is_none() {
        return Err(format!(
            "Only software adapter '{}' found; preferring rust-cpu",
            info.name
        ));
    }

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("graphaxis-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
        },
        None,
    ))
    .map_err(|e| format!("Failed to request GPU device: {e}"))?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("graphaxis-wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/render.wgsl").into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("graphaxis-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
            bgl_storage(5, false),
            bgl_storage(6, false),
            bgl_storage(7, false),
        ],
    });

    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("graphaxis-pl"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("graphaxis-pipeline"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    Ok(CachedGpuContext {
        info,
        device,
        queue,
        bgl,
        pipeline,
        res_buffers: HashMap::new(),
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAdapterInfo {
    pub index: usize,
    pub name: String,
    pub backend: String,
    pub device_type: String,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuParams {
    width: u32,
    height: u32,
    node_count: u32,
    light_count: u32,
    aspect: f32,
    ambient: f32,
    vignette: f32,
    grain: f32,
    bloom: f32,
    seed: f32,
    bg_r: f32,
    bg_g: f32,
    bg_b: f32,
    exposure: f32,
    tonemap_id: f32,
    _pad2: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuNode {
    inv0: [f32; 4],
    inv1: [f32; 4],
    meta: [f32; 4],
    fill: [f32; 4],
    fill2: [f32; 4],
    mat: [f32; 4],
    mat2: [f32; 4],
    csg: [f32; 4],
    dom: [f32; 4],
    p0: [f32; 4],
    p1: [f32; 4],
    tex: [f32; 4], // tex_id, bump, tex_scale, blend_mode
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuLight {
    pos_dir: [f32; 4],
    col_int: [f32; 4],
    extra: [f32; 4],
}

fn kind_to_id(kind: &str) -> u32 {
    match kind {
        "bg_grad" => 0,
        "sdf_circle" => 1,
        "sdf_box" => 2,
        "sdf_rbox" => 3,
        "sdf_capsule" => 4,
        "sdf_ellipse" => 5,
        "sdf_star" => 6,
        "sdf_polygon" => 7,
        "bezier" => 8,
        "gaussian2d" => 9,
        "fbm_ridge" => 10,
        "noise_field" => 11,
        "text" => 12,
        "sdf_ring" => 13,
        "sdf_arc" => 14,
        "diffusion_curve" => 15,
        _ => 12,
    }
}

pub fn probe_gpu_devices() -> Vec<GpuAdapterInfo> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12 | wgpu::Backends::GL,
        ..Default::default()
    });
    instance
        .enumerate_adapters(wgpu::Backends::all())
        .into_iter()
        .enumerate()
        .map(|(index, adapter)| {
            let info = adapter.get_info();
            GpuAdapterInfo {
                index,
                name: info.name,
                backend: format!("{:?}", info.backend),
                device_type: format!("{:?}", info.device_type),
            }
        })
        .collect()
}

pub fn render_gpu(
    scene: &SceneGraph,
    nodes: &[ResolvedNode],
    width: u32,
    height: u32,
    gpu_index: Option<usize>,
) -> Result<RenderOutput, String> {
    let start = Instant::now();
    let cache = GPU_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if !guard.contains_key(&gpu_index) {
        let ctx = build_gpu_context(gpu_index)?;
        guard.insert(gpu_index, ctx);
    }
    let ctx = guard.get_mut(&gpu_index).ok_or_else(|| "GPU context missing".to_string())?;
    let total_px = (width as usize) * (height as usize);
    let out_bytes = (total_px * 4) as u64;
    let max_binding = ctx.device.limits().max_storage_buffer_binding_size as u64;
    if out_bytes > max_binding {
        return Err(format!(
            "Output buffer size {out_bytes} bytes exceeds GPU limit {max_binding} bytes"
        ));
    }

    let info = ctx.info.clone();
    let device = &ctx.device;
    let queue = &ctx.queue;
    let bgl = &ctx.bgl;
    let pipeline = &ctx.pipeline;

    let bg = resolve_background(scene);
    let lights = resolve_lights(scene);

    let mask_to_pos: HashMap<u32, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.mask_id, i))
        .collect();

    let mut poly_verts: Vec<[f32; 2]> = Vec::new();
    let mut gpu_nodes: Vec<GpuNode> = Vec::with_capacity(nodes.len().max(1));
    for n in nodes {
        let poly_offset = poly_verts.len() as f32;
        let poly_count = n.poly_verts.len() as f32;
        for v in &n.poly_verts {
            poly_verts.push(*v);
        }
        let target_pos_plus1 = if n.csg_target_mask > 0 {
            mask_to_pos.get(&n.csg_target_mask).map(|&pi| (pi + 1) as f32).unwrap_or(0.0)
        } else {
            0.0
        };
        gpu_nodes.push(GpuNode {
            inv0: [n.inv_world.m00, n.inv_world.m01, n.inv_world.tx, n.scale_est],
            inv1: [n.inv_world.m10, n.inv_world.m11, n.inv_world.ty, n.z],
            meta: [
                kind_to_id(&n.kind) as f32,
                n.mask_id as f32,
                if n.visible { 1.0 } else { 0.0 },
                n.softness,
            ],
            fill: n.fill,
            fill2: [n.fill2[0], n.fill2[1], n.fill2[2], if n.has_fill2 { 1.0 } else { 0.0 }],
            mat: [n.material.roughness, n.material.metallic, n.material.elevation, n.material.emissive],
            mat2: [n.material.opacity, n.material.bevel, n.grad_angle_rad, if n.mirror_x { 1.0 } else { 0.0 }],
            csg: [n.csg_op as f32, n.csg_k, target_pos_plus1, n.repeat_x],
            dom: [n.repeat_y, poly_offset, poly_count, 0.0],
            p0: [n.p[0], n.p[1], n.p[2], n.p[3]],
            p1: [n.p[4], n.p[5], n.p[6], n.p[7]],
            tex: [n.tex_id as f32, n.material.bump, n.material.tex_scale.max(0.5), n.blend_mode as f32],
        });
    }
    if gpu_nodes.is_empty() {
        gpu_nodes.push(GpuNode::zeroed());
    }
    if poly_verts.is_empty() {
        poly_verts.push([0.0, 0.0]);
    }

    let gpu_lights: Vec<GpuLight> = lights
        .iter()
        .map(|l| GpuLight {
            pos_dir: [l.pos[0], l.pos[1], l.pos[2], if l.directional { 1.0 } else { 0.0 }],
            col_int: [l.color[0], l.color[1], l.color[2], l.intensity],
            extra: [l.radius, 0.0, 0.0, 0.0],
        })
        .collect();

    let params = GpuParams {
        width,
        height,
        node_count: nodes.len() as u32,
        light_count: gpu_lights.len() as u32,
        aspect: width as f32 / height as f32,
        ambient: scene.meta.ambient.clamp(0.0, 1.5),
        vignette: scene.meta.vignette,
        grain: scene.meta.grain,
        bloom: scene.meta.bloom.clamp(0.0, 2.0),
        seed: scene.meta.seed as f32,
        bg_r: bg[0],
        bg_g: bg[1],
        bg_b: bg[2],
        exposure: scene.meta.exposure.clamp(0.05, 8.0),
        tonemap_id: match scene.meta.tonemap.trim().to_ascii_lowercase().as_str() {
            "aces" => 1.0,
            "reinhard" => 2.0,
            _ => 0.0,
        },
        _pad2: 0.0,
    };

    // Keep cache bounded to at most 4 resolution buckets to prevent unbounded VRAM growth
    if ctx.res_buffers.len() >= 4 && !ctx.res_buffers.contains_key(&(width, height)) {
        ctx.res_buffers.clear();
    }
    let bufs = ctx.res_buffers.entry((width, height)).or_insert_with(|| {
        let make_out = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let make_readback = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: out_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        };
        CachedResolutionBuffers {
            rgba_buf: make_out("out_rgba"),
            depth_buf: make_out("out_depth"),
            normals_buf: make_out("out_normals"),
            masks_buf: make_out("out_masks"),
            rb_rgba: make_readback("rb_rgba"),
            rb_depth: make_readback("rb_depth"),
            rb_normals: make_readback("rb_normals"),
            rb_masks: make_readback("rb_masks"),
        }
    });

    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let nodes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("nodes"),
        contents: bytemuck::cast_slice(&gpu_nodes),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let lights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lights"),
        contents: bytemuck::cast_slice(&gpu_lights),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let poly_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("poly_verts"),
        contents: bytemuck::cast_slice(&poly_verts),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let bg_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("graphaxis-bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: nodes_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: lights_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: poly_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: bufs.rgba_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: bufs.depth_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: bufs.normals_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: bufs.masks_buf.as_entire_binding() },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("graphaxis-encoder"),
    });
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("graphaxis-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(pipeline);
        cpass.set_bind_group(0, &bg_group, &[]);
        cpass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
    }
    encoder.copy_buffer_to_buffer(&bufs.rgba_buf, 0, &bufs.rb_rgba, 0, out_bytes);
    encoder.copy_buffer_to_buffer(&bufs.depth_buf, 0, &bufs.rb_depth, 0, out_bytes);
    encoder.copy_buffer_to_buffer(&bufs.normals_buf, 0, &bufs.rb_normals, 0, out_bytes);
    encoder.copy_buffer_to_buffer(&bufs.masks_buf, 0, &bufs.rb_masks, 0, out_bytes);
    queue.submit(Some(encoder.finish()));

    let read_u32_buf = |buf: &wgpu::Buffer| -> Result<Vec<u32>, String> {
        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("GPU readback channel error: {e}"))?
            .map_err(|e| format!("GPU map_async error: {e}"))?;
        let data = slice.get_mapped_range();
        let vec: Vec<u32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        buf.unmap();
        Ok(vec)
    };

    let raw_rgba = read_u32_buf(&bufs.rb_rgba)?;
    let raw_depth = read_u32_buf(&bufs.rb_depth)?;
    let raw_normals = read_u32_buf(&bufs.rb_normals)?;
    let masks = read_u32_buf(&bufs.rb_masks)?;

    let mut rgba = Vec::with_capacity(total_px * 4);
    for px in raw_rgba {
        rgba.push((px & 0xFF) as u8);
        rgba.push(((px >> 8) & 0xFF) as u8);
        rgba.push(((px >> 16) & 0xFF) as u8);
        rgba.push(((px >> 24) & 0xFF) as u8);
    }

    let depth: Vec<f32> = raw_depth.into_iter().map(f32::from_bits).collect();

    if postfx::needs_cinema_postfx(&scene.meta) && (scene.meta.dof > 0.001 || scene.meta.bloom > 0.01) {
        let mut hdr_rgb: Vec<[f32; 3]> = Vec::with_capacity(total_px);
        for i in 0..total_px {
            let bi = i * 4;
            hdr_rgb.push([
                rgba[bi] as f32 / 255.0,
                rgba[bi + 1] as f32 / 255.0,
                rgba[bi + 2] as f32 / 255.0,
            ]);
        }
        let mut post_meta = scene.meta.clone();
        // Exposure and tonemap already applied in shader when bloom/dof are absent
        post_meta.exposure = 1.0;
        post_meta.tonemap = "none".to_string();
        postfx::apply_cinema_postfx(&mut hdr_rgb, &depth, width as usize, height as usize, &post_meta);
        for (i, px) in hdr_rgb.iter().enumerate() {
            let bi = i * 4;
            rgba[bi] = (px[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgba[bi + 1] = (px[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgba[bi + 2] = (px[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }

    let mut normals = Vec::with_capacity(total_px * 3);
    for px in raw_normals {
        normals.push((px & 0xFF) as u8);
        normals.push(((px >> 8) & 0xFF) as u8);
        normals.push(((px >> 16) & 0xFF) as u8);
    }

    let mut node_pixel_counts = vec![0u32; scene.nodes.len()];
    for &m in &masks {
        if m > 0 && (m as usize) <= node_pixel_counts.len() {
            node_pixel_counts[(m - 1) as usize] += 1;
        }
    }

    let render_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(RenderOutput {
        width,
        height,
        rgba,
        depth,
        normals,
        masks,
        backend_used: format!("rust-wgpu ({:?}: {})", info.backend, info.name),
        render_ms,
        warnings: Vec::new(),
        node_pixel_counts,
    })
}

#[inline]
fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
