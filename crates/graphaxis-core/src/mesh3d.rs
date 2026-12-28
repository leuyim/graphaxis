//! Pure-Rust Wavefront `.obj` & glTF 2.0 `.glb` importer + flat AABB BVH PBR mesh raytracer.
//!
//! Zero external C dependencies, zero VRAM, Rayon parallel, Cook-Torrance GGX shading,
//! albedo UV textures, panoramic equirectangular HDRI IBL, soft BVH shadows, floor reflections,
//! and ACES Filmic tonemapping.

use crate::ir::SceneMeta;
use crate::postfx;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::Value;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

pub const MAX_MESH_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_TRIANGLES: usize = 100_000;
pub const MAX_MESH_DIM: u32 = 2048;
const MAX_BVH_DEPTH: usize = 48;
const MAX_BVH_CACHE_ENTRIES: usize = 8;

struct CachedBvh {
    tris: Vec<Tri>,
    indices: Vec<u32>,
    bvh_nodes: Vec<BvhNode>,
    glb_color: Option<[f32; 3]>,
    glb_metallic: Option<f32>,
    glb_roughness: Option<f32>,
}

static BVH_CACHE: OnceLock<Mutex<Vec<(u64, Arc<CachedBvh>)>>> = OnceLock::new();

#[inline]
fn fnv1a_hash_mesh(bytes: &[u8], fmt: &str, auto_center: bool, rot_y_deg: f32) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mix = |hash: &mut u64, data: &[u8]| {
        for &b in data {
            *hash ^= b as u64;
            *hash = hash.wrapping_mul(0x100000001b3);
        }
    };
    mix(&mut h, fmt.as_bytes());
    mix(&mut h, &[auto_center as u8]);
    mix(&mut h, &rot_y_deg.to_bits().to_le_bytes());
    mix(&mut h, &(bytes.len() as u64).to_le_bytes());
    mix(&mut h, bytes);
    h
}

fn get_or_build_bvh(
    mesh_bytes: &[u8],
    format: &str,
    auto_center: bool,
    rot_y_deg: f32,
) -> Result<(Arc<CachedBvh>, bool), String> {
    let fmt = format.trim().to_ascii_lowercase();
    let key = fnv1a_hash_mesh(mesh_bytes, &fmt, auto_center, rot_y_deg);
    let cache = BVH_CACHE.get_or_init(|| Mutex::new(Vec::with_capacity(MAX_BVH_CACHE_ENTRIES)));
    {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            let entry = guard.remove(pos);
            let hit = Arc::clone(&entry.1);
            guard.push(entry);
            return Ok((hit, true));
        }
    }

    let mut parsed = match fmt.as_str() {
        "obj" => parse_obj(mesh_bytes)?,
        "glb" | "gltf" => parse_glb(mesh_bytes)?,
        other => return Err(format!("Unsupported mesh format '{other}'. Expected 'obj' or 'glb'.")),
    };
    transform_mesh(&mut parsed.tris, auto_center, rot_y_deg);
    let tri_count = parsed.tris.len();
    let mut indices: Vec<u32> = (0..tri_count as u32).collect();
    let mut bvh_nodes: Vec<BvhNode> = Vec::with_capacity(tri_count * 2);
    build_bvh_recursive(&parsed.tris, &mut indices, &mut bvh_nodes, 0, tri_count, 0);

    let built = Arc::new(CachedBvh {
        tris: parsed.tris,
        indices,
        bvh_nodes,
        glb_color: parsed.glb_color,
        glb_metallic: parsed.glb_metallic,
        glb_roughness: parsed.glb_roughness,
    });
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if !guard.iter().any(|(k, _)| *k == key) {
        if guard.len() >= MAX_BVH_CACHE_ENTRIES {
            guard.remove(0);
        }
        guard.push((key, Arc::clone(&built)));
    }
    Ok((built, false))
}

#[derive(Clone, Copy, Debug)]
struct V3 {
    x: f32,
    y: f32,
    z: f32,
}

impl V3 {
    #[inline]
    fn new(x: f32, y: f32, z: f32) -> Self { Self { x, y, z } }
    #[inline]
    fn zero() -> Self { Self::new(0.0, 0.0, 0.0) }
    #[inline]
    fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y, self.z + o.z) }
    #[inline]
    fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y, self.z - o.z) }
    #[inline]
    fn mul(self, s: f32) -> Self { Self::new(self.x * s, self.y * s, self.z * s) }
    #[inline]
    fn dot(self, o: Self) -> f32 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline]
    fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline]
    fn len(self) -> f32 { self.dot(self).sqrt() }
    #[inline]
    fn norm(self) -> Self {
        let l = self.len();
        if l > 1e-6 && l.is_finite() {
            Self::new(self.x / l, self.y / l, self.z / l)
        } else {
            Self::new(0.0, 1.0, 0.0)
        }
    }
    #[inline]
    fn reflect(self, n: Self) -> Self { self.sub(n.mul(2.0 * self.dot(n))) }
    #[inline]
    fn get(self, axis: usize) -> f32 {
        match axis {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }
    #[inline]
    fn to_arr(self) -> [f32; 3] { [self.x, self.y, self.z] }
}

#[derive(Clone, Copy)]
struct Tri {
    p0: V3,
    p1: V3,
    p2: V3,
    n0: V3,
    n1: V3,
    n2: V3,
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv2: [f32; 2],
    centroid: V3,
    bmin: [f32; 3],
    bmax: [f32; 3],
}

#[derive(Clone, Copy)]
struct BvhNode {
    bmin: [f32; 3],
    bmax: [f32; 3],
    left_or_first: u32,
    right: u32,
    count: u32, // 0 = internal (left = left_or_first, right = right); >0 = leaf
}

#[derive(Debug, Clone, Deserialize)]
pub struct MeshCameraCfg {
    #[serde(default = "default_cam_pos")]
    pub pos: [f32; 3],
    #[serde(default = "default_cam_look")]
    pub look_at: [f32; 3],
    #[serde(default = "default_fov")]
    pub fov_deg: f32,
    #[serde(default)]
    pub rot_y_deg: f32,
    #[serde(default = "default_true")]
    pub auto_center: bool,
}

fn default_cam_pos() -> [f32; 3] { [0.0, 1.05, 2.55] }
fn default_cam_look() -> [f32; 3] { [0.0, 0.55, 0.0] }
fn default_fov() -> f32 { 38.0 }
fn default_true() -> bool { true }

impl Default for MeshCameraCfg {
    fn default() -> Self {
        Self {
            pos: default_cam_pos(),
            look_at: default_cam_look(),
            fov_deg: default_fov(),
            rot_y_deg: 0.0,
            auto_center: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct MeshMatCfg {
    #[serde(default = "default_base_color")]
    pub base_color: [f32; 3],
    #[serde(default = "default_metallic")]
    pub metallic: f32,
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    #[serde(default = "default_true")]
    pub floor: bool,
    #[serde(default = "default_floor_pat")]
    pub floor_pattern: String,
    #[serde(default = "default_sky")]
    pub sky: String,
    #[serde(default = "default_exposure")]
    pub exposure: f32,
    #[serde(default = "default_bloom")]
    pub bloom: f32,
    #[serde(default = "default_vignette")]
    pub vignette: f32,
    #[serde(default)]
    pub shadow_samples: Option<u8>,
    #[serde(default = "default_true")]
    pub reflections: bool,
    #[serde(default = "default_mesh_quality")]
    pub quality: String,
    #[serde(default)]
    pub sss: f32,
    #[serde(default)]
    pub surface_detail: f32,
}

fn default_base_color() -> [f32; 3] { [0.92, 0.78, 0.42] }
fn default_metallic() -> f32 { 0.75 }
fn default_roughness() -> f32 { 0.24 }
fn default_floor_pat() -> String { "grid".to_string() }
fn default_sky() -> String { "studio".to_string() }
fn default_exposure() -> f32 { 1.05 }
fn default_bloom() -> f32 { 0.15 }
fn default_vignette() -> f32 { 0.16 }
fn default_mesh_quality() -> String { "balanced".to_string() }

impl Default for MeshMatCfg {
    fn default() -> Self {
        Self {
            base_color: default_base_color(),
            metallic: default_metallic(),
            roughness: default_roughness(),
            floor: true,
            floor_pattern: default_floor_pat(),
            sky: default_sky(),
            exposure: default_exposure(),
            bloom: default_bloom(),
            vignette: default_vignette(),
            shadow_samples: None,
            reflections: true,
            quality: default_mesh_quality(),
            sss: 0.0,
            surface_detail: 0.0,
        }
    }
}

pub struct MeshRenderOutput {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub depth: Vec<f32>,
    pub normals: Vec<u8>,
    pub masks: Vec<u32>,
    pub triangle_count: usize,
    pub bvh_nodes: usize,
    pub render_ms: f64,
}

struct ParsedMesh {
    tris: Vec<Tri>,
    glb_color: Option<[f32; 3]>,
    glb_metallic: Option<f32>,
    glb_roughness: Option<f32>,
}

fn resolve_obj_index(raw: isize, len: usize) -> Option<usize> {
    if raw > 0 {
        let idx = raw as usize - 1;
        if idx < len { Some(idx) } else { None }
    } else if raw < 0 {
        let offset = (-raw) as usize;
        if offset <= len { Some(len - offset) } else { None }
    } else {
        None
    }
}

fn make_tri(
    p0: V3, p1: V3, p2: V3,
    n0: V3, n1: V3, n2: V3,
    uv0: [f32; 2], uv1: [f32; 2], uv2: [f32; 2],
) -> Tri {
    let centroid = V3::new(
        (p0.x + p1.x + p2.x) / 3.0,
        (p0.y + p1.y + p2.y) / 3.0,
        (p0.z + p1.z + p2.z) / 3.0,
    );
    let bmin = [
        p0.x.min(p1.x).min(p2.x),
        p0.y.min(p1.y).min(p2.y),
        p0.z.min(p1.z).min(p2.z),
    ];
    let bmax = [
        p0.x.max(p1.x).max(p2.x),
        p0.y.max(p1.y).max(p2.y),
        p0.z.max(p1.z).max(p2.z),
    ];
    Tri { p0, p1, p2, n0, n1, n2, uv0, uv1, uv2, centroid, bmin, bmax }
}

fn parse_obj(bytes: &[u8]) -> Result<ParsedMesh, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "OBJ file is not valid UTF-8.".to_string())?;
    let mut pos: Vec<V3> = Vec::new();
    let mut nrms: Vec<V3> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut faces: Vec<Vec<(usize, Option<usize>, Option<usize>)>> = Vec::new();

    for line in text.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let mut it = s.split_whitespace();
        let head = match it.next() {
            Some(h) => h,
            None => continue,
        };
        match head {
            "v" => {
                let x: f32 = it.next().and_then(|v| v.parse().ok()).ok_or("Invalid OBJ vertex x.")?;
                let y: f32 = it.next().and_then(|v| v.parse().ok()).ok_or("Invalid OBJ vertex y.")?;
                let z: f32 = it.next().and_then(|v| v.parse().ok()).ok_or("Invalid OBJ vertex z.")?;
                if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                    return Err("Non-finite vertex in OBJ.".to_string());
                }
                pos.push(V3::new(x, y, z));
            }
            "vn" => {
                let x: f32 = it.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                let y: f32 = it.next().and_then(|v| v.parse().ok()).unwrap_or(1.0);
                let z: f32 = it.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                nrms.push(V3::new(x, y, z).norm());
            }
            "vt" => {
                let u: f32 = it.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                let v: f32 = it.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                uvs.push([if u.is_finite() { u } else { 0.0 }, if v.is_finite() { v } else { 0.0 }]);
            }
            "f" => {
                let mut fverts = Vec::new();
                for tok in it {
                    let mut parts = tok.split('/');
                    let vi_raw: isize = parts.next().and_then(|v| v.parse().ok()).ok_or("Invalid OBJ face index.")?;
                    let vi = resolve_obj_index(vi_raw, pos.len()).ok_or("OBJ vertex index out of bounds.")?;
                    let ti = parts
                        .next()
                        .filter(|s| !s.is_empty())
                        .and_then(|v| v.parse::<isize>().ok())
                        .and_then(|r| resolve_obj_index(r, uvs.len()));
                    let ni = parts
                        .next()
                        .filter(|s| !s.is_empty())
                        .and_then(|v| v.parse::<isize>().ok())
                        .and_then(|r| resolve_obj_index(r, nrms.len()));
                    fverts.push((vi, ti, ni));
                }
                if fverts.len() >= 3 {
                    faces.push(fverts);
                }
            }
            _ => {}
        }
    }

    // Build smooth fallback normals if missing
    let mut smooth = vec![V3::zero(); pos.len()];
    let mut tri_count = 0usize;
    for f in &faces {
        tri_count = tri_count.saturating_add(f.len().saturating_sub(2));
        if tri_count > MAX_TRIANGLES {
            return Err(format!("OBJ exceeds MAX_TRIANGLES ({MAX_TRIANGLES})."));
        }
        let a = pos[f[0].0];
        for k in 1..(f.len() - 1) {
            let b = pos[f[k].0];
            let c = pos[f[k + 1].0];
            let fnrm = b.sub(a).cross(c.sub(a));
            smooth[f[0].0] = smooth[f[0].0].add(fnrm);
            smooth[f[k].0] = smooth[f[k].0].add(fnrm);
            smooth[f[k + 1].0] = smooth[f[k + 1].0].add(fnrm);
        }
    }
    for s in &mut smooth {
        *s = s.norm();
    }

    let mut tris = Vec::with_capacity(tri_count);
    for f in faces {
        for k in 1..(f.len() - 1) {
            let (i0, t0, n0i) = f[0];
            let (i1, t1, n1i) = f[k];
            let (i2, t2, n2i) = f[k + 1];
            let p0 = pos[i0];
            let p1 = pos[i1];
            let p2 = pos[i2];
            let n0 = n0i.map(|j| nrms[j]).unwrap_or(smooth[i0]);
            let n1 = n1i.map(|j| nrms[j]).unwrap_or(smooth[i1]);
            let n2 = n2i.map(|j| nrms[j]).unwrap_or(smooth[i2]);
            let uv0 = t0.map(|j| uvs[j]).unwrap_or([0.0, 0.0]);
            let uv1 = t1.map(|j| uvs[j]).unwrap_or([0.0, 0.0]);
            let uv2 = t2.map(|j| uvs[j]).unwrap_or([0.0, 0.0]);
            tris.push(make_tri(p0, p1, p2, n0, n1, n2, uv0, uv1, uv2));
        }
    }
    if tris.is_empty() {
        return Err("OBJ contains no triangles.".to_string());
    }
    Ok(ParsedMesh { tris, glb_color: None, glb_metallic: None, glb_roughness: None })
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let s = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let s = bytes.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn read_f32_le(bytes: &[u8], off: usize) -> Option<f32> {
    let bits = read_u32_le(bytes, off)?;
    let v = f32::from_bits(bits);
    if v.is_finite() { Some(v) } else { None }
}

fn read_accessor_span(
    root: &Value,
    bin: &[u8],
    acc_idx: usize,
) -> Result<(usize, usize, usize, u32), String> {
    let acc = root
        .get("accessors")
        .and_then(|a| a.get(acc_idx))
        .ok_or("GLB accessor index out of bounds.")?;
    let bv_idx = acc
        .get("bufferView")
        .and_then(|v| v.as_u64())
        .ok_or("GLB accessor missing bufferView.")? as usize;
    let bv = root
        .get("bufferViews")
        .and_then(|a| a.get(bv_idx))
        .ok_or("GLB bufferView index out of bounds.")?;
    let bv_off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let bv_len = bv.get("byteLength").and_then(|v| v.as_u64()).ok_or("GLB bufferView missing byteLength.")? as usize;
    let acc_off = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let count = acc.get("count").and_then(|v| v.as_u64()).ok_or("GLB accessor missing count.")? as usize;
    let comp = acc.get("componentType").and_then(|v| v.as_u64()).ok_or("GLB accessor missing componentType.")? as u32;
    let stride = bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let start = bv_off.checked_add(acc_off).ok_or("GLB byteOffset overflow.")?;
    if bv_off.checked_add(bv_len).map_or(true, |end| end > bin.len()) {
        return Err("GLB bufferView exceeds BIN chunk length.".to_string());
    }
    Ok((start, count, stride, comp))
}

fn parse_glb(bytes: &[u8]) -> Result<ParsedMesh, String> {
    if bytes.len() < 20 {
        return Err("GLB file too short.".to_string());
    }
    let magic = read_u32_le(bytes, 0).ok_or("GLB header truncated.")?;
    let version = read_u32_le(bytes, 4).ok_or("GLB header truncated.")?;
    let total_len = read_u32_le(bytes, 8).ok_or("GLB header truncated.")? as usize;
    if magic != 0x4654_6C67 || version != 2 {
        return Err("Invalid GLB magic or glTF version (expected glTF 2.0).".to_string());
    }
    if total_len > bytes.len() {
        return Err("GLB header total length exceeds file size.".to_string());
    }

    let mut off = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: &[u8] = &[];
    while off + 8 <= total_len {
        let clen = read_u32_le(bytes, off).ok_or("GLB chunk header truncated.")? as usize;
        let ctype = read_u32_le(bytes, off + 4).ok_or("GLB chunk header truncated.")?;
        let cstart = off + 8;
        let cend = cstart.checked_add(clen).ok_or("GLB chunk overflow.")?;
        if cend > total_len {
            return Err("GLB chunk exceeds total length.".to_string());
        }
        if ctype == 0x4E4F_534A {
            json_slice = Some(&bytes[cstart..cend]);
        } else if ctype == 0x004E_4942 {
            bin_slice = &bytes[cstart..cend];
        }
        off = cend;
    }

    let jbytes = json_slice.ok_or("GLB missing JSON chunk.")?;
    let root: Value = serde_json::from_slice(jbytes).map_err(|e| format!("GLB invalid JSON chunk: {e}"))?;
    let meshes = root.get("meshes").and_then(|v| v.as_array()).ok_or("GLB missing meshes array.")?;

    let mut tris: Vec<Tri> = Vec::new();
    let mut glb_color = None;
    let mut glb_metallic = None;
    let mut glb_roughness = None;

    for mesh in meshes {
        let prims = match mesh.get("primitives").and_then(|v| v.as_array()) {
            Some(p) => p,
            None => continue,
        };
        for prim in prims {
            if glb_color.is_none() {
                if let Some(mi) = prim.get("material").and_then(|v| v.as_u64()).map(|x| x as usize) {
                    if let Some(pbr) = root
                        .get("materials")
                        .and_then(|m| m.get(mi))
                        .and_then(|m| m.get("pbrMetallicRoughness"))
                    {
                        if let Some(bc) = pbr.get("baseColorFactor").and_then(|v| v.as_array()) {
                            if bc.len() >= 3 {
                                glb_color = Some([
                                    bc[0].as_f64().unwrap_or(0.8) as f32,
                                    bc[1].as_f64().unwrap_or(0.8) as f32,
                                    bc[2].as_f64().unwrap_or(0.8) as f32,
                                ]);
                            }
                        }
                        if let Some(mf) = pbr.get("metallicFactor").and_then(|v| v.as_f64()) {
                            glb_metallic = Some(mf as f32);
                        }
                        if let Some(rf) = pbr.get("roughnessFactor").and_then(|v| v.as_f64()) {
                            glb_roughness = Some(rf as f32);
                        }
                    }
                }
            }
            let attrs = match prim.get("attributes") {
                Some(a) => a,
                None => continue,
            };
            let pos_acc = match attrs.get("POSITION").and_then(|v| v.as_u64()) {
                Some(i) => i as usize,
                None => continue,
            };
            let (p_start, p_count, p_stride_raw, p_comp) = read_accessor_span(&root, bin_slice, pos_acc)?;
            if p_comp != 5126 || p_count == 0 {
                return Err("GLB POSITION accessor must be FLOAT32.".to_string());
            }
            let p_stride = if p_stride_raw == 0 { 12 } else { p_stride_raw };
            let mut pos = Vec::with_capacity(p_count);
            for i in 0..p_count {
                let o = p_start.checked_add(i.saturating_mul(p_stride)).ok_or("GLB pos overflow.")?;
                let x = read_f32_le(bin_slice, o).ok_or("GLB pos x invalid/OOB.")?;
                let y = read_f32_le(bin_slice, o + 4).ok_or("GLB pos y invalid/OOB.")?;
                let z = read_f32_le(bin_slice, o + 8).ok_or("GLB pos z invalid/OOB.")?;
                pos.push(V3::new(x, y, z));
            }

            let mut nrms: Vec<V3> = Vec::new();
            if let Some(n_acc) = attrs.get("NORMAL").and_then(|v| v.as_u64()).map(|x| x as usize) {
                let (n_start, n_count, n_stride_raw, n_comp) = read_accessor_span(&root, bin_slice, n_acc)?;
                if n_comp == 5126 && n_count == p_count {
                    let n_stride = if n_stride_raw == 0 { 12 } else { n_stride_raw };
                    nrms.reserve(n_count);
                    for i in 0..n_count {
                        let o = n_start.checked_add(i.saturating_mul(n_stride)).ok_or("GLB norm overflow.")?;
                        let x = read_f32_le(bin_slice, o).unwrap_or(0.0);
                        let y = read_f32_le(bin_slice, o + 4).unwrap_or(1.0);
                        let z = read_f32_le(bin_slice, o + 8).unwrap_or(0.0);
                        nrms.push(V3::new(x, y, z).norm());
                    }
                }
            }

            let mut uvs: Vec<[f32; 2]> = Vec::new();
            if let Some(t_acc) = attrs.get("TEXCOORD_0").and_then(|v| v.as_u64()).map(|x| x as usize) {
                let (t_start, t_count, t_stride_raw, t_comp) = read_accessor_span(&root, bin_slice, t_acc)?;
                if t_comp == 5126 && t_count == p_count {
                    let t_stride = if t_stride_raw == 0 { 8 } else { t_stride_raw };
                    uvs.reserve(t_count);
                    for i in 0..t_count {
                        let o = t_start.checked_add(i.saturating_mul(t_stride)).ok_or("GLB uv overflow.")?;
                        let u = read_f32_le(bin_slice, o).unwrap_or(0.0);
                        let v = read_f32_le(bin_slice, o + 4).unwrap_or(0.0);
                        uvs.push([u, v]);
                    }
                }
            }

            let indices: Vec<usize> = if let Some(idx_acc) = prim.get("indices").and_then(|v| v.as_u64()).map(|x| x as usize) {
                let (i_start, i_count, i_stride_raw, i_comp) = read_accessor_span(&root, bin_slice, idx_acc)?;
                let mut out_i = Vec::with_capacity(i_count);
                for i in 0..i_count {
                    let val = match i_comp {
                        5121 => {
                            let st = if i_stride_raw == 0 { 1 } else { i_stride_raw };
                            *bin_slice.get(i_start + i * st).ok_or("GLB u8 index OOB.")? as usize
                        }
                        5123 => {
                            let st = if i_stride_raw == 0 { 2 } else { i_stride_raw };
                            read_u16_le(bin_slice, i_start + i * st).ok_or("GLB u16 index OOB.")? as usize
                        }
                        5125 => {
                            let st = if i_stride_raw == 0 { 4 } else { i_stride_raw };
                            read_u32_le(bin_slice, i_start + i * st).ok_or("GLB u32 index OOB.")? as usize
                        }
                        _ => return Err("Unsupported GLB index componentType.".to_string()),
                    };
                    if val >= p_count {
                        return Err("GLB vertex index out of bounds.".to_string());
                    }
                    out_i.push(val);
                }
                out_i
            } else {
                (0..p_count).collect()
            };

            let n_new_tris = indices.len() / 3;
            if tris.len().saturating_add(n_new_tris) > MAX_TRIANGLES {
                return Err(format!("GLB exceeds MAX_TRIANGLES ({MAX_TRIANGLES})."));
            }

            let use_smooth = nrms.len() != p_count;
            let mut smooth = if use_smooth { vec![V3::zero(); p_count] } else { Vec::new() };
            if use_smooth {
                for t in 0..n_new_tris {
                    let (i0, i1, i2) = (indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]);
                    let fnrm = pos[i1].sub(pos[i0]).cross(pos[i2].sub(pos[i0]));
                    smooth[i0] = smooth[i0].add(fnrm);
                    smooth[i1] = smooth[i1].add(fnrm);
                    smooth[i2] = smooth[i2].add(fnrm);
                }
                for s in &mut smooth {
                    *s = s.norm();
                }
            }

            for t in 0..n_new_tris {
                let (i0, i1, i2) = (indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]);
                let n0 = if use_smooth { smooth[i0] } else { nrms[i0] };
                let n1 = if use_smooth { smooth[i1] } else { nrms[i1] };
                let n2 = if use_smooth { smooth[i2] } else { nrms[i2] };
                let uv0 = uvs.get(i0).copied().unwrap_or([0.0, 0.0]);
                let uv1 = uvs.get(i1).copied().unwrap_or([0.0, 0.0]);
                let uv2 = uvs.get(i2).copied().unwrap_or([0.0, 0.0]);
                tris.push(make_tri(pos[i0], pos[i1], pos[i2], n0, n1, n2, uv0, uv1, uv2));
            }
        }
    }

    if tris.is_empty() {
        return Err("GLB contains no renderable triangles.".to_string());
    }
    Ok(ParsedMesh { tris, glb_color, glb_metallic, glb_roughness })
}

fn transform_mesh(tris: &mut [Tri], auto_center: bool, rot_y_deg: f32) {
    if tris.is_empty() {
        return;
    }
    let rot_rad = rot_y_deg.to_radians();
    let (s, c) = rot_rad.sin_cos();
    let rot_v = |v: V3| -> V3 { V3::new(v.x * c + v.z * s, v.y, -v.x * s + v.z * c) };

    if auto_center {
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for t in tris.iter() {
            for p in [t.p0, t.p1, t.p2] {
                for a in 0..3 {
                    mn[a] = mn[a].min(p.get(a));
                    mx[a] = mx[a].max(p.get(a));
                }
            }
        }
        let cx = (mn[0] + mx[0]) * 0.5;
        let cy = mn[1];
        let cz = (mn[2] + mx[2]) * 0.5;
        let extent = (mx[0] - mn[0]).max(mx[1] - mn[1]).max(mx[2] - mn[2]).max(1e-5);
        let scale = 1.45 / extent;
        for t in tris.iter_mut() {
            let p0 = rot_v(V3::new((t.p0.x - cx) * scale, (t.p0.y - cy) * scale, (t.p0.z - cz) * scale));
            let p1 = rot_v(V3::new((t.p1.x - cx) * scale, (t.p1.y - cy) * scale, (t.p1.z - cz) * scale));
            let p2 = rot_v(V3::new((t.p2.x - cx) * scale, (t.p2.y - cy) * scale, (t.p2.z - cz) * scale));
            let n0 = rot_v(t.n0).norm();
            let n1 = rot_v(t.n1).norm();
            let n2 = rot_v(t.n2).norm();
            *t = make_tri(p0, p1, p2, n0, n1, n2, t.uv0, t.uv1, t.uv2);
        }
    } else if rot_y_deg.abs() > 1e-4 {
        for t in tris.iter_mut() {
            *t = make_tri(
                rot_v(t.p0), rot_v(t.p1), rot_v(t.p2),
                rot_v(t.n0).norm(), rot_v(t.n1).norm(), rot_v(t.n2).norm(),
                t.uv0, t.uv1, t.uv2,
            );
        }
    }
}

fn build_bvh_recursive(
    tris: &[Tri],
    indices: &mut [u32],
    nodes: &mut Vec<BvhNode>,
    start: usize,
    end: usize,
    depth: usize,
) -> u32 {
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    let mut cmin = [f32::INFINITY; 3];
    let mut cmax = [f32::NEG_INFINITY; 3];
    for &ti in &indices[start..end] {
        let t = &tris[ti as usize];
        for a in 0..3 {
            bmin[a] = bmin[a].min(t.bmin[a]);
            bmax[a] = bmax[a].max(t.bmax[a]);
            let cv = t.centroid.get(a);
            cmin[a] = cmin[a].min(cv);
            cmax[a] = cmax[a].max(cv);
        }
    }

    let count = end - start;
    let node_idx = nodes.len() as u32;
    if count <= 4 || depth >= MAX_BVH_DEPTH {
        nodes.push(BvhNode { bmin, bmax, left_or_first: start as u32, right: 0, count: count as u32 });
        return node_idx;
    }

    let ex = cmax[0] - cmin[0];
    let ey = cmax[1] - cmin[1];
    let ez = cmax[2] - cmin[2];
    let axis = if ex >= ey && ex >= ez { 0 } else if ey >= ez { 1 } else { 2 };
    let mid = start + count / 2;
    indices[start..end].select_nth_unstable_by(count / 2, |&ia, &ib| {
        let ca = tris[ia as usize].centroid.get(axis);
        let cb = tris[ib as usize].centroid.get(axis);
        ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
    });

    nodes.push(BvhNode { bmin, bmax, left_or_first: 0, right: 0, count: 0 });
    let left_idx = build_bvh_recursive(tris, indices, nodes, start, mid, depth + 1);
    let right_idx = build_bvh_recursive(tris, indices, nodes, mid, end, depth + 1);
    nodes[node_idx as usize].left_or_first = left_idx;
    nodes[node_idx as usize].right = right_idx;
    node_idx
}

#[inline]
fn ray_aabb(ro: V3, inv_rd: V3, bmin: [f32; 3], bmax: [f32; 3], tmax: f32) -> bool {
    let tx1 = (bmin[0] - ro.x) * inv_rd.x;
    let tx2 = (bmax[0] - ro.x) * inv_rd.x;
    let mut tmin = tx1.min(tx2);
    let mut thit = tx1.max(tx2);

    let ty1 = (bmin[1] - ro.y) * inv_rd.y;
    let ty2 = (bmax[1] - ro.y) * inv_rd.y;
    tmin = tmin.max(ty1.min(ty2));
    thit = thit.min(ty1.max(ty2));

    let tz1 = (bmin[2] - ro.z) * inv_rd.z;
    let tz2 = (bmax[2] - ro.z) * inv_rd.z;
    tmin = tmin.max(tz1.min(tz2));
    thit = thit.min(tz1.max(tz2));

    thit >= tmin.max(0.0) && tmin < tmax
}

#[inline]
fn ray_tri(ro: V3, rd: V3, t: &Tri, tmax: f32) -> Option<(f32, f32, f32)> {
    let e1 = t.p1.sub(t.p0);
    let e2 = t.p2.sub(t.p0);
    let h = rd.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-7 {
        return None;
    }
    let f = 1.0 / a;
    let s = ro.sub(t.p0);
    let u = f * s.dot(h);
    if u < 0.0 || u > 1.0 {
        return None;
    }
    let q = s.cross(e1);
    let v = f * rd.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let dist = f * e2.dot(q);
    if dist > 1e-4 && dist < tmax {
        Some((dist, u, v))
    } else {
        None
    }
}

fn intersect_bvh(ro: V3, rd: V3, tris: &[Tri], indices: &[u32], nodes: &[BvhNode], tmax: f32) -> Option<(f32, f32, f32, usize)> {
    if nodes.is_empty() {
        return None;
    }
    let inv_rd = V3::new(
        if rd.x.abs() > 1e-8 { 1.0 / rd.x } else { 1e8 },
        if rd.y.abs() > 1e-8 { 1.0 / rd.y } else { 1e8 },
        if rd.z.abs() > 1e-8 { 1.0 / rd.z } else { 1e8 },
    );
    let mut best_t = tmax;
    let mut best: Option<(f32, f32, f32, usize)> = None;
    let mut stack = [0usize; 64];
    let mut sp = 1usize;
    stack[0] = 0;

    while sp > 0 {
        sp -= 1;
        let n = &nodes[stack[sp]];
        if !ray_aabb(ro, inv_rd, n.bmin, n.bmax, best_t) {
            continue;
        }
        if n.count > 0 {
            let s = n.left_or_first as usize;
            let e = s + n.count as usize;
            for &ti in &indices[s..e] {
                if let Some((d, u, v)) = ray_tri(ro, rd, &tris[ti as usize], best_t) {
                    best_t = d;
                    best = Some((d, u, v, ti as usize));
                }
            }
        } else if sp + 2 < stack.len() {
            stack[sp] = n.left_or_first as usize;
            stack[sp + 1] = n.right as usize;
            sp += 2;
        }
    }
    best
}

fn occluded_bvh(ro: V3, rd: V3, tris: &[Tri], indices: &[u32], nodes: &[BvhNode], tmax: f32) -> bool {
    intersect_bvh(ro, rd, tris, indices, nodes, tmax).is_some()
}

fn sample_tex_bilinear(rgba: &[u8], tw: u32, th: u32, u: f32, v: f32) -> [f32; 3] {
    let w = tw as usize;
    let h = th as usize;
    let fu = u.rem_euclid(1.0) * (w as f32 - 1.0).max(0.0);
    let fv = (1.0 - v.rem_euclid(1.0)) * (h as f32 - 1.0).max(0.0);
    let x0 = fu as usize;
    let y0 = fv as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fu - x0 as f32;
    let ty = fv - y0 as f32;
    let px = |x: usize, y: usize| -> [f32; 3] {
        let o = (y * w + x) * 4;
        [rgba[o] as f32 / 255.0, rgba[o + 1] as f32 / 255.0, rgba[o + 2] as f32 / 255.0]
    };
    let a = px(x0, y0);
    let b = px(x1, y0);
    let c = px(x0, y1);
    let d = px(x1, y1);
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    [
        a[0] * w00 + b[0] * w10 + c[0] * w01 + d[0] * w11,
        a[1] * w00 + b[1] * w10 + c[1] * w01 + d[1] * w11,
        a[2] * w00 + b[2] * w10 + c[2] * w01 + d[2] * w11,
    ]
}

fn sample_env(rd: V3, sky: &str, hdri: Option<(&[u8], u32, u32)>) -> V3 {
    if let Some((buf, hw, hh)) = hdri {
        if hw >= 2 && hh >= 2 && buf.len() == (hw as usize) * (hh as usize) * 4 {
            let u = 0.5 + rd.z.atan2(rd.x) / std::f32::consts::TAU;
            let v = 0.5 + rd.y.clamp(-1.0, 1.0).asin() / std::f32::consts::PI;
            let c = sample_tex_bilinear(buf, hw, hh, u, v);
            // Mild linear expansion for bright highlights
            return V3::new(c[0].powf(1.35) * 1.4, c[1].powf(1.35) * 1.4, c[2].powf(1.35) * 1.4);
        }
    }
    let t = (rd.y * 0.5 + 0.5).clamp(0.0, 1.0);
    if sky == "golden_hour" {
        let elev = rd.y.clamp(0.0, 1.0);
        let horizon = V3::new(0.98, 0.58, 0.30);
        let mid_sky = V3::new(0.56, 0.58, 0.72);
        let zenith = V3::new(0.14, 0.28, 0.54);
        let mut col = if elev < 0.35 {
            let k = (elev / 0.35).powf(0.75);
            horizon.mul(1.0 - k).add(mid_sky.mul(k))
        } else {
            let k = ((elev - 0.35) / 0.65).clamp(0.0, 1.0);
            mid_sky.mul(1.0 - k).add(zenith.mul(k))
        };
        let sun_dir = V3::new(0.68, 0.28, -0.68).norm();
        let sd = rd.dot(sun_dir).max(0.0);
        col = col.add(V3::new(1.0, 0.72, 0.38).mul(sd.powf(8.0) * 0.65));
        col = col.add(V3::new(1.0, 0.94, 0.78).mul(sd.powf(96.0) * 2.8));
        // Subtle warm atmospheric haze near the horizon band
        let haze = (1.0 - elev * 2.4).clamp(0.0, 1.0).powi(2);
        col = col.add(V3::new(0.45, 0.24, 0.12).mul(haze * 0.35));
        return col;
    }
    if sky == "blue_hour" {
        let elev = rd.y.clamp(0.0, 1.0);
        let horizon = V3::new(0.32, 0.30, 0.50);
        let zenith = V3::new(0.04, 0.08, 0.22);
        let mut col = horizon.mul(1.0 - elev.powf(0.65)).add(zenith.mul(elev.powf(0.65)));
        let glow_dir = V3::new(-0.62, 0.12, -0.78).norm();
        let gd = rd.dot(glow_dir).max(0.0);
        col = col.add(V3::new(0.95, 0.52, 0.32).mul(gd.powf(6.0) * 0.42));
        return col;
    }
    let mut col = match sky {
        "white_studio" => V3::new(0.88, 0.90, 0.94).mul(1.0 - t).add(V3::new(0.98, 0.99, 1.0).mul(t)),
        "sunset" => V3::new(0.95, 0.42, 0.22).mul(1.0 - t).add(V3::new(0.14, 0.18, 0.42).mul(t)),
        "cyber" => V3::new(0.08, 0.28, 0.42).mul(1.0 - t).add(V3::new(0.04, 0.04, 0.12).mul(t)),
        "night" => V3::new(0.03, 0.05, 0.10).mul(1.0 - t).add(V3::new(0.01, 0.02, 0.05).mul(t)),
        _ => V3::new(0.05, 0.08, 0.14).mul(1.0 - t).add(V3::new(0.16, 0.22, 0.34).mul(t)),
    };
    // Crisp studio softbox reflections for metallic highlights
    let box1 = rd.dot(V3::new(0.65, 0.68, 0.34).norm()).max(0.0).powf(28.0);
    let box2 = rd.dot(V3::new(-0.72, 0.46, 0.52).norm()).max(0.0).powf(22.0);
    let rim = rd.dot(V3::new(0.0, 0.32, -0.94).norm()).max(0.0).powf(16.0);
    col = col.add(V3::new(1.0, 0.96, 0.88).mul(box1 * 2.2));
    col = col.add(V3::new(0.65, 0.85, 1.0).mul(box2 * 1.4));
    col = col.add(V3::new(0.85, 0.72, 1.0).mul(rim * 0.85));
    col
}

#[inline]
fn ggx_spec(n: V3, v: V3, l: V3, rough: f32) -> f32 {
    let h = v.add(l).norm();
    let ndh = n.dot(h).max(0.0);
    let a = (rough * rough).max(0.002);
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    (a2 / (std::f32::consts::PI * denom * denom + 1e-6)).min(12.0)
}

pub fn render_mesh3d(
    mesh_bytes: &[u8],
    format: &str,
    width: u32,
    height: u32,
    cam: &MeshCameraCfg,
    mat: &MeshMatCfg,
    albedo_tex: Option<(&[u8], u32, u32)>,
    hdri_tex: Option<(&[u8], u32, u32)>,
) -> Result<MeshRenderOutput, String> {
    let t0 = Instant::now();
    if mesh_bytes.is_empty() || mesh_bytes.len() > MAX_MESH_BYTES {
        return Err(format!("Mesh size must be within [1, {MAX_MESH_BYTES}] bytes."));
    }
    if width == 0 || height == 0 || width > MAX_MESH_DIM || height > MAX_MESH_DIM {
        return Err(format!("Mesh render dimensions must be within [1, {MAX_MESH_DIM}]."));
    }
    let w = width as usize;
    let h = height as usize;
    let total = w.checked_mul(h).ok_or("Dimension overflow.")?;

    let (cached, _bvh_hit) = get_or_build_bvh(mesh_bytes, format, cam.auto_center, cam.rot_y_deg)?;
    let tri_count = cached.tris.len();
    let tris = &cached.tris;
    let indices = &cached.indices;
    let bvh_nodes = &cached.bvh_nodes;

    let ro = V3::new(cam.pos[0], cam.pos[1], cam.pos[2]);
    let look = V3::new(cam.look_at[0], cam.look_at[1], cam.look_at[2]);
    let diff = look.sub(ro);
    let forward = if diff.len() > 1e-5 { diff.norm() } else { V3::new(0.0, 0.0, -1.0) };
    let world_up = if forward.y.abs() > 0.99 { V3::new(0.0, 0.0, 1.0) } else { V3::new(0.0, 1.0, 0.0) };
    let right = forward.cross(world_up).norm();
    let up = right.cross(forward).norm();
    let fov_rad = cam.fov_deg.clamp(15.0, 95.0).to_radians();
    let focal = 1.0 / (fov_rad * 0.5).tan();
    let aspect = width as f32 / height as f32;

    let base_c = cached.glb_color.unwrap_or(mat.base_color);
    let metallic = cached.glb_metallic.unwrap_or(mat.metallic).clamp(0.0, 1.0);
    let roughness = cached.glb_roughness.unwrap_or(mat.roughness).clamp(0.05, 1.0);
    let sky = mat.sky.trim().to_ascii_lowercase();
    let floor_pat = mat.floor_pattern.trim().to_ascii_lowercase();
    let sss_amt = if mat.sss.is_finite() { mat.sss.clamp(0.0, 1.0) } else { 0.0 };
    let detail_amt = if mat.surface_detail.is_finite() { mat.surface_detail.clamp(0.0, 1.0) } else { 0.0 };
    let default_shadows = match mat.quality.trim().to_ascii_lowercase().as_str() {
        "ultra_fast" | "fast" | "draft" => 1usize,
        "studio_max" | "max" | "cinema" | "studio" => 4usize,
        _ => 2usize,
    };
    let n_shadow = mat.shadow_samples.map(|v| (v as usize).min(4)).unwrap_or(default_shadows);
    let allow_reflections = mat.reflections;

    let key_dir = V3::new(0.62, 0.72, 0.34).norm();
    let fill_dir = V3::new(-0.68, 0.44, 0.58).norm();
    let shadow_jitters = [
        V3::new(0.0, 0.0, 0.0),
        V3::new(0.07, 0.0, -0.05),
        V3::new(-0.06, 0.0, 0.06),
        V3::new(0.04, 0.0, 0.07),
    ];

    let shade_mesh = |hp: V3, n: V3, uv: [f32; 2], rd: V3, allow_refl: bool| -> V3 {
        let mut alb = if let Some((tbuf, tw, th)) = albedo_tex {
            if tw >= 1 && th >= 1 && tbuf.len() == (tw as usize) * (th as usize) * 4 {
                let tc = sample_tex_bilinear(tbuf, tw, th, uv[0], uv[1]);
                V3::new(tc[0], tc[1], tc[2])
            } else {
                V3::new(base_c[0], base_c[1], base_c[2])
            }
        } else {
            V3::new(base_c[0], base_c[1], base_c[2])
        };
        alb = V3::new(alb.x.clamp(0.0, 1.0), alb.y.clamp(0.0, 1.0), alb.z.clamp(0.0, 1.0));
        let mut eff_n = n;
        let mut eff_rough = roughness;
        if detail_amt > 0.001 {
            // Deterministic world-space 3D stone/grain micro-detail (0 textures, 0 VRAM)
            let p1 = (hp.x * 19.0 + (hp.z * 7.3).sin() * 0.8).sin()
                * (hp.y * 23.0 + (hp.x * 5.1).cos() * 0.6).cos();
            let p2 = (hp.z * 31.0 + hp.x * 13.0).sin() * (hp.y * 37.0).sin();
            let mortar_y = (hp.y * 14.0).rem_euclid(1.0);
            let mortar_x = ((hp.x + hp.z) * 8.0).rem_euclid(1.0);
            let seam = if mortar_y < 0.06 || mortar_x < 0.04 { -0.22 } else { 0.0 };
            let delta = (p1 * 0.55 + p2 * 0.35 + seam).clamp(-1.0, 1.0);
            let mul = (1.0 + delta * 0.14 * detail_amt).clamp(0.72, 1.24);
            alb = V3::new(
                (alb.x * mul).clamp(0.0, 1.0),
                (alb.y * mul).clamp(0.0, 1.0),
                (alb.z * mul).clamp(0.0, 1.0),
            );
            eff_rough = (roughness - delta * 0.08 * detail_amt).clamp(0.05, 1.0);
            let bx = (hp.x * 29.0 + hp.y * 11.0).cos() * 0.09 * detail_amt;
            let by = (hp.y * 31.0 + seam * 6.0).sin() * 0.09 * detail_amt;
            let bz = (hp.z * 27.0 + hp.x * 9.0).sin() * 0.09 * detail_amt;
            eff_n = eff_n.add(V3::new(bx, by, bz)).norm();
        }
        let v = rd.mul(-1.0);
        let ndv = eff_n.dot(v).max(0.0);
        let f0 = 0.04 * (1.0 - metallic) + 0.96 * metallic;
        let fresnel = f0 + (1.0 - f0) * (1.0 - ndv).clamp(0.0, 1.0).powi(5);

        // Configurable soft BVH shadow on key light (0..4 samples)
        let s_ro = hp.add(n.mul(0.004));
        let vis = if n_shadow == 0 {
            1.0f32
        } else {
            let mut acc = 0.0f32;
            for jit in &shadow_jitters[..n_shadow] {
                let ld = key_dir.add(*jit).norm();
                if !occluded_bvh(s_ro, ld, tris, indices, bvh_nodes, 12.0) {
                    acc += 1.0;
                }
            }
            acc / n_shadow as f32
        };

        let diff_k = 1.0 - metallic * 0.85;
        let ndl_key = eff_n.dot(key_dir).max(0.0);
        let ndl_fill = eff_n.dot(fill_dir).max(0.0);
        let spec_key = ggx_spec(eff_n, v, key_dir, eff_rough) * ndl_key * vis;
        let spec_fill = ggx_spec(eff_n, v, fill_dir, eff_rough) * ndl_fill * 0.45;
        let spec_tint = V3::new(
            1.0 - metallic + alb.x * metallic,
            1.0 - metallic + alb.y * metallic,
            1.0 - metallic + alb.z * metallic,
        );

        let mut col = alb.mul(0.14);
        col = col.add(alb.mul(ndl_key * vis * 1.45 * diff_k));
        col = col.add(alb.mul(ndl_fill * 0.52 * diff_k));
        if sss_amt > 0.001 {
            // Wrap-diffuse warm subsurface scattering (skin, marble, porous cantera stone)
            let wrap = ((eff_n.dot(key_dir) + 0.55) / 1.55).clamp(0.0, 1.0);
            let sss_scale = sss_amt * 0.42 * diff_k * wrap * (0.45 + 0.55 * vis);
            col = col.add(V3::new(
                alb.x * 1.0 * sss_scale,
                alb.y * 0.72 * sss_scale,
                alb.z * 0.52 * sss_scale,
            ));
        }
        col = col.add(V3::new(spec_tint.x * (spec_key * 1.3 + spec_fill), spec_tint.y * (spec_key * 1.25 + spec_fill), spec_tint.z * (spec_key * 1.15 + spec_fill)));

        if allow_refl {
            let refl_rd = rd.reflect(eff_n).norm();
            let r_ro = hp.add(n.mul(0.004));
            let env_c = if let Some((rt, ru, rv, rti)) = intersect_bvh(r_ro, refl_rd, tris, indices, bvh_nodes, 12.0) {
                let rtr = &tris[rti];
                let rw = 1.0 - ru - rv;
                let rn = rtr.n0.mul(rw).add(rtr.n1.mul(ru)).add(rtr.n2.mul(rv)).norm();
                let r_alb = V3::new(base_c[0], base_c[1], base_c[2]);
                let _ = rt;
                r_alb.mul(rn.dot(key_dir).max(0.15) * 0.9 + 0.15)
            } else {
                sample_env(refl_rd, &sky, hdri_tex)
            };
            let refl_amt = (fresnel * (1.0 - eff_rough * 0.65)).clamp(0.0, 0.92);
            col = col.add(V3::new(env_c.x * spec_tint.x * refl_amt, env_c.y * spec_tint.y * refl_amt, env_c.z * spec_tint.z * refl_amt));
        }
        col
    };

    let rows: Vec<_> = (0..h)
        .into_par_iter()
        .map(|py| {
            let mut r_hdr = vec![[0.0f32; 3]; w];
            let mut r_dep = vec![0.0f32; w];
            let mut r_nrm = vec![0u8; w * 3];
            let mut r_msk = vec![0u32; w];
            let uv_y = 1.0 - ((py as f32 + 0.5) / h as f32) * 2.0;

            for px in 0..w {
                let uv_x = (((px as f32 + 0.5) / w as f32) * 2.0 - 1.0) * aspect;
                let rd = forward.mul(focal).add(right.mul(uv_x)).add(up.mul(uv_y)).norm();

                let mesh_hit = intersect_bvh(ro, rd, tris, indices, bvh_nodes, 30.0);
                let floor_t = if mat.floor && rd.y < -1e-4 {
                    let ft = -ro.y / rd.y;
                    if ft > 1e-4 && ft < 30.0 { Some(ft) } else { None }
                } else {
                    None
                };

                let mesh_wins = match (mesh_hit, floor_t) {
                    (Some((mt, _, _, _)), Some(ft)) => mt <= ft,
                    (Some(_), None) => true,
                    _ => false,
                };

                if mesh_wins {
                    let (mt, u, v, ti) = mesh_hit.unwrap();
                    let tr = &tris[ti];
                    let bw = 1.0 - u - v;
                    let mut n = tr.n0.mul(bw).add(tr.n1.mul(u)).add(tr.n2.mul(v)).norm();
                    if n.dot(rd) > 0.0 {
                        n = n.mul(-1.0);
                    }
                    let hp = ro.add(rd.mul(mt));
                    let uv = [
                        tr.uv0[0] * bw + tr.uv1[0] * u + tr.uv2[0] * v,
                        tr.uv0[1] * bw + tr.uv1[1] * u + tr.uv2[1] * v,
                    ];
                    let col = shade_mesh(hp, n, uv, rd, allow_reflections);
                    r_hdr[px] = col.to_arr();
                    r_dep[px] = (1.0 - (mt / 20.0).clamp(0.0, 1.0)).clamp(0.01, 1.0);
                    let ni = px * 3;
                    r_nrm[ni] = ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    r_nrm[ni + 1] = ((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    r_nrm[ni + 2] = ((n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    r_msk[px] = 1;
                } else if let Some(ft) = floor_t {
                    let hp = ro.add(rd.mul(ft));
                    let fnrm = V3::new(0.0, 1.0, 0.0);
                    let base_f = match floor_pat.as_str() {
                        "checker" => {
                            let chk = ((hp.x * 2.0).floor() as i32 + (hp.z * 2.0).floor() as i32) & 1;
                            if chk == 0 { V3::new(0.16, 0.19, 0.24) } else { V3::new(0.09, 0.11, 0.15) }
                        }
                        "solid" => V3::new(0.11, 0.14, 0.19),
                        _ => {
                            let gx = (hp.x * 2.0).rem_euclid(1.0);
                            let gz = (hp.z * 2.0).rem_euclid(1.0);
                            let line = (gx < 0.035 || gx > 0.965 || gz < 0.035 || gz > 0.965) as u8 as f32;
                            V3::new(0.07, 0.10, 0.15).add(V3::new(0.14, 0.24, 0.36).mul(line))
                        }
                    };
                    // Configurable soft BVH shadow from mesh on floor
                    let s_ro = hp.add(V3::new(0.0, 0.004, 0.0));
                    let vis = if n_shadow == 0 {
                        1.0f32
                    } else {
                        let mut acc = 0.0f32;
                        for jit in &shadow_jitters[..n_shadow] {
                            let ld = key_dir.add(*jit).norm();
                            if !occluded_bvh(s_ro, ld, tris, indices, bvh_nodes, 12.0) {
                                acc += 1.0;
                            }
                        }
                        acc / n_shadow as f32
                    };
                    let mut fcol = base_f.mul(0.28 + 0.72 * vis);

                    // Glossy floor reflection of the mesh
                    if allow_reflections {
                        let refl_rd = rd.reflect(fnrm).norm();
                        if let Some((rt, ru, rv, rti)) = intersect_bvh(s_ro, refl_rd, tris, indices, bvh_nodes, 12.0) {
                            let rtr = &tris[rti];
                            let rw = 1.0 - ru - rv;
                            let rn = rtr.n0.mul(rw).add(rtr.n1.mul(ru)).add(rtr.n2.mul(rv)).norm();
                            let ruv = [
                                rtr.uv0[0] * rw + rtr.uv1[0] * ru + rtr.uv2[0] * rv,
                                rtr.uv0[1] * rw + rtr.uv1[1] * ru + rtr.uv2[1] * rv,
                            ];
                            let rc = shade_mesh(s_ro.add(refl_rd.mul(rt)), rn, ruv, refl_rd, false);
                            fcol = fcol.mul(0.76).add(rc.mul(0.24));
                        }
                    }

                    // Horizon fade into sky
                    let fog = ((ft - 5.0) / 16.0).clamp(0.0, 1.0);
                    let sky_c = sample_env(rd, &sky, hdri_tex);
                    fcol = fcol.mul(1.0 - fog).add(sky_c.mul(fog));

                    r_hdr[px] = fcol.to_arr();
                    r_dep[px] = (1.0 - (ft / 20.0).clamp(0.0, 1.0)).clamp(0.01, 1.0);
                    let ni = px * 3;
                    r_nrm[ni] = 128;
                    r_nrm[ni + 1] = 255;
                    r_nrm[ni + 2] = 128;
                    r_msk[px] = 2;
                } else {
                    r_hdr[px] = sample_env(rd, &sky, hdri_tex).to_arr();
                    let ni = px * 3;
                    r_nrm[ni] = 128;
                    r_nrm[ni + 1] = 128;
                    r_nrm[ni + 2] = 255;
                }
            }
            (r_hdr, r_dep, r_nrm, r_msk)
        })
        .collect();

    let mut hdr_rgb = Vec::with_capacity(total);
    let mut depth = Vec::with_capacity(total);
    let mut normals = Vec::with_capacity(total * 3);
    let mut masks = Vec::with_capacity(total);
    for (rh, rd, rn, rm) in rows {
        hdr_rgb.extend_from_slice(&rh);
        depth.extend_from_slice(&rd);
        normals.extend_from_slice(&rn);
        masks.extend_from_slice(&rm);
    }

    let mut meta = SceneMeta::default();
    meta.tonemap = "aces".to_string();
    meta.exposure = mat.exposure.clamp(0.2, 4.0);
    meta.bloom = mat.bloom.clamp(0.0, 1.5);
    meta.vignette = mat.vignette.clamp(0.0, 1.0);
    postfx::apply_cinema_postfx(&mut hdr_rgb, &depth, w, h, &meta);

    let vig_amt = meta.vignette;
    let mut rgba = Vec::with_capacity(total * 4);
    for py in 0..h {
        let ny = 1.0 - (py as f32 + 0.5) / h as f32 * 2.0;
        for px in 0..w {
            let mut c = hdr_rgb[py * w + px];
            if vig_amt > 0.001 {
                let nx = (px as f32 + 0.5) / w as f32 * 2.0 - 1.0;
                let vig = 1.0 - ((nx * nx + ny * ny).sqrt() * 0.62).clamp(0.0, 1.0).powf(1.8) * vig_amt;
                c[0] *= vig;
                c[1] *= vig;
                c[2] *= vig;
            }
            rgba.push((c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            rgba.push((c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            rgba.push((c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            rgba.push(255);
        }
    }

    Ok(MeshRenderOutput {
        width,
        height,
        rgba,
        depth,
        normals,
        masks,
        triangle_count: tri_count,
        bvh_nodes: bvh_nodes.len(),
        render_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_obj_and_render_mesh3d() {
        let obj = "\
v 0 1 0\n\
v -1 0 1\n\
v 1 0 1\n\
v 1 0 -1\n\
v -1 0 -1\n\
f 1 2 3\n\
f 1 3 4\n\
f 1 4 5\n\
f 1 5 2\n\
f 2 5 4 3\n";
        let out = render_mesh3d(
            obj.as_bytes(),
            "obj",
            128,
            128,
            &MeshCameraCfg::default(),
            &MeshMatCfg::default(),
            None,
            None,
        )
        .expect("obj render ok");
        assert_eq!(out.triangle_count, 6);
        assert!(out.bvh_nodes >= 1);
        assert!(out.masks.iter().any(|&m| m == 1), "mesh should be visible");
        assert!(out.masks.iter().any(|&m| m == 2), "floor should be visible");
    }

    #[test]
    fn test_bvh_cache_hit_and_shadow_reflection_flags() {
        let obj = "\
v 0 1 0\n\
v -1 0 1\n\
v 1 0 1\n\
v 1 0 -1\n\
v -1 0 -1\n\
f 1 2 3\n\
f 1 3 4\n\
f 1 4 5\n\
f 1 5 2\n\
f 2 5 4 3\n";
        let (b1, hit1) = get_or_build_bvh(obj.as_bytes(), "obj", true, 12.5).expect("build ok");
        let (b2, hit2) = get_or_build_bvh(obj.as_bytes(), "obj", true, 12.5).expect("cache ok");
        assert!(hit2 || !hit1);
        assert!(Arc::ptr_eq(&b1, &b2), "second lookup must hit cached Arc<CachedBvh>");

        let mut fast_mat = MeshMatCfg::default();
        fast_mat.quality = "ultra_fast".to_string();
        fast_mat.shadow_samples = Some(0);
        fast_mat.reflections = false;
        let out_fast = render_mesh3d(
            obj.as_bytes(),
            "obj",
            64,
            64,
            &MeshCameraCfg::default(),
            &fast_mat,
            None,
            None,
        )
        .expect("fast mesh render ok");
        assert_eq!(out_fast.rgba.len(), 64 * 64 * 4);
        assert!(out_fast.masks.iter().any(|&m| m == 1));
    }

    #[test]
    fn test_mesh3d_sss_surface_detail_and_golden_hour() {
        let obj = "\
v 0 1 0\n\
v -1 0 1\n\
v 1 0 1\n\
v 1 0 -1\n\
v -1 0 -1\n\
f 1 2 3\n\
f 1 3 4\n\
f 1 4 5\n\
f 1 5 2\n\
f 2 5 4 3\n";
        let base_mat = MeshMatCfg::default();
        let out_base = render_mesh3d(obj.as_bytes(), "obj", 64, 64, &MeshCameraCfg::default(), &base_mat, None, None)
            .expect("base render ok");

        let mut gh_mat = MeshMatCfg::default();
        gh_mat.sky = "golden_hour".to_string();
        gh_mat.sss = 0.35;
        gh_mat.surface_detail = 0.6;
        let out_gh = render_mesh3d(obj.as_bytes(), "obj", 64, 64, &MeshCameraCfg::default(), &gh_mat, None, None)
            .expect("golden_hour render ok");
        assert!(out_gh.depth.iter().all(|v| v.is_finite()));
        assert_ne!(out_base.rgba, out_gh.rgba);

        let mut bh_mat = gh_mat;
        bh_mat.sky = "blue_hour".to_string();
        let out_bh = render_mesh3d(obj.as_bytes(), "obj", 64, 64, &MeshCameraCfg::default(), &bh_mat, None, None)
            .expect("blue_hour render ok");
        assert!(out_bh.depth.iter().all(|v| v.is_finite()));
        assert_ne!(out_gh.rgba, out_bh.rgba);
    }

    #[test]
    fn test_parse_glb_rejects_malformed() {
        assert!(parse_glb(b"not a glb").is_err());
        assert!(parse_glb(&[0x67, 0x6C, 0x54, 0x46, 2, 0, 0, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).is_err());
    }
}
