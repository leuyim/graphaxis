//! SceneGraph IR types and strict OWASP-safe validation.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

pub const MIN_DIM: u32 = 16;
pub const MAX_DIM: u32 = 4096;
pub const MAX_NODES: usize = 4096;
pub const MAX_PALETTE: usize = 256;
pub const MAX_MATERIALS: usize = 64;
pub const MAX_LIGHTS: usize = 16;
pub const MAX_POLY_VERTS: usize = 32;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneMeta {
    #[serde(default)]
    pub title: String,
    #[serde(default = "default_dim")]
    pub width: u32,
    #[serde(default = "default_dim")]
    pub height: u32,
    #[serde(default = "default_style")]
    pub style: String,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_ambient")]
    pub ambient: f32,
    #[serde(default)]
    pub grain: f32,
    #[serde(default)]
    pub vignette: f32,
    #[serde(default)]
    pub bloom: f32,
    #[serde(default = "default_bg")]
    pub background: String,
    #[serde(default = "default_tonemap")]
    pub tonemap: String,
    #[serde(default = "default_one")]
    pub exposure: f32,
    #[serde(default)]
    pub dof: f32,
    #[serde(default = "default_focus_z")]
    pub focus_z: f32,
    #[serde(default = "default_bloom_threshold")]
    pub bloom_threshold: f32,
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default = "default_sky")]
    pub sky: String,
    #[serde(default)]
    pub gi: f32,
    #[serde(default = "default_quality")]
    pub quality: String,
}

impl Default for SceneMeta {
    fn default() -> Self {
        Self {
            title: String::new(),
            width: default_dim(),
            height: default_dim(),
            style: default_style(),
            seed: default_seed(),
            ambient: default_ambient(),
            grain: 0.0,
            vignette: 0.0,
            bloom: 0.0,
            background: default_bg(),
            tonemap: default_tonemap(),
            exposure: 1.0,
            dof: 0.0,
            focus_z: default_focus_z(),
            bloom_threshold: default_bloom_threshold(),
            mode: default_mode(),
            sky: default_sky(),
            gi: 0.0,
            quality: default_quality(),
        }
    }
}

fn default_dim() -> u32 { 1024 }
fn default_style() -> String { "default".to_string() }
fn default_seed() -> u64 { 42 }
fn default_ambient() -> f32 { 0.28 }
fn default_bg() -> String { "#0b1020".to_string() }
fn default_tonemap() -> String { "none".to_string() }
fn default_focus_z() -> f32 { 0.5 }
fn default_bloom_threshold() -> f32 { 0.72 }
fn default_mode() -> String { "2d".to_string() }
fn default_sky() -> String { "studio".to_string() }
fn default_quality() -> String { "balanced".to_string() }
fn default_texture() -> String { "none".to_string() }
fn default_tex_scale() -> f32 { 8.0 }
fn default_ior() -> f32 { 1.5 }
fn default_pattern() -> String { "none".to_string() }
fn default_blend() -> String { "normal".to_string() }
fn default_cam_pos() -> [f32; 3] { [0.0, 1.15, 2.8] }
fn default_cam_look() -> [f32; 3] { [0.0, 0.25, 0.0] }
fn default_cam_fov() -> f32 { 38.0 }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Camera3D {
    #[serde(default = "default_cam_pos")]
    pub pos: [f32; 3],
    #[serde(default = "default_cam_look")]
    pub look_at: [f32; 3],
    #[serde(default = "default_cam_fov")]
    pub fov_deg: f32,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            pos: default_cam_pos(),
            look_at: default_cam_look(),
            fov_deg: default_cam_fov(),
        }
    }
}
fn default_one() -> f32 { 1.0 }
fn default_roughness() -> f32 { 0.45 }
fn default_elevation() -> f32 { 0.2 }
fn default_bevel() -> f32 { 0.04 }
fn default_softness() -> f32 { 0.008 }
fn default_light_z() -> f32 { 0.85 }
fn default_light_radius() -> f32 { 1.2 }
fn default_light_kind() -> String { "point".to_string() }
fn default_light_color() -> String { "#ffffff".to_string() }
fn default_csg_op() -> String { "none".to_string() }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Transform2D {
    #[serde(default)]
    pub tx: f32,
    #[serde(default)]
    pub ty: f32,
    #[serde(default)]
    pub rot_deg: f32,
    #[serde(default = "default_one")]
    pub sx: f32,
    #[serde(default = "default_one")]
    pub sy: f32,
    #[serde(default)]
    pub polar_r: Option<f32>,
    #[serde(default)]
    pub polar_theta_deg: Option<f32>,
}

impl Default for Transform2D {
    fn default() -> Self {
        Self {
            tx: 0.0,
            ty: 0.0,
            rot_deg: 0.0,
            sx: 1.0,
            sy: 1.0,
            polar_r: None,
            polar_theta_deg: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterialDef {
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    #[serde(default)]
    pub metallic: f32,
    #[serde(default = "default_elevation")]
    pub elevation: f32,
    #[serde(default)]
    pub emissive: f32,
    #[serde(default = "default_one")]
    pub opacity: f32,
    #[serde(default = "default_bevel")]
    pub bevel: f32,
    #[serde(default = "default_texture")]
    pub texture: String,
    #[serde(default)]
    pub bump: f32,
    #[serde(default = "default_tex_scale")]
    pub tex_scale: f32,
    #[serde(default = "default_ior")]
    pub ior: f32,
    #[serde(default)]
    pub transmission: f32,
    #[serde(default = "default_pattern")]
    pub pattern: String,
}

impl Default for MaterialDef {
    fn default() -> Self {
        Self {
            roughness: default_roughness(),
            metallic: 0.0,
            elevation: default_elevation(),
            emissive: 0.0,
            opacity: 1.0,
            bevel: default_bevel(),
            texture: default_texture(),
            bump: 0.0,
            tex_scale: default_tex_scale(),
            ior: default_ior(),
            transmission: 0.0,
            pattern: default_pattern(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightDef {
    #[serde(default)]
    pub x: f32,
    #[serde(default = "default_one")]
    pub y: f32,
    #[serde(default = "default_light_z")]
    pub z: f32,
    #[serde(default = "default_light_color")]
    pub color: String,
    #[serde(default = "default_one")]
    pub intensity: f32,
    #[serde(default = "default_light_radius")]
    pub radius: f32,
    #[serde(default = "default_light_kind")]
    pub kind: String,
}

impl Default for LightDef {
    fn default() -> Self {
        Self {
            x: 0.35,
            y: 0.55,
            z: default_light_z(),
            color: default_light_color(),
            intensity: 1.0,
            radius: default_light_radius(),
            kind: default_light_kind(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CsgDef {
    #[serde(default = "default_csg_op")]
    pub op: String,
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub k: f32,
    #[serde(default)]
    pub repeat_x: f32,
    #[serde(default)]
    pub repeat_y: f32,
    #[serde(default)]
    pub mirror_x: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LayoutDef {
    #[serde(default)]
    pub relation: String,
    #[serde(default)]
    pub target: String,
    #[serde(default)]
    pub gap: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeDef {
    pub id: String,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub z: f32,
    #[serde(default)]
    pub transform: Transform2D,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub params: serde_json::Map<String, serde_json::Value>,
    #[serde(default)]
    pub csg: Option<CsgDef>,
    #[serde(default)]
    pub fill: Option<String>,
    #[serde(default)]
    pub fill2: Option<String>,
    #[serde(default)]
    pub grad_angle_deg: f32,
    #[serde(default)]
    pub material: Option<usize>,
    #[serde(default)]
    pub layout: Option<LayoutDef>,
    #[serde(default = "default_softness")]
    pub softness: f32,
    #[serde(default)]
    pub label: String,
    #[serde(default = "default_one")]
    pub visible: f32,
    #[serde(default = "default_blend")]
    pub blend: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SceneGraph {
    #[serde(default)]
    pub meta: SceneMeta,
    #[serde(default)]
    pub palette: Vec<String>,
    #[serde(default)]
    pub materials: Vec<MaterialDef>,
    #[serde(default)]
    pub lights: Vec<LightDef>,
    #[serde(default)]
    pub nodes: Vec<NodeDef>,
    #[serde(default)]
    pub camera: Option<Camera3D>,
}

impl SceneGraph {
    pub fn validate(&self, width: u32, height: u32) -> Result<(), String> {
        if !(MIN_DIM..=MAX_DIM).contains(&width) || !(MIN_DIM..=MAX_DIM).contains(&height) {
            return Err(format!(
                "Invalid resolution {width}x{height}; must be within [{MIN_DIM}, {MAX_DIM}]."
            ));
        }
        if self.nodes.len() > MAX_NODES {
            return Err(format!("Too many nodes: {} > {MAX_NODES}", self.nodes.len()));
        }
        if self.palette.len() > MAX_PALETTE {
            return Err(format!("Palette too large: {} > {MAX_PALETTE}", self.palette.len()));
        }
        if self.materials.len() > MAX_MATERIALS {
            return Err(format!("Too many materials: {} > {MAX_MATERIALS}", self.materials.len()));
        }
        if self.lights.len() > MAX_LIGHTS {
            return Err(format!("Too many lights: {} > {MAX_LIGHTS}", self.lights.len()));
        }
        check_finite("meta.ambient", self.meta.ambient)?;
        check_finite("meta.grain", self.meta.grain)?;
        check_finite("meta.vignette", self.meta.vignette)?;
        check_finite("meta.bloom", self.meta.bloom)?;
        check_finite("meta.exposure", self.meta.exposure)?;
        check_finite("meta.dof", self.meta.dof)?;
        check_finite("meta.focus_z", self.meta.focus_z)?;
        check_finite("meta.bloom_threshold", self.meta.bloom_threshold)?;
        check_finite("meta.gi", self.meta.gi)?;

        for m in &self.materials {
            check_finite("material.roughness", m.roughness)?;
            check_finite("material.metallic", m.metallic)?;
            check_finite("material.elevation", m.elevation)?;
            check_finite("material.emissive", m.emissive)?;
            check_finite("material.opacity", m.opacity)?;
            check_finite("material.bevel", m.bevel)?;
            check_finite("material.bump", m.bump)?;
            check_finite("material.tex_scale", m.tex_scale)?;
            check_finite("material.ior", m.ior)?;
            check_finite("material.transmission", m.transmission)?;
        }
        if let Some(ref cam) = self.camera {
            for v in cam.pos {
                check_finite("camera.pos", v)?;
            }
            for v in cam.look_at {
                check_finite("camera.look_at", v)?;
            }
            check_finite("camera.fov_deg", cam.fov_deg)?;
        }
        for l in &self.lights {
            check_finite("light.x", l.x)?;
            check_finite("light.y", l.y)?;
            check_finite("light.z", l.z)?;
            check_finite("light.intensity", l.intensity)?;
            check_finite("light.radius", l.radius)?;
        }

        let mut ids: HashMap<&str, usize> = HashMap::with_capacity(self.nodes.len());
        for (idx, n) in self.nodes.iter().enumerate() {
            if n.id.trim().is_empty() {
                return Err(format!("Node at index {idx} has empty id."));
            }
            if ids.insert(n.id.as_str(), idx).is_some() {
                return Err(format!("Duplicate node id '{}'.", n.id));
            }
            check_finite("z", n.z)?;
            check_finite("softness", n.softness)?;
            check_finite("visible", n.visible)?;
            check_finite("grad_angle_deg", n.grad_angle_deg)?;
            check_finite("tx", n.transform.tx)?;
            check_finite("ty", n.transform.ty)?;
            check_finite("rot_deg", n.transform.rot_deg)?;
            check_finite("sx", n.transform.sx)?;
            check_finite("sy", n.transform.sy)?;
            if let Some(ref csg) = n.csg {
                check_finite("csg.k", csg.k)?;
                check_finite("csg.repeat_x", csg.repeat_x)?;
                check_finite("csg.repeat_y", csg.repeat_y)?;
            }
            if let Some(ref lay) = n.layout {
                check_finite("layout.gap", lay.gap)?;
            }
            if let Some(pr) = n.transform.polar_r {
                check_finite("polar_r", pr)?;
            }
            if let Some(pt) = n.transform.polar_theta_deg {
                check_finite("polar_theta_deg", pt)?;
            }
            if n.kind == "sdf_polygon" {
                if let Some(arr) = n.params.get("points").and_then(|v| v.as_array()) {
                    if arr.len() > MAX_POLY_VERTS {
                        return Err(format!(
                            "Node '{}' polygon has {} vertices (max {MAX_POLY_VERTS}).",
                            n.id,
                            arr.len()
                        ));
                    }
                }
            }
        }

        // Check parent DAG cycles
        for n in &self.nodes {
            if let Some(ref parent) = n.parent {
                if !ids.contains_key(parent.as_str()) {
                    return Err(format!("Node '{}' references missing parent '{}'.", n.id, parent));
                }
                let mut seen = HashSet::new();
                seen.insert(n.id.as_str());
                let mut cur = Some(parent.as_str());
                while let Some(pid) = cur {
                    if !seen.insert(pid) {
                        return Err(format!("Cycle detected in parent hierarchy at '{}'.", pid));
                    }
                    let pidx = ids[pid];
                    cur = self.nodes[pidx].parent.as_deref();
                }
            }
        }

        Ok(())
    }
}

#[inline]
fn check_finite(label: &str, v: f32) -> Result<(), String> {
    if !v.is_finite() {
        return Err(format!("Non-finite float in '{label}': {v}"));
    }
    Ok(())
}
