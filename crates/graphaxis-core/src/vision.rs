//! Pure-Rust sub-pixel edge-aligned vision engine (0 MB VRAM, zero OpenCV/PyTorch).
//!
//! Provides:
//! - `rgb_guided_filter`: O(N) 3-channel RGB Color Guided Filter (He et al. 2010)
//! - `point_segment_fullres`: Full-resolution minimax geodesic-barrier Dijkstra + edge-hugging + guided matte
//! - `refine_dark_panels_fullres`: Connected-component pruning + trench-bounded glossy glare completion + guided matte

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

#[inline]
fn srgb_to_linear(c: u8) -> f32 {
    let v = c as f32 / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Björn Ottosson exact sRGB -> OKLab `(L, a, b)` conversion (a, b scaled by 2.2 for perceptual parity).
#[inline]
fn rgb_u8_to_oklab(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let lr = srgb_to_linear(r);
    let lg = srgb_to_linear(g);
    let lb = srgb_to_linear(b);

    let l = 0.41222147 * lr + 0.53633255 * lg + 0.05144599 * lb;
    let m = 0.2119035 * lr + 0.6806995 * lg + 0.10739696 * lb;
    let s = 0.08830246 * lr + 0.28171884 * lg + 0.6299787 * lb;

    let l_ = l.max(0.0).cbrt();
    let m_ = m.max(0.0).cbrt();
    let s_ = s.max(0.0).cbrt();

    let ol = 0.21045426 * l_ + 0.7936178 * m_ - 0.00407205 * s_;
    let oa = (1.9779985 * l_ - 2.4285922 * m_ + 0.4505937 * s_) * 2.2;
    let ob = (0.02590404 * l_ + 0.78277177 * m_ - 0.80867577 * s_) * 2.2;
    (ol, oa, ob)
}

/// O(N) separable sliding-window box mean (clamped border padding).
fn box_mean(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let r = radius as isize;
    let mut tmp = vec![0.0f32; w * h];
    let mut out = vec![0.0f32; w * h];
    let win = (2 * radius + 1) as f32;

    // Horizontal pass
    for y in 0..h {
        let row = y * w;
        let mut acc = 0.0f32;
        for dx in -r..=r {
            let sx = dx.clamp(0, w as isize - 1) as usize;
            acc += src[row + sx];
        }
        tmp[row] = acc / win;
        for x in 1..w {
            let add_x = (x as isize + r).clamp(0, w as isize - 1) as usize;
            let rem_x = (x as isize - r - 1).clamp(0, w as isize - 1) as usize;
            acc += src[row + add_x] - src[row + rem_x];
            tmp[row + x] = acc / win;
        }
    }

    // Vertical pass
    for x in 0..w {
        let mut acc = 0.0f32;
        for dy in -r..=r {
            let sy = dy.clamp(0, h as isize - 1) as usize;
            acc += tmp[sy * w + x];
        }
        out[x] = acc / win;
        for y in 1..h {
            let add_y = (y as isize + r).clamp(0, h as isize - 1) as usize;
            let rem_y = (y as isize - r - 1).clamp(0, h as isize - 1) as usize;
            acc += tmp[add_y * w + x] - tmp[rem_y * w + x];
            out[y * w + x] = acc / win;
        }
    }
    out
}

/// Exact O(N) 3-channel RGB Color Guided Filter (He et al. 2010).
/// Aligns soft mask edges strictly to physical sub-pixel RGB boundaries.
pub fn rgb_guided_filter(
    rgb: &[u8],
    p: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    eps: f32,
) -> Result<Vec<f32>, String> {
    let n = w.checked_mul(h).ok_or_else(|| "Overflow in image dims".to_string())?;
    if n == 0 || rgb.len() < n * 3 || p.len() < n {
        return Err("Invalid buffer size for rgb_guided_filter".to_string());
    }
    let eps_c = eps.max(1e-6);

    let mut ir = vec![0.0f32; n];
    let mut ig = vec![0.0f32; n];
    let mut ib = vec![0.0f32; n];
    let mut irr = vec![0.0f32; n];
    let mut irg = vec![0.0f32; n];
    let mut irb = vec![0.0f32; n];
    let mut igg = vec![0.0f32; n];
    let mut igb = vec![0.0f32; n];
    let mut ibb = vec![0.0f32; n];
    let mut irp = vec![0.0f32; n];
    let mut igp = vec![0.0f32; n];
    let mut ibp = vec![0.0f32; n];

    for i in 0..n {
        let r = rgb[i * 3] as f32 / 255.0;
        let g = rgb[i * 3 + 1] as f32 / 255.0;
        let b = rgb[i * 3 + 2] as f32 / 255.0;
        let pv = p[i];
        ir[i] = r;
        ig[i] = g;
        ib[i] = b;
        irr[i] = r * r;
        irg[i] = r * g;
        irb[i] = r * b;
        igg[i] = g * g;
        igb[i] = g * b;
        ibb[i] = b * b;
        irp[i] = r * pv;
        igp[i] = g * pv;
        ibp[i] = b * pv;
    }

    let mr = box_mean(&ir, w, h, radius);
    let mg = box_mean(&ig, w, h, radius);
    let mb = box_mean(&ib, w, h, radius);
    let mp = box_mean(&p[..n], w, h, radius);

    let mrr = box_mean(&irr, w, h, radius);
    let mrg = box_mean(&irg, w, h, radius);
    let mrb = box_mean(&irb, w, h, radius);
    let mgg = box_mean(&igg, w, h, radius);
    let mgb = box_mean(&igb, w, h, radius);
    let mbb = box_mean(&ibb, w, h, radius);

    let mrp = box_mean(&irp, w, h, radius);
    let mgp = box_mean(&igp, w, h, radius);
    let mbp = box_mean(&ibp, w, h, radius);

    let mut ar = vec![0.0f32; n];
    let mut ag = vec![0.0f32; n];
    let mut ab = vec![0.0f32; n];
    let mut bb = vec![0.0f32; n];

    for i in 0..n {
        let r0 = mr[i];
        let g0 = mg[i];
        let b0 = mb[i];
        let p0 = mp[i];

        // Symmetric 3x3 covariance + eps * I
        let s00 = mrr[i] - r0 * r0 + eps_c;
        let s01 = mrg[i] - r0 * g0;
        let s02 = mrb[i] - r0 * b0;
        let s11 = mgg[i] - g0 * g0 + eps_c;
        let s12 = mgb[i] - g0 * b0;
        let s22 = mbb[i] - b0 * b0 + eps_c;

        // Cofactors
        let c00 = s11 * s22 - s12 * s12;
        let c01 = -(s01 * s22 - s12 * s02);
        let c02 = s01 * s12 - s11 * s02;
        let c11 = s00 * s22 - s02 * s02;
        let c12 = -(s00 * s12 - s01 * s02);
        let c22 = s00 * s11 - s01 * s01;

        let det = (s00 * c00 + s01 * c01 + s02 * c02).max(1e-12);
        let inv_det = 1.0 / det;

        let cov_r = mrp[i] - r0 * p0;
        let cov_g = mgp[i] - g0 * p0;
        let cov_b = mbp[i] - b0 * p0;

        let a0 = (c00 * cov_r + c01 * cov_g + c02 * cov_b) * inv_det;
        let a1 = (c01 * cov_r + c11 * cov_g + c12 * cov_b) * inv_det;
        let a2 = (c02 * cov_r + c12 * cov_g + c22 * cov_b) * inv_det;

        ar[i] = a0;
        ag[i] = a1;
        ab[i] = a2;
        bb[i] = p0 - (a0 * r0 + a1 * g0 + a2 * b0);
    }

    let mar = box_mean(&ar, w, h, radius);
    let mag = box_mean(&ag, w, h, radius);
    let mab = box_mean(&ab, w, h, radius);
    let mbb_out = box_mean(&bb, w, h, radius);

    let mut q = vec![0.0f32; n];
    for i in 0..n {
        let v = mar[i] * ir[i] + mag[i] * ig[i] + mab[i] * ib[i] + mbb_out[i];
        q[i] = v.clamp(0.0, 1.0);
    }
    Ok(q)
}

fn compute_sobel_grad(l_buf: &[f32], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let mut grad = vec![0.0f32; n];
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let p00 = l_buf[ym * w + xm];
            let p01 = l_buf[ym * w + x];
            let p02 = l_buf[ym * w + xp];
            let p10 = l_buf[y * w + xm];
            let p12 = l_buf[y * w + xp];
            let p20 = l_buf[yp * w + xm];
            let p21 = l_buf[yp * w + x];
            let p22 = l_buf[yp * w + xp];
            let gx = (p02 + 2.0 * p12 + p22) - (p00 + 2.0 * p10 + p20);
            let gy = (p20 + 2.0 * p21 + p22) - (p00 + 2.0 * p01 + p02);
            grad[y * w + x] = (gx * gx + gy * gy).sqrt();
        }
    }
    // Fast 99th-percentile normalization via coarse sampling
    let step = (n / 8192).max(1);
    let mut sample: Vec<f32> = grad.iter().step_by(step).copied().collect();
    if sample.is_empty() {
        return grad;
    }
    sample.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let p99 = sample[((sample.len() - 1) * 99) / 100].max(1e-5);
    for g in &mut grad {
        *g = (*g / p99).clamp(0.0, 1.0);
    }
    grad
}

#[derive(Clone, Copy)]
struct HeapItem {
    cost: f32,
    idx: usize,
    ref_idx: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.partial_cmp(&self.cost).unwrap_or(Ordering::Equal)
    }
}

fn run_minimax_dijkstra(
    lab_l: &[f32],
    lab_a: &[f32],
    lab_b: &[f32],
    grad: &[f32],
    w: usize,
    h: usize,
    seeds: &[(usize, usize)],
    max_cost: f32,
    edge_weight: f32,
) -> (Vec<f32>, Vec<(f32, f32, f32)>) {
    let n = w * h;
    let mut dist = vec![1e9f32; n];
    let mut refs = Vec::with_capacity(seeds.len());
    let mut pq = BinaryHeap::new();
    let eff_edge = edge_weight.clamp(0.0, 2.0);

    for (ridx, &(sy, sx)) in seeds.iter().enumerate() {
        let mut ls = Vec::with_capacity(9);
        let mut as_ = Vec::with_capacity(9);
        let mut bs = Vec::with_capacity(9);
        for dy in -1isize..=1 {
            let y = (sy as isize + dy).clamp(0, h as isize - 1) as usize;
            for dx in -1isize..=1 {
                let x = (sx as isize + dx).clamp(0, w as isize - 1) as usize;
                let k = y * w + x;
                ls.push(lab_l[k]);
                as_.push(lab_a[k]);
                bs.push(lab_b[k]);
            }
        }
        ls.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        as_.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        bs.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        let mid = ls.len() / 2;
        refs.push((ls[mid], as_[mid], bs[mid]));
        let sidx = sy * w + sx;
        dist[sidx] = 0.0;
        pq.push(HeapItem { cost: 0.0, idx: sidx, ref_idx: ridx });
    }

    while let Some(item) = pq.pop() {
        let u = item.idx;
        if item.cost > dist[u] + 1e-6 || item.cost > max_cost {
            continue;
        }
        let y = u / w;
        let x = u % w;
        let ul = lab_l[u];
        let ua = lab_a[u];
        let ub = lab_b[u];
        let (rl, ra, rb) = refs[item.ref_idx];

        let mut try_nb = |ny: usize, nx: usize| {
            let v = ny * w + nx;
            let vl = lab_l[v];
            let va = lab_a[v];
            let vb = lab_b[v];
            let dl = vl - ul;
            let da = va - ua;
            let db = vb - ub;
            let d_adj = (dl * dl + da * da + db * db).sqrt();
            let rdl = vl - rl;
            let rda = va - ra;
            let rdb = vb - rb;
            let d_ref = (rdl * rdl + rda * rda + rdb * rdb).sqrt();
            let g_wall = (grad[v] - 0.20).max(0.0) * eff_edge;
            let barrier = d_ref + d_adj * 0.65 + g_wall;
            let nd = barrier.max(item.cost) + 0.0004;
            if nd <= max_cost && nd < dist[v] {
                dist[v] = nd;
                pq.push(HeapItem { cost: nd, idx: v, ref_idx: item.ref_idx });
            }
        };
        if y > 0 { try_nb(y - 1, x); }
        if y + 1 < h { try_nb(y + 1, x); }
        if x > 0 { try_nb(y, x - 1); }
        if x + 1 < w { try_nb(y, x + 1); }
    }
    (dist, refs)
}

/// Fill enclosed holes strictly smaller than `max_hole_pixels` (avoids swallowing adjacent bright panels).
fn fill_small_holes(mask: &mut [u8], w: usize, h: usize, max_hole_pixels: usize) {
    let n = w * h;
    let mut visited = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut comp: Vec<usize> = Vec::new();

    for i in 0..n {
        if mask[i] != 0 || visited[i] {
            continue;
        }
        visited[i] = true;
        stack.clear();
        comp.clear();
        stack.push(i);
        let mut touches_border = false;
        while let Some(u) = stack.pop() {
            comp.push(u);
            let y = u / w;
            let x = u % w;
            if y == 0 || y + 1 == h || x == 0 || x + 1 == w {
                touches_border = true;
            }
            if y > 0 {
                let v = u - w;
                if mask[v] == 0 && !visited[v] { visited[v] = true; stack.push(v); }
            }
            if y + 1 < h {
                let v = u + w;
                if mask[v] == 0 && !visited[v] { visited[v] = true; stack.push(v); }
            }
            if x > 0 {
                let v = u - 1;
                if mask[v] == 0 && !visited[v] { visited[v] = true; stack.push(v); }
            }
            if x + 1 < w {
                let v = u + 1;
                if mask[v] == 0 && !visited[v] { visited[v] = true; stack.push(v); }
            }
        }
        if !touches_border && comp.len() <= max_hole_pixels {
            for &u in &comp {
                mask[u] = 1;
            }
        }
    }
}

/// Full-resolution SAM-style interactive point segmentation in pure Rust (0 MB VRAM).
/// Returns `(mask_u8, guided_alpha_f32)`.
pub fn point_segment_fullres(
    rgb: &[u8],
    w: usize,
    h: usize,
    pos_pts: &[(f32, f32)],
    neg_pts: &[(f32, f32)],
    threshold: f32,
    edge_weight: f32,
) -> Result<(Vec<u8>, Vec<f32>), String> {
    let n = w.checked_mul(h).ok_or_else(|| "Overflow in image dims".to_string())?;
    if n == 0 || rgb.len() < n * 3 || pos_pts.is_empty() {
        return Err("Invalid inputs for point_segment_fullres".to_string());
    }

    let mut lab_l = vec![0.0f32; n];
    let mut lab_a = vec![0.0f32; n];
    let mut lab_b = vec![0.0f32; n];
    for i in 0..n {
        let (l, a, b) = rgb_u8_to_oklab(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]);
        lab_l[i] = l;
        lab_a[i] = a;
        lab_b[i] = b;
    }
    let grad = compute_sobel_grad(&lab_l, w, h);

    let to_seeds = |pts: &[(f32, f32)]| -> Vec<(usize, usize)> {
        let max_abs = pts.iter().fold(0.0f32, |m, &(x, y)| m.max(x.abs()).max(y.abs()));
        let is_norm = max_abs <= 1.5;
        let wd = (w.saturating_sub(1)).max(1) as f32;
        let hd = (h.saturating_sub(1)).max(1) as f32;
        pts.iter()
            .map(|&(x, y)| {
                let nx = if is_norm { x } else { x / wd }.clamp(0.0, 1.0);
                let ny = if is_norm { y } else { y / hd }.clamp(0.0, 1.0);
                ((ny * hd).round() as usize, (nx * wd).round() as usize)
            })
            .collect()
    };

    let pos_seeds = to_seeds(pos_pts);
    let max_cost = threshold.clamp(0.05, 1.0) * 2.2;
    let (dist_pos, pos_refs) = run_minimax_dijkstra(&lab_l, &lab_a, &lab_b, &grad, w, h, &pos_seeds, max_cost, edge_weight);

    let mut mask = vec![0u8; n];
    if !neg_pts.is_empty() {
        let neg_seeds = to_seeds(neg_pts);
        let (dist_neg, _) = run_minimax_dijkstra(&lab_l, &lab_a, &lab_b, &grad, w, h, &neg_seeds, max_cost * 1.5, edge_weight);
        for i in 0..n {
            if dist_pos[i] <= max_cost && dist_pos[i] < dist_neg[i] {
                mask[i] = 1;
            }
        }
    } else {
        for i in 0..n {
            if dist_pos[i] <= max_cost {
                mask[i] = 1;
            }
        }
    }

    // Fill enclosed specular holes cleanly
    fill_small_holes(&mut mask, w, h, (n / 20).max(64));

    // Edge-hugging 2px seam snap: pull boundary right up to the exact dark stitching pixel
    // so there is NO 2-3 px black halo between the recolored panel and the white seam!
    let (ref_l, ref_a, ref_b) = pos_refs[0];
    let mut hug_thresh = threshold.clamp(0.08, 0.75) * 1.35 + 0.14;
    if ref_l < 0.35 {
        hug_thresh = hug_thresh.min(0.48);
    }
    for _pass in 0..3 {
        let snap = mask.clone();
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if snap[idx] != 0 {
                    continue;
                }
                let has_nb = (y > 0 && snap[idx - w] != 0)
                    || (y + 1 < h && snap[idx + w] != 0)
                    || (x > 0 && snap[idx - 1] != 0)
                    || (x + 1 < w && snap[idx + 1] != 0);
                if !has_nb {
                    continue;
                }
                let dl = lab_l[idx] - ref_l;
                let da = lab_a[idx] - ref_a;
                let db = lab_b[idx] - ref_b;
                let d_ref = (dl * dl + da * da + db * db).sqrt();
                if d_ref <= hug_thresh {
                    mask[idx] = 1;
                }
            }
        }
    }

    // Sub-pixel RGB Color Guided Filter for razor-crisp anti-aliased edge
    let p_f: Vec<f32> = mask.iter().map(|&v| v as f32).collect();
    let mut alpha = rgb_guided_filter(rgb, &p_f, w, h, 3, 1.5e-4)?;
    for i in 0..n {
        if alpha[i] < 0.06 {
            alpha[i] = 0.0;
            mask[i] = 0;
        } else {
            if alpha[i] > 0.88 {
                alpha[i] = 1.0;
            }
            mask[i] = if alpha[i] >= 0.45 { 1 } else { 0 };
        }
    }
    Ok((mask, alpha))
}

/// Full-resolution refinement for dark/black panel recoloring (e.g. soccer ball pentagons):
/// 1. Connected-component pruning removes stray bottom-rim threads/slivers.
/// 2. Stitching-trench & white-panel bounded BFS completes glossy sun/sky glare wedges
///    inside dark panels without ever crossing a white seam or dimming lower white hexagons.
/// 3. Sub-pixel RGB Color Guided Filter snaps the matte cleanly to the real seams.
pub fn refine_dark_panels_fullres(
    rgb: &[u8],
    core_mask: &[u8],
    roi_mask: &[u8],
    exclude_mask: &[u8],
    w: usize,
    h: usize,
) -> Result<Vec<f32>, String> {
    let n = w.checked_mul(h).ok_or_else(|| "Overflow in image dims".to_string())?;
    if n == 0 || rgb.len() < n * 3 || core_mask.len() < n || roi_mask.len() < n || exclude_mask.len() < n {
        return Err("Invalid buffer size for refine_dark_panels_fullres".to_string());
    }

    let mut l_buf = vec![0.0f32; n];
    let mut roi_area = 0usize;
    for i in 0..n {
        let (l, _, _) = rgb_u8_to_oklab(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]);
        l_buf[i] = l;
        if roi_mask[i] != 0 {
            roi_area += 1;
        }
    }
    let l_blur_env = box_mean(&l_buf, w, h, 24);
    let grad = compute_sobel_grad(&l_buf, w, h);

    // Phase A: Prune tiny disconnected slivers/threads (kills stray bottom-rim pink pixels!)
    let min_comp = (roi_area / 450).max(40);
    let mut clean_core = vec![0u8; n];
    let mut visited = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut comp: Vec<usize> = Vec::new();
    for i in 0..n {
        if visited[i] || core_mask[i] == 0 || roi_mask[i] == 0 || exclude_mask[i] != 0 {
            continue;
        }
        visited[i] = true;
        stack.clear();
        comp.clear();
        stack.push(i);
        while let Some(u) = stack.pop() {
            comp.push(u);
            let y = u / w;
            let x = u % w;
            if y > 0 {
                let v = u - w;
                if !visited[v] && core_mask[v] != 0 && roi_mask[v] != 0 && exclude_mask[v] == 0 {
                    visited[v] = true; stack.push(v);
                }
            }
            if y + 1 < h {
                let v = u + w;
                if !visited[v] && core_mask[v] != 0 && roi_mask[v] != 0 && exclude_mask[v] == 0 {
                    visited[v] = true; stack.push(v);
                }
            }
            if x > 0 {
                let v = u - 1;
                if !visited[v] && core_mask[v] != 0 && roi_mask[v] != 0 && exclude_mask[v] == 0 {
                    visited[v] = true; stack.push(v);
                }
            }
            if x + 1 < w {
                let v = u + 1;
                if !visited[v] && core_mask[v] != 0 && roi_mask[v] != 0 && exclude_mask[v] == 0 {
                    visited[v] = true; stack.push(v);
                }
            }
        }
        if comp.len() >= min_comp {
            for &u in &comp {
                clean_core[u] = 1;
            }
        }
    }

    // Phase A2: Morphological opening (radius 4) removes thin recessed stitching-seam leaks
    // (e.g. 6-7 px dark shadow creases between white hexagons) while preserving full pentagons.
    let open_r = 4usize;
    let mut dist_erode = clean_core.clone();
    for _ in 0..open_r {
        let prev = dist_erode.clone();
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if prev[idx] == 0 {
                    continue;
                }
                let ok_nb = y > 0
                    && y + 1 < h
                    && x > 0
                    && x + 1 < w
                    && prev[idx - 1] != 0
                    && prev[idx + 1] != 0
                    && prev[idx - w] != 0
                    && prev[idx + w] != 0;
                if !ok_nb {
                    dist_erode[idx] = 0;
                }
            }
        }
    }
    // Re-filter surviving eroded components and geodesically dilate back inside clean_core
    let mut opened_core = vec![0u8; n];
    visited.fill(false);
    for i in 0..n {
        if visited[i] || dist_erode[i] == 0 {
            continue;
        }
        visited[i] = true;
        stack.clear();
        comp.clear();
        stack.push(i);
        while let Some(u) = stack.pop() {
            comp.push(u);
            let y = u / w;
            let x = u % w;
            if y > 0 {
                let v = u - w;
                if !visited[v] && dist_erode[v] != 0 { visited[v] = true; stack.push(v); }
            }
            if y + 1 < h {
                let v = u + w;
                if !visited[v] && dist_erode[v] != 0 { visited[v] = true; stack.push(v); }
            }
            if x > 0 {
                let v = u - 1;
                if !visited[v] && dist_erode[v] != 0 { visited[v] = true; stack.push(v); }
            }
            if x + 1 < w {
                let v = u + 1;
                if !visited[v] && dist_erode[v] != 0 { visited[v] = true; stack.push(v); }
            }
        }
        if comp.len() >= (min_comp / 2).max(20) {
            for &u in &comp {
                opened_core[u] = 1;
            }
        }
    }
    // Fall back to clean_core if all components were intentionally thin (e.g. small synthetic panels)
    let has_opened = opened_core.iter().any(|&v| v != 0);
    if has_opened {
        for _ in 0..(open_r + 1) {
            let prev = opened_core.clone();
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    if prev[idx] != 0 || clean_core[idx] == 0 {
                        continue;
                    }
                    let has_nb = (y > 0 && prev[idx - w] != 0)
                        || (y + 1 < h && prev[idx + w] != 0)
                        || (x > 0 && prev[idx - 1] != 0)
                        || (x + 1 < w && prev[idx + 1] != 0);
                    if has_nb && grad[idx] <= 0.48 {
                        opened_core[idx] = 1;
                    }
                }
            }
        }
    } else {
        opened_core = clean_core;
    }

    // Phase B: Trench-bounded glossy specular glare completion seeded from the OUTER BOUNDARY
    // of opened_core so the BFS walks freely from panel edges into adjacent glare wedges!
    let mut grown = opened_core.clone();
    let mut q: VecDeque<(usize, u16)> = VecDeque::new();
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let idx = y * w + x;
            if opened_core[idx] == 0 {
                continue;
            }
            if opened_core[idx - 1] == 0
                || opened_core[idx + 1] == 0
                || opened_core[idx - w] == 0
                || opened_core[idx + w] == 0
            {
                q.push_back((idx, 0));
            }
        }
    }

    let max_steps: u16 = 56;
    while let Some((u, step)) = q.pop_front() {
        if step >= max_steps {
            continue;
        }
        let y = u / w;
        let x = u % w;
        let lu = l_buf[u];
        let mut try_expand = |v: usize| {
            if grown[v] != 0 || roi_mask[v] == 0 || exclude_mask[v] != 0 {
                return;
            }
            let lv = l_buf[v];
            if lv > 0.825 {
                return;
            }
            // Reject hard intensity jumps across seams (inside a smooth glare ramp |dL| is tiny)
            if (lv - lu).abs() > 0.055 {
                return;
            }
            // True 2-sided stitching-trench valley detector (H, V, D1, D2 spans of 3 px)
            // Never fires on monotonic upward glare ramps inside glossy dark panels.
            let vx = v % w;
            let vy = v / w;
            let span: usize = 3;
            let is_valley = |y1: usize, x1: usize, y2: usize, x2: usize| -> bool {
                (l_buf[y1 * w + x1] - lv) > 0.045 && (l_buf[y2 * w + x2] - lv) > 0.045
            };
            let is_trench = lv > 0.40
                && ((vx >= span && vx + span < w && is_valley(vy, vx - span, vy, vx + span))
                    || (vy >= span && vy + span < h && is_valley(vy - span, vx, vy + span, vx))
                    || (vx >= span
                        && vx + span < w
                        && vy >= span
                        && vy + span < h
                        && (is_valley(vy - span, vx - span, vy + span, vx + span)
                            || is_valley(vy - span, vx + span, vy + span, vx - span))));
            // Tight Sobel wall blocks crossing white stitching seams into sunlit white hexagons
            if is_trench || grad[v] > 0.22 {
                return;
            }
            // Protect dim lower-rim white hexagons: only absorb bright glare where surrounding scene is sunlit
            if lv > 0.58 && l_blur_env[v] < 0.60 {
                return;
            }
            grown[v] = 1;
            q.push_back((v, step + 1));
        };
        if y > 0 { try_expand(u - w); }
        if y + 1 < h { try_expand(u + w); }
        if x > 0 { try_expand(u - 1); }
        if x + 1 < w { try_expand(u + 1); }
    }

    // Seal tiny enclosed bright specular centers inside glossy black panels (< 2% image area)
    fill_small_holes(&mut grown, w, h, (n / 50).max(48));

    // Phase C: Sub-pixel RGB Color Guided Filter strictly clipped to ROI & !exclude
    let p_f: Vec<f32> = grown.iter().map(|&v| v as f32).collect();
    let mut alpha = rgb_guided_filter(rgb, &p_f, w, h, 3, 1.5e-4)?;
    for i in 0..n {
        if roi_mask[i] == 0 || exclude_mask[i] != 0 {
            alpha[i] = 0.0;
        } else {
            let y = i / w;
            let x = i % w;
            let is_interior = y > 0
                && y + 1 < h
                && x > 0
                && x + 1 < w
                && grown[i] != 0
                && grown[i - 1] != 0
                && grown[i + 1] != 0
                && grown[i - w] != 0
                && grown[i + w] != 0;
            if is_interior && l_buf[i] <= 0.855 {
                alpha[i] = alpha[i].max(0.88);
            }
            if alpha[i] < 0.08 {
                alpha[i] = 0.0;
            } else if alpha[i] > 0.84 {
                alpha[i] = 1.0;
            }
        }
    }
    Ok(alpha)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rgb_guided_filter_preserves_sharp_edge() {
        let w = 48usize;
        let h = 48usize;
        let mut rgb = vec![0u8; w * h * 3];
        let mut p = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if x >= 24 {
                    rgb[i * 3] = 240;
                    rgb[i * 3 + 1] = 240;
                    rgb[i * 3 + 2] = 245;
                    p[i] = 1.0;
                } else {
                    rgb[i * 3] = 18;
                    rgb[i * 3 + 1] = 20;
                    rgb[i * 3 + 2] = 30;
                }
            }
        }
        let q = rgb_guided_filter(&rgb, &p, w, h, 3, 1e-4).expect("guided ok");
        assert!(q[24 * w + 10] < 0.05);
        assert!(q[24 * w + 38] > 0.95);
        assert!(q[24 * w + 23] < 0.20, "left edge leaked: {}", q[24 * w + 23]);
        assert!(q[24 * w + 24] > 0.80, "right edge blurred: {}", q[24 * w + 24]);
    }

    #[test]
    fn test_point_segment_fullres_basic() {
        let w = 64usize;
        let h = 64usize;
        let mut rgb = vec![240u8; w * h * 3];
        for y in 18..46 {
            for x in 18..46 {
                let i = (y * w + x) * 3;
                rgb[i] = 15;
                rgb[i + 1] = 18;
                rgb[i + 2] = 28;
            }
        }
        let (mask, alpha) = point_segment_fullres(&rgb, w, h, &[(0.5, 0.5)], &[(0.1, 0.1)], 0.28, 1.4).expect("seg ok");
        assert_eq!(mask[32 * w + 32], 1);
        assert_eq!(mask[5 * w + 5], 0);
        assert!(alpha[32 * w + 32] > 0.95);
        assert!(alpha[5 * w + 5] < 0.01);
    }
}
