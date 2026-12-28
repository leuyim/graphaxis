//! Hex, sRGB, linear RGB, OKLCH conversions and WCAG contrast helpers.

#[inline]
pub fn parse_hex_rgba(s: &str) -> Option<[f32; 4]> {
    let h = s.trim().strip_prefix('#').unwrap_or(s.trim());
    let (r, g, b, a) = match h.len() {
        3 => {
            let r = u8::from_str_radix(&h[0..1], 16).ok()? * 17;
            let g = u8::from_str_radix(&h[1..2], 16).ok()? * 17;
            let b = u8::from_str_radix(&h[2..3], 16).ok()? * 17;
            (r, g, b, 255u8)
        }
        4 => {
            let r = u8::from_str_radix(&h[0..1], 16).ok()? * 17;
            let g = u8::from_str_radix(&h[1..2], 16).ok()? * 17;
            let b = u8::from_str_radix(&h[2..3], 16).ok()? * 17;
            let a = u8::from_str_radix(&h[3..4], 16).ok()? * 17;
            (r, g, b, a)
        }
        6 => {
            let r = u8::from_str_radix(&h[0..2], 16).ok()?;
            let g = u8::from_str_radix(&h[2..4], 16).ok()?;
            let b = u8::from_str_radix(&h[4..6], 16).ok()?;
            (r, g, b, 255u8)
        }
        8 => {
            let r = u8::from_str_radix(&h[0..2], 16).ok()?;
            let g = u8::from_str_radix(&h[2..4], 16).ok()?;
            let b = u8::from_str_radix(&h[4..6], 16).ok()?;
            let a = u8::from_str_radix(&h[6..8], 16).ok()?;
            (r, g, b, a)
        }
        _ => return None,
    };
    Some([
        r as f32 / 255.0,
        g as f32 / 255.0,
        b as f32 / 255.0,
        a as f32 / 255.0,
    ])
}

#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    if !c.is_finite() {
        return 0.0;
    }
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
pub fn relative_luminance(srgb: [f32; 3]) -> f32 {
    0.2126 * srgb_to_linear(srgb[0])
        + 0.7152 * srgb_to_linear(srgb[1])
        + 0.0722 * srgb_to_linear(srgb[2])
}

#[inline]
pub fn wcag_contrast(a: [f32; 3], b: [f32; 3]) -> f32 {
    let la = relative_luminance(a);
    let lb = relative_luminance(b);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

/// Converts OKLCH (L in 0..1, C ~0..0.4, H in degrees) -> sRGB [0..1].
pub fn oklch_to_srgb(l: f32, c: f32, h_deg: f32) -> [f32; 3] {
    let h = h_deg.to_radians();
    let a = c * h.cos();
    let b = c * h.sin();

    let l_ = l + 0.3963377774 * a + 0.2158037573 * b;
    let m_ = l - 0.1055613458 * a - 0.0638541728 * b;
    let s_ = l - 0.0894841775 * a - 1.2914855480 * b;

    let l3 = l_ * l_ * l_;
    let m3 = m_ * m_ * m_;
    let s3 = s_ * s_ * s_;

    let r = 4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3;
    let g = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3;
    let bl = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3;

    [linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(bl)]
}

pub fn parse_color(spec: &str) -> Option<[f32; 4]> {
    let s = spec.trim();
    if let Some(inner) = s.strip_prefix("oklch(").and_then(|t| t.strip_suffix(')')) {
        let parts: Vec<&str> = inner
            .split(|ch: char| ch == ',' || ch.is_whitespace())
            .filter(|t| !t.is_empty())
            .collect();
        if parts.len() >= 3 {
            let l: f32 = parts[0].trim_end_matches('%').parse().ok()?;
            let l = if parts[0].ends_with('%') { l / 100.0 } else { l };
            let c: f32 = parts[1].parse().ok()?;
            let h: f32 = parts[2].parse().ok()?;
            if !l.is_finite() || !c.is_finite() || !h.is_finite() {
                return None;
            }
            let rgb = oklch_to_srgb(l.clamp(0.0, 1.0), c.max(0.0), h);
            let a: f32 = if parts.len() >= 4 {
                parts[3].trim_start_matches('/').parse().unwrap_or(1.0)
            } else {
                1.0
            };
            let a = if a.is_finite() { a } else { 1.0 };
            return Some([rgb[0], rgb[1], rgb[2], a.clamp(0.0, 1.0)]);
        }
        return None;
    }
    parse_hex_rgba(s)
}
