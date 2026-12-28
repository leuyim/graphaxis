//! Normalized centered Cartesian coordinates and affine Mat3x3 transforms.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
    #[inline]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y
    }
    #[inline]
    pub fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y).sqrt()
    }
    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self { x: self.x - o.x, y: self.y - o.y }
    }
    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self { x: self.x + o.x, y: self.y + o.y }
    }
    #[inline]
    pub fn mul(self, s: f32) -> Self {
        Self { x: self.x * s, y: self.y * s }
    }
}

/// 2D affine matrix stored in row-major order:
/// [ m00 m01 tx ]
/// [ m10 m11 ty ]
/// [  0   0   1 ]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat3 {
    pub m00: f32,
    pub m01: f32,
    pub tx: f32,
    pub m10: f32,
    pub m11: f32,
    pub ty: f32,
}

impl Mat3 {
    pub const IDENTITY: Self = Self {
        m00: 1.0,
        m01: 0.0,
        tx: 0.0,
        m10: 0.0,
        m11: 1.0,
        ty: 0.0,
    };

    #[inline]
    pub fn from_trs(tx: f32, ty: f32, rot_deg: f32, sx: f32, sy: f32) -> Self {
        let rad = rot_deg.to_radians();
        let (s, c) = rad.sin_cos();
        Self {
            m00: c * sx,
            m01: -s * sy,
            tx,
            m10: s * sx,
            m11: c * sy,
            ty,
        }
    }

    #[inline]
    pub fn mul(self, b: Self) -> Self {
        Self {
            m00: self.m00 * b.m00 + self.m01 * b.m10,
            m01: self.m00 * b.m01 + self.m01 * b.m11,
            tx: self.m00 * b.tx + self.m01 * b.ty + self.tx,
            m10: self.m10 * b.m00 + self.m11 * b.m10,
            m11: self.m10 * b.m01 + self.m11 * b.m11,
            ty: self.m10 * b.tx + self.m11 * b.ty + self.ty,
        }
    }

    #[inline]
    pub fn inverse(self) -> Option<Self> {
        let det = self.m00 * self.m11 - self.m01 * self.m10;
        if det.abs() < 1e-8 || !det.is_finite() {
            return None;
        }
        let inv_det = 1.0 / det;
        let m00 = self.m11 * inv_det;
        let m01 = -self.m01 * inv_det;
        let m10 = -self.m10 * inv_det;
        let m11 = self.m00 * inv_det;
        let tx = -(m00 * self.tx + m01 * self.ty);
        let ty = -(m10 * self.tx + m11 * self.ty);
        Some(Self { m00, m01, tx, m10, m11, ty })
    }

    #[inline]
    pub fn apply(self, p: Vec2) -> Vec2 {
        Vec2 {
            x: self.m00 * p.x + self.m01 * p.y + self.tx,
            y: self.m10 * p.x + self.m11 * p.y + self.ty,
        }
    }

    #[inline]
    pub fn min_scale(self) -> f32 {
        let sx = (self.m00 * self.m00 + self.m10 * self.m10).sqrt();
        let sy = (self.m01 * self.m01 + self.m11 * self.m11).sqrt();
        sx.min(sy).max(1e-4)
    }
}

/// Exact pixel -> normalized centered Cartesian mapping shared across ALL backends.
#[inline]
pub fn pixel_to_cartesian(px: u32, py: u32, width: u32, height: u32) -> Vec2 {
    let aspect = width as f32 / height as f32;
    let x = ((px as f32 + 0.5) / width as f32 * 2.0 - 1.0) * aspect;
    let y = 1.0 - (py as f32 + 0.5) / height as f32 * 2.0;
    Vec2 { x, y }
}

/// Polar (r, theta_deg) -> Cartesian (x, y).
#[inline]
pub fn polar_to_cartesian(r: f32, theta_deg: f32) -> Vec2 {
    let rad = theta_deg.to_radians();
    Vec2 {
        x: r * rad.cos(),
        y: r * rad.sin(),
    }
}
