//! The camera. Godot's conventions on purpose — Y up, -Z forward, yaw about Y, pitch about X —
//! so a `--pos= --yaw= --pitch=` from a Godot probe frames the same view here.

use glam::{Mat4, Quat, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    /// About the view axis, radians (Godot's `rotation.z`): the toadstool's whisper.
    pub roll: f32,
    /// Vertical field of view, radians. The Godot game's is 70 degrees.
    pub fov: f32,
    pub near: f32,
    /// A pose the camera takes outright instead of yaw and pitch (the sleeper's: lying on a
    /// side rolls the view, which yaw and pitch cannot say). None: yaw and pitch.
    pub pose: Option<Quat>,
}

impl Default for Camera {
    fn default() -> Self {
        Camera { pos: Vec3::new(0.0, 10.0, 0.0), yaw: 0.0, pitch: 0.0, roll: 0.0, fov: 70f32.to_radians(), near: 0.08, pose: None }
    }
}

impl Camera {
    pub fn rotation(&self) -> Quat {
        if let Some(q) = self.pose {
            return q;
        }
        // Godot's YXZ Euler order.
        Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch) * Quat::from_rotation_z(self.roll)
    }
    pub fn forward(&self) -> Vec3 {
        self.rotation() * Vec3::NEG_Z
    }
    pub fn right(&self) -> Vec3 {
        self.rotation() * Vec3::X
    }
    pub fn view(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.rotation(), self.pos).inverse()
    }
    /// Reverse-Z, infinite far plane: depth 1 at the near plane, 0 at infinity. The precision
    /// sits where a 1 km island needs it and nothing is ever clipped by a far plane.
    pub fn proj(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_infinite_reverse_rh(self.fov, aspect, self.near)
    }
}
