use crate::collision::{CapsuleHit, WorldCollider};

/// 角色胶囊碰撞半径（米），适配 `0.5 m` 体素并可轻松穿过 2 格宽（`1.0 m`）门洞。
pub const CHARACTER_RADIUS: f32 = 0.35;
/// 角色胶囊总高度（米），适配 4 格高（`2.0 m`）门洞。
pub const CHARACTER_HEIGHT: f32 = 1.75;
/// 角色眼高（米）。
pub const CHARACTER_EYE_HEIGHT: f32 = 1.55;
/// 自动上台阶高度（米，`>= 0.55 m` 以一步迈上 `0.5 m` 高的单格硬砖台阶）。
pub const MAX_STEP_UP: f32 = 0.56;
/// 最大可行走坡度（度）。
pub const MAX_SLOPE_ANGLE_DEG: f32 = 48.0;

const WALK_SPEED_MPS: f32 = 5.5;
const SPRINT_SPEED_MPS: f32 = 8.5;
const GRAVITY_MPS2: f32 = 22.0;
const JUMP_SPEED_MPS: f32 = 7.8;
const GROUND_ACCEL: f32 = 45.0;
const AIR_ACCEL: f32 = 14.0;
const SKIN_METERS: f32 = 0.0015;
const MAX_SLIDE_ITERS: usize = 5;

#[inline]
fn min_floor_normal_y() -> f32 {
    MAX_SLOPE_ANGLE_DEG.to_radians().cos()
}

/// 运动学胶囊角色状态。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CharacterState {
    pub feet_pos: [f32; 3],
    pub velocity: [f32; 3],
    pub grounded: bool,
    pub ground_normal: [f32; 3],
}

impl CharacterState {
    #[must_use]
    pub const fn new(feet_pos: [f32; 3]) -> Self {
        Self {
            feet_pos,
            velocity: [0.0; 3],
            grounded: false,
            ground_normal: [0.0, 1.0, 0.0],
        }
    }

    #[must_use]
    pub fn eye_pos(&self) -> [f32; 3] {
        [
            self.feet_pos[0],
            self.feet_pos[1] + CHARACTER_EYE_HEIGHT,
            self.feet_pos[2],
        ]
    }

    #[must_use]
    pub fn capsule_segment(&self) -> ([f32; 3], [f32; 3]) {
        capsule_segment_at(self.feet_pos)
    }
}

/// 角色控制每帧输入。
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CharacterInput {
    pub move_xz: [f32; 2],
    pub sprint: bool,
    pub jump: bool,
}

/// 计算角色胶囊当前姿态与下一帧期望运动扫掠的轴对齐包围盒 `[min, max]`（世界米坐标），
/// 严格包络初始/终态重叠推离、上台阶探测与高速碰撞/陡坡切向侧滑的整步最大可达范围。
#[must_use]
pub fn character_sweep_aabb(
    state: &CharacterState,
    input: CharacterInput,
    dt: f32,
) -> ([f32; 3], [f32; 3]) {
    let dt = if dt.is_finite() && dt > 0.0 {
        dt.min(0.05)
    } else {
        0.0
    };
    let (vel, jumped) = next_step_velocity(state, input, dt);
    let dx = vel[0] * dt;
    let dy = vel[1] * dt;
    let dz = vel[2] * dt;
    let horiz_len = (dx * dx + dz * dz).sqrt();
    let speed_travel = (dx * dx + dy * dy + dz * dz).sqrt();
    let jump_travel = if input.jump { JUMP_SPEED_MPS * dt } else { 0.0 };
    // 覆盖“水平滑移 + 陡坡垂直切向重投影”与单步速度标量模长可达包络，
    // 再叠加上下界初始/终态重叠推离与接触查询余量（`2 * CHARACTER_RADIUS + 0.08`）。
    let reach = (horiz_len + 0.5 * dy.abs())
        .max(speed_travel)
        .max(jump_travel);
    let overlap_pad = CHARACTER_RADIUS * 2.0 + 0.08;
    let horiz_reach = reach + overlap_pad;
    let step_up_pad = if !jumped && vel[1] <= 0.0 {
        MAX_STEP_UP
    } else {
        0.0
    };
    let down_reach = reach.max(horiz_len * 1.25 + 0.08) + overlap_pad;
    let up_reach = reach + step_up_pad + overlap_pad;
    let feet = state.feet_pos;
    let min = [
        feet[0] - horiz_reach,
        feet[1] - down_reach,
        feet[2] - horiz_reach,
    ];
    let max = [
        feet[0] + horiz_reach,
        feet[1] + CHARACTER_HEIGHT + up_reach,
        feet[2] + horiz_reach,
    ];
    (min, max)
}

fn next_step_velocity(state: &CharacterState, input: CharacterInput, dt: f32) -> ([f32; 3], bool) {
    let mut vel = state.velocity;
    let mut wish_x = input.move_xz[0];
    let mut wish_z = input.move_xz[1];
    let wish_len_sq = wish_x * wish_x + wish_z * wish_z;
    if wish_len_sq > 1.0 {
        let inv = 1.0 / wish_len_sq.sqrt();
        wish_x *= inv;
        wish_z *= inv;
    }
    let speed = if input.sprint {
        SPRINT_SPEED_MPS
    } else {
        WALK_SPEED_MPS
    };
    let target_vx = wish_x * speed;
    let target_vz = wish_z * speed;
    let accel = if state.grounded {
        GROUND_ACCEL
    } else {
        AIR_ACCEL
    };
    let blend = (accel * dt).min(1.0);
    vel[0] += (target_vx - vel[0]) * blend;
    vel[2] += (target_vz - vel[2]) * blend;

    let mut jumped = false;
    if state.grounded && input.jump {
        vel[1] = JUMP_SPEED_MPS;
        jumped = true;
    } else if state.grounded {
        vel[1] = 0.0;
    } else {
        vel[1] = (vel[1] - GRAVITY_MPS2 * dt).max(-45.0);
    }
    (vel, jumped)
}

/// 推进运动学胶囊角色单步：重力、跳跃、斜坡行走、自动上台阶、5 次 collide-and-slide 滑移与零穿透解析。
pub fn step_character(
    state: &mut CharacterState,
    input: CharacterInput,
    dt: f32,
    collider: &WorldCollider,
) {
    if !dt.is_finite() || dt <= 0.0 {
        return;
    }
    let dt = dt.min(0.05);
    let min_floor_y = min_floor_normal_y();

    // 1. 先清理初始潜在重叠，保证扫掠起点无穿透。
    let (init_a, init_b) = capsule_segment_at(state.feet_pos);
    let (init_push, init_hit) = collider.resolve_capsule_overlaps(init_a, init_b, CHARACTER_RADIUS);
    state.feet_pos = add3(state.feet_pos, init_push);
    if let Some(hit) = init_hit
        && hit.normal[1] >= min_floor_y
        && state.velocity[1] <= 0.0
    {
        state.grounded = true;
        state.ground_normal = hit.normal;
    }

    // 2. 更新水平期望速度、起跳与重力。
    let (next_vel, jumped) = next_step_velocity(state, input, dt);
    state.velocity = next_vel;
    let was_grounded = state.grounded;
    if jumped {
        state.grounded = false;
    }

    // 3. 水平 collide-and-slide 与自动上台阶。
    let start_pos = state.feet_pos;
    let horiz_delta = [state.velocity[0] * dt, 0.0, state.velocity[2] * dt];
    let desired_horiz_len =
        (horiz_delta[0] * horiz_delta[0] + horiz_delta[2] * horiz_delta[2]).sqrt();

    let regular = collide_and_slide_horiz(start_pos, horiz_delta, collider, min_floor_y);
    let mut cur_pos = regular.pos;
    let mut did_step_up = false;

    if was_grounded && !jumped && regular.hit_wall && desired_horiz_len > 1e-5 {
        let regular_horiz_sq = horiz_dist_sq(regular.pos, start_pos);
        if regular_horiz_sq + 1e-6 < desired_horiz_len * desired_horiz_len
            && let Some((step_pos, floor_normal)) =
                try_step_up(start_pos, horiz_delta, collider, min_floor_y)
            && horiz_dist_sq(step_pos, start_pos) > regular_horiz_sq + 1e-5
        {
            cur_pos = step_pos;
            state.grounded = true;
            state.ground_normal = floor_normal;
            state.velocity[1] = 0.0;
            did_step_up = true;
        }
    }

    if !did_step_up {
        for plane in &regular.wall_planes[..regular.wall_plane_count] {
            let vn = state.velocity[0] * plane[0] + state.velocity[2] * plane[2];
            if vn < 0.0 {
                state.velocity[0] -= vn * plane[0];
                state.velocity[2] -= vn * plane[2];
            }
        }
    }

    // 4. 垂直运动与地面贴合（斜坡顺滑贴地、陡坡下滑、起跳/下落）。
    if !did_step_up {
        if was_grounded && !jumped {
            let moved_horiz = horiz_dist_sq(cur_pos, start_pos).sqrt();
            let snap_dist = (moved_horiz * 1.25 + 0.05).max(0.06);
            let (sa, sb) = capsule_segment_at(cur_pos);
            if let Some(hit) =
                collider.sweep_capsule(sa, sb, CHARACTER_RADIUS, [0.0, -snap_dist, 0.0])
            {
                if hit.normal[1] >= min_floor_y {
                    let drop = (snap_dist * hit.fraction - SKIN_METERS).max(0.0);
                    cur_pos[1] -= drop;
                    state.grounded = true;
                    state.ground_normal = hit.normal;
                    state.velocity[1] = 0.0;
                } else {
                    state.grounded = false;
                }
            } else {
                state.grounded = false;
            }
        } else {
            let vert_delta = [0.0, state.velocity[1] * dt, 0.0];
            let (sa, sb) = capsule_segment_at(cur_pos);
            if let Some(hit) = collider.sweep_capsule(sa, sb, CHARACTER_RADIUS, vert_delta) {
                let travel = (vert_delta[1].abs() * hit.fraction - SKIN_METERS).max(0.0);
                cur_pos[1] += vert_delta[1].signum() * travel;
                if state.velocity[1] <= 0.0 {
                    if hit.normal[1] >= min_floor_y {
                        state.grounded = true;
                        state.ground_normal = hit.normal;
                        state.velocity[1] = 0.0;
                    } else {
                        state.grounded = false;
                        let rem = [0.0, (1.0 - hit.fraction) * vert_delta[1], 0.0];
                        let slid = slide_vector(rem, hit.normal);
                        let (sa2, sb2) = capsule_segment_at(cur_pos);
                        if collider
                            .sweep_capsule(sa2, sb2, CHARACTER_RADIUS, slid)
                            .is_none()
                        {
                            cur_pos = add3(cur_pos, slid);
                        }
                        let vn = dot3(state.velocity, hit.normal);
                        if vn < 0.0 {
                            state.velocity = sub3(state.velocity, scale3(hit.normal, vn));
                        }
                    }
                } else {
                    let vn = dot3(state.velocity, hit.normal);
                    if vn < 0.0 {
                        state.velocity = sub3(state.velocity, scale3(hit.normal, vn));
                    }
                }
            } else {
                cur_pos[1] += vert_delta[1];
                state.grounded = false;
            }
        }
    }

    // 5. 终态零穿透兜底。
    let (fin_a, fin_b) = capsule_segment_at(cur_pos);
    let (fin_push, fin_hit) = collider.resolve_capsule_overlaps(fin_a, fin_b, CHARACTER_RADIUS);
    cur_pos = add3(cur_pos, fin_push);
    if let Some(hit) = fin_hit
        && hit.normal[1] >= min_floor_y
        && state.velocity[1] <= 0.0
    {
        state.grounded = true;
        state.ground_normal = hit.normal;
        state.velocity[1] = 0.0;
    }

    state.feet_pos = cur_pos;
}

struct SlideResult {
    pos: [f32; 3],
    hit_wall: bool,
    wall_planes: [[f32; 3]; MAX_SLIDE_ITERS],
    wall_plane_count: usize,
}

fn collide_and_slide_horiz(
    start_pos: [f32; 3],
    delta: [f32; 3],
    collider: &WorldCollider,
    min_floor_y: f32,
) -> SlideResult {
    let mut pos = start_pos;
    let mut rem = delta;
    let mut hit_wall = false;
    let mut planes = [[0.0_f32; 3]; MAX_SLIDE_ITERS];
    let mut plane_count = 0_usize;
    let mut wall_planes = [[0.0_f32; 3]; MAX_SLIDE_ITERS];
    let mut wall_plane_count = 0_usize;

    for _ in 0..MAX_SLIDE_ITERS {
        let rem_len = dot3(rem, rem).sqrt();
        if rem_len <= 1e-6 {
            break;
        }
        let (sa, sb) = capsule_segment_at(pos);
        let Some(hit) = collider.sweep_capsule(sa, sb, CHARACTER_RADIUS, rem) else {
            pos = add3(pos, rem);
            break;
        };

        let safe_frac = (hit.fraction - (SKIN_METERS / rem_len)).max(0.0);
        pos = add3(pos, scale3(rem, safe_frac));
        if hit.fraction == 0.0 && hit.penetration > 0.0 {
            pos = add3(pos, scale3(hit.normal, hit.penetration + SKIN_METERS));
        }

        let constraint = if hit.normal[1] >= min_floor_y {
            hit.normal
        } else {
            hit_wall = true;
            let xz_len_sq = hit.normal[0] * hit.normal[0] + hit.normal[2] * hit.normal[2];
            if xz_len_sq > 1e-6 {
                let inv = 1.0 / xz_len_sq.sqrt();
                let wn = [hit.normal[0] * inv, 0.0, hit.normal[2] * inv];
                if wall_plane_count < MAX_SLIDE_ITERS {
                    wall_planes[wall_plane_count] = wn;
                    wall_plane_count += 1;
                }
                wn
            } else {
                hit.normal
            }
        };

        if plane_count < MAX_SLIDE_ITERS {
            planes[plane_count] = constraint;
            plane_count += 1;
        }

        rem = scale3(rem, 1.0 - safe_frac);
        rem = slide_vector(rem, constraint);

        // 若同时贴合多面墙角，沿交线方向投影防止往返抖动。
        if plane_count >= 2 {
            let mut blocked = false;
            for i in 0..plane_count - 1 {
                if dot3(rem, planes[i]) < -1e-5 {
                    let crease = cross3(planes[i], constraint);
                    let crease_len_sq = dot3(crease, crease);
                    if crease_len_sq > 1e-6 {
                        let c_dir = scale3(crease, 1.0 / crease_len_sq.sqrt());
                        rem = scale3(c_dir, dot3(rem, c_dir));
                        for prev_plane in planes.iter().take(plane_count) {
                            if dot3(rem, *prev_plane) < -1e-4 {
                                blocked = true;
                                break;
                            }
                        }
                    } else {
                        blocked = true;
                    }
                    break;
                }
            }
            if blocked {
                break;
            }
        }
    }

    SlideResult {
        pos,
        hit_wall,
        wall_planes,
        wall_plane_count,
    }
}

fn try_step_up(
    start_pos: [f32; 3],
    horiz_delta: [f32; 3],
    collider: &WorldCollider,
    min_floor_y: f32,
) -> Option<([f32; 3], [f32; 3])> {
    let (sa, sb) = capsule_segment_at(start_pos);
    let actual_up = match collider.sweep_capsule(sa, sb, CHARACTER_RADIUS, [0.0, MAX_STEP_UP, 0.0])
    {
        Some(hit) => (MAX_STEP_UP * hit.fraction - SKIN_METERS).max(0.0),
        None => MAX_STEP_UP,
    };
    if actual_up <= 0.02 {
        return None;
    }

    let up_pos = [start_pos[0], start_pos[1] + actual_up, start_pos[2]];
    let slid = collide_and_slide_horiz(up_pos, horiz_delta, collider, min_floor_y);
    let drop_dist = actual_up + 0.05;
    let (da, db) = capsule_segment_at(slid.pos);
    let land: CapsuleHit =
        collider.sweep_capsule(da, db, CHARACTER_RADIUS, [0.0, -drop_dist, 0.0])?;
    let fallen = (drop_dist * land.fraction - SKIN_METERS).max(0.0);
    let landed_pos = [slid.pos[0], slid.pos[1] - fallen, slid.pos[2]];
    if land.normal[1] >= min_floor_y {
        return Some((landed_pos, land.normal));
    }

    // 胶囊底球攀爬直角台阶前沿时接触法线可能略陡，向前缘补探确认其上方确实存在可行走台阶顶面。
    let h_len = (horiz_delta[0] * horiz_delta[0] + horiz_delta[2] * horiz_delta[2]).sqrt();
    if land.normal[1] > 0.1 && landed_pos[1] > start_pos[1] + 0.02 && h_len > 1e-6 {
        let probe_x = slid.pos[0] + (horiz_delta[0] / h_len) * (CHARACTER_RADIUS * 0.95);
        let probe_z = slid.pos[2] + (horiz_delta[2] / h_len) * (CHARACTER_RADIUS * 0.95);
        if let Some(top) = collider.raycast(
            [probe_x, up_pos[1] + 0.05, probe_z],
            [0.0, -1.0, 0.0],
            drop_dist + 0.05,
        ) && top.normal[1] >= min_floor_y
            && top.point_m[1] > start_pos[1] + 0.02
        {
            return Some((landed_pos, top.normal));
        }
    }
    None
}

#[inline]
fn capsule_segment_at(feet_pos: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    (
        [feet_pos[0], feet_pos[1] + CHARACTER_RADIUS, feet_pos[2]],
        [
            feet_pos[0],
            feet_pos[1] + CHARACTER_HEIGHT - CHARACTER_RADIUS,
            feet_pos[2],
        ],
    )
}

#[inline]
fn slide_vector(v: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let d = dot3(v, n);
    if d < 0.0 { sub3(v, scale3(n, d)) } else { v }
}

#[inline]
fn horiz_dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dz = a[2] - b[2];
    dx * dx + dz * dz
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests {
    use std::{num::NonZeroU16, sync::Arc};

    use mesher::{ChunkNeighborhood, SurfaceScratch, extract_surface};
    use voxel::{BlockId, ChunkCoord, ChunkData, NaturalSample, VoxelSample};

    use super::*;

    fn build_slope_and_step_collider() -> WorldCollider {
        let mat = NonZeroU16::new(1).unwrap();
        let center = ChunkData::from_fn(|index| {
            let [x, y, z] = index.coords().map(i32::from);
            // 前半段 z < 16 平地 y=4 (2.0 m)，z >= 16 为约 35° 自然斜坡。
            let slope_h = if z < 16 {
                4.0
            } else {
                4.0 + (z - 16) as f32 * 0.7
            };
            let dist = (y as f32 + 0.5) - slope_h;
            let density = NaturalSample::encode_distance(f64::from(dist));
            // 在平地 x ∈ [14, 18), z = 10 放置 1 格高硬砖台阶 (y = 4, 即 2.0..2.5 m)，
            // 在 x ∈ [22, 26), z = 10 放置 3 格高垂直砖墙 (y = 4..7, 即 2.0..3.5 m)。
            let block = if ((10..15).contains(&z) && (14..18).contains(&x) && y == 4)
                || (z == 10 && (22..26).contains(&x) && (4..7).contains(&y))
            {
                BlockId(1)
            } else {
                BlockId(0)
            };
            VoxelSample {
                natural: NaturalSample::from_density(density, mat),
                block,
                ..VoxelSample::AIR
            }
        });
        let mut scratch = SurfaceScratch::default();
        let geom = Arc::new(extract_surface(
            &ChunkNeighborhood::new(&center),
            &mut scratch,
        ));
        let mut collider = WorldCollider::new();
        collider.upsert(ChunkCoord::new(0, 0, 0), geom);
        collider
    }

    #[test]
    fn capsule_lands_on_slope_steps_half_meter_brick_and_slides_along_wall() {
        let collider = build_slope_and_step_collider();

        // 1. 从半空下落到自然斜坡上稳定着陆。
        let mut slope_char = CharacterState::new([5.0, 6.0, 10.5]);
        for _ in 0..90 {
            step_character(
                &mut slope_char,
                CharacterInput::default(),
                1.0 / 60.0,
                &collider,
            );
        }
        assert!(slope_char.grounded, "角色应在自然斜坡上稳定着陆");
        let landed_y = slope_char.feet_pos[1];
        // 沿 +Z 向自然斜坡上方走动（斜坡约 35° < 48°）。
        for _ in 0..45 {
            step_character(
                &mut slope_char,
                CharacterInput {
                    move_xz: [0.0, 1.0],
                    ..Default::default()
                },
                1.0 / 60.0,
                &collider,
            );
        }
        assert!(slope_char.grounded);
        assert!(
            slope_char.feet_pos[1] > landed_y + 0.5,
            "应沿自然斜坡顺滑上行"
        );

        // 2. 自动上 0.5 m 高单格硬砖台阶：台阶平台位于 x ∈ [7.0, 9.0), z ∈ [5.0, 7.5), 顶面 y = 2.5 m。
        let mut step_char = CharacterState::new([8.0, 2.02, 4.3]);
        for _ in 0..30 {
            step_character(
                &mut step_char,
                CharacterInput::default(),
                1.0 / 60.0,
                &collider,
            );
        }
        assert!(step_char.grounded);
        for _ in 0..22 {
            step_character(
                &mut step_char,
                CharacterInput {
                    move_xz: [0.0, 1.0],
                    ..Default::default()
                },
                1.0 / 60.0,
                &collider,
            );
        }
        assert!(
            step_char.feet_pos[2] > 5.05 && step_char.feet_pos[2] < 7.45,
            "应迈上并停留在 0.5m 台阶顶面，z={}",
            step_char.feet_pos[2]
        );
        assert!(
            step_char.feet_pos[1] >= 2.48,
            "应一步迈上 0.5m 硬砖台阶顶面，当前 y={}",
            step_char.feet_pos[1]
        );

        // 3. 撞击 1.5 m 高垂直砖墙（x ∈ [11.0, 13.0), z ∈ [5.0, 5.5)）严禁穿墙并沿墙滑移。
        let mut wall_char = CharacterState::new([12.0, 2.02, 4.2]);
        for _ in 0..20 {
            step_character(
                &mut wall_char,
                CharacterInput::default(),
                1.0 / 60.0,
                &collider,
            );
        }
        for _ in 0..60 {
            step_character(
                &mut wall_char,
                CharacterInput {
                    move_xz: [0.6, 1.0],
                    ..Default::default()
                },
                1.0 / 60.0,
                &collider,
            );
            assert!(
                wall_char.feet_pos[2] <= 5.0 - CHARACTER_RADIUS + 0.02
                    || wall_char.feet_pos[0] >= 13.0,
                "不得穿透垂直砖墙，pos={:?}",
                wall_char.feet_pos
            );
        }
        assert!(wall_char.feet_pos[0] > 12.5, "撞墙时应沿墙面平滑滑动");
    }

    #[test]
    fn sweep_aabb_covers_capsule_motion_and_step_margins() {
        let grounded = CharacterState {
            feet_pos: [15.9, 2.0, 8.0],
            velocity: [5.5, 0.0, 0.0],
            grounded: true,
            ground_normal: [0.0, 1.0, 0.0],
        };
        let (min_g, max_g) = character_sweep_aabb(
            &grounded,
            CharacterInput {
                move_xz: [1.0, 0.0],
                ..Default::default()
            },
            1.0 / 60.0,
        );
        assert!(min_g[0] <= grounded.feet_pos[0] - CHARACTER_RADIUS);
        assert!(max_g[0] > 16.0 + CHARACTER_RADIUS, "向前跨越 16m 块边界");
        assert!(max_g[1] >= grounded.feet_pos[1] + CHARACTER_HEIGHT + MAX_STEP_UP);
        assert!(min_g[1] <= grounded.feet_pos[1] - 0.15);

        let falling = CharacterState {
            feet_pos: [8.0, 100.0, 8.0],
            velocity: [0.0, -20.0, 0.0],
            grounded: false,
            ground_normal: [0.0, 1.0, 0.0],
        };
        let (min_f, max_f) = character_sweep_aabb(&falling, CharacterInput::default(), 0.05);
        assert!(min_f[1] < 98.5 && min_f[1] > 96.0);
        assert!(max_f[1] >= falling.feet_pos[1] + CHARACTER_HEIGHT + 1.0);

        // 高速纯下落 (45 m/s, dt=0.05) 逼近 x=16.0 块边界时，陡坡法线 (0.8, 0.6, 0) 切向侧滑可达邻块 x>=16.0；
        // 扫掠 AABB 必须严格覆盖该跨界侧滑范围。
        let high_speed_edge = CharacterState {
            feet_pos: [15.2, 6.0, 8.0],
            velocity: [0.0, -45.0, 0.0],
            grounded: false,
            ground_normal: [0.0, 1.0, 0.0],
        };
        let (min_e, max_e) =
            character_sweep_aabb(&high_speed_edge, CharacterInput::default(), 0.05);
        assert!(
            max_e[0] > 16.0 + 0.972 + CHARACTER_RADIUS,
            "高速纯下落切向侧滑包络必须覆盖邻块，max_x={}",
            max_e[0]
        );
        assert!(min_e[1] <= high_speed_edge.feet_pos[1] - 45.0 * 0.05 - CHARACTER_RADIUS);

        let (min_zero, max_zero) =
            character_sweep_aabb(&falling, CharacterInput::default(), f32::NAN);
        assert!(min_zero[1] <= falling.feet_pos[1] - 0.15);
        assert!(max_zero[1] >= falling.feet_pos[1] + CHARACTER_HEIGHT);
    }
}
