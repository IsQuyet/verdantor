use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    sync::{
        Arc,
        mpsc::{self, Receiver, Sender},
    },
};

use mesher::{ChunkNeighborhood, SurfaceGeometry, SurfaceScratch};
use voxel::{CHUNK_VOLUME, ChunkCoord, ChunkData};

use crate::worldgen::{TerrainGenerator, WorldgenScratch};

thread_local! {
    static GEN_SCRATCH: RefCell<WorldgenScratch> = RefCell::new(WorldgenScratch::default());
    static MESH_SCRATCH: RefCell<SurfaceScratch> = RefCell::new(SurfaceScratch::default());
}

/// 面向客户端/渲染层的增量世界事件。
#[derive(Debug, Clone)]
pub enum WorldEvent {
    MeshReady {
        coord: ChunkCoord,
        geometry: Arc<SurfaceGeometry>,
    },
    ChunkUnloaded(ChunkCoord),
}

/// 流式调度参数。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamerConfig {
    pub max_in_flight_gen: usize,
    pub max_in_flight_mesh: usize,
    pub unload_hysteresis: i64,
}

impl Default for StreamerConfig {
    fn default() -> Self {
        Self {
            max_in_flight_gen: 256,
            max_in_flight_mesh: 256,
            unload_hysteresis: 2,
        }
    }
}

/// 权威世界内存与队列统计快照（供 HUD 与基准测试读取）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldStats {
    pub loaded_chunks: usize,
    pub uniform_chunks: usize,
    pub mixed_chunks: usize,
    pub pending_gen: usize,
    pub in_flight_gen: usize,
    pub pending_mesh: usize,
    pub in_flight_mesh: usize,
    pub total_chunk_bytes: usize,
    pub bytes_per_voxel: f64,
}

enum WorkerDone {
    Gen {
        coord: ChunkCoord,
        ticket: u64,
        data: ChunkData,
    },
    Mesh {
        coord: ChunkCoord,
        ticket: u64,
        geometry: Option<Arc<SurfaceGeometry>>,
    },
}

/// 单一权威内存驻留与 Rayon 异步流式加载/构网调度器。
pub struct WorldStreamer {
    generator: TerrainGenerator,
    config: StreamerConfig,
    chunks: HashMap<ChunkCoord, Arc<ChunkData>>,
    uniform_chunks: usize,
    mixed_chunks: usize,
    total_chunk_bytes: usize,
    focus: Option<(ChunkCoord, i64)>,
    next_ticket: u64,
    pending_gen: Vec<(i128, ChunkCoord)>,
    in_flight_gen: HashMap<ChunkCoord, u64>,
    needs_mesh: HashSet<ChunkCoord>,
    ready_mesh: HashSet<ChunkCoord>,
    in_flight_mesh: HashMap<ChunkCoord, u64>,
    meshed_coords: HashSet<ChunkCoord>,
    pending_events: Vec<WorldEvent>,
    empty_geometry: Arc<SurfaceGeometry>,
    done_tx: Sender<WorkerDone>,
    done_rx: Receiver<WorkerDone>,
}

impl WorldStreamer {
    #[must_use]
    pub fn new(generator: TerrainGenerator, config: StreamerConfig) -> Self {
        let (done_tx, done_rx) = mpsc::channel();
        Self {
            generator,
            config: StreamerConfig {
                max_in_flight_gen: config.max_in_flight_gen.max(1),
                max_in_flight_mesh: config.max_in_flight_mesh.max(1),
                unload_hysteresis: config.unload_hysteresis.max(0),
            },
            chunks: HashMap::new(),
            uniform_chunks: 0,
            mixed_chunks: 0,
            total_chunk_bytes: 0,
            focus: None,
            next_ticket: 0,
            pending_gen: Vec::new(),
            in_flight_gen: HashMap::new(),
            needs_mesh: HashSet::new(),
            ready_mesh: HashSet::new(),
            in_flight_mesh: HashMap::new(),
            meshed_coords: HashSet::new(),
            pending_events: Vec::new(),
            empty_geometry: Arc::new(SurfaceGeometry::default()),
            done_tx,
            done_rx,
        }
    }

    #[must_use]
    pub fn chunk(&self, coord: ChunkCoord) -> Option<&Arc<ChunkData>> {
        self.chunks.get(&coord)
    }

    #[must_use]
    pub fn chunks(&self) -> &HashMap<ChunkCoord, Arc<ChunkData>> {
        &self.chunks
    }

    /// 动态调整后台并发任务上限（冷加载高并发，移动态保留主线程/渲染核余量；`max_mesh = 0` 可暂停构网背压）。
    pub fn set_in_flight_limits(&mut self, max_gen: usize, max_mesh: usize) {
        self.config.max_in_flight_gen = max_gen.max(1);
        self.config.max_in_flight_mesh = max_mesh;
    }

    #[must_use]
    pub fn is_idle(&self) -> bool {
        self.pending_gen.is_empty()
            && self.in_flight_gen.is_empty()
            && self.needs_mesh.is_empty()
            && self.ready_mesh.is_empty()
            && self.in_flight_mesh.is_empty()
            && self.pending_events.is_empty()
    }

    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "统计指标仅用于监控展示，不参与确定性计算"
    )]
    pub fn stats(&self) -> WorldStats {
        let loaded_chunks = self.chunks.len();
        let total_voxels = loaded_chunks * CHUNK_VOLUME;
        let bytes_per_voxel = if total_voxels > 0 {
            self.total_chunk_bytes as f64 / total_voxels as f64
        } else {
            0.0
        };
        WorldStats {
            loaded_chunks,
            uniform_chunks: self.uniform_chunks,
            mixed_chunks: self.mixed_chunks,
            pending_gen: self.pending_gen.len(),
            in_flight_gen: self.in_flight_gen.len(),
            pending_mesh: self.needs_mesh.len() + self.ready_mesh.len(),
            in_flight_mesh: self.in_flight_mesh.len(),
            total_chunk_bytes: self.total_chunk_bytes,
            bytes_per_voxel,
        }
    }

    /// 更新关注中心与加载半径，立即卸载滞回半径外区块并按由近到远排队生成任务。
    pub fn update_focus(&mut self, center: ChunkCoord, load_radius: i64) {
        let load_radius = load_radius.max(0);
        let unload_radius = load_radius.saturating_add(self.config.unload_hysteresis);
        let prev_focus = self.focus;
        self.focus = Some((center, load_radius));

        let mut dropped_chunks: Vec<Arc<ChunkData>> = Vec::new();
        let can_incremental = prev_focus.is_some_and(|(prev_center, prev_radius)| {
            prev_radius == load_radius && max_axis_delta(prev_center, center) <= 2
        });

        if let Some((prev_center, _)) = prev_focus
            && can_incremental
        {
            if prev_center != center {
                let mut unload_coords = Vec::new();
                for_each_box_diff(prev_center, center, unload_radius, |coord| {
                    if self.chunks.contains_key(&coord) {
                        unload_coords.push(coord);
                    }
                });
                for coord in unload_coords {
                    if let Some(prev) = self.remove_chunk(coord) {
                        dropped_chunks.push(prev);
                    }
                    self.in_flight_mesh.remove(&coord);
                    self.needs_mesh.remove(&coord);
                    self.ready_mesh.remove(&coord);
                    self.meshed_coords.remove(&coord);
                    self.pending_events.push(WorldEvent::ChunkUnloaded(coord));
                }

                self.in_flight_gen
                    .retain(|&coord, _| within_radius(center, unload_radius, coord));
                self.in_flight_mesh
                    .retain(|&coord, _| within_radius(center, unload_radius, coord));
                self.needs_mesh
                    .retain(|&coord| within_radius(center, load_radius, coord));
                self.ready_mesh
                    .retain(|&coord| within_radius(center, load_radius, coord));

                // 原先处于旧外缘的 ready 块进入内部后，可能依赖新进入加载盒的邻块。
                let demote: Vec<ChunkCoord> = self
                    .ready_mesh
                    .iter()
                    .copied()
                    .filter(|&c| max_axis_delta(prev_center, c) >= i128::from(load_radius))
                    .filter(|&c| !self.is_ready_to_mesh(c, center, load_radius))
                    .collect();
                for c in demote {
                    self.ready_mesh.remove(&c);
                    self.needs_mesh.insert(c);
                }

                // 原先受缺失邻块阻塞的 needs_mesh 若现在位于新外缘，外侧邻块不再阻塞。
                let promote: Vec<ChunkCoord> = self
                    .needs_mesh
                    .iter()
                    .copied()
                    .filter(|&c| max_axis_delta(center, c) == i128::from(load_radius))
                    .filter(|&c| self.is_ready_to_mesh(c, center, load_radius))
                    .collect();
                for c in promote {
                    self.needs_mesh.remove(&c);
                    self.ready_mesh.insert(c);
                }

                self.pending_gen.retain_mut(|(dist2, coord)| {
                    if within_radius(center, load_radius, *coord)
                        && !self.chunks.contains_key(coord)
                        && !self.in_flight_gen.contains_key(coord)
                    {
                        *dist2 = distance_sq(center, *coord);
                        true
                    } else {
                        false
                    }
                });

                let mut newly_entered = Vec::new();
                for_each_box_diff(center, prev_center, load_radius, |coord| {
                    newly_entered.push(coord);
                });
                for coord in newly_entered {
                    if self.chunks.contains_key(&coord) {
                        if !self.meshed_coords.contains(&coord)
                            && !self.in_flight_mesh.contains_key(&coord)
                        {
                            self.enqueue_mesh(coord, center, load_radius);
                        }
                    } else if !self.in_flight_gen.contains_key(&coord) {
                        self.pending_gen.push((distance_sq(center, coord), coord));
                    }
                }
            }
        } else {
            let to_unload: Vec<ChunkCoord> = self
                .chunks
                .keys()
                .copied()
                .filter(|&coord| !within_radius(center, unload_radius, coord))
                .collect();
            dropped_chunks.reserve(to_unload.len());
            for coord in to_unload {
                if let Some(prev) = self.remove_chunk(coord) {
                    dropped_chunks.push(prev);
                }
                self.in_flight_mesh.remove(&coord);
                self.needs_mesh.remove(&coord);
                self.ready_mesh.remove(&coord);
                self.meshed_coords.remove(&coord);
                self.pending_events.push(WorldEvent::ChunkUnloaded(coord));
            }

            self.in_flight_gen
                .retain(|&coord, _| within_radius(center, unload_radius, coord));
            self.in_flight_mesh
                .retain(|&coord, _| within_radius(center, unload_radius, coord));
            self.needs_mesh
                .retain(|&coord| within_radius(center, load_radius, coord));
            self.ready_mesh
                .retain(|&coord| within_radius(center, load_radius, coord));

            for &coord in self.chunks.keys() {
                if within_radius(center, load_radius, coord)
                    && !self.meshed_coords.contains(&coord)
                    && !self.in_flight_mesh.contains_key(&coord)
                {
                    self.needs_mesh.insert(coord);
                }
            }
            let all_needs: Vec<ChunkCoord> = self.needs_mesh.iter().copied().collect();
            for coord in all_needs {
                if self.is_ready_to_mesh(coord, center, load_radius) {
                    self.needs_mesh.remove(&coord);
                    self.ready_mesh.insert(coord);
                }
            }

            self.pending_gen.clear();
            for dz in -load_radius..=load_radius {
                for dy in -load_radius..=load_radius {
                    for dx in -load_radius..=load_radius {
                        let Some(coord) = center.offset(dx, dy, dz) else {
                            continue;
                        };
                        if !self.chunks.contains_key(&coord)
                            && !self.in_flight_gen.contains_key(&coord)
                        {
                            let dist2 = i128::from(dx) * i128::from(dx)
                                + i128::from(dy) * i128::from(dy)
                                + i128::from(dz) * i128::from(dz);
                            self.pending_gen.push((dist2, coord));
                        }
                    }
                }
            }
        }

        if !dropped_chunks.is_empty() {
            rayon::spawn(move || drop(dropped_chunks));
        }

        // 降序排列，使 pop() 始终弹出最近区块。
        self.pending_gen
            .sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
        self.dispatch_pending();
    }

    /// 非阻塞收集已完成区块与网格事件，并继续补齐后台在途任务。
    pub fn poll(&mut self, events: &mut Vec<WorldEvent>) {
        if !self.pending_events.is_empty() {
            events.append(&mut self.pending_events);
        }
        while let Ok(done) = self.done_rx.try_recv() {
            self.handle_done(done, events);
        }
        self.dispatch_pending();
    }

    /// 阻塞等待所有待生成与待构网任务收敛到稳态（供基准与测试使用）。
    pub fn wait_until_idle(&mut self, events: &mut Vec<WorldEvent>) {
        self.poll(events);
        while !self.is_idle() {
            debug_assert!(
                !self.in_flight_gen.is_empty() || !self.in_flight_mesh.is_empty(),
                "调度队列非空时必然存在可等待的后台任务"
            );
            let Ok(done) = self.done_rx.recv() else {
                break;
            };
            self.handle_done(done, events);
            while let Ok(more) = self.done_rx.try_recv() {
                self.handle_done(more, events);
            }
            self.dispatch_pending();
        }
    }

    fn handle_done(&mut self, done: WorkerDone, events: &mut Vec<WorldEvent>) {
        match done {
            WorkerDone::Gen {
                coord,
                ticket,
                data,
            } => {
                if self.in_flight_gen.get(&coord) != Some(&ticket) {
                    return;
                }
                self.in_flight_gen.remove(&coord);
                let Some((center, load_radius)) = self.focus else {
                    return;
                };
                let unload_radius = load_radius.saturating_add(self.config.unload_hysteresis);
                if !within_radius(center, unload_radius, coord) {
                    return;
                }

                self.insert_chunk(coord, Arc::new(data));
                if within_radius(center, load_radius, coord) {
                    self.enqueue_mesh(coord, center, load_radius);
                }
                for dz in -1_i64..=1 {
                    for dy in -1_i64..=1 {
                        for dx in -1_i64..=1 {
                            if dx == 0 && dy == 0 && dz == 0 {
                                continue;
                            }
                            let Some(nb) = coord.offset(dx, dy, dz) else {
                                continue;
                            };
                            if self.chunks.contains_key(&nb)
                                && within_radius(center, load_radius, nb)
                                && !self.ready_mesh.contains(&nb)
                            {
                                self.enqueue_mesh(nb, center, load_radius);
                            }
                        }
                    }
                }
            }
            WorkerDone::Mesh {
                coord,
                ticket,
                geometry,
            } => {
                if self.in_flight_mesh.get(&coord) != Some(&ticket) {
                    return;
                }
                self.in_flight_mesh.remove(&coord);
                let Some((center, load_radius)) = self.focus else {
                    return;
                };
                if !self.chunks.contains_key(&coord) || !within_radius(center, load_radius, coord) {
                    return;
                }

                self.meshed_coords.insert(coord);
                events.push(WorldEvent::MeshReady {
                    coord,
                    geometry: geometry.unwrap_or_else(|| Arc::clone(&self.empty_geometry)),
                });
            }
        }
    }

    fn dispatch_pending(&mut self) {
        let Some((center, _load_radius)) = self.focus else {
            return;
        };

        while self.in_flight_gen.len() < self.config.max_in_flight_gen {
            let Some((_, coord)) = self.pending_gen.pop() else {
                break;
            };
            if self.chunks.contains_key(&coord) || self.in_flight_gen.contains_key(&coord) {
                continue;
            }
            self.next_ticket += 1;
            let ticket = self.next_ticket;
            self.in_flight_gen.insert(coord, ticket);
            let generator = self.generator;
            let tx = self.done_tx.clone();
            rayon::spawn(move || {
                let data = GEN_SCRATCH.with(|cell| {
                    if let Ok(mut scratch) = cell.try_borrow_mut() {
                        generator.generate_chunk_with(coord, &mut scratch)
                    } else {
                        generator.generate_chunk(coord)
                    }
                });
                let _ = tx.send(WorkerDone::Gen {
                    coord,
                    ticket,
                    data,
                });
            });
        }

        let mesh_slots = self
            .config
            .max_in_flight_mesh
            .saturating_sub(self.in_flight_mesh.len());
        if mesh_slots == 0 || self.ready_mesh.is_empty() {
            return;
        }

        let mut ready: Vec<(i128, ChunkCoord)> = self
            .ready_mesh
            .iter()
            .copied()
            .map(|coord| (distance_sq(center, coord), coord))
            .collect();
        if ready.len() > mesh_slots {
            let nth = mesh_slots - 1;
            ready.select_nth_unstable_by_key(nth, |entry| entry.0);
            ready.truncate(mesh_slots);
        }
        ready.sort_unstable_by_key(|entry| entry.0);

        for (_, coord) in ready {
            self.ready_mesh.remove(&coord);
            self.needs_mesh.remove(&coord);
            self.next_ticket += 1;
            let ticket = self.next_ticket;
            self.in_flight_mesh.insert(coord, ticket);
            let slots = self.collect_neighborhood_arcs(coord);
            let tx = self.done_tx.clone();
            rayon::spawn(move || {
                let geometry = MESH_SCRATCH.with(|cell| {
                    let mut out = SurfaceGeometry::default();
                    if let Ok(mut scratch) = cell.try_borrow_mut() {
                        extract_chunk_mesh(&slots, &mut scratch, &mut out);
                    } else {
                        let mut fallback = SurfaceScratch::default();
                        extract_chunk_mesh(&slots, &mut fallback, &mut out);
                    }
                    out
                });
                let payload = if geometry.is_empty() {
                    None
                } else {
                    Some(Arc::new(geometry))
                };
                let _ = tx.send(WorkerDone::Mesh {
                    coord,
                    ticket,
                    geometry: payload,
                });
            });
        }
    }

    fn enqueue_mesh(&mut self, coord: ChunkCoord, center: ChunkCoord, load_radius: i64) {
        if self.in_flight_mesh.contains_key(&coord) {
            return;
        }
        if self.is_ready_to_mesh(coord, center, load_radius) {
            self.needs_mesh.remove(&coord);
            self.ready_mesh.insert(coord);
        } else {
            self.needs_mesh.insert(coord);
        }
    }

    fn is_ready_to_mesh(&self, coord: ChunkCoord, center: ChunkCoord, load_radius: i64) -> bool {
        if self.in_flight_mesh.contains_key(&coord)
            || !self.chunks.contains_key(&coord)
            || !within_radius(center, load_radius, coord)
        {
            return false;
        }
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    if within_radius(center, load_radius, nb) && !self.chunks.contains_key(&nb) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn collect_neighborhood_arcs(&self, coord: ChunkCoord) -> [Option<Arc<ChunkData>>; 27] {
        std::array::from_fn(|slot| {
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            coord
                .offset(dx, dy, dz)
                .and_then(|c| self.chunks.get(&c).cloned())
        })
    }

    fn insert_chunk(&mut self, coord: ChunkCoord, chunk: Arc<ChunkData>) {
        if let Some(prev) = self.chunks.insert(coord, Arc::clone(&chunk)) {
            self.sub_chunk_stats(&prev);
        }
        self.add_chunk_stats(&chunk);
    }

    fn remove_chunk(&mut self, coord: ChunkCoord) -> Option<Arc<ChunkData>> {
        let prev = self.chunks.remove(&coord)?;
        self.sub_chunk_stats(&prev);
        Some(prev)
    }

    fn add_chunk_stats(&mut self, chunk: &ChunkData) {
        self.total_chunk_bytes += chunk.memory_usage().total_bytes();
        if chunk.uniform_value().is_some() {
            self.uniform_chunks += 1;
        } else {
            self.mixed_chunks += 1;
        }
    }

    fn sub_chunk_stats(&mut self, chunk: &ChunkData) {
        self.total_chunk_bytes -= chunk.memory_usage().total_bytes();
        if chunk.uniform_value().is_some() {
            self.uniform_chunks -= 1;
        } else {
            self.mixed_chunks -= 1;
        }
    }
}

fn extract_chunk_mesh(
    slots: &[Option<Arc<ChunkData>>; 27],
    scratch: &mut SurfaceScratch,
    out: &mut SurfaceGeometry,
) {
    let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| slots[i].as_deref());
    let mut nb = ChunkNeighborhood::from_grid(refs).expect("中心 Chunk 槽位在构网前已保证非空");
    if let Some(uniform) = nb.center().uniform_value() {
        nb = nb.with_missing_default(uniform.natural);
    }
    mesher::extract_surface_into(&nb, scratch, out);
}

#[inline]
fn within_radius(center: ChunkCoord, radius: i64, coord: ChunkCoord) -> bool {
    let r = i128::from(radius);
    let dx = (i128::from(coord.x) - i128::from(center.x)).abs();
    let dy = (i128::from(coord.y) - i128::from(center.y)).abs();
    let dz = (i128::from(coord.z) - i128::from(center.z)).abs();
    dx.max(dy).max(dz) <= r
}

#[inline]
fn max_axis_delta(a: ChunkCoord, b: ChunkCoord) -> i128 {
    let dx = (i128::from(a.x) - i128::from(b.x)).abs();
    let dy = (i128::from(a.y) - i128::from(b.y)).abs();
    let dz = (i128::from(a.z) - i128::from(b.z)).abs();
    dx.max(dy).max(dz)
}

fn axis_split(
    r: i128,
    shift: i128,
) -> (
    [std::ops::RangeInclusive<i128>; 2],
    std::ops::RangeInclusive<i128>,
) {
    let low = (-r)..=(r.min(shift - r - 1));
    let high = ((-r).max(shift + r + 1))..=r;
    let inside = ((-r).max(shift - r))..=(r.min(shift + r));
    ([low, high], inside)
}

/// 仅遍历 `box(from_c, radius) \ box(avoid_c, radius)` 的精确边界壳体，避免每次跨块全表扫描。
fn for_each_box_diff(
    from_c: ChunkCoord,
    avoid_c: ChunkCoord,
    radius: i64,
    mut f: impl FnMut(ChunkCoord),
) {
    let r = i128::from(radius);
    let sx = i128::from(avoid_c.x) - i128::from(from_c.x);
    let sy = i128::from(avoid_c.y) - i128::from(from_c.y);
    let sz = i128::from(avoid_c.z) - i128::from(from_c.z);

    let (z_out, z_in) = axis_split(r, sz);
    let (y_out, y_in) = axis_split(r, sy);
    let (x_out, _) = axis_split(r, sx);

    let mut emit = |dx: i128, dy: i128, dz: i128| {
        if let (Ok(dx), Ok(dy), Ok(dz)) = (i64::try_from(dx), i64::try_from(dy), i64::try_from(dz))
            && let Some(coord) = from_c.offset(dx, dy, dz)
        {
            f(coord);
        }
    };

    for z_range in z_out {
        for dz in z_range {
            for dy in -r..=r {
                for dx in -r..=r {
                    emit(dx, dy, dz);
                }
            }
        }
    }
    for dz in z_in {
        for y_range in y_out.clone() {
            for dy in y_range {
                for dx in -r..=r {
                    emit(dx, dy, dz);
                }
            }
        }
        for dy in y_in.clone() {
            for x_range in x_out.clone() {
                for dx in x_range {
                    emit(dx, dy, dz);
                }
            }
        }
    }
}

#[inline]
fn distance_sq(center: ChunkCoord, coord: ChunkCoord) -> i128 {
    let dx = i128::from(coord.x) - i128::from(center.x);
    let dy = i128::from(coord.y) - i128::from(center.y);
    let dz = i128::from(coord.z) - i128::from(center.z);
    dx * dx + dy * dy + dz * dz
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::worldgen::TerrainConfig;

    fn drive_with_timeout(streamer: &mut WorldStreamer, timeout: Duration) -> Vec<WorldEvent> {
        let mut events = Vec::new();
        let deadline = Instant::now() + timeout;
        while !streamer.is_idle() {
            assert!(Instant::now() < deadline, "流式调度未在超时时间内收敛");
            streamer.poll(&mut events);
            if !streamer.is_idle() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        events
    }

    #[test]
    fn small_radius_streams_and_meshes_all_chunks_cleanly() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);

        let events = drive_with_timeout(&mut streamer, Duration::from_secs(5));
        let stats = streamer.stats();
        assert_eq!(stats.loaded_chunks, 27);
        assert_eq!(stats.pending_gen, 0);
        assert_eq!(stats.in_flight_gen, 0);
        assert_eq!(stats.pending_mesh, 0);
        assert_eq!(stats.in_flight_mesh, 0);

        let mut meshed = HashMap::new();
        for ev in events {
            match ev {
                WorldEvent::MeshReady { coord, geometry } => {
                    meshed.insert(coord, geometry);
                }
                WorldEvent::ChunkUnloaded(c) => panic!("未移动焦点不应卸载 {c:?}"),
            }
        }
        assert_eq!(meshed.len(), 27);
        assert!(meshed.values().any(|g| !g.is_empty()));
    }

    #[test]
    fn moving_focus_unloads_old_chunks_and_drops_stale_events() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_in_flight_gen: 8,
                max_in_flight_mesh: 8,
                unload_hysteresis: 1,
            },
        );
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let _ = drive_with_timeout(&mut streamer, Duration::from_secs(5));
        let before_bytes = streamer.stats().total_chunk_bytes;
        assert_eq!(streamer.stats().loaded_chunks, 27);

        // 连续远距离跳转，验证卸载滞回与防过期网格投递。
        streamer.update_focus(ChunkCoord::new(100, 0, 0), 1);
        let events = drive_with_timeout(&mut streamer, Duration::from_secs(5));

        let mut unloaded = HashSet::new();
        let mut live_meshes = HashSet::new();
        for ev in events {
            match ev {
                WorldEvent::ChunkUnloaded(c) => {
                    unloaded.insert(c);
                }
                WorldEvent::MeshReady { coord, .. } => {
                    assert!(!unloaded.contains(&coord), "不得投递已卸载区块 {coord:?}");
                    live_meshes.insert(coord);
                }
            }
        }
        assert_eq!(unloaded.len(), 27);
        assert_eq!(live_meshes.len(), 27);
        assert!(live_meshes.iter().all(|c| c.x >= 99 && c.x <= 101));

        let after = streamer.stats();
        assert_eq!(after.loaded_chunks, 27);
        assert!(after.total_chunk_bytes > 0 && before_bytes > 0);
    }

    #[test]
    fn incremental_focus_steps_match_exact_loaded_and_meshed_sets() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        for hysteresis in [0, 1] {
            let mut streamer = WorldStreamer::new(
                generator,
                StreamerConfig {
                    max_in_flight_gen: 16,
                    max_in_flight_mesh: 16,
                    unload_hysteresis: hysteresis,
                },
            );

            let steps = [
                ChunkCoord::new(0, 0, 0),
                ChunkCoord::new(1, 0, 0),
                ChunkCoord::new(2, 0, -1),
                ChunkCoord::new(2, 1, -2),
                ChunkCoord::new(1, 0, -1),
            ];
            let mut active_meshes = HashSet::new();
            for center in steps {
                streamer.update_focus(center, 1);
                for ev in drive_with_timeout(&mut streamer, Duration::from_secs(5)) {
                    match ev {
                        WorldEvent::MeshReady { coord, .. } => {
                            active_meshes.insert(coord);
                        }
                        WorldEvent::ChunkUnloaded(coord) => {
                            active_meshes.remove(&coord);
                        }
                    }
                }
            }

            let last = *steps.last().unwrap();
            let unload_r = 1 + hysteresis;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let coord = last.offset(dx, dy, dz).unwrap();
                        assert!(active_meshes.contains(&coord));
                        assert!(streamer.chunk(coord).is_some());
                    }
                }
            }
            assert!(
                active_meshes
                    .iter()
                    .all(|&c| within_radius(last, unload_r, c))
            );
            assert!(
                streamer
                    .chunks()
                    .keys()
                    .all(|&c| within_radius(last, unload_r, c))
            );
            if hysteresis == 0 {
                assert_eq!(active_meshes.len(), 27);
                assert_eq!(streamer.stats().loaded_chunks, 27);
            }
        }
    }
}
