//! GPU 3D 环形光照体（Toroidal 3D Light Volume）与局部子块异步上传通道。
//!
//! 设计要点：
//! - 两张同尺寸 `256 × 192 × 256`（`16 × 12 × 16` 个 L0 区块，1.0m 精度）3D 纹理：
//!   - `light_volume`（`Rgba8Unorm`，48 MiB）：存储 `(r, g, b, sky)`，全暗不透明格为 `(0, 0, 0, 0)`；
//!   - `light_valid_volume`（`R8Unorm`，12 MiB）：全暗不透明格写 `0`，其余有效格写 `255`；
//! - 两张纹理均采用 `AddressMode::Repeat + FilterMode::Linear`，着色器在 `local_pos + geom_n * 0.5`
//!   处仅需 2 次硬件三线性 `textureSampleLevel(..., 0.0)` 并相除，与 8 角点遮挡感知插值数学完全等价；
//! - 通过 `slot_owner` 精确追踪每个环形槽位在显存中的归属，仅上传真正变更或新滑入窗口的 `16³` 子块。

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::lighting::{LIGHT_EDGE, LightChunkUpdate, LightTileData};
use crate::mesh_pack::CHUNK_SIZE_METERS;
use crate::visual_streamer::VisualStreamer;
use bevy::asset::RenderAssetUsages;
use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::prelude::*;
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::{
    Extent3d, Origin3d, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect,
    TextureDimension, TextureFormat, TextureUsages, TextureViewDescriptor,
};
use bevy::render::renderer::RenderQueue;
use bevy::render::texture::GpuImage;
use bevy::render::{Extract, ExtractSchedule, Render, RenderApp, RenderSystems};
use voxel::ChunkCoord;

pub const LIGHT_VOL_CHUNKS_XZ: i64 = 16;
pub const LIGHT_VOL_CHUNKS_Y: i64 = 12;
pub const LIGHT_CELLS_PER_CHUNK: u32 = LIGHT_EDGE as u32;
pub const LIGHT_VOL_TEXELS_XZ: u32 = LIGHT_VOL_CHUNKS_XZ as u32 * LIGHT_CELLS_PER_CHUNK;
pub const LIGHT_VOL_TEXELS_Y: u32 = LIGHT_VOL_CHUNKS_Y as u32 * LIGHT_CELLS_PER_CHUNK;
pub const LIGHT_VOL_SLOT_COUNT: usize =
    (LIGHT_VOL_CHUNKS_XZ as usize) * (LIGHT_VOL_CHUNKS_Y as usize) * (LIGHT_VOL_CHUNKS_XZ as usize);
pub const LIGHT_TILE_CELLS: usize = LIGHT_EDGE * LIGHT_EDGE * LIGHT_EDGE;

pub(crate) const DEFAULT_SKY_TILE: LightTileData = LightTileData::Uniform {
    rgba: [0, 0, 0, 255],
    valid: 255,
};

/// 传递给 `TerrainUniform` 的 3D 环形光照体局部参数（浮动原点安全）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightVolumeUniformParams {
    pub center_local: Vec4,
    pub half_extents: Vec4,
    pub anchor_wrap: Vec4,
}

impl Default for LightVolumeUniformParams {
    fn default() -> Self {
        Self {
            center_local: Vec4::ZERO,
            half_extents: Vec4::new(
                (LIGHT_VOL_CHUNKS_XZ as f32 * CHUNK_SIZE_METERS) * 0.5,
                (LIGHT_VOL_CHUNKS_Y as f32 * CHUNK_SIZE_METERS) * 0.5,
                (LIGHT_VOL_CHUNKS_XZ as f32 * CHUNK_SIZE_METERS) * 0.5,
                0.0,
            ),
            anchor_wrap: Vec4::ZERO,
        }
    }
}

#[derive(Clone)]
pub(crate) struct GpuLightTileUpload {
    pub(crate) origin: Origin3d,
    pub(crate) data: LightTileData,
}

#[derive(Resource, Clone)]
struct SharedLightUploadQueue(Arc<Mutex<Vec<GpuLightTileUpload>>>);

#[derive(Resource, Clone)]
struct LightVolumeGpuHandles {
    light: Handle<Image>,
    valid: Handle<Image>,
}

#[derive(Resource, Default)]
struct RenderPendingLightUploads {
    uploads: Vec<GpuLightTileUpload>,
    uniform_rgba_scratch: Vec<u8>,
    uniform_valid_scratch: Vec<u8>,
}

/// 主世界侧 3D 环形光照体窗口追踪与增量上传调度状态。
#[derive(Resource)]
pub struct LightVolumeState {
    origin_chunk: Option<ChunkCoord>,
    slot_owner: Box<[Option<ChunkCoord>; LIGHT_VOL_SLOT_COUNT]>,
    pending_uploads: HashMap<ChunkCoord, LightTileData>,
    upload_queue: Arc<Mutex<Vec<GpuLightTileUpload>>>,
}

impl LightVolumeState {
    #[must_use]
    pub(crate) fn new(upload_queue: Arc<Mutex<Vec<GpuLightTileUpload>>>) -> Self {
        Self {
            origin_chunk: None,
            slot_owner: vec![None; LIGHT_VOL_SLOT_COUNT]
                .into_boxed_slice()
                .try_into()
                .expect("槽位数组长度与 LIGHT_VOL_SLOT_COUNT 严格相等"),
            pending_uploads: HashMap::new(),
            upload_queue,
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn slot_owner_for(&self, coord: ChunkCoord) -> Option<ChunkCoord> {
        self.slot_owner[toroidal_slot_index(coord)]
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn texel_origin_for(coord: ChunkCoord) -> Origin3d {
        chunk_to_texel_origin(coord)
    }

    /// 以相机当前聚焦 L0 区块为中心滚动 3D 环形窗口，仅对新滑入的区块拉取已加载光照或清空脏旧槽位。
    pub fn sync_window(&mut self, focus: ChunkCoord, streamer: &VisualStreamer) {
        let target_origin = window_origin_for_focus(focus);
        if self.origin_chunk == Some(target_origin) {
            return;
        }
        let prev_origin = self.origin_chunk;
        self.origin_chunk = Some(target_origin);

        for dz in 0..LIGHT_VOL_CHUNKS_XZ {
            let cz = target_origin.z + dz;
            for dy in 0..LIGHT_VOL_CHUNKS_Y {
                let cy = target_origin.y + dy;
                for dx in 0..LIGHT_VOL_CHUNKS_XZ {
                    let cx = target_origin.x + dx;
                    let coord = ChunkCoord::new(cx, cy, cz);
                    if prev_origin.is_some_and(|prev| contains_in_window(prev, coord)) {
                        continue;
                    }
                    let slot = toroidal_slot_index(coord);
                    if let Some(tile) = streamer.build_light_tile(coord) {
                        self.slot_owner[slot] = Some(coord);
                        self.pending_uploads.insert(coord, tile.data);
                    } else if self.slot_owner[slot].is_some() {
                        self.slot_owner[slot] = None;
                        self.pending_uploads.insert(coord, DEFAULT_SKY_TILE);
                    }
                }
            }
        }
    }

    /// 接收单个 L0 区块的增量光照切片（仅窗口内区块立即入队上传；窗口外由 `sync_window` 滑入时按需补齐）。
    pub fn apply_light_update(&mut self, tile: &LightChunkUpdate) {
        let Some(origin) = self.origin_chunk else {
            return;
        };
        if !contains_in_window(origin, tile.coord) {
            return;
        }
        let slot = toroidal_slot_index(tile.coord);
        self.slot_owner[slot] = Some(tile.coord);
        self.pending_uploads.insert(tile.coord, tile.data.clone());
    }

    /// 区块卸载时若当前仍占用环形槽位，则清回默认满天光以防相邻采样读到已卸载陈旧暗区。
    pub fn apply_light_unload(&mut self, coord: ChunkCoord) {
        let slot = toroidal_slot_index(coord);
        if self.slot_owner[slot] == Some(coord) {
            self.slot_owner[slot] = None;
            self.pending_uploads.insert(coord, DEFAULT_SKY_TILE);
        }
    }

    /// 切换世界 / 返回标题时清空所有已被写入过的显存槽位并重置窗口原点。
    pub fn reset_for_world_change(&mut self) {
        self.pending_uploads.clear();
        self.origin_chunk = None;
        let mut clears = Vec::new();
        for (slot, owner) in self.slot_owner.iter_mut().enumerate() {
            if owner.take().is_some() {
                clears.push(GpuLightTileUpload {
                    origin: slot_index_to_texel_origin(slot),
                    data: DEFAULT_SKY_TILE,
                });
            }
        }
        if !clears.is_empty()
            && let Ok(mut queue) = self.upload_queue.lock()
        {
            queue.extend(clears);
        }
    }

    /// 将本帧去重后的所有增量切片提交至渲染线程上传队列。
    pub fn flush_to_render_queue(&mut self) {
        if self.pending_uploads.is_empty() {
            return;
        }
        if let Ok(mut queue) = self.upload_queue.lock() {
            queue.reserve(self.pending_uploads.len());
            for (coord, data) in self.pending_uploads.drain() {
                queue.push(GpuLightTileUpload {
                    origin: chunk_to_texel_origin(coord),
                    data,
                });
            }
        }
    }

    /// 计算与当前浮动原点 `anchor` 对齐的 Shader 均匀参数（走百万米不丢 `f32` 精度）。
    #[must_use]
    pub fn uniform_params(&self, anchor: ChunkCoord) -> LightVolumeUniformParams {
        let origin = self
            .origin_chunk
            .unwrap_or_else(|| window_origin_for_focus(anchor));
        compute_light_volume_uniform_params(origin, anchor)
    }
}

#[inline]
#[must_use]
pub const fn window_origin_for_focus(focus: ChunkCoord) -> ChunkCoord {
    ChunkCoord::new(
        focus.x - LIGHT_VOL_CHUNKS_XZ / 2,
        focus.y - LIGHT_VOL_CHUNKS_Y / 2,
        focus.z - LIGHT_VOL_CHUNKS_XZ / 2,
    )
}

#[inline]
#[must_use]
pub const fn contains_in_window(origin: ChunkCoord, coord: ChunkCoord) -> bool {
    coord.x >= origin.x
        && coord.x < origin.x + LIGHT_VOL_CHUNKS_XZ
        && coord.y >= origin.y
        && coord.y < origin.y + LIGHT_VOL_CHUNKS_Y
        && coord.z >= origin.z
        && coord.z < origin.z + LIGHT_VOL_CHUNKS_XZ
}

#[inline]
#[must_use]
pub const fn toroidal_slot_coords(coord: ChunkCoord) -> (usize, usize, usize) {
    (
        coord.x.rem_euclid(LIGHT_VOL_CHUNKS_XZ) as usize,
        coord.y.rem_euclid(LIGHT_VOL_CHUNKS_Y) as usize,
        coord.z.rem_euclid(LIGHT_VOL_CHUNKS_XZ) as usize,
    )
}

#[inline]
#[must_use]
pub const fn toroidal_slot_index(coord: ChunkCoord) -> usize {
    let (sx, sy, sz) = toroidal_slot_coords(coord);
    sx + (LIGHT_VOL_CHUNKS_XZ as usize) * (sy + (LIGHT_VOL_CHUNKS_Y as usize) * sz)
}

#[inline]
#[must_use]
const fn slot_index_to_texel_origin(slot: usize) -> Origin3d {
    let xz = LIGHT_VOL_CHUNKS_XZ as usize;
    let y = LIGHT_VOL_CHUNKS_Y as usize;
    let sx = slot % xz;
    let sy = (slot / xz) % y;
    let sz = slot / (xz * y);
    Origin3d {
        x: (sx as u32) * LIGHT_CELLS_PER_CHUNK,
        y: (sy as u32) * LIGHT_CELLS_PER_CHUNK,
        z: (sz as u32) * LIGHT_CELLS_PER_CHUNK,
    }
}

#[inline]
#[must_use]
pub const fn chunk_to_texel_origin(coord: ChunkCoord) -> Origin3d {
    let (sx, sy, sz) = toroidal_slot_coords(coord);
    Origin3d {
        x: (sx as u32) * LIGHT_CELLS_PER_CHUNK,
        y: (sy as u32) * LIGHT_CELLS_PER_CHUNK,
        z: (sz as u32) * LIGHT_CELLS_PER_CHUNK,
    }
}

#[must_use]
pub fn compute_light_volume_uniform_params(
    origin: ChunkCoord,
    anchor: ChunkCoord,
) -> LightVolumeUniformParams {
    let center_chunks_x = (origin.x - anchor.x) as f32 + (LIGHT_VOL_CHUNKS_XZ as f32) * 0.5;
    let center_chunks_y = (origin.y - anchor.y) as f32 + (LIGHT_VOL_CHUNKS_Y as f32) * 0.5;
    let center_chunks_z = (origin.z - anchor.z) as f32 + (LIGHT_VOL_CHUNKS_XZ as f32) * 0.5;
    let (ax, ay, az) = toroidal_slot_coords(anchor);
    LightVolumeUniformParams {
        center_local: Vec4::new(
            center_chunks_x * CHUNK_SIZE_METERS,
            center_chunks_y * CHUNK_SIZE_METERS,
            center_chunks_z * CHUNK_SIZE_METERS,
            0.0,
        ),
        half_extents: Vec4::new(
            (LIGHT_VOL_CHUNKS_XZ as f32 * CHUNK_SIZE_METERS) * 0.5,
            (LIGHT_VOL_CHUNKS_Y as f32 * CHUNK_SIZE_METERS) * 0.5,
            (LIGHT_VOL_CHUNKS_XZ as f32 * CHUNK_SIZE_METERS) * 0.5,
            0.0,
        ),
        anchor_wrap: Vec4::new(
            ax as f32 * CHUNK_SIZE_METERS,
            ay as f32 * CHUNK_SIZE_METERS,
            az as f32 * CHUNK_SIZE_METERS,
            0.0,
        ),
    }
}

/// 构造启动期 3D 环形光照体纹理对（初始化为满天光有效态，上传后释放 CPU 副本）。
#[must_use]
pub fn build_light_volume_images() -> (Image, Image) {
    let size = Extent3d {
        width: LIGHT_VOL_TEXELS_XZ,
        height: LIGHT_VOL_TEXELS_Y,
        depth_or_array_layers: LIGHT_VOL_TEXELS_XZ,
    };
    let texel_count = (LIGHT_VOL_TEXELS_XZ as usize)
        * (LIGHT_VOL_TEXELS_Y as usize)
        * (LIGHT_VOL_TEXELS_XZ as usize);
    let mut light_bytes = vec![0_u8; texel_count * 4];
    for px in light_bytes.chunks_exact_mut(4) {
        px[3] = 255;
    }
    let valid_bytes = vec![255_u8; texel_count];

    let sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        label: Some("verdantor_light_volume_sampler".to_owned()),
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        address_mode_w: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Nearest,
        ..default()
    });

    let mut light_img = Image::new(
        size,
        TextureDimension::D3,
        light_bytes,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    light_img.texture_descriptor.label = Some("verdantor_light_volume");
    light_img.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
    light_img.texture_view_descriptor = Some(TextureViewDescriptor {
        label: Some("verdantor_light_volume_view"),
        ..Default::default()
    });
    light_img.sampler = sampler.clone();

    let mut valid_img = Image::new(
        size,
        TextureDimension::D3,
        valid_bytes,
        TextureFormat::R8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    valid_img.texture_descriptor.label = Some("verdantor_light_valid_volume");
    valid_img.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
    valid_img.texture_view_descriptor = Some(TextureViewDescriptor {
        label: Some("verdantor_light_valid_volume_view"),
        ..Default::default()
    });
    valid_img.sampler = sampler;

    (light_img, valid_img)
}

/// 注册 3D 环形光照体的主世界资源与渲染世界局部子块上传系统。
pub fn init_light_volume_resources(
    app: &mut App,
    light_handle: Handle<Image>,
    valid_handle: Handle<Image>,
) {
    let upload_queue = Arc::new(Mutex::new(Vec::new()));
    app.insert_resource(LightVolumeState::new(Arc::clone(&upload_queue)));
    app.insert_resource(SharedLightUploadQueue(Arc::clone(&upload_queue)));

    if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
        render_app
            .insert_resource(LightVolumeGpuHandles {
                light: light_handle,
                valid: valid_handle,
            })
            .init_resource::<RenderPendingLightUploads>()
            .add_systems(ExtractSchedule, extract_light_volume_uploads)
            .add_systems(
                Render,
                upload_light_volume_tiles.in_set(RenderSystems::PrepareResources),
            );
    }
}

fn extract_light_volume_uploads(
    shared: Extract<Option<Res<SharedLightUploadQueue>>>,
    mut pending: ResMut<RenderPendingLightUploads>,
) {
    let Some(shared) = shared.as_ref() else {
        return;
    };
    if let Ok(mut queue) = shared.0.lock()
        && !queue.is_empty()
    {
        pending.uploads.append(&mut queue);
    }
}

fn upload_light_volume_tiles(
    render_queue: Res<RenderQueue>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    handles: Res<LightVolumeGpuHandles>,
    mut pending: ResMut<RenderPendingLightUploads>,
) {
    if pending.uploads.is_empty() {
        return;
    }
    let (Some(light_gpu), Some(valid_gpu)) = (
        gpu_images.get(&handles.light),
        gpu_images.get(&handles.valid),
    ) else {
        // 首帧初始 3D 纹理尚未完成资产准备时保留队列，下一帧自动补传。
        return;
    };

    let tile_extent = Extent3d {
        width: LIGHT_CELLS_PER_CHUNK,
        height: LIGHT_CELLS_PER_CHUNK,
        depth_or_array_layers: LIGHT_CELLS_PER_CHUNK,
    };
    let rgba_layout = TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(LIGHT_CELLS_PER_CHUNK * 4),
        rows_per_image: Some(LIGHT_CELLS_PER_CHUNK),
    };
    let valid_layout = TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(LIGHT_CELLS_PER_CHUNK),
        rows_per_image: Some(LIGHT_CELLS_PER_CHUNK),
    };

    let RenderPendingLightUploads {
        uploads,
        uniform_rgba_scratch,
        uniform_valid_scratch,
    } = &mut *pending;

    for upload in uploads.drain(..) {
        let (rgba_slice, valid_slice): (&[u8], &[u8]) = match &upload.data {
            LightTileData::Uniform { rgba, valid } => {
                if uniform_rgba_scratch.len() != LIGHT_TILE_CELLS * 4 {
                    uniform_rgba_scratch.resize(LIGHT_TILE_CELLS * 4, 0);
                }
                for px in uniform_rgba_scratch.chunks_exact_mut(4) {
                    px.copy_from_slice(rgba);
                }
                if uniform_valid_scratch.len() != LIGHT_TILE_CELLS {
                    uniform_valid_scratch.resize(LIGHT_TILE_CELLS, 0);
                }
                uniform_valid_scratch.fill(*valid);
                (
                    uniform_rgba_scratch.as_slice(),
                    uniform_valid_scratch.as_slice(),
                )
            }
            LightTileData::Dense { rgba, valid } => (&rgba[..], &valid[..]),
        };

        render_queue.write_texture(
            TexelCopyTextureInfo {
                texture: &light_gpu.texture,
                mip_level: 0,
                origin: upload.origin,
                aspect: TextureAspect::All,
            },
            rgba_slice,
            rgba_layout,
            tile_extent,
        );
        render_queue.write_texture(
            TexelCopyTextureInfo {
                texture: &valid_gpu.texture,
                mip_level: 0,
                origin: upload.origin,
                aspect: TextureAspect::All,
            },
            valid_slice,
            valid_layout,
            tile_extent,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lod_tree::{LodQuality, LodViewParams};
    use crate::visual_streamer::VisualStreamerConfig;
    use content::ContentRegistry;
    use world::VoxelWorld;
    use worldgen::{TerrainConfig, TerrainGenerator};

    #[test]
    fn toroidal_uvw_matches_chunk_texel_center_at_negative_and_distant_anchors() {
        let vol_size = Vec3::new(
            LIGHT_VOL_TEXELS_XZ as f32,
            LIGHT_VOL_TEXELS_Y as f32,
            LIGHT_VOL_TEXELS_XZ as f32,
        );
        for anchor in [
            ChunkCoord::new(0, 0, 0),
            ChunkCoord::new(-37, -5, 19),
            ChunkCoord::new(62_500, 14, -48_123),
        ] {
            let origin = window_origin_for_focus(anchor);
            let params = compute_light_volume_uniform_params(origin, anchor);
            for (dcx, dcy, dcz) in [(-1, 0, 0), (0, 0, 0), (3, -2, 5)] {
                let coord = ChunkCoord::new(anchor.x + dcx, anchor.y + dcy, anchor.z + dcz);
                let cell = (3_u32, 7_u32, 11_u32);
                let local_m = Vec3::new(
                    dcx as f32 * CHUNK_SIZE_METERS + cell.0 as f32 + 0.5,
                    dcy as f32 * CHUNK_SIZE_METERS + cell.1 as f32 + 0.5,
                    dcz as f32 * CHUNK_SIZE_METERS + cell.2 as f32 + 0.5,
                );
                let uvw = (local_m + params.anchor_wrap.truncate()) / vol_size;
                let wrapped = Vec3::new(
                    uvw.x.rem_euclid(1.0),
                    uvw.y.rem_euclid(1.0),
                    uvw.z.rem_euclid(1.0),
                );
                let tex_origin = chunk_to_texel_origin(coord);
                let expected = Vec3::new(
                    (tex_origin.x + cell.0) as f32 + 0.5,
                    (tex_origin.y + cell.1) as f32 + 0.5,
                    (tex_origin.z + cell.2) as f32 + 0.5,
                ) / vol_size;
                assert!(
                    (wrapped - expected).length() < 1e-5,
                    "anchor={anchor:?}, coord={coord:?}, wrapped={wrapped:?}, expected={expected:?}"
                );
            }
        }
    }

    #[test]
    fn two_tap_premultiplied_trilinear_matches_eight_corner_occlusion_filter() {
        // 构造一个 2×2×2 采样邻域：其中 x=0 侧为暗不透明岩墙 (rgba=0, valid=0)，x=1 侧为满天光空气 (sky=1, valid=1)。
        let mut light_corners = [0.0_f32; 8];
        let mut valid_corners = [0.0_f32; 8];
        for idx in 0..8 {
            let x = idx & 1;
            if x == 1 {
                light_corners[idx] = 1.0;
                valid_corners[idx] = 1.0;
            }
        }
        let fx = 0.25_f32;
        let fy = 0.4_f32;
        let fz = 0.6_f32;
        let wx = [1.0 - fx, fx];
        let wy = [1.0 - fy, fy];
        let wz = [1.0 - fz, fz];

        // 模拟硬件 2 次三线性采样（raw_light / valid_w）。
        let mut raw_light = 0.0_f32;
        let mut valid_w = 0.0_f32;
        for (z, &wz_v) in wz.iter().enumerate() {
            for (y, &wy_v) in wy.iter().enumerate() {
                for (x, &wx_v) in wx.iter().enumerate() {
                    let w = wx_v * wy_v * wz_v;
                    let idx = x + 2 * (y + 2 * z);
                    raw_light += w * light_corners[idx];
                    valid_w += w * valid_corners[idx];
                }
            }
        }
        let gpu_two_tap = raw_light / valid_w;
        assert!(
            (gpu_two_tap - 1.0).abs() < 1e-6,
            "暗不透明岩墙不得拉低空气侧满天光采样: got={gpu_two_tap}"
        );
    }

    #[test]
    fn sliding_window_pulls_loaded_tiles_and_clears_evicted_toroidal_slots() {
        let queue = Arc::new(Mutex::new(Vec::new()));
        let mut state = LightVolumeState::new(Arc::clone(&queue));
        let content = ContentRegistry::builtin_core_arc();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let world = VoxelWorld::new(generator, content.emissive_rules());
        let mut streamer = VisualStreamer::new(
            generator,
            content,
            VisualStreamerConfig {
                max_in_flight_gen: 8,
                max_in_flight_mesh: 8,
                unload_hysteresis: 0,
                max_lod: 0,
            },
        );
        streamer.update_focus(&world, ChunkCoord::new(0, 0, 0), 0);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&world, &mut ev);

        state.sync_window(ChunkCoord::new(0, 0, 0), &streamer);
        assert!(
            state
                .pending_uploads
                .contains_key(&ChunkCoord::new(0, 0, 0))
        );
        state.flush_to_render_queue();
        assert!(!queue.lock().unwrap().is_empty());
        queue.lock().unwrap().clear();

        // 向 +X 移动 16 块（正好绕回同一个环形槽位）：旧槽位原本由 (0,0,0) 占用，新窗口处 (16,0,0) 未加载，必须下发清空切片。
        state.sync_window(ChunkCoord::new(16, 0, 0), &streamer);
        assert_eq!(
            state.pending_uploads.get(&ChunkCoord::new(16, 0, 0)),
            Some(&DEFAULT_SKY_TILE)
        );
    }

    #[test]
    fn light_volume_images_have_descriptive_gpu_debug_labels() {
        let (light_img, valid_img) = build_light_volume_images();
        assert_eq!(
            light_img.texture_descriptor.label,
            Some("verdantor_light_volume")
        );
        assert_eq!(
            valid_img.texture_descriptor.label,
            Some("verdantor_light_valid_volume")
        );
        assert_eq!(
            light_img
                .texture_view_descriptor
                .as_ref()
                .and_then(|v| v.label),
            Some("verdantor_light_volume_view")
        );
        assert_eq!(
            valid_img
                .texture_view_descriptor
                .as_ref()
                .and_then(|v| v.label),
            Some("verdantor_light_valid_volume_view")
        );
    }

    #[test]
    fn cold_start_deep_rock_and_boundary_emissive_edit_tiles_overwrite_toroidal_gpu_slots() {
        let content = ContentRegistry::builtin_core_arc();
        let lantern = content.block_id_by_name("core:lantern_stone").unwrap();
        let stone = content.block_id_by_name("core:stone").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig {
            seed: 11,
            base_height: 10,
            relief: 0.0,
            sea_level: 0,
            caves: false,
            ..TerrainConfig::default()
        });
        let mut world = VoxelWorld::new(generator, content.emissive_rules());
        let mut streamer = VisualStreamer::new(
            generator,
            content,
            VisualStreamerConfig {
                max_in_flight_gen: 8,
                max_in_flight_mesh: 8,
                unload_hysteresis: 0,
                max_lod: 4,
            },
        );

        // 冷启动设置视图但尚未 poll（驻留为空），环形 GPU 光照体窗口初始化为默认满天光槽位。
        let focus = ChunkCoord::new(0, 0, 0);
        streamer.update_view(
            &world,
            LodViewParams::from_focus(
                focus,
                2,
                std::f32::consts::FRAC_PI_4,
                720.0,
                4,
                LodQuality::Medium,
            ),
        );
        assert_eq!(streamer.stats().loaded_chunks, 0);

        let queue = Arc::new(Mutex::new(Vec::new()));
        let mut lv = LightVolumeState::new(Arc::clone(&queue));
        lv.sync_window(focus, &streamer);
        lv.flush_to_render_queue();
        queue.lock().unwrap().clear();

        // 1. 首次在 (0,0,0) 边界 x=28 放灯笼：必须同步产出 (0,0,0) 与 +X 邻块 (1,0,0) 含点光切片并入队。
        let lantern_rep = world.edit_block([28, 20, 16], lantern).unwrap();
        let lantern_lights = streamer.notify_world_edits(&world, &lantern_rep);
        for tile in &lantern_lights {
            lv.apply_light_update(tile);
        }
        let nb = ChunkCoord::new(1, 0, 0);
        let nb_tile = lv
            .pending_uploads
            .get(&nb)
            .expect("+X 邻块必须随冷启动边界放灯立即入队 GPU 上传");
        match nb_tile {
            LightTileData::Dense { rgba, .. } => {
                // 1.0m 单元 (cx=0, cy=10, cz=8) 毗邻世界体素 (28, 20, 16)。
                let cell_idx = 16 * (10 + 16 * 8);
                let px = &rgba[cell_idx * 4..cell_idx * 4 + 4];
                assert!(
                    px[0] > 0 || px[1] > 0 || px[2] > 0,
                    "+X 邻块 GPU 切片边界单元必须带非零 RGB 点光: {px:?}"
                );
            }
            other => panic!("+X 邻块受灯笼点光照亮后应产出 Dense 切片: {other:?}"),
        }

        // 2. 首次修改深岩块 (0, -3, 0)：必须产出全暗切片覆盖环形槽位默认的 DEFAULT_SKY_TILE。
        let deep = ChunkCoord::new(0, -3, 0);
        let deep_orig = deep.origin_voxel().unwrap();
        let deep_rep = world
            .edit_block(
                [deep_orig[0] + 8, deep_orig[1] + 8, deep_orig[2] + 8],
                stone,
            )
            .unwrap();
        let deep_lights = streamer.notify_world_edits(&world, &deep_rep);
        for tile in &deep_lights {
            lv.apply_light_update(tile);
        }
        assert_eq!(
            lv.pending_uploads.get(&deep),
            Some(&LightTileData::Uniform {
                rgba: [0, 0, 0, 0],
                valid: 0,
            }),
            "深岩块编辑后必须立即推送全暗瓦片覆盖环形槽位默认天光"
        );
    }
}
