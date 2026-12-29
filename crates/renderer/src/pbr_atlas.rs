use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

use bevy::asset::RenderAssetUsages;
use bevy::image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor};
use bevy::prelude::*;
use bevy::render::render_resource::{
    Extent3d, TextureDataOrder, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
    TextureViewDescriptor, TextureViewDimension,
};
use content::{ContentRegistry, MaterialDef};
use image::{GrayImage, RgbaImage, imageops::FilterType};

/// 默认自适应贴图数组单边分辨率上限（像素）。
pub const DEFAULT_MAX_TEXTURE_SIZE: u32 = 1024;

/// 材质贴图通道掩码：存在有效反照率贴图。
pub const MAT_FLAG_HAS_ALBEDO: u32 = 1 << 0;
/// 材质贴图通道掩码：存在有效 OpenGL 切线空间法线贴图。
pub const MAT_FLAG_HAS_NORMAL: u32 = 1 << 1;
/// 材质贴图通道掩码：存在有效粗糙度贴图（打包在 ORM 的 G 通道）。
pub const MAT_FLAG_HAS_ROUGHNESS_MAP: u32 = 1 << 2;
/// 材质贴图通道掩码：存在有效环境光遮蔽贴图（打包在 ORM 的 R 通道）。
pub const MAT_FLAG_HAS_AO_MAP: u32 = 1 << 3;

/// 单个统一物质槽位在 `Texture2DArray` 中的层索引与通道掩码。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PbrLayerAssignment {
    pub texture_layer: u32,
    pub map_flags: u32,
}

/// 启动期构建 GPU `Texture2DArray` 的尺寸、显存占用与耗时统计。
#[derive(Resource, Debug, Clone, Copy, Default, PartialEq)]
pub struct PbrAtlasStats {
    pub width: u32,
    pub height: u32,
    pub layer_count: u32,
    pub mip_level_count: u32,
    pub vram_bytes: usize,
    pub loaded_maps: usize,
    pub expected_maps: usize,
    pub from_pack_dir: bool,
    pub build_ms: f64,
}

impl PbrAtlasStats {
    #[inline]
    #[must_use]
    pub const fn is_fallback_1x1(&self) -> bool {
        self.loaded_maps == 0
    }
}

/// CPU 端构建完成、待注册至 `Assets<Image>` 的三套 `Texture2DArray` 资产与槽位映射。
pub struct BuiltPbrAtlas {
    pub albedo_array: Image,
    pub normal_array: Image,
    pub orm_array: Image,
    pub slots: Vec<PbrLayerAssignment>,
    pub stats: PbrAtlasStats,
}

struct DecodedMaterialMaps {
    slot: u16,
    fallback_roughness: f32,
    albedo: Option<RgbaImage>,
    normal: Option<RgbaImage>,
    roughness: Option<GrayImage>,
    ao: Option<GrayImage>,
    decoded_count: usize,
}

struct LayerMipChain {
    albedo: Vec<u8>,
    normal: Vec<u8>,
    orm: Vec<u8>,
}

/// 从 `ContentRegistry` 统一物质定义加载贴图并构建带完整 Mipmap 链的三套 `Texture2DArray`。
///
/// 当内容包包含真实贴图时仅分配实际有贴图的材质层（不为未贴图材质额外烘焙全分辨率占位空层）；
/// 当内容包无磁盘目录、未配置贴图或磁盘贴图尚未下载时，自动退回 `1x1x1` 中性默认数组，绝不 panic。
#[must_use]
pub fn build_pbr_atlas(
    registry: &ContentRegistry,
    max_texture_size: u32,
    force_size: Option<u32>,
) -> BuiltPbrAtlas {
    let started = Instant::now();
    let total_slots = registry.materials().len();
    let mut assignments = vec![PbrLayerAssignment::default(); total_slots];

    let expected_maps: usize = registry
        .materials()
        .iter()
        .map(count_material_texture_refs)
        .sum();
    let from_pack_dir = registry.pack_dir().is_some();

    let Some(pack_dir) = registry.pack_dir() else {
        return build_fallback_atlas(
            assignments,
            expected_maps,
            from_pack_dir,
            started.elapsed().as_secs_f64() * 1000.0,
        );
    };

    let active_mats: Vec<&MaterialDef> = registry
        .materials()
        .iter()
        .filter(|m| !m.id.is_empty() && has_any_texture_ref(m))
        .collect();

    if active_mats.is_empty() {
        return build_fallback_atlas(
            assignments,
            expected_maps,
            from_pack_dir,
            started.elapsed().as_secs_f64() * 1000.0,
        );
    }

    let decoded: Vec<DecodedMaterialMaps> = std::thread::scope(|scope| {
        let handles: Vec<_> = active_mats
            .iter()
            .map(|&mat| scope.spawn(move || decode_material_maps(pack_dir, mat)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("texture decode worker panicked"))
            .collect()
    });

    let total_loaded: usize = decoded.iter().map(|d| d.decoded_count).sum();
    if total_loaded == 0 {
        return build_fallback_atlas(
            assignments,
            expected_maps,
            from_pack_dir,
            started.elapsed().as_secs_f64() * 1000.0,
        );
    }

    let (target_w, target_h) = resolve_target_dimensions(&decoded, max_texture_size, force_size);
    let mip_level_count = compute_mip_level_count(target_w, target_h);

    let mut textured_entries: Vec<&DecodedMaterialMaps> = Vec::with_capacity(decoded.len());
    for item in &decoded {
        if item.decoded_count == 0 {
            continue;
        }
        let layer_idx = textured_entries.len() as u32;
        let mut flags = 0_u32;
        if item.albedo.is_some() {
            flags |= MAT_FLAG_HAS_ALBEDO;
        }
        if item.normal.is_some() {
            flags |= MAT_FLAG_HAS_NORMAL;
        }
        if item.roughness.is_some() {
            flags |= MAT_FLAG_HAS_ROUGHNESS_MAP;
        }
        if item.ao.is_some() {
            flags |= MAT_FLAG_HAS_AO_MAP;
        }
        assignments[usize::from(item.slot)] = PbrLayerAssignment {
            texture_layer: layer_idx,
            map_flags: flags,
        };
        textured_entries.push(item);
    }

    let layer_count = textured_entries.len() as u32;
    let layer_bytes = layer_mip_chain_bytes(target_w, target_h, mip_level_count);

    let layers: Vec<LayerMipChain> = std::thread::scope(|scope| {
        let handles: Vec<_> = textured_entries
            .into_iter()
            .map(|entry| {
                scope.spawn(move || {
                    build_material_layer(entry, target_w, target_h, mip_level_count, layer_bytes)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("mipmap builder worker panicked"))
            .collect()
    });

    let total_bytes_per_array = layer_bytes * layer_count as usize;
    let mut albedo_data = Vec::with_capacity(total_bytes_per_array);
    let mut normal_data = Vec::with_capacity(total_bytes_per_array);
    let mut orm_data = Vec::with_capacity(total_bytes_per_array);

    for layer in layers {
        albedo_data.extend_from_slice(&layer.albedo);
        normal_data.extend_from_slice(&layer.normal);
        orm_data.extend_from_slice(&layer.orm);
    }

    let albedo_array = make_array_image(
        "verdantor_pbr_albedo_array",
        "verdantor_pbr_albedo_array_view",
        target_w,
        target_h,
        layer_count,
        mip_level_count,
        TextureFormat::Rgba8UnormSrgb,
        albedo_data,
    );
    let normal_array = make_array_image(
        "verdantor_pbr_normal_array",
        "verdantor_pbr_normal_array_view",
        target_w,
        target_h,
        layer_count,
        mip_level_count,
        TextureFormat::Rgba8Unorm,
        normal_data,
    );
    let orm_array = make_array_image(
        "verdantor_pbr_orm_array",
        "verdantor_pbr_orm_array_view",
        target_w,
        target_h,
        layer_count,
        mip_level_count,
        TextureFormat::Rgba8Unorm,
        orm_data,
    );

    let build_ms = started.elapsed().as_secs_f64() * 1000.0;
    let stats = PbrAtlasStats {
        width: target_w,
        height: target_h,
        layer_count,
        mip_level_count,
        vram_bytes: total_bytes_per_array * 3,
        loaded_maps: total_loaded,
        expected_maps,
        from_pack_dir,
        build_ms,
    };

    BuiltPbrAtlas {
        albedo_array,
        normal_array,
        orm_array,
        slots: assignments,
        stats,
    }
}

fn build_fallback_atlas(
    slots: Vec<PbrLayerAssignment>,
    expected_maps: usize,
    from_pack_dir: bool,
    build_ms: f64,
) -> BuiltPbrAtlas {
    let albedo_array = make_array_image(
        "verdantor_pbr_albedo_array",
        "verdantor_pbr_albedo_array_view",
        1,
        1,
        1,
        1,
        TextureFormat::Rgba8UnormSrgb,
        vec![255, 255, 255, 255],
    );
    let normal_array = make_array_image(
        "verdantor_pbr_normal_array",
        "verdantor_pbr_normal_array_view",
        1,
        1,
        1,
        1,
        TextureFormat::Rgba8Unorm,
        vec![128, 128, 255, 255],
    );
    let orm_array = make_array_image(
        "verdantor_pbr_orm_array",
        "verdantor_pbr_orm_array_view",
        1,
        1,
        1,
        1,
        TextureFormat::Rgba8Unorm,
        vec![255, 255, 0, 255],
    );

    BuiltPbrAtlas {
        albedo_array,
        normal_array,
        orm_array,
        slots,
        stats: PbrAtlasStats {
            width: 1,
            height: 1,
            layer_count: 1,
            mip_level_count: 1,
            vram_bytes: 12,
            loaded_maps: 0,
            expected_maps,
            from_pack_dir,
            build_ms,
        },
    }
}

fn count_material_texture_refs(mat: &MaterialDef) -> usize {
    if mat.id.is_empty() {
        return 0;
    }
    usize::from(!mat.albedo.is_empty())
        + usize::from(!mat.normal.is_empty())
        + usize::from(!mat.roughness_map.is_empty())
        + usize::from(!mat.ao_map.is_empty())
}

fn has_any_texture_ref(mat: &MaterialDef) -> bool {
    count_material_texture_refs(mat) > 0
}

fn decode_material_maps(pack_dir: &Path, mat: &MaterialDef) -> DecodedMaterialMaps {
    let albedo = load_rgba_if_present(pack_dir, &mat.albedo);
    let normal = load_rgba_if_present(pack_dir, &mat.normal);
    let roughness = load_luma_if_present(pack_dir, &mat.roughness_map);
    let ao = load_luma_if_present(pack_dir, &mat.ao_map);
    let decoded_count = usize::from(albedo.is_some())
        + usize::from(normal.is_some())
        + usize::from(roughness.is_some())
        + usize::from(ao.is_some());

    DecodedMaterialMaps {
        slot: mat.slot,
        fallback_roughness: mat.roughness,
        albedo,
        normal,
        roughness,
        ao,
        decoded_count,
    }
}

fn load_rgba_if_present(pack_dir: &Path, rel: &str) -> Option<RgbaImage> {
    if rel.is_empty() {
        return None;
    }
    let path = pack_dir.join(rel);
    if !path.is_file() {
        return None;
    }
    match image::open(&path) {
        Ok(img) => Some(img.to_rgba8()),
        Err(err) => {
            warn!("解码贴图 '{}' 失败，将回退默认颜色: {err}", path.display());
            None
        }
    }
}

fn load_luma_if_present(pack_dir: &Path, rel: &str) -> Option<GrayImage> {
    if rel.is_empty() {
        return None;
    }
    let path = pack_dir.join(rel);
    if !path.is_file() {
        return None;
    }
    match image::open(&path) {
        Ok(img) => Some(img.to_luma8()),
        Err(err) => {
            warn!(
                "解码单通道贴图 '{}' 失败，将回退默认标量: {err}",
                path.display()
            );
            None
        }
    }
}

fn resolve_target_dimensions(
    decoded: &[DecodedMaterialMaps],
    max_texture_size: u32,
    force_size: Option<u32>,
) -> (u32, u32) {
    if let Some(sz) = force_size {
        let clamped = sz.clamp(1, 4096);
        return (clamped, clamped);
    }

    let mut max_w = 1_u32;
    let mut max_h = 1_u32;
    for entry in decoded {
        if let Some(ref img) = entry.albedo {
            max_w = max_w.max(img.width());
            max_h = max_h.max(img.height());
        }
        if let Some(ref img) = entry.normal {
            max_w = max_w.max(img.width());
            max_h = max_h.max(img.height());
        }
        if let Some(ref img) = entry.roughness {
            max_w = max_w.max(img.width());
            max_h = max_h.max(img.height());
        }
        if let Some(ref img) = entry.ao {
            max_w = max_w.max(img.width());
            max_h = max_h.max(img.height());
        }
    }
    let cap = max_texture_size.clamp(1, 4096);
    (max_w.min(cap), max_h.min(cap))
}

#[inline]
pub(crate) const fn compute_mip_level_count(width: u32, height: u32) -> u32 {
    let max_dim = if width > height { width } else { height };
    if max_dim <= 1 {
        1
    } else {
        32 - max_dim.leading_zeros()
    }
}

#[inline]
fn layer_mip_chain_bytes(width: u32, height: u32, mip_levels: u32) -> usize {
    let mut total = 0_usize;
    for level in 0..mip_levels {
        let w = (width >> level).max(1) as usize;
        let h = (height >> level).max(1) as usize;
        total += w * h * 4;
    }
    total
}

fn build_material_layer(
    entry: &DecodedMaterialMaps,
    target_w: u32,
    target_h: u32,
    mip_levels: u32,
    layer_bytes: usize,
) -> LayerMipChain {
    let base_px = (target_w as usize) * (target_h as usize);

    let albedo_mip0: Vec<u8> = match &entry.albedo {
        Some(img) if img.width() == target_w && img.height() == target_h => img.as_raw().clone(),
        Some(img) => {
            image::imageops::resize(img, target_w, target_h, FilterType::Triangle).into_raw()
        }
        None => [255_u8, 255, 255, 255].repeat(base_px),
    };

    let normal_mip0: Vec<u8> = match &entry.normal {
        Some(img) if img.width() == target_w && img.height() == target_h => img.as_raw().clone(),
        Some(img) => {
            let mut resized =
                image::imageops::resize(img, target_w, target_h, FilterType::Triangle).into_raw();
            renormalize_rgba_normals(&mut resized);
            resized
        }
        None => [128_u8, 128, 255, 255].repeat(base_px),
    };

    let rough_resized = entry.roughness.as_ref().map(|img| {
        if img.width() == target_w && img.height() == target_h {
            img.as_raw().clone()
        } else {
            image::imageops::resize(img, target_w, target_h, FilterType::Triangle).into_raw()
        }
    });
    let ao_resized = entry.ao.as_ref().map(|img| {
        if img.width() == target_w && img.height() == target_h {
            img.as_raw().clone()
        } else {
            image::imageops::resize(img, target_w, target_h, FilterType::Triangle).into_raw()
        }
    });

    let fallback_rough_u8 = (entry.fallback_roughness * 255.0)
        .round()
        .clamp(10.0, 255.0) as u8;
    let mut orm_mip0 = Vec::with_capacity(base_px * 4);
    for i in 0..base_px {
        let ao_byte = ao_resized.as_ref().map_or(255, |buf| buf[i]);
        let rough_byte = rough_resized
            .as_ref()
            .map_or(fallback_rough_u8, |buf| buf[i]);
        orm_mip0.extend_from_slice(&[ao_byte, rough_byte, 0, 255]);
    }

    LayerMipChain {
        albedo: build_srgb_mip_chain(albedo_mip0, target_w, target_h, mip_levels, layer_bytes),
        normal: build_normal_mip_chain(normal_mip0, target_w, target_h, mip_levels, layer_bytes),
        orm: build_linear_mip_chain(orm_mip0, target_w, target_h, mip_levels, layer_bytes),
    }
}

fn srgb_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = [0.0_f32; 256];
        for (i, slot) in arr.iter_mut().enumerate() {
            let s = i as f32 / 255.0;
            *slot = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
        }
        arr
    })
}

#[inline]
fn linear_to_srgb_u8(linear: f32) -> u8 {
    let c = linear.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn build_srgb_mip_chain(
    mip0: Vec<u8>,
    width: u32,
    height: u32,
    mip_levels: u32,
    layer_bytes: usize,
) -> Vec<u8> {
    let lut = srgb_lut();
    let mut out = Vec::with_capacity(layer_bytes);
    let mut cur_w = width;
    let mut cur_h = height;
    let mut cur = mip0;
    out.extend_from_slice(&cur);

    for _ in 1..mip_levels {
        let next_w = (cur_w >> 1).max(1);
        let next_h = (cur_h >> 1).max(1);
        let mut next = vec![0_u8; (next_w as usize) * (next_h as usize) * 4];
        let cw = cur_w as usize;
        let ch = cur_h as usize;

        for y in 0..next_h as usize {
            let y0 = (y * 2).min(ch - 1);
            let y1 = (y * 2 + 1).min(ch - 1);
            for x in 0..next_w as usize {
                let x0 = (x * 2).min(cw - 1);
                let x1 = (x * 2 + 1).min(cw - 1);
                let idx = [
                    (y0 * cw + x0) * 4,
                    (y0 * cw + x1) * 4,
                    (y1 * cw + x0) * 4,
                    (y1 * cw + x1) * 4,
                ];
                let dst = (y * next_w as usize + x) * 4;
                for c in 0..3 {
                    let sum = lut[cur[idx[0] + c] as usize]
                        + lut[cur[idx[1] + c] as usize]
                        + lut[cur[idx[2] + c] as usize]
                        + lut[cur[idx[3] + c] as usize];
                    next[dst + c] = linear_to_srgb_u8(sum * 0.25);
                }
                let a = (u16::from(cur[idx[0] + 3])
                    + u16::from(cur[idx[1] + 3])
                    + u16::from(cur[idx[2] + 3])
                    + u16::from(cur[idx[3] + 3])
                    + 2)
                    / 4;
                next[dst + 3] = a as u8;
            }
        }
        out.extend_from_slice(&next);
        cur = next;
        cur_w = next_w;
        cur_h = next_h;
    }
    out
}

fn build_normal_mip_chain(
    mip0: Vec<u8>,
    width: u32,
    height: u32,
    mip_levels: u32,
    layer_bytes: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(layer_bytes);
    let mut cur_w = width;
    let mut cur_h = height;
    let mut cur = mip0;
    out.extend_from_slice(&cur);

    for _ in 1..mip_levels {
        let next_w = (cur_w >> 1).max(1);
        let next_h = (cur_h >> 1).max(1);
        let mut next = vec![0_u8; (next_w as usize) * (next_h as usize) * 4];
        let cw = cur_w as usize;
        let ch = cur_h as usize;

        for y in 0..next_h as usize {
            let y0 = (y * 2).min(ch - 1);
            let y1 = (y * 2 + 1).min(ch - 1);
            for x in 0..next_w as usize {
                let x0 = (x * 2).min(cw - 1);
                let x1 = (x * 2 + 1).min(cw - 1);
                let idx = [
                    (y0 * cw + x0) * 4,
                    (y0 * cw + x1) * 4,
                    (y1 * cw + x0) * 4,
                    (y1 * cw + x1) * 4,
                ];
                let mut sx = 0.0_f32;
                let mut sy = 0.0_f32;
                let mut sz = 0.0_f32;
                for &i in &idx {
                    sx += f32::from(cur[i]) * (2.0 / 255.0) - 1.0;
                    sy += f32::from(cur[i + 1]) * (2.0 / 255.0) - 1.0;
                    sz += f32::from(cur[i + 2]) * (2.0 / 255.0) - 1.0;
                }
                let len_sq = sx * sx + sy * sy + sz * sz;
                let (nx, ny, nz) = if len_sq > 1e-8 {
                    let inv = 1.0 / len_sq.sqrt();
                    (sx * inv, sy * inv, sz * inv)
                } else {
                    (0.0, 0.0, 1.0)
                };
                let dst = (y * next_w as usize + x) * 4;
                next[dst] = ((nx * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                next[dst + 1] = ((ny * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                next[dst + 2] = ((nz * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                next[dst + 3] = 255;
            }
        }
        out.extend_from_slice(&next);
        cur = next;
        cur_w = next_w;
        cur_h = next_h;
    }
    out
}

fn build_linear_mip_chain(
    mip0: Vec<u8>,
    width: u32,
    height: u32,
    mip_levels: u32,
    layer_bytes: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(layer_bytes);
    let mut cur_w = width;
    let mut cur_h = height;
    let mut cur = mip0;
    out.extend_from_slice(&cur);

    for _ in 1..mip_levels {
        let next_w = (cur_w >> 1).max(1);
        let next_h = (cur_h >> 1).max(1);
        let mut next = vec![0_u8; (next_w as usize) * (next_h as usize) * 4];
        let cw = cur_w as usize;
        let ch = cur_h as usize;

        for y in 0..next_h as usize {
            let y0 = (y * 2).min(ch - 1);
            let y1 = (y * 2 + 1).min(ch - 1);
            for x in 0..next_w as usize {
                let x0 = (x * 2).min(cw - 1);
                let x1 = (x * 2 + 1).min(cw - 1);
                let idx = [
                    (y0 * cw + x0) * 4,
                    (y0 * cw + x1) * 4,
                    (y1 * cw + x0) * 4,
                    (y1 * cw + x1) * 4,
                ];
                let dst = (y * next_w as usize + x) * 4;
                for c in 0..4 {
                    let avg = (u16::from(cur[idx[0] + c])
                        + u16::from(cur[idx[1] + c])
                        + u16::from(cur[idx[2] + c])
                        + u16::from(cur[idx[3] + c])
                        + 2)
                        / 4;
                    next[dst + c] = avg as u8;
                }
            }
        }
        out.extend_from_slice(&next);
        cur = next;
        cur_w = next_w;
        cur_h = next_h;
    }
    out
}

fn renormalize_rgba_normals(raw: &mut [u8]) {
    for px in raw.chunks_exact_mut(4) {
        let nx = f32::from(px[0]) * (2.0 / 255.0) - 1.0;
        let ny = f32::from(px[1]) * (2.0 / 255.0) - 1.0;
        let nz = f32::from(px[2]) * (2.0 / 255.0) - 1.0;
        let len_sq = nx * nx + ny * ny + nz * nz;
        let (x, y, z) = if len_sq > 1e-8 {
            let inv = 1.0 / len_sq.sqrt();
            (nx * inv, ny * inv, nz * inv)
        } else {
            (0.0, 0.0, 1.0)
        };
        px[0] = ((x * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
        px[1] = ((y * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
        px[2] = ((z * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
        px[3] = 255;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "构建 Texture2DArray 需要同步传入调试标签、维度、Mipmap 层数、像素格式与字节数据"
)]
fn make_array_image(
    label: &'static str,
    view_label: &'static str,
    width: u32,
    height: u32,
    layer_count: u32,
    mip_level_count: u32,
    format: TextureFormat,
    data: Vec<u8>,
) -> Image {
    let mut sampler = ImageSamplerDescriptor::linear();
    sampler.label = Some("verdantor_pbr_atlas_sampler".to_owned());
    sampler.set_address_mode(ImageAddressMode::Repeat);
    sampler.set_anisotropic_filter(8);

    Image {
        data: Some(data),
        data_order: TextureDataOrder::LayerMajor,
        texture_descriptor: TextureDescriptor {
            label: Some(label),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: layer_count,
            },
            mip_level_count,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        },
        sampler: ImageSampler::Descriptor(sampler),
        texture_view_descriptor: Some(TextureViewDescriptor {
            label: Some(view_label),
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        }),
        asset_usage: RenderAssetUsages::RENDER_WORLD,
        copy_on_resize: false,
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use image::{ImageBuffer, Luma, Rgb};

    use super::*;

    struct TempAtlasDir(PathBuf);

    impl TempAtlasDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "verdantor_atlas_test_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(path.join("textures")).unwrap();
            Self(path)
        }
    }

    impl Drop for TempAtlasDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn no_texture_pack_falls_back_cleanly_to_1x1_d2_array() {
        let builtin = ContentRegistry::builtin_core();
        let atlas = build_pbr_atlas(builtin, DEFAULT_MAX_TEXTURE_SIZE, None);

        assert_eq!(atlas.stats.width, 1);
        assert_eq!(atlas.stats.height, 1);
        assert_eq!(atlas.stats.layer_count, 1);
        assert_eq!(atlas.stats.mip_level_count, 1);
        assert!(!atlas.stats.from_pack_dir);
        assert_eq!(atlas.stats.loaded_maps, 0);
        assert_eq!(atlas.stats.vram_bytes, 12);

        assert_eq!(
            atlas.albedo_array.texture_descriptor.format,
            TextureFormat::Rgba8UnormSrgb
        );
        assert_eq!(
            atlas.albedo_array.texture_descriptor.label,
            Some("verdantor_pbr_albedo_array")
        );
        assert_eq!(
            atlas.normal_array.texture_descriptor.label,
            Some("verdantor_pbr_normal_array")
        );
        assert_eq!(
            atlas.orm_array.texture_descriptor.label,
            Some("verdantor_pbr_orm_array")
        );
        assert_eq!(
            atlas
                .albedo_array
                .texture_view_descriptor
                .as_ref()
                .and_then(|v| v.label),
            Some("verdantor_pbr_albedo_array_view")
        );
        assert_eq!(
            atlas
                .albedo_array
                .texture_view_descriptor
                .as_ref()
                .and_then(|v| v.dimension),
            Some(TextureViewDimension::D2Array)
        );
        assert_eq!(
            atlas.albedo_array.data.as_deref(),
            Some(&[255, 255, 255, 255][..])
        );
        assert_eq!(
            atlas.normal_array.data.as_deref(),
            Some(&[128, 128, 255, 255][..])
        );
        assert_eq!(
            atlas.orm_array.data.as_deref(),
            Some(&[255, 255, 0, 255][..])
        );
        assert!(
            atlas
                .slots
                .iter()
                .all(|s| s.texture_layer == 0 && s.map_flags == 0)
        );
    }

    #[test]
    fn builds_adaptive_arrays_with_full_mipmap_chain_and_auto_fills_missing_ao() {
        let dir = TempAtlasDir::new("mips");
        fs::write(
            dir.0.join("pack.toml"),
            "id = \"test\"\nname = \"Test\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        fs::write(
            dir.0.join("materials.toml"),
            r#"
[[materials]]
id = "test:rock"
display_name = "Rock"
forms = ["natural", "block"]
hardness = 2.0
base_color = [0.3, 0.3, 0.3]
roughness = 0.80
uv_scale = 0.5
albedo = "textures/rock_albedo.png"
normal = "textures/rock_normal.png"
roughness_map = "textures/rock_rough.png"

[[materials]]
id = "test:solid"
display_name = "Solid"
forms = ["block"]
hardness = 1.0
base_color = [0.6, 0.2, 0.2]
roughness = 0.60
uv_scale = 1.0
"#,
        )
        .unwrap();

        // 写入 16x16 真实 PNG 贴图（故意省略 ao_map，校验自动补 255 与 16->8->4->2->1 5 级 Mipmap）。
        let albedo_img: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_pixel(16, 16, Rgb([180, 120, 60]));
        albedo_img
            .save(dir.0.join("textures/rock_albedo.png"))
            .unwrap();

        let normal_img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(16, 16, |x, _| {
            if x % 2 == 0 {
                Rgb([200, 128, 220])
            } else {
                Rgb([56, 128, 220])
            }
        });
        normal_img
            .save(dir.0.join("textures/rock_normal.png"))
            .unwrap();

        let rough_img: ImageBuffer<Luma<u8>, Vec<u8>> =
            ImageBuffer::from_pixel(16, 16, Luma([190]));
        rough_img
            .save(dir.0.join("textures/rock_rough.png"))
            .unwrap();

        let reg = ContentRegistry::load_from_dir(&dir.0).expect("load temp pack");
        let atlas = build_pbr_atlas(&reg, DEFAULT_MAX_TEXTURE_SIZE, None);

        assert_eq!(atlas.stats.width, 16);
        assert_eq!(atlas.stats.height, 16);
        assert_eq!(atlas.stats.layer_count, 1); // 仅 0=test:rock（test:solid 无贴图且 map_flags=0，不烘焙占位空层）
        assert_eq!(atlas.stats.mip_level_count, 5); // 16, 8, 4, 2, 1
        assert!(atlas.stats.from_pack_dir);
        assert_eq!(atlas.stats.loaded_maps, 3);
        assert_eq!(atlas.stats.expected_maps, 3);

        let expected_layer_bytes = (16 * 16 + 8 * 8 + 4 * 4 + 2 * 2 + 1) * 4;
        let expected_array_bytes = expected_layer_bytes;
        assert_eq!(
            atlas.albedo_array.data.as_ref().unwrap().len(),
            expected_array_bytes
        );
        assert_eq!(
            atlas.normal_array.data.as_ref().unwrap().len(),
            expected_array_bytes
        );
        assert_eq!(
            atlas.orm_array.data.as_ref().unwrap().len(),
            expected_array_bytes
        );
        assert_eq!(atlas.stats.vram_bytes, expected_array_bytes * 3);

        let rock_slot = reg.material_by_name("test:rock").unwrap().slot as usize;
        let solid_slot = reg.material_by_name("test:solid").unwrap().slot as usize;
        assert_eq!(atlas.slots[rock_slot].texture_layer, 0);
        assert_eq!(
            atlas.slots[rock_slot].map_flags,
            MAT_FLAG_HAS_ALBEDO | MAT_FLAG_HAS_NORMAL | MAT_FLAG_HAS_ROUGHNESS_MAP
        );
        assert_eq!(atlas.slots[solid_slot].texture_layer, 0);
        assert_eq!(atlas.slots[solid_slot].map_flags, 0);

        // 验证 layer 0 mip0 ORM R=255 (自动补全 AO), G=190 (粗糙度贴图), B=0。
        let orm = atlas.orm_array.data.as_ref().unwrap();
        assert_eq!(&orm[..4], &[255, 190, 0, 255]);

        // 验证 mip1 法线重新单位化：(+X 与 -X 平均后 X≈128, Y≈128, Z≈255)。
        let normal = atlas.normal_array.data.as_ref().unwrap();
        let mip1_offset = 16 * 16 * 4;
        let n_mip1 = &normal[mip1_offset..mip1_offset + 4];
        assert!((i16::from(n_mip1[0]) - 128).abs() <= 1);
        assert!((i16::from(n_mip1[1]) - 128).abs() <= 1);
        assert_eq!(n_mip1[2], 255);

        // 验证 force_size 强制缩放至 8x8 并生成 4 级 Mipmap (8->4->2->1)。
        let resized = build_pbr_atlas(&reg, DEFAULT_MAX_TEXTURE_SIZE, Some(8));
        assert_eq!(resized.stats.width, 8);
        assert_eq!(resized.stats.height, 8);
        assert_eq!(resized.stats.layer_count, 1);
        assert_eq!(resized.stats.mip_level_count, 4);
        let expected_8x8_layer = (8 * 8 + 4 * 4 + 2 * 2 + 1) * 4;
        assert_eq!(resized.stats.vram_bytes, expected_8x8_layer * 3);

        // 验证 1024x1024 标准分辨率下不再烘焙无用占位空层，精确省去 1 层三通道 Mip 链（16,777,212 B ≈ 16 MiB）。
        let standard_1024 = build_pbr_atlas(&reg, DEFAULT_MAX_TEXTURE_SIZE, Some(1024));
        assert_eq!(standard_1024.stats.layer_count, 1);
        assert_eq!(standard_1024.stats.mip_level_count, 11);
        let one_1024_layer_bytes = layer_mip_chain_bytes(1024, 1024, 11);
        assert_eq!(one_1024_layer_bytes * 3, 16_777_212);
        assert_eq!(standard_1024.stats.vram_bytes, one_1024_layer_bytes * 3);
    }

    #[test]
    fn missing_texture_files_on_disk_fall_back_gracefully_without_panic() {
        let dir = TempAtlasDir::new("missing");
        fs::write(
            dir.0.join("pack.toml"),
            include_str!("../../../packs/core/pack.toml"),
        )
        .unwrap();
        fs::write(
            dir.0.join("materials.toml"),
            include_str!("../../../packs/core/materials.toml"),
        )
        .unwrap();

        let reg = ContentRegistry::load_from_dir(&dir.0).expect("load core without textures");
        let atlas = build_pbr_atlas(&reg, DEFAULT_MAX_TEXTURE_SIZE, None);
        assert_eq!(atlas.stats.width, 1);
        assert_eq!(atlas.stats.height, 1);
        assert_eq!(atlas.stats.layer_count, 1);
        assert!(atlas.stats.from_pack_dir);
        assert_eq!(atlas.stats.loaded_maps, 0);
        assert!(
            atlas
                .slots
                .iter()
                .all(|s| s.texture_layer == 0 && s.map_flags == 0)
        );
    }
}
