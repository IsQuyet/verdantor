use std::{mem::size_of, num::NonZeroUsize};

use bevy_render::render_resource::WgpuLimits;

use super::{GpuNatural, GpuSurface, TerrainError};

/// 来自实际设备和共享资源所有者的限制，不把适配器理论能力当设备已启用能力。
#[derive(Debug, Clone)]
pub struct ContentGpuLimits {
    pub(crate) asset_bytes: NonZeroUsize,
    pub(crate) contents: NonZeroUsize,
    pub(super) dimension: u32,
    pub(super) layers: u32,
    buffer_bytes: u64,
}

impl ContentGpuLimits {
    /// 固定本次所有者预算，正式程序应传 `RenderDevice::limits()`。
    ///
    /// # Errors
    ///
    /// 设备不能容纳标准前向 PBR 与本材质的 storage buffer 时返回错误。
    pub fn new(
        max_asset_bytes: NonZeroUsize,
        max_contents: NonZeroUsize,
        device: &WgpuLimits,
    ) -> Result<Self, TerrainError> {
        // 常规 PBR 的 cluster 三项与 mesh 一项占四个片元 storage，本扩展另占四个。
        check_limit(
            "标准前向 PBR 与自然材质片元 storage buffer 数量",
            8,
            u64::from(device.max_storage_buffers_per_shader_stage),
        )?;
        check_limit("材质绑定组索引", 4, u64::from(device.max_bind_groups))?;
        check_limit(
            "材质 binding 编号范围",
            107,
            u64::from(device.max_bindings_per_bind_group),
        )?;
        check_limit(
            "顶点 shader location 范围",
            10,
            u64::from(device.max_vertex_attributes),
        )?;
        Ok(Self {
            asset_bytes: max_asset_bytes,
            contents: max_contents,
            dimension: device.max_texture_dimension_2d,
            layers: device.max_texture_array_layers,
            buffer_bytes: device
                .max_buffer_size
                .min(device.max_storage_buffer_binding_size),
        })
    }

    pub(crate) fn check_buffer(&self, bytes: usize) -> Result<(), TerrainError> {
        check_limit(
            "storage buffer 字节",
            u64::try_from(bytes).map_err(|_| TerrainError::SizeOverflow)?,
            self.buffer_bytes,
        )
    }
}

pub(super) fn shared_bytes(
    image: usize,
    surfaces: usize,
    naturals: usize,
    hard: usize,
    limits: &ContentGpuLimits,
) -> Result<usize, TerrainError> {
    let mut total = image;
    for (count, stride) in [
        (surfaces, size_of::<GpuSurface>()),
        (naturals, size_of::<GpuNatural>()),
        (hard, size_of::<u32>()),
    ] {
        let bytes = count
            .checked_mul(stride)
            .ok_or(TerrainError::SizeOverflow)?;
        limits.check_buffer(bytes)?;
        total = total.checked_add(bytes).ok_or(TerrainError::SizeOverflow)?;
    }
    if total > limits.asset_bytes.get() {
        return Err(TerrainError::Budget {
            required: total,
            limit: limits.asset_bytes.get(),
        });
    }
    Ok(total)
}

pub(super) fn check_limit(
    resource: &'static str,
    required: u64,
    limit: u64,
) -> Result<(), TerrainError> {
    if required > limit {
        Err(TerrainError::DeviceLimit {
            resource,
            required,
            limit,
        })
    } else {
        Ok(())
    }
}
