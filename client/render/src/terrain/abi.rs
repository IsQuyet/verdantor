use bevy_math::{UVec4, Vec4};
use bevy_reflect::Reflect;
use bevy_render::render_resource::ShaderType;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable, ShaderType, Reflect)]
pub(crate) struct TerrainUniform {
    pub mode: u32,
    pub padding_0: u32,
    pub padding_1: u32,
    pub padding_2: u32,
}

/// 每个纹理保留原生尺寸和 mip 数，物理数组只负责存储。
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable, ShaderType)]
pub(crate) struct GpuTexture {
    pub dimensions: UVec4,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable, ShaderType)]
pub(crate) struct GpuSurface {
    /// 由可信 `TextureId` 映射而来的原生宽、高、物理层和 mip 数。
    pub texture: UVec4,
    pub tint: Vec4,
    pub parameters: Vec4,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable, ShaderType)]
pub(crate) struct GpuNatural {
    pub surfaces: UVec4,
    pub projection: Vec4,
    pub hard_neighbors: UVec4,
}

/// 一个三角形完整材料并集中的一项，权重对应三个源顶点。
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable, ShaderType)]
pub struct TerrainInfluence {
    /// 三个源顶点各自对该材料的权重。
    pub weights: Vec4,
    /// 已冻结的 GPU 自然材质稠密行号。
    pub material: UVec4,
    /// 基于绝对 Chunk 原点与纹理周期计算的投影相位。
    pub phase: Vec4,
}

#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};

    use naga::TypeInner;

    use super::*;

    // 实际着色器结构成员偏移及总跨度符合类型布局。
    #[test]
    fn shader_member_offsets_and_spans_match_rust_layouts() {
        let module = naga::front::wgsl::parse_str(include_str!("types.wesl")).unwrap();
        macro_rules! check {
            ($rust_name:ident, $shader_name:ident { $($field:ident),+ $(,)? }) => {{
                let (_, ty) = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some(stringify!($shader_name))).unwrap();
                let TypeInner::Struct { members, span } = &ty.inner else {
                    panic!("GPU ABI 必须是结构");
                };
                let expected = [$( (stringify!($field), offset_of!($rust_name, $field)) ),+];
                assert_eq!(members.len(), expected.len());
                for (member, (name, offset)) in members.iter().zip(expected) {
                    assert_eq!(member.name.as_deref(), Some(name));
                    assert_eq!(usize::try_from(member.offset).unwrap(), offset);
                }
                assert_eq!(usize::try_from(*span).unwrap(), size_of::<$rust_name>());
                assert_eq!(<$rust_name as ShaderType>::min_size().get(), u64::try_from(size_of::<$rust_name>()).unwrap());
            }};
        }
        check!(
            TerrainUniform,
            TerrainUniform {
                mode,
                padding_0,
                padding_1,
                padding_2
            }
        );
        check!(GpuTexture, GpuTexture { dimensions });
        check!(
            GpuSurface,
            GpuSurface {
                texture,
                tint,
                parameters
            }
        );
        check!(
            GpuNatural,
            GpuNatural {
                surfaces,
                projection,
                hard_neighbors
            }
        );
        check!(
            TerrainInfluence,
            GpuInfluence {
                weights,
                material,
                phase
            }
        );
    }
}
