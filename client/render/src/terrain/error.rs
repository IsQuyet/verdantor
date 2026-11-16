use std::fmt;

use mesh::MeshError;
use voxel::NaturalId;

/// 自然材质投影或 GPU 资源计划不能保持输入语义。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TerrainError {
    /// 资源尺寸或索引不能由目标整数表示。
    SizeOverflow,
    /// 完整资源超过实际设备能力，不裁切纹理或材料。
    DeviceLimit {
        /// 受限资源。
        resource: &'static str,
        /// 实际需求。
        required: u64,
        /// 设备上限。
        limit: u64,
    },
    /// GPU 资源计划超过对应所有者或单次准备预算。
    Budget {
        /// 完整需求。
        required: usize,
        /// 所有者预算。
        limit: usize,
    },
    /// 内容模式需要真实外观，不能隐式退回几何检查色。
    MissingAppearance(NaturalId),
    /// 材料编号不属于冻结内容快照。
    UnknownMaterial(NaturalId),
    /// 已编译资源之间的引用或像素链不一致。
    InvalidContent(&'static str),
    /// 源顶点没有非负、有限且非空的材料分布。
    InvalidMixture {
        /// 源载荷顶点编号。
        vertex: u32,
    },
    /// 网格属性或源顶点映射不完整。
    InvalidMesh(&'static str),
    /// 自然形状适配失败。
    Mesh(MeshError),
}

impl fmt::Display for TerrainError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeOverflow => formatter.write_str("自然材质资源尺寸或索引溢出"),
            Self::DeviceLimit {
                resource,
                required,
                limit,
            } => {
                write!(formatter, "{resource} 需要 {required}，设备上限为 {limit}")
            }
            Self::Budget { required, limit } => {
                write!(
                    formatter,
                    "自然 GPU 资源需要 {required} 字节，预算为 {limit} 字节"
                )
            }
            Self::MissingAppearance(id) => write!(formatter, "自然材料 {} 没有可绘制外观", id.0),
            Self::UnknownMaterial(id) => write!(formatter, "自然材料 {} 不属于冻结内容", id.0),
            Self::InvalidContent(reason) => write!(formatter, "自然内容 GPU 投影不一致：{reason}"),
            Self::InvalidMixture { vertex } => write!(formatter, "源顶点 {vertex} 的材料分布无效"),
            Self::InvalidMesh(reason) => write!(formatter, "自然材质网格不完整：{reason}"),
            Self::Mesh(error) => write!(formatter, "自然形状适配失败：{error}"),
        }
    }
}

impl std::error::Error for TerrainError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Mesh(error) => Some(error),
            _ => None,
        }
    }
}

impl From<MeshError> for TerrainError {
    fn from(error: MeshError) -> Self {
        Self::Mesh(error)
    }
}
