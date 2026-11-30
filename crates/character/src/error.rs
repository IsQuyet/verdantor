use query::QueryError;

/// 角色运动控制器无法接受配置或完成求解的原因。
#[derive(Debug, thiserror::Error)]
pub enum MoveError {
    /// 胶囊大小、间隙、台阶、贴地范围或坡度无效。
    #[error("运动学胶囊控制器参数无效")]
    InvalidConfig,
    /// 输入中心或期望位移非有限，或其长度无法表示。
    #[error("角色中心或期望位移无效")]
    InvalidMotion,
    /// 行走输入分量非有限或不在 `[-1, 1]` 内。
    #[error("角色行走输入无效")]
    InvalidWalkIntent,
    /// 固定步行速度、重力、下落速度或步长无效。
    #[error("固定步行规则参数无效")]
    InvalidWalkConfig,
    /// 姿势换锚时遇到无法表示的世界坐标。
    #[error(transparent)]
    Space(#[from] space::SpaceError),
    /// 地形查询未能完成；调用方保留原位置。
    #[error(transparent)]
    Terrain(#[from] QueryError),
}
