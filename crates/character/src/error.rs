use query::QueryError;

/// 角色运动控制器无法接受配置或完成求解的原因。
#[derive(Debug, thiserror::Error)]
pub enum MoveError {
    /// 胶囊大小、间隙、台阶、贴地范围或坡度无效。
    #[error("运动学胶囊控制器参数无效")]
    InvalidConfig,
    /// 输入中心、期望位移或位移的长度不是有限值。
    #[error("角色中心或期望位移不有限")]
    InvalidMotion,
    /// 地形查询未能完成；调用方保留原位置。
    #[error(transparent)]
    Terrain(#[from] QueryError),
}
