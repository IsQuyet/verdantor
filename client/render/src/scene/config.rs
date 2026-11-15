use std::num::NonZeroUsize;

/// 场景持有的逻辑网格资源预算，不等同于驱动实际显存或在途帧内存。
#[derive(Debug, Clone, Copy)]
pub struct SceneLimits {
    /// 尚未释放的非空资源上限，包含已撤下但等待资源回收的网格。
    pub max_meshes: NonZeroUsize,
    /// 顶点和索引载荷上限，包含等待资源回收的网格，不含 GPU 对齐和驱动开销。
    pub max_mesh_bytes: NonZeroUsize,
}

/// 单次客户端推进的资源工作量，零预算允许独立推进其他阶段。
#[derive(Debug, Clone, Copy, Default)]
pub struct SceneBudget {
    /// 准备或采用网格的最大次数，空结果和不能进入容量的准备也计入。
    pub updates: usize,
    /// 本次提交给资源系统的顶点与索引字节，不承诺驱动在同一帧完成上传。
    pub upload_bytes: usize,
    /// 从资源系统移除已撤下网格的最大次数，撤下实体不等待此预算。
    pub removals: usize,
}

/// 场景推进的实际工作量，不以提交资源表示已经完成绘制。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SceneProgress {
    /// 本次形状适配次数。
    pub prepared: usize,
    /// 本次采用的结果数，包含确认没有三角形的结果。
    pub installed: usize,
    /// 本次释放的资源数。
    pub removed: usize,
    /// 本次交给资源系统的载荷字节。
    pub uploaded_bytes: usize,
}

/// 场景所有者的目录与资源统计，不统计外部复制的资源或驱动在途帧。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SceneStats {
    /// 当前非空场景实体数，不表示通过视锥测试或已完成绘制的数量。
    pub visible_meshes: usize,
    /// 持有的非空资源总数，包含待回收资源。
    pub meshes: usize,
    /// 持有的顶点和索引载荷总字节。
    pub mesh_bytes: usize,
    /// 已撤下实体、等待资源移除的网格数。
    pub retired: usize,
    /// 等待每帧上传额度的单个已准备结果。
    pub pending: bool,
    /// 已知容量或上传额度不足的目标数，不每帧重复适配它们。
    pub blocked: usize,
}
