use std::num::NonZeroUsize;

/// 场景独占的不可变网格资产组预算，不等同于驱动实际显存或在途帧内存。
#[derive(Debug, Clone, Copy)]
pub struct SceneLimits {
    /// 尚未释放的非空资产组上限，包含已撤下但等待回收的旧组。
    pub max_meshes: NonZeroUsize,
    /// 顶点、索引、每网格材质参数与权重 buffer 的逻辑字节上限。
    ///
    /// 包含退役旧组。共享内容图像和表由 `TerrainResources` 单独计费。
    pub max_asset_bytes: NonZeroUsize,
    /// 背景打包的预留与等待安装的成品合计上限，按逻辑资产字节计。
    pub max_prepared_bytes: NonZeroUsize,
}

/// 单次客户端推进的资源工作量，零预算允许独立推进其他阶段。
#[derive(Debug, Clone, Copy, Default)]
pub struct SceneBudget {
    /// 接纳、回报消费和场景采用各自每次推进的工作数上限。
    pub updates: usize,
    /// 本次提交给资源系统的完整每网格资产组字节，不承诺同帧完成上传。
    pub upload_bytes: usize,
    /// 从资源系统移除已退役资产组的最大次数，撤下表现不等待此预算。
    pub removals: usize,
}

/// 场景推进的实际工作量，不以提交资源表示已经完成绘制。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SceneProgress {
    /// 本次收到的有效准备结果和当场采用的空结果数。
    pub prepared: usize,
    /// 本次采用的结果数，包含确认没有三角形的结果。
    pub installed: usize,
    /// 本次释放的完整资产组数。
    pub removed: usize,
    /// 本次交给资源系统的每网格资产载荷字节。
    pub uploaded_bytes: usize,
}

/// 场景所有者的目录与独占资源统计，不重复计入共享内容资源。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SceneStats {
    /// 当前非空表现实体数，不表示通过视锥测试或已完成绘制的数量。
    pub visible_meshes: usize,
    /// 持有的非空资产组总数，包含待回收旧组。
    pub meshes: usize,
    /// 独占网格、参数与权重 buffer 的逻辑字节，包含待回收旧组。
    pub asset_bytes: usize,
    /// 已撤下或已替换、等待回收的旧组数。
    pub retired: usize,
    /// 等待上传额度或旧组回收的单个受限准备结果。
    pub pending: bool,
    /// 排队、执行或尚未消费回报的后台打包任务数。
    pub packing: usize,
    /// 打包任务中已经进入回报队列的数量。
    pub packing_reports: usize,
    /// 已完成但尚未安装的 CPU 网格数，包含单独等待容量的结果。
    pub prepared: usize,
    /// 在途预留与已完成网格合计占用的逻辑字节。
    pub preparation_bytes: usize,
    /// 已知容量或单次上传额度不足的目标数，不逐帧重复准备。
    pub blocked: usize,
}

impl SceneStats {
    /// 所有打包和待采用结果均已离开 CPU 周转区。
    #[must_use]
    pub const fn preparation_idle(self) -> bool {
        self.packing == 0 && self.prepared == 0
    }
}
