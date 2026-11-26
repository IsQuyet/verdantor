/// 可以移交到共享计算池的私有工作，不直接发布领域事实。
///
/// 来源校验由领域入口完成。排队任务在停止或致命故障后走取消路径，
/// 取消产物也属于正常回报，由领域所有者归还其物理任务凭证。
pub trait ComputeTask: Send + 'static {
    /// 与本任务类型绑定的可复用工作缓冲，不跨任务种类混用。
    type Scratch: Default + Send + 'static;
    /// 执行或取消的领域结果，正常业务失败可以作为此类型的一部分返回。
    type Output: Send + 'static;

    /// 执行计算，只读取已经绑定的输入。
    fn execute(self, scratch: &mut Self::Scratch) -> Self::Output;
    /// 尚未执行时取消，不丢弃领域任务生命周期的完成确认。
    fn cancel(self) -> Self::Output;
}

/// 一个待接纳的任务及其只读定位标签，不用回调在故障路径中重新查询任务身份。
#[derive(Debug)]
#[must_use = "未接纳的工作须由领域所有者重试、取消或结束其所属生命周期"]
pub struct TaskInput<K, T> {
    pub(crate) key: K,
    pub(crate) task: T,
}

impl<K: Copy, T> TaskInput<K, T> {
    /// 标签由领域所有者从输入事实派生，本层不分配世界或区域身份。
    pub const fn new(key: K, task: T) -> Self {
        Self { key, task }
    }
    /// 取得原始定位标签。
    #[must_use]
    pub const fn key(&self) -> K {
        self.key
    }
    /// 收回尚未接纳的工作，标签不会改变工作载荷。
    #[must_use]
    pub fn into_task(self) -> T {
        self.task
    }
}

/// 有界接纳被拒绝，始终保留原输入。
#[derive(Debug)]
pub enum SubmitRejected<K, T> {
    /// 排队、执行与未消费回报已达到容量。
    Full(TaskInput<K, T>),
    /// 任务域已发生致命计算故障。
    Failed(TaskInput<K, T>),
}

impl<K, T> SubmitRejected<K, T> {
    /// 收回未接纳的输入，由领域入口决定重试或取消。
    pub fn into_input(self) -> TaskInput<K, T> {
        match self {
            Self::Full(input) | Self::Failed(input) => input,
        }
    }
}

/// 正常结果或任务执行、取消、私有缓冲释放中的致命故障。
///
/// 结果消费与领域发布分别完成，出队只归还本层接纳容量。
#[derive(Debug)]
#[must_use = "任务回报须消费或在明确结束任务域时释放"]
pub enum TaskEvent<K, O> {
    /// 任务已经执行或确认取消。
    Completed {
        /// 提交时绑定的定位标签。
        key: K,
        /// 领域完成结果。
        output: O,
    },
    /// 任务执行或任务域清理已经失败，不能继续接纳新工作。
    Failed {
        /// Some 为提交时绑定的任务标签，None 为无法归属单个任务的缓存清理故障。
        key: Option<K>,
        /// 后台异常或私有缓冲交接失败的原因。
        message: String,
    },
}
